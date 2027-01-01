"""Build the end-to-end deck from the saved metrics, models and Streamlit screenshots.

    python -m presentation.build_presentation      # after run_end_to_end.sh
"""
from __future__ import annotations

import io
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from src.evaluation.uplift_metrics import policy_values
from src.features.feature_engineering import RAW_SCHEMA, build_features
from src.models.dml_uplift import SideModels, load_split, load_xlearner
from src.models.dragonnet_gpu import DragonNetPredictor
from src.models.policy_optimizer import decide
from src.utils.io_helpers import ROOT, SIDES, load_config, load_json, output_dir

OUT = ROOT / "presentation" / "Causal_Uplift_Retention_End_to_End.pptx"
NAVY, BLUE, ORANGE, AQUA, YELLOW = "14233C", "257DE0", "F47230", "00B894", "F2A600"
INK, MUTED, TINT, WHITE, GREY = "1C1C1C", "5F6672", "F1F4F9", "FFFFFF", "9A9A9A"
HEAD, BODY = "Cambria", "Calibri"
MODELS = [("causal_forest", "Causal Forest DML", BLUE), ("x_learner", "X-Learner", ORANGE),
          ("dragonnet", "DragonNet", AQUA)]
CFG = load_config()


def rgb(color: str) -> RGBColor:
    return RGBColor.from_string(color)


def usd(v: float) -> str:
    return f"-${-v:,.0f}" if v < -0.5 else f"${abs(v):,.0f}"


def pct(v: float) -> str:
    return f"{v:.0%}"


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self._theme()
        self._layouts()
        self.sections: list[tuple[str, list]] = []

    # ------------------------------------------------------------- template
    def _theme(self) -> None:
        master = self.prs.slide_master
        part = next(r.target_part for r in master.part.rels.values() if r.reltype.endswith("/theme"))
        root = etree.fromstring(part.blob)
        ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": TINT, "accent1": BLUE, "accent2": ORANGE,
                  "accent3": AQUA, "accent4": YELLOW, "accent5": GREY, "accent6": "6A4CE2"}
        for name, value in colors.items():
            node = root.find(f".//a:clrScheme/a:{name}", ns)
            for child in list(node):
                node.remove(child)
            etree.SubElement(node, qn("a:srgbClr"), val=value)
        for tag, face in (("majorFont", HEAD), ("minorFont", BODY)):
            root.find(f".//a:{tag}/a:latin", ns).set("typeface", face)
        part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    def _layouts(self) -> None:
        """Re-position the stock title layouts for 16:9."""
        boxes = {0: {0: (0.9, 2.0, 11.5, 1.9), 1: (0.9, 4.2, 11.5, 1.2)},
                 2: {0: (0.9, 2.5, 11.5, 1.4), 1: (0.9, 4.1, 11.5, 1.6)},
                 5: {0: (0.5, 0.3, 12.3, 0.85)}}
        for index, wanted in boxes.items():
            layout = self.prs.slide_layouts[index]
            for ph in layout.placeholders:
                idx = ph.placeholder_format.idx
                if idx in wanted:
                    ph.left, ph.top, ph.width, ph.height = (Inches(v) for v in wanted[idx])

    # ------------------------------------------------------------- slides
    def section(self, name: str) -> None:
        self.sections.append((name, []))

    def _add(self, layout: int):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[layout])
        self.sections[-1][1].append(slide)
        return slide

    @staticmethod
    def _background(slide, color: str) -> None:
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = rgb(color)

    @staticmethod
    def _style(shape, text: str, size: int, color: str, bold=False, font=None, align=PP_ALIGN.LEFT) -> None:
        shape.text_frame.text = text
        shape.text_frame.word_wrap = True
        for p in shape.text_frame.paragraphs:
            p.alignment = align
            for run in p.runs:
                run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, rgb(color)
                if font:
                    run.font.name = font

    def cover(self, title: str, subtitle: str, layout: int = 0):
        slide = self._add(layout)
        self._background(slide, NAVY)
        self._style(slide.shapes.title, title, 40 if layout == 0 else 36, WHITE, True, "+mj-lt")
        body = slide.placeholders[1]
        self._style(body, subtitle, 18, "CADCFC")
        return slide

    def slide(self, title: str, notes: str = ""):
        slide = self._add(5)
        self._style(slide.shapes.title, title, 28, NAVY, True, "+mj-lt")
        box = self.text(slide, 12.2, 7.02, 0.8, 0.3, "0", size=10, color=MUTED, align=PP_ALIGN.RIGHT)
        run = box.text_frame.paragraphs[0].runs[0]
        field = box.text_frame.paragraphs[0]._p.makeelement(qn("a:fld"), id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}",
                                                           type="slidenum")
        field.append(run._r.find(qn("a:rPr")))
        etree.SubElement(field, qn("a:t")).text = str(len(self.prs.slides))
        run._r.addprevious(field)
        run._r.getparent().remove(run._r)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    # ------------------------------------------------------------- elements
    def text(self, slide, x, y, w, h, text, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, font=None):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        box.text_frame.margin_left = box.text_frame.margin_right = 0
        self._style(box, text, size, color, bold, font, align)
        return box

    def bullets(self, slide, x, y, w, h, items: list, size=15, space=8):
        """Items are strings or (bold lead, rest) pairs."""
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = 0
        for i, item in enumerate(items):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.space_after = Pt(space)
            props = p._p.get_or_add_pPr()
            props.set("marL", str(Inches(0.22)))
            props.set("indent", str(-Inches(0.22)))
            etree.SubElement(props, qn("a:buChar"), char="•")
            lead, rest = item if isinstance(item, tuple) else ("", item)
            for value, bold in ((lead, True), (rest, False)):
                if value:
                    run = p.add_run()
                    run.text = value
                    run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, rgb(INK)
        return box

    def card(self, slide, x, y, w, h, head: str, body: str = "", fill=TINT, head_color=NAVY, size=13,
             head_size=16):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = 0.06
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
        shape.line.fill.background()
        shape.shadow.inherit = False
        frame = shape.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.TOP
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(frame, side, Inches(0.14))
        dark = fill in (NAVY, BLUE)
        parts = [(head, head_size, WHITE if dark else head_color, True), (body, size, WHITE if dark else INK, False)]
        for i, (value, points, color, bold) in enumerate(part for part in parts if part[0]):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.alignment = PP_ALIGN.LEFT
            p.space_after = Pt(4)
            run = p.add_run()
            run.text = value
            run.font.size, run.font.bold, run.font.color.rgb = Pt(points), bold, rgb(color)
        return shape

    def flow(self, slide, x, y, w, h, steps: list[tuple[str, str]], per_row: int, gap=0.32, size=11):
        """Numbered process cards joined by arrows, wrapping into rows."""
        width = (w - gap * (per_row - 1)) / per_row
        for i, (head, body) in enumerate(steps):
            row, col = divmod(i, per_row)
            left, top = x + col * (width + gap), y + row * (h + 0.35)
            self.card(slide, left, top, width, h, head, body, size=size, head_size=13)
            if col < per_row - 1 and i < len(steps) - 1:
                arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + width + 0.05),
                                               Inches(top + h / 2 - 0.11), Inches(gap - 0.1), Inches(0.22))
                arrow.fill.solid()
                arrow.fill.fore_color.rgb = rgb(BLUE)
                arrow.line.fill.background()

    def table(self, slide, x, y, w, rows: list[list], widths: list[float] | None = None, size=12,
              row_h=0.32, bold_first_col=False):
        shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                       Inches(row_h * len(rows)))
        table = shape.table
        table.horz_banding = True
        total = sum(widths) if widths else len(rows[0])
        for c in range(len(rows[0])):
            table.columns[c].width = Emu(int(Inches(w) * (widths[c] if widths else 1) / total))
        for r, row in enumerate(rows):
            table.rows[r].height = Inches(row_h)
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.margin_left = cell.margin_right = Inches(0.07)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else (TINT if r % 2 == 0 else WHITE))
                self._style(cell, str(value), size, WHITE if r == 0 else INK,
                            bold=r == 0 or (bold_first_col and c == 0))
        return shape

    def bar_chart(self, slide, x, y, w, h, categories, series: dict, title="", colors=(BLUE, ORANGE, AQUA, YELLOW),
                  fmt="#,##0.0", labels=True, horizontal=False):
        data = CategoryChartData()
        data.categories = [str(c) for c in categories]
        for name, values in series.items():
            data.add_series(name, [float(v) for v in values])
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        chart = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
        self._chart_frame(chart, title, len(series) > 1, fmt)
        for s, color in zip(chart.plots[0].series, colors):
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = rgb(color)
            s.invert_if_negative = False
        if all(v >= 0 for values in series.values() for v in values):
            chart.value_axis.minimum_scale = 0
        if labels:
            plot = chart.plots[0]
            plot.has_data_labels = True
            plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
            plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            plot.data_labels.font.size = Pt(10)
        if horizontal:
            chart.category_axis.reverse_order = True
        return chart

    def xy_chart(self, slide, x, y, w, h, series: list[tuple], title="", x_title="", fmt="#,##0"):
        data = XyChartData()
        for name, xs, ys, _ in series:
            s = data.add_series(name)
            for a, b in zip(xs, ys):
                s.add_data_point(float(a), float(b))
        chart = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y), Inches(w),
                                       Inches(h), data).chart
        self._chart_frame(chart, title, True, fmt)
        for s, (_, _, _, color) in zip(chart.plots[0].series, series):
            s.smooth = False
            s.format.line.color.rgb = rgb(color)
            s.format.line.width = Pt(2)
        if x_title:
            axis = chart.category_axis
            axis.has_title = True
            axis.axis_title.text_frame.text = x_title
            axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
        return chart

    @staticmethod
    def _chart_frame(chart, title: str, legend: bool, fmt: str) -> None:
        chart.font.size, chart.font.name, chart.font.color.rgb = Pt(11), "+mn-lt", rgb(MUTED)
        chart.has_title = bool(title)
        if title:
            chart.chart_title.text_frame.text = title
            run = chart.chart_title.text_frame.paragraphs[0].runs[0]
            run.font.size, run.font.bold, run.font.color.rgb = Pt(13), True, rgb(NAVY)
        chart.has_legend = legend
        if legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        axis = chart.value_axis
        axis.has_major_gridlines = True
        axis.major_gridlines.format.line.color.rgb = rgb("E3E6EB")
        axis.tick_labels.number_format, axis.tick_labels.number_format_is_linked = fmt, False

    def picture(self, slide, source, x, y, w, h, alt: str):
        """Fit an image (path or PIL image) inside the box, keeping its aspect ratio."""
        image = Image.open(source) if isinstance(source, Path) else source
        scale = min(w / image.width, h / image.height)
        width, height = image.width * scale, image.height * scale
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "PNG")
        buffer.seek(0)
        pic = slide.shapes.add_picture(buffer, Inches(x + (w - width) / 2), Inches(y), Inches(width), Inches(height))
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        return pic

    def finish(self, toc_slide, path: Path) -> None:
        # Table of contents with clickable entries.
        entries = [(name, slides) for name, slides in self.sections if name != "Opening"]
        numbers = {s.slide_id: n for n, s in enumerate(self.prs.slides, 1)}
        for i, (name, slides) in enumerate(entries):
            col, row = divmod(i, 5)
            left, top = 0.6 + col * 6.2, 1.5 + row * 1.08
            card = self.card(toc_slide, left, top, 5.9, 0.9, f"{i + 1}.  {name}",
                             f"Slides {numbers[slides[0].slide_id]} to {numbers[slides[-1].slide_id]}", size=12)
            card.click_action.target_slide = slides[0]
        # PowerPoint sections.
        root = self.prs.part._element
        p14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
        ext_list = etree.SubElement(root, qn("p:extLst"))
        ext = etree.SubElement(ext_list, qn("p:ext"), uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
        lst = etree.SubElement(ext, f"{{{p14}}}sectionLst", nsmap={"p14": p14})
        for i, (name, slides) in enumerate(self.sections):
            node = etree.SubElement(lst, f"{{{p14}}}section", name=name,
                                    id=f"{{00000000-0000-4000-8000-{i + 1:012d}}}")
            ids = etree.SubElement(node, f"{{{p14}}}sldIdLst")
            for s in slides:
                etree.SubElement(ids, f"{{{p14}}}sldId", id=str(s.slide_id))
        self.prs.save(path)


# ------------------------------------------------------------------ data
def load() -> dict:
    m = output_dir("metrics")
    return {"eval": load_json(m / "evaluation_metrics.json"), "flow": load_json(m / "flow_report.json"),
            "curves": load_json(m / "qini_curves.json"), "dml": load_json(m / "training_dml.json"),
            "net": load_json(m / "training_dragonnet.json")}


def compare_models_end_to_end() -> pd.DataFrame:
    """Run the same allocation policy on each causal model's estimates and score it against the truth."""
    rows = []
    for side in SIDES:
        test = load_split(side, "test")
        models = SideModels.load(side)
        X = build_features(test, side)[models.feature_names].to_numpy()
        pred = models.predict(test)
        xl, net = load_xlearner(side), DragonNetPredictor(side, device="cpu")

        def timed(fn):
            started = time.perf_counter()
            value = fn()
            return value, (time.perf_counter() - started) * 1000

        _, forest_ms = timed(lambda: models.forest.const_marginal_effect(X))
        x_tau, x_ms = timed(lambda: np.column_stack(
            [np.asarray(xl.effect(X, T0=0, T1=k)).ravel() for k in (1, 2, 3)]))
        d_tau, d_ms = timed(lambda: net.effects(test))
        data = {"t": test["treatment"].to_numpy(), "y": test["outcome_margin"].to_numpy(float),
                "redeemed": test["redeemed"].to_numpy(float), "e": models.propensity.predict_proba(X),
                "mu0_hat": pred["mu0"], "tau_hat": pred["tau"], "r_hat": pred["r"],
                "mu0_true": test["mu0_true"].to_numpy(),
                "tau_true": test[[f"tau_true_{k}" for k in (1, 2, 3)]].to_numpy(),
                "r_true": test[[f"r_true_{k}" for k in (1, 2, 3)]].to_numpy(),
                "archetype_true": test["archetype_true"].to_numpy()}
        costs = np.asarray(CFG[side]["costs"])
        budget = CFG[side]["budget_per_user"] * len(test)
        variants = [("Causal Forest DML + interval gate (served)", pred["tau"], pred["lb"], forest_ms),
                    ("Causal Forest DML, point estimate", pred["tau"], pred["tau"], forest_ms),
                    ("X-Learner, point estimate", x_tau, x_tau, x_ms),
                    ("DragonNet, point estimate", d_tau, d_tau, d_ms),
                    ("Oracle: true effects", data["tau_true"], data["tau_true"], np.nan)]
        for name, tau, lb, ms in variants:
            r = data["r_true"] if name.startswith("Oracle") else pred["r"]
            decision = decide(side, tau, lb, r, pred["mu0"], test["market_occupancy"].to_numpy(),
                              models.baseline_threshold, budget=budget)
            v = policy_values(decision.arm, data, costs)
            rows.append({"side": side, "variant": name, "net": v["true_incremental_net_total"],
                         "spend": v["true_spend_total"], "treated": v["treated_share"],
                         "wasted": v["false_targeting_rate"], "dogs": v["sleeping_dogs_treated_share"],
                         "score_ms": ms})
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir("metrics") / "model_policy_comparison.csv", index=False)
    return frame


def crop_table(side: str, number: int, key: str, n_rows: int) -> Image.Image:
    """The worked-examples table from a flow-stage screenshot."""
    image = Image.open(output_dir("screenshots") / f"flow_{side}_{number:02d}_{key}.png").convert("RGB")
    pixels = np.asarray(image).astype(int)
    column = pixels[:, 20]
    # First row of the table header: a light grey band below the stage description.
    header = (np.abs(column - np.array([247, 247, 246])).max(axis=1) <= 3)
    top = next(i for i in range(60, len(header) - 10) if header[i:i + 10].all())
    strip = np.abs(pixels[top + 3] - np.array([247, 247, 246])).max(axis=1) <= 3
    right = next(x for x in range(40, image.width - 12) if not strip[x:x + 12].any()) + 2
    return image.crop((12, top - 2, right, min(image.height, top + 37 + 35 * n_rows + 4)))


def crop(name: str, box: tuple[float, float, float, float]) -> Image.Image:
    image = Image.open(output_dir("screenshots") / name)
    return image.crop((int(box[0] * image.width), int(box[1] * image.height),
                       int(box[2] * image.width), int(box[3] * image.height)))


# ------------------------------------------------------------------ content
ARCHETYPE_STORY = [("Persuadable", "Acts only if offered. The only group worth spending on.", BLUE),
                   ("Always-Taker", "Returns anyway. A discount is pure margin loss.", AQUA),
                   ("Lost Cause", "Will not return whatever is offered.", GREY),
                   ("Sleeping Dog", "The offer itself pushes them away.", ORANGE)]

STAGE_MESSAGE = {
    "guest": {
        "signal": "Four real test-split guests; the system sees only what happened after stay 1",
        "features": "Friction, search intent and marketing fatigue are derived from raw signals",
        "propensity": "Past campaigns treated guests unevenly, so raw comparisons would mislead",
        "baseline": "Before any offer, estimate what each guest is worth and who would redeem",
        "cate": "Only guest A shows a clear positive effect; guest B is harmed by offers",
        "economics": "An offer qualifies only if it is confidently positive and pays for itself",
        "archetype": "The four guests land in the four behavioral groups",
        "budget": "A full market blocks travel credits: guest A gets trust recovery instead",
        "decision": "Three correct holds and one offer that pays back",
    },
    "host": {
        "signal": "Four real test-split hosts, seen on day 14 of their listing",
        "features": "Price gap, calendar openness, scarcity and response time drive the host view",
        "propensity": "Stalled and over-priced listings were contacted more often in the past",
        "baseline": "Host value at stake is several times larger than guest value",
        "cate": "Host effects are larger and noisier than guest effects",
        "economics": "Wide intervals keep hosts C and D below the bar",
        "archetype": "Predicted groups differ from the latent truth for three of four hosts",
        "budget": "The host budget is not binding at the evaluation level",
        "decision": "One good offer, one right hold, two missed opportunities",
    },
}
STAGE_STORY = {
    "guest": {
        "signal": "Guest A had a severe ticket and a bad review. Guest C had a smooth stay. The system must tell them apart.",
        "features": "The friction index condenses delay, tickets and review into one number from 0 to 1.",
        "propensity": "The logged arm is shown for each guest. Every arm had some chance, which is what makes estimation possible.",
        "baseline": "A guest who would return anyway is worth protecting, not subsidising.",
        "cate": "Compare each model with TRUE effect: this is only possible because the data is synthetic.",
        "economics": "Net margin = effect minus (cost x chance of redemption).",
        "archetype": "Archetypes explain a decision to a business owner; they do not replace the margin test.",
        "budget": "Guest A's market is 92% full. At 70% the system would send the $50 credit.",
        "decision": "For A the truly best arm is the $50 credit, but the guardrail correctly keeps it out of a full market.",
    },
    "host": {
        "signal": "Host A is new, priced above comparables and has no booking. Host B's profile looks established.",
        "features": "Demand divided by supply becomes the scarcity index.",
        "propensity": "Confounding is strong: the nudge went mostly to listings already in trouble.",
        "baseline": "The churn score is what a conventional system would target on.",
        "cate": "For A the forest ranks co-host first, as the truth does, but its estimates are about half the true size.",
        "economics": "C and D have positive estimates but intervals that include zero.",
        "archetype": "Host archetypes are much harder to recover than guest archetypes.",
        "budget": "Nobody is cut for budget reasons; qualification is the constraint.",
        "decision": "C and D were truly persuadable. This is the cost of demanding a positive lower bound.",
    },
}

ABBREVIATIONS = [
    ("AI", "Artificial Intelligence", "Software that performs tasks needing judgement"),
    ("ADR", "Average Daily Rate", "Average nightly price actually charged"),
    ("API", "Application Programming Interface", "How other software calls this system"),
    ("ATE", "Average Treatment Effect", "Mean effect of an offer over everyone"),
    ("AUUC", "Area Under the Uplift Curve", "Ranking quality of an uplift model"),
    ("CATE", "Conditional Average Treatment Effect", "Effect of an offer for users like this one"),
    ("CI", "Confidence Interval", "Plausible range of an estimate"),
    ("CPU / GPU", "Central / Graphics Processing Unit", "General processor / parallel processor"),
    ("CUDA", "Compute Unified Device Architecture", "NVIDIA's GPU computing platform"),
    ("DML", "Double Machine Learning", "Causal estimation after removing nuisance effects"),
    ("DR", "Doubly Robust", "Right if either the outcome or propensity model is right"),
    ("E2E", "End to End", "From raw data to decision and measurement"),
    ("GBV", "Gross Booking Value", "Total amount a guest pays for a booking"),
    ("IPW", "Inverse Propensity Weighting", "Reweighting logs to mimic a fair experiment"),
    ("LB", "Lower Bound", "Low end of the confidence interval"),
    ("LTV", "Lifetime Value", "Margin a user brings over time (here 12 months)"),
    ("MAE", "Mean Absolute Error", "Average size of prediction mistakes"),
    ("ML", "Machine Learning", "Models learned from data"),
    ("RCT", "Randomized Controlled Trial", "Experiment with random assignment"),
    ("REST", "Representational State Transfer", "The web style the API follows"),
    ("RMSE", "Root Mean Square Error", "Error measure that penalizes large misses"),
    ("ROC-AUC", "Area Under the ROC Curve", "Chance a positive is ranked above a negative"),
    ("ROI", "Return on Investment", "Net gain per dollar spent"),
    ("SHAP", "SHapley Additive exPlanations", "Share of a prediction due to each feature"),
    ("SNIPS", "Self-Normalized IPW Score", "A steadier form of IPW"),
    ("CF / X / DN", "Causal Forest / X-Learner / DragonNet", "The three effect models, in short form"),
    ("p50 / p95", "50th / 95th percentile", "Typical / slow-case response time"),
    ("TLS", "Transport Layer Security", "Encryption of network traffic"),
    ("UI", "User Interface", "The Streamlit screens"),
    ("XGB", "XGBoost", "Gradient-boosted decision trees"),
]
DOMAIN_TERMS = [
    ("Two-sided marketplace", "A platform that needs both guests (demand) and hosts (supply)"),
    ("Guest", "A traveller who books a stay"),
    ("Host", "An owner or manager who lists a property"),
    ("Second-action activation", "Getting a user to act again: a second stay, or a listing's first booking"),
    ("Churn", "No further activity within 12 months"),
    ("Retention", "Keeping users active"),
    ("Contribution margin", "Booking fees minus support costs and refunds"),
    ("Incentive burn", "Money spent on redeemed credits and services"),
    ("Redemption", "The user actually uses the offer, so its cost is incurred"),
    ("Blanket discount", "The same offer sent to everyone"),
    ("Resolution center ticket", "A complaint or dispute opened about a stay"),
    ("Review delta", "Rating given compared with what was expected"),
    ("Comps", "Comparable nearby listings used as a price benchmark"),
    ("Smart Pricing", "Automated price recommendations for hosts"),
    ("Superhost coaching", "A one-to-one call with a highly rated host"),
    ("Co-Host matching", "Pairing an owner with a local manager"),
    ("Calendar openness", "Share of coming nights available to book"),
    ("Market occupancy", "Share of available nights already booked in a destination"),
    ("Supply liquidity / scarcity", "How much demand there is compared with available listings"),
    ("Instant Book", "Guests can book without host approval"),
]
CAUSAL_TERMS = [
    ("Treatment / arm", "One of the interventions, or control (nothing)"),
    ("Control / holdout", "Users who receive no intervention"),
    ("Counterfactual", "What would have happened under a different action"),
    ("Uplift", "The change in outcome caused by an offer"),
    ("Persuadable", "Responds positively only when treated"),
    ("Always-Taker", "Has the good outcome with or without the offer"),
    ("Lost Cause", "Has the poor outcome with or without the offer"),
    ("Sleeping Dog", "Does worse because of the offer"),
    ("Confounding", "A factor that drives both who was treated and the outcome"),
    ("Propensity", "Probability of having received an arm"),
    ("Overlap", "Every kind of user had some chance of every arm"),
    ("Nuisance model", "Helper model needed to isolate the effect"),
    ("Residualization", "Subtracting what is predictable before estimating the effect"),
    ("Cross-fitting", "Predicting each row with a model that did not train on it"),
    ("Targeted regularization", "DragonNet's correction toward an unbiased estimate"),
    ("Qini curve", "Incremental gain as more of the ranked users are targeted"),
    ("Top-decile lift", "Effect in the best-scored 10% divided by the average effect"),
    ("Shadow price (lambda)", "Extra value a dollar must earn when budget is tight"),
    ("Off-policy evaluation", "Estimating a new policy's value from old logs"),
    ("Ground truth", "The true effects, known here because the data is generated"),
]


def build() -> Path:
    d = load()
    ev, flow = d["eval"], d["flow"]
    versus = compare_models_end_to_end()
    deck = Deck()
    policy = {s: {r["policy"]: r for r in ev[s]["policies"]} for s in SIDES}
    accuracy = {s: pd.DataFrame(ev[s]["accuracy"]) for s in SIDES}
    ranking = {s: pd.DataFrame(ev[s]["ranking"]) for s in SIDES}
    arms = {s: CFG[s]["arms"] for s in SIDES}

    def per_arm(frame: pd.DataFrame, model: str, column: str) -> list[float]:
        return frame[frame["model"] == model].sort_values("arm")[column].tolist()

    def stage(side: str, key: str) -> dict:
        return next(s for s in flow["sides"][side]["stages"] if s["key"] == key)

    # ============================================================ opening
    deck.section("Opening")
    deck.cover("Causal Churn Prevention and Second-Action Activation",
               "Uplift modeling for a two-sided lodging marketplace: end-to-end flow, models, metrics and "
               "scenarios\nAll data is synthetic with known ground truth")
    toc = deck.slide("Table of contents", "Click a card to jump to its section.")

    # ============================================================ summary
    deck.section("Summary and problem")
    g, h = policy["guest"], policy["host"]
    s = deck.slide("Targeted offers double net margin over blanket offers")
    stats = [(usd(g["causal"]["true_incremental_net_total"]), "guest incremental net margin",
              f"vs {usd(g['blanket']['true_incremental_net_total'])} for a blanket $25 credit"),
             (usd(h["causal"]["true_incremental_net_total"]), "host incremental net margin",
              f"vs {usd(h['blanket']['true_incremental_net_total'])} for coaching everyone"),
             (usd(g["causal"]["true_spend_total"] + h["causal"]["true_spend_total"]), "total promo spend",
              f"vs {usd(g['blanket']['true_spend_total'] + h['blanket']['true_spend_total'])} blanket")]
    for i, (value, label, note) in enumerate(stats):
        x = 0.5 + i * 4.15
        deck.card(s, x, 1.45, 3.9, 2.0, "", "")
        deck.text(s, x + 0.2, 1.6, 3.6, 0.8, value, 40, BLUE, True, font="+mj-lt")
        deck.text(s, x + 0.2, 2.45, 3.6, 0.35, label, 15, NAVY, True)
        deck.text(s, x + 0.2, 2.85, 3.6, 0.35, note, 13, MUTED)
    deck.bullets(s, 0.6, 3.85, 12, 3.0, [
        ("Test split, synthetic data: ", "7,500 guests and 4,500 hosts; values are true margin net of incentive cost."),
        ("Served model: ", "Causal Forest DML. X-Learner and DragonNet earn similar or slightly more net margin "
                           "under the same policy, but waste more offers."),
        ("Policy: ", "an offer must have a positive lower bound, beat a margin hurdle, fit the budget and respect "
                     "local supply."),
        ("Caveats: ", f"intervals labelled 95% cover the truth 78 to 87% of the time; "
                      f"{pct(g['causal']['sleeping_dogs_treated_share'])} of guest and "
                      f"{pct(h['causal']['sleeping_dogs_treated_share'])} of host Sleeping Dogs are still treated; "
                      "the host nudge is assumed to cost $0. Harm is arm-specific, so even a perfect-information "
                      "policy treats about 9% of Sleeping Dogs with an arm that helps them."),
    ], 16)

    s = deck.slide("Blanket discounts pay three of four user types for nothing")
    for i, (name, body, color) in enumerate(ARCHETYPE_STORY):
        x, y = 0.6 + (i % 2) * 6.15, 1.5 + (i // 2) * 2.35
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y + 0.25), Inches(0.6), Inches(0.6))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(color)
        dot.line.fill.background()
        share = [f"{side}s {pct(ev[side]['archetypes']['true_counts'][name.lower().replace('-', '_').replace(' ', '_')] / ev[side]['n_test'])}"
                 for side in SIDES]
        deck.card(s, x + 0.8, y, 5.1, 2.0, name, f"{body}\n\nShare of test users: {', '.join(share)}", size=15,
                  head_size=20)
    deck.text(s, 0.6, 6.45, 12, 0.4, "The question is not who will churn, but whose behavior an offer will change.",
              16, NAVY, True)

    s = deck.slide("Two pipelines, three interventions each")
    for i, side in enumerate(SIDES):
        x = 0.5 + i * 6.25
        deck.text(s, x, 1.35, 6, 0.4, "Guest: second-stay activation" if side == "guest"
                  else "Host: first-booking and supply retention", 18, NAVY, True)
        deck.table(s, x, 1.9, 6.0, [["Arm", "Intervention", "Cost"]] + [
            [f"T{k}", arms[side][k], f"${CFG[side]['costs'][k]:.0f}"] for k in range(4)], [0.7, 4, 0.8], 13, 0.45)
    deck.bullets(s, 0.6, 4.6, 5.8, 2.3, [
        "Signals: check-in delay, resolution tickets, review delta, trip type, searches after the stay",
        f"Minimum net margin per treated guest: ${CFG['guest']['hurdle_delta']:.0f}",
        "Travel credits blocked when the destination is over 90% booked"], 14)
    deck.bullets(s, 6.85, 4.6, 5.8, 2.3, [
        "Signals: price vs comps, bookings at day 14, calendar openness, photo score, scarcity, response time",
        f"Minimum net margin per treated host: ${CFG['host']['hurdle_delta']:.0f}",
        "Co-host and smart-pricing costs are assumptions, as is trust recovery for guests"], 14)

    # ============================================================ high-level flow
    deck.section("High-level end-to-end flow")
    s = deck.slide("From raw signals to a measured decision in six steps")
    deck.flow(s, 0.5, 1.6, 12.3, 1.9, [
        ("1. Data", "50,000 guests and 30,000 hosts with biased historical campaigns; 70/15/15 split"),
        ("2. Features", "One transform shared by training and serving"),
        ("3. Causal models", "Effect of each arm versus nothing, per user"),
        ("4. Policy", "Margin gate, budget, supply guardrail"),
        ("5. Serving", "Flask API and Streamlit workbench"),
        ("6. Evaluation", "Ranking, error, policy value and latency")], 3, size=13)
    deck.text(s, 0.5, 6.2, 12.3, 0.6, "One command, run_end_to_end.sh, performs every step: GPU check, data, "
              "features, training, evaluation, flow report, tests, API, UI and screenshots.", 14, MUTED)

    s = deck.slide("Each user passes nine stages before an offer is sent")
    deck.flow(s, 0.5, 1.5, 12.3, 1.55, [
        ("1. Signals", "What is known about the user now"), ("2. Features", "Friction, price gap, scarcity"),
        ("3. Propensity", "How past campaigns chose whom to treat"),
        ("4. Baseline", "Value with no offer; chance of redemption"),
        ("5. Causal effect", "Incremental margin of each arm with an interval"),
        ("6. Margin gate", "Lower bound above 0 and net above hurdle"),
        ("7. Archetype", "Persuadable, Always-Taker, Lost Cause, Sleeping Dog"),
        ("8. Budget", "Shadow price and occupancy guardrail"),
        ("9. Decision", "Best arm or nothing; compare with truth")], 3, size=13)

    s = deck.slide("Training and serving share one feature transform")
    boxes = [(0.5, 1.6, "Synthetic generator", "Confounded logs with known effects"),
             (3.7, 1.6, "Feature engineering", "build_features()"),
             (6.9, 1.6, "Model training", "XGBoost and DragonNet on CUDA; causal forest on CPU"),
             (10.1, 1.6, "Saved artifacts", "outputs/models, metrics, plots"),
             (0.5, 4.2, "Client or Streamlit", "Seven tabs; calls the API"),
             (3.7, 4.2, "Flask API", "Validates input; 5 endpoints; Swagger"),
             (6.9, 4.2, "Models in memory", "Effects, bounds, redemption, baseline"),
             (10.1, 4.2, "Policy optimizer", "Arm, archetype, reason")]
    for x, y, head, body in boxes:
        deck.card(s, x, y, 2.75, 1.5, head, body, size=13, head_size=15)
    for x, y in [(3.28, 2.25), (6.48, 2.25), (9.68, 2.25), (3.28, 4.85), (6.48, 4.85), (9.68, 4.85)]:
        arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(0.38), Inches(0.24))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = rgb(BLUE)
        arrow.line.fill.background()
    deck.text(s, 0.5, 1.2, 4, 0.3, "Training (offline)", 14, MUTED, True)
    deck.text(s, 0.5, 3.8, 4, 0.3, "Serving (online)", 14, MUTED, True)
    deck.text(s, 0.5, 6.2, 12.3, 0.6, "XGBoost trains on the GPU and predicts on the CPU, which avoids a Windows "
              "crash with GPU prediction in short-lived server threads.", 13, MUTED)

    s = deck.slide("Past campaigns make raw comparisons point the wrong way")
    deck.picture(s, output_dir("feature_viz") / "host_price_delta_churn_curve.png", 0.4, 1.4, 8.3, 5.2,
                 "Host churn rate by price gap for control and nudged hosts")
    deck.bullets(s, 9.0, 1.6, 3.8, 5, [
        "Nudged hosts churn more than untouched ones",
        "Yet the nudge helps most of them: it was sent to listings already in trouble",
        "Causal models remove this by first predicting treatment and outcome from the features",
        "Synthetic data: every arm kept at least a 5% chance for every user"], 15, 12)

    s = deck.slide("Where everything is documented")
    deck.table(s, 0.5, 1.5, 12.3, [
        ["Document or artifact", "What it covers"],
        ["README.md", "Results, end-to-end flow with examples, architecture, API, parameters, limits"],
        ["docs/MATHEMATICAL_FORMULATION.md", "Equations A to E, parameter tables and short proofs"],
        ["docs/ARCHITECTURE_AND_FLOWS.md", "System, request and decision diagrams; operational guardrails"],
        ["config/config.yaml", "Costs, hurdles, budgets, caps and model settings"],
        ["Streamlit tab 0", "Nine-stage flow with four worked examples per side"],
        ["Swagger at /apidocs", "Interactive API reference"],
        ["outputs/", "Data, models, metrics, plots, feature views, screenshots, logs"]], [3.5, 8], 14, 0.55, True)

    # ============================================================ models
    deck.section("Models")
    s = deck.slide("Seven model families, each with one job")
    deck.table(s, 0.5, 1.45, 12.3, [
        ["Model", "Job in the flow", "Stage", "Training device"],
        ["Causal Forest DML (EconML)", "Serves the effect of each arm, with intervals", "5", "Forest on CPU; nuisances on GPU"],
        ["X-Learner (EconML + XGBoost)", "Challenger effect estimate", "5", "GPU"],
        ["DragonNet (PyTorch)", "Neural challenger with targeted regularization", "5", "GPU"],
        ["XGBoost propensity", "Probability of each logged arm; used in evaluation", "3, 9", "GPU"],
        ["XGBoost baseline", "Margin with no offer; splits Always-Taker from Lost Cause", "4, 7", "GPU"],
        ["XGBoost redemption (x3)", "Chance an offer is used, so cost is incurred", "4, 6, 8", "GPU"],
        ["XGBoost churn", "Benchmark: the conventional targeting score", "4, 9", "GPU"]], [3.3, 5.2, 0.9, 2.9],
        13, 0.5, True)
    deck.text(s, 0.5, 5.8, 12.3, 0.8, "The policy optimizer is not a learned model: it is a Lagrangian knapsack "
              "solver over the model outputs. The propensity overlap chart also uses a simple logistic regression.",
              14, MUTED)

    def model_slide(title, steps, equation, pros, cons):
        s = deck.slide(title)
        deck.flow(s, 0.5, 1.45, 12.3, 1.55, steps, len(steps), size=12)
        deck.card(s, 0.5, 3.3, 12.3, 0.8, "", equation, size=17)
        deck.text(s, 0.6, 4.4, 5.8, 0.35, "Strengths", 16, NAVY, True)
        deck.bullets(s, 0.6, 4.85, 5.8, 2, pros, 14)
        deck.text(s, 6.9, 4.4, 5.8, 0.35, "Limitations", 16, NAVY, True)
        deck.bullets(s, 6.9, 4.85, 5.8, 2, cons, 14)

    model_slide("Causal Forest DML removes bias first, then finds who differs",
                [("Predict outcome", "XGBoost estimates margin from features"),
                 ("Predict treatment", "XGBoost estimates each arm's propensity"),
                 ("Take residuals", "Keep what neither could predict (3-fold cross-fitting)"),
                 ("Grow forest", "200 trees split where effects differ")],
                "Y - m(X)  =  sum over arms k of  tau_k(X) x (1[T = k] - e_k(X))  +  noise",
                ["Confidence intervals drive the safety gate", "Best error on most arms", "Errors in helper models matter only a little"],
                ["Forest is CPU code and the slowest to score", "Nominal 95% intervals are too narrow here"])
    model_slide("X-Learner imputes what each user would have done otherwise",
                [("Outcome per arm", "One model for control, one for each arm"),
                 ("Impute effects", "Observed outcome minus predicted other outcome"),
                 ("Model the effects", "Regress imputed effects on features"),
                 ("Blend", "Weight the two estimates by propensity")],
                "tau(x)  =  g(x) x tau_control(x)  +  (1 - g(x)) x tau_treated(x),   g = propensity",
                ["Simple and fast to score", "Copes with uneven arm sizes", "Close to the forest on guests"],
                ["No intervals, so cannot gate offers safely", "Weaker than the forest on hosts"])
    net = d["net"]
    model_slide("DragonNet learns effects and propensity in one network",
                [("Shared trunk", "Three layers of 128 units"), ("Four outcome heads", "One per arm"),
                 ("Propensity head", "Keeps features relevant to treatment"),
                 ("Targeted term", "A learned nudge toward unbiased estimates")],
                "Loss  =  outcome error  +  alpha x propensity cross-entropy  +  beta x targeted regularization",
                [f"Trains in {net['guest']['seconds']:.0f}s (guest) and {net['host']['seconds']:.0f}s (host) on the GPU",
                 "Strong ranking on guests", "Very fast to score"],
                ["No confidence intervals", "Largest error on host T1 and T2 and the $50 guest credit"])

    s = deck.slide("Supporting models: baseline margin is strong, redemption is weak")
    rows = [["Model and metric", "Guest", "Host"]]
    pairs = [("Propensity: log loss (model)", "propensity", "log loss: model"),
             ("Propensity: log loss (arm shares only)", "propensity", "log loss: arm frequencies only"),
             ("Baseline margin: mean absolute error", "baseline", "baseline margin: mean absolute error"),
             ("Baseline margin: correlation with truth", "baseline", "baseline margin: correlation with truth"),
             ("Redemption T1: ROC-AUC", "baseline", "redemption T1: ROC-AUC"),
             ("Redemption T2: ROC-AUC", "baseline", "redemption T2: ROC-AUC"),
             ("Redemption T3: ROC-AUC", "baseline", "redemption T3: ROC-AUC"),
             ("Churn benchmark: ROC-AUC", "baseline", "churn model ROC-AUC (control rows)")]
    for label, key, metric in pairs:
        rows.append([label] + [next(m["value"] for m in stage(side, key)["metrics"] if m["metric"] == metric)
                               for side in SIDES])
    deck.table(s, 0.5, 1.45, 8.6, rows, [4.6, 1.5, 1.5], 14, 0.48, True)
    deck.bullets(s, 9.4, 1.6, 3.4, 5, [
        "Propensity is only slightly better than arm shares: past selection was noisy, which helps overlap",
        "Baseline margin is recovered well",
        "Redemption is hard to predict, so the expected cost per user is approximate"], 14, 12)

    # ============================================================ comparison
    deck.section("Model comparison across the flow")
    s = deck.slide("The causal forest has the lowest effect error on most arms")
    for i, side in enumerate(SIDES):
        deck.bar_chart(s, 0.4 + i * 6.3, 1.35, 6.2, 4.7, ["T1", "T2", "T3"],
                       {label: per_arm(accuracy[side], key, "cate_rmse") for key, label, _ in MODELS},
                       f"{side.title()}s: CATE RMSE (USD, lower is better)")
    zero = {side: per_arm(accuracy[side], "predict_zero", "cate_rmse") for side in SIDES}
    deck.text(s, 0.5, 6.3, 12.3, 0.5, "Predicting no effect at all would score " + "; ".join(
        f"{side}s " + " / ".join(f"{v:.0f}" for v in zero[side]) for side in SIDES) + " USD on T1 / T2 / T3.", 14, MUTED)

    s = deck.slide("All three models rank users well; none wins everywhere")
    for i, side in enumerate(SIDES):
        for j, (column, label) in enumerate((("qini_coefficient", "Qini coefficient (USD per treated)"),
                                             ("top_decile_lift", "top-decile lift (x)"))):
            deck.bar_chart(s, 0.4 + i * 6.3, 1.3 + j * 2.85, 6.2, 2.75, ["T1", "T2", "T3"],
                           {name: per_arm(ranking[side], key, column)
                            for key, name, _ in MODELS + [("oracle", "Oracle", GREY)]},
                           f"{side.title()}s: {label}", (BLUE, ORANGE, AQUA, GREY), labels=False)

    for side in SIDES:
        s = deck.slide(f"{side.title()} Qini curves sit far above random targeting")
        for k in (1, 2, 3):
            series = []
            for key, label, color in MODELS + [("oracle", "Oracle", INK)]:
                curve = d["curves"][side][f"{k}/{key}"]
                series.append((label, np.array(curve["q"])[::4] * 100, np.array(curve["qini"])[::4], color))
            end = d["curves"][side][f"{k}/causal_forest"]["qini"][-1]
            series.append(("Random", [0, 100], [0, end], GREY))
            chart = deck.xy_chart(s, 0.35 + (k - 1) * 4.22, 1.35, 4.15, 4.8, series, f"T{k}: {arms[side][k]}",
                                  "targeted share (%)")
            chart.category_axis.minimum_scale, chart.category_axis.maximum_scale = 0, 100
        deck.text(s, 0.5, 6.35, 12.3, 0.4, "Vertical axis: incremental margin in USD from targeting the top share of "
                  "users by predicted effect (propensity-weighted, test split).", 13, MUTED)

    for side in SIDES:
        table = stage(side, "cate")["table"]
        names = flow["sides"][side]["examples"]
        rows = [["Arm and source"] + names]
        for row in table:
            label = row["quantity"].replace(" forest effect [95% interval]", " Causal Forest")
            rows.append([label] + [row[n].split(" [")[0] for n in names])
        s = deck.slide(f"Same {side}s, three models and the truth")
        deck.table(s, 0.5, 1.35, 12.3, rows, [3, 2, 2, 2, 2], 12, 0.4, True)

    for side in SIDES:
        part = versus[versus["side"] == side]
        s = deck.slide(f"{side.title()}s: challengers match on margin but waste more")
        deck.bar_chart(s, 0.4, 1.3, 12.4, 3.0,
                       ["Forest + gate", "Forest point", "X-Learner", "DragonNet", "Oracle"],
                       {"true incremental net margin (USD)": part["net"]}, fmt="$#,##0", horizontal=False)
        deck.table(s, 0.5, 4.5, 12.3, [["Policy input", "Net margin", "Spend", "Treated", "Wasted", "Sleeping Dogs treated"]] + [
            [r.variant, usd(r.net), usd(r.spend), pct(r.treated), pct(r.wasted), pct(r.dogs)]
            for r in part.itertuples()], [4.2, 1.5, 1.4, 1.1, 1.1, 1.9], 12, 0.35, True)
    gate = {side: versus[versus["side"] == side]["net"].tolist() for side in SIDES}
    s = deck.slide("The interval gate trades a little margin for less waste")
    deck.table(s, 0.5, 1.5, 12.3, [["", "Guest with gate", "Guest point", "Host with gate", "Host point"]] + [
        [label] + [fmt(versus[(versus["side"] == side)].iloc[i][col]) for side in SIDES for i in (0, 1)]
        for label, col, fmt in (("Net margin", "net", usd), ("Promo spend", "spend", usd), ("Users treated", "treated", pct),
                                ("Treated for no gain", "wasted", pct), ("Sleeping Dogs treated", "dogs", pct))],
        [3, 2, 2, 2, 2], 15, 0.55, True)
    deck.bullets(s, 0.6, 5.2, 12, 1.6, [
        f"Net margin with the gate: guests {usd(gate['guest'][0])} vs {usd(gate['guest'][1])} without; "
        f"hosts {usd(gate['host'][0])} vs {usd(gate['host'][1])}",
        "The gate is a risk choice: it avoids uncertain users, and sometimes those users were persuadable",
        "Because the intervals are too narrow, calibrating them is the first improvement to make"], 15)

    s = deck.slide("Operational comparison favors different models for different needs")
    ms = {m: [versus[(versus["side"] == side) & versus["variant"].str.startswith(m)].iloc[0]["score_ms"]
              for side in SIDES] for m in ("Causal Forest", "X-Learner", "DragonNet")}
    deck.table(s, 0.5, 1.5, 12.3, [
        ["Property", "Causal Forest DML", "X-Learner", "DragonNet"],
        ["Confidence intervals", "Yes", "No", "No"],
        ["Training time, guest / host (s)", f"{d['dml']['guest']['causal_forest_seconds']:.0f} / {d['dml']['host']['causal_forest_seconds']:.0f}",
         f"{d['dml']['guest']['xlearner_seconds']:.0f} / {d['dml']['host']['xlearner_seconds']:.0f}",
         f"{net['guest']['seconds']:.0f} / {net['host']['seconds']:.0f}"],
        ["Point scoring of test split, guest / host (ms)"] + [" / ".join(f"{v:,.0f}" for v in ms[m]) for m in ms],
        ["Saved size, guest model (MB)"] + [f"{(output_dir('models') / f).stat().st_size / 2**20:.1f}" for f in
                                            ("guest_causal_forest.joblib", "guest_xlearner.joblib", "guest_dragonnet.pt")],
        ["Role", "Serving model", "Challenger", "Challenger"]], [4, 2.8, 2.8, 2.8], 14, 0.55, True)
    deck.text(s, 0.5, 5.2, 12.3, 0.9, f"Serving latency for one record, including intervals: "
              f"{ev['guest']['latency_ms_single']['p50']:.0f} ms p50 (guest), dominated by the forest. "
              "The forest file also holds the supporting models.", 14, MUTED)

    # ============================================================ overall metrics
    deck.section("Overall, flow-level and stage-level metrics")
    order = ["control", "blanket", "churn", "causal"]
    labels = ["No intervention", "Blanket", "Churn targeting", "Causal policy"]
    s = deck.slide("Overall: the causal policy earns most and wastes least")
    for i, side in enumerate(SIDES):
        deck.bar_chart(s, 0.4 + i * 6.3, 1.3, 6.2, 3.0, labels,
                       {"incremental net margin": [policy[side][p]["true_incremental_net_total"] for p in order],
                        "promo spend": [policy[side][p]["true_spend_total"] for p in order]},
                       f"{side.title()}s (USD)", fmt="$#,##0,\"k\"")
    business = flow["overall"][0]["rows"]
    deck.table(s, 0.5, 4.45, 12.3, [list(business[0])] + [list(r.values()) for r in business if r["policy"] != "No intervention"],
               [0.8, 2.6, 1.6, 1.3, 0.8, 1.1, 1.3, 1.4], 11, 0.34)

    value = flow["overall"][1]["rows"]
    s = deck.slide("Doubly robust and true values both rank causal first")
    deck.table(s, 0.5, 1.45, 12.3, [list(value[0])] + [list(r.values()) for r in value], [1, 3.2, 1.5, 1.7, 1.5, 2], 13, 0.46)
    deck.text(s, 0.5, 5.9, 12.3, 0.8, "Value is net margin per user. For hosts, plain IPW wrongly ranks blanket first, and doubly robust swaps "
              "blanket and churn targeting. On real data, confirm with a randomized holdout.", 14, MUTED)

    s = deck.slide("A budget beyond the qualifying users buys almost nothing")
    for i, side in enumerate(SIDES):
        frontier = pd.DataFrame(ev[side]["frontier"])
        series = []
        for key, label, color in (("causal", "Causal policy", BLUE), ("churn", "Churn targeting", ORANGE)):
            part = frontier[frontier["policy"] == key].sort_values("budget")
            series.append((label, part["true_spend"], part["true_incremental_net"], color))
        deck.xy_chart(s, 0.4 + i * 6.3, 1.35, 6.2, 4.7, series, f"{side.title()}s: budget frontier", "promo spend (USD)",
                      "$#,##0,\"k\"")
    deck.text(s, 0.5, 6.3, 12.3, 0.5, "Hosts start above zero because the smart-pricing nudge is assumed free.", 14, MUTED)

    s = deck.slide("Flow level: how many users survive each gate")
    for i, side in enumerate(SIDES):
        res = ev[side]
        persuadable = res["archetypes"]["predicted_counts"]["persuadable"]
        guard = res["reason_counts"].get("occupancy_guardrail", 0)
        deck.bar_chart(s, 0.4 + i * 6.3, 1.35, 6.2, 4.6,
                       ["Test users", "Pass margin gate", "After supply guardrail", "After budget (treated)"],
                       {"users": [res["n_test"], persuadable, persuadable - guard,
                                  res["reason_counts"]["assigned"]]},
                       f"{side.title()}s", fmt="#,##0", horizontal=True)
    deck.text(s, 0.5, 6.2, 12.3, 0.6, "The margin gate does most of the selection; the budget and guardrail trim the rest.",
              15, NAVY, True)

    headline = {"signal": ["test-split users", "churn rate observed"], "features": ["effect driver 1 (summed mean |SHAP|)"],
                "propensity": ["log loss: model"], "baseline": ["baseline margin: correlation with truth"],
                "cate": ["T3 RMSE: forest / X-Learner / DragonNet / predict zero", "T3 interval coverage (nominal 95%)"],
                "economics": ["users with at least one qualifying arm", "qualifying offers that truly pay back"],
                "archetype": ["agreement with latent archetype"], "budget": ["expected spend", "shadow price lambda"],
                "decision": ["treated for no net gain", "latent Sleeping Dogs treated"]}
    for side in SIDES:
        rows = [["Stage", "Headline metric", "Value"]]
        for number, item in enumerate(flow["sides"][side]["stages"], 1):
            for metric in headline[item["key"]]:
                rows.append([f"{number}. {item['title']}", metric,
                             next(m["value"] for m in item["metrics"] if m["metric"] == metric)])
        s = deck.slide(f"{side.title()} stage scorecard")
        deck.table(s, 0.5, 1.3, 12.3, rows, [3.2, 4.8, 3.6], 12, 0.37, True)

    # ============================================================ stories
    people = {
        "guest": [("A: the let-down guest", "Severe support ticket, poor review, sold-out destination"),
                  ("B: the guest to leave alone", "Minor ticket, recent stay, several promo emails already"),
                  ("C: the happy regular", "Smooth stay; returns without any incentive"),
                  ("D: the one-off", "Low engagement; unlikely to return either way")],
        "host": [("A: the stalled new listing", "Priced above comparables, no booking by day 14"),
                 ("B: the host who dislikes nudges", "Profile that reacts badly to pricing alerts"),
                 ("C: the host who seems fine", "Looks self-sufficient to the model"),
                 ("D: the host who seems lost", "Looks unlikely to succeed to the model")],
    }
    for side in SIDES:
        deck.section(f"{side.title()} flow story")
        s = deck.slide(f"Meet four {side}s")
        for i, (name, body) in enumerate(people[side]):
            x = 0.5 + i * 3.13
            record = flow["sides"][side]["records"][flow["sides"][side]["examples"][i]]
            shown = (["checkin_delay_min", "resolution_tickets", "review_delta", "trip_type", "market_occupancy"]
                     if side == "guest" else ["nightly_price", "comp_median_price", "bookings_d14", "photo_score", "tenure_months"])
            deck.card(s, x, 1.5, 2.95, 2.3, name, body, size=14, head_size=16)
            deck.table(s, x, 4.0, 2.95, [["Signal", "Value"]] + [[k.replace("_", " "), record[k]] for k in shown],
                       [2.1, 0.9], 11, 0.4)
        deck.text(s, 0.5, 6.6, 12.3, 0.35, "Each is the median test user of a predicted group, so none was hand-picked. "
                  "The next nine slides follow them through the app.", 13, MUTED)
        for number, item in enumerate(flow["sides"][side]["stages"], 1):
            key = item["key"]
            s = deck.slide(f"{number}. {item['title']}", STAGE_STORY[side][key])
            deck.text(s, 0.5, 1.15, 12.3, 0.4, STAGE_MESSAGE[side][key], 17, BLUE, True)
            if (side, key) == ("host", "cate"):
                # The app clips the last interval column on screen, so draw this one from the same data.
                names = flow["sides"][side]["examples"]
                deck.table(s, 0.5, 1.75, 7.75, [["quantity"] + names] + [
                    [r["quantity"].replace(" forest effect [95% interval]", " forest [95% CI]")] + [r[n] for n in names]
                    for r in item["table"]], [1.75, 1.5, 1.5, 1.5, 1.5], 10, 0.33, True)
            else:
                deck.picture(s, crop_table(side, number, key, len(item["table"])), 0.5, 1.75, 7.7, 4.4,
                             f"Streamlit worked-examples table for {side} stage {number}")
            metrics = [[m["metric"], m["value"]] for m in item["metrics"]]
            if key == "cate":
                metrics = [m for m in metrics if "RMSE" in m[0] or "coverage" in m[0]]
                metrics = [[m[0].replace("RMSE: forest / X-Learner / DragonNet / predict zero", "RMSE CF / X / DN / zero")
                            .replace("interval coverage (nominal 95%)", "interval coverage"), m[1]] for m in metrics]
            deck.table(s, 8.45, 1.75, 4.4, [["Stage metric (test split)", "Value"]] + metrics, [2.75, 1.65], 11,
                       min(0.42, 4.4 / (len(metrics) + 1)))
            deck.card(s, 0.5, 6.3, 12.35, 0.65, "", STAGE_STORY[side][key], size=14)

    # ============================================================ scenarios
    deck.section("Scenarios in the app")

    def scenario(title, image, alt, points, box=(0.4, 1.35, 8.6, 5.6)):
        s = deck.slide(title)
        deck.picture(s, image, *box, alt)
        deck.bullets(s, 9.3, 1.5, 3.55, 5.3, points, 15, 12)

    scenario("A leader opens the overview to see what targeting is worth", crop("ui_tab1_overview.png", (0.03, 0.16, 0.97, 0.9)),
             "Executive overview tab", [("Scene: ", "Monday review of the retention program"),
                                        ("Sees: ", "margin, spend, ROI and wasted targeting against a blanket offer"),
                                        ("Asks: ", "are predicted groups close to reality? The bars show predicted against true")])
    scenario("A support agent handles a guest after a 75-minute check-in delay", crop("ui_tab2_guest.png", (0.03, 0.16, 0.97, 0.69)),
             "Guest simulator tab", [("Input: ", "delay, ticket, review and destination occupancy"),
                                     ("Answer: ", "Persuadable; the $50 recovery credit nets most"),
                                     ("Why: ", "largest effect, and only about 40% redeem, so expected cost stays low")])
    scenario("A host success manager reviews a listing with no bookings", crop("ui_tab3_host.png", (0.03, 0.16, 0.97, 0.71)),
             "Host simulator tab", [("Input: ", "28% above comparables, 14 days without a booking"),
                                    ("Answer: ", "smart-pricing nudge: largest effect and free"),
                                    ("Note: ", "intervals are wide, so confidence matters")])
    scenario("A marketing owner sets a budget and sees the trade-off", crop("ui_tab4_optimizer.png", (0.03, 0.16, 0.97, 0.69)),
             "Budget optimizer tab", [("Controls: ", "budget, hurdle, occupancy cap and batch size"),
                                      ("Output: ", "spend, return, Sleeping Dogs suppressed and the frontier"),
                                      ("Reading: ", "figures here are model estimates, not ground truth")])
    scenario("The same guest, two markets, two different offers", crop_table("guest", 8, "budget", len(stage("guest", "budget")["table"])),
             "Budget stage table showing what-if occupancy", [
                 ("At 70% occupancy: ", "guest A receives the $50 credit (T3)"),
                 ("At 97%: ", "credits are blocked and A receives trust recovery (T1)"),
                 ("Purpose: ", "do not pay to fill nights that will sell anyway")], (0.4, 1.6, 8.6, 5.0))
    scenario("An engineer integrates through the documented API", crop("flask_swagger_score.png", (0, 0.5, 1, 0.85)),
             "Swagger response for guest scoring", [("Endpoint: ", "POST /api/v1/score/guest"),
                                                    ("Returns: ", "effects, intervals, archetype, offer and reason"),
                                                    ("Safety: ", "every field is range-checked")])

    s = deck.slide("Where the system gets it wrong")
    examples = flow["overall"][4]["rows"]
    deck.table(s, 0.5, 1.4, 12.3, [list(examples[0])] + [list(r.values()) for r in examples],
               [0.8, 2.2, 3.1, 1.3, 1.1, 2.0, 1.6], 12, 0.39)
    deck.bullets(s, 0.6, 5.35, 12, 1.5, [
        "Guest A differs from the truly best arm because of the supply guardrail, which is intended",
        "Hosts C and D were persuadable and got nothing: their intervals included zero",
        f"Guest churn targeting treats fewer Sleeping Dogs than the causal policy "
        f"({pct(g['churn']['sleeping_dogs_treated_share'])} vs {pct(g['causal']['sleeping_dogs_treated_share'])})"], 15)

    s = deck.slide("What to do before using this on real users")
    for i, (head, body) in enumerate([
            ("1. Run a randomized holdout", "Confirm effects on real traffic; logs alone cannot rule out hidden confounding"),
            ("2. Calibrate the intervals", "Coverage is 78 to 87% against a 95% label; revisit the gate after fixing it"),
            ("3. Validate the costs", "Smart pricing, co-host and trust recovery costs are assumptions"),
            ("4. Monitor and retrain", "Track feature drift, redemption and realized uplift"),
            ("5. Review fairness", "Check who receives offers and who is excluded"),
            ("6. Harden the service", "Authentication, rate limits and TLS before any exposure")]):
        deck.card(s, 0.5 + (i % 2) * 6.25, 1.45 + (i // 2) * 1.75, 6.0, 1.5, head, body, size=14)

    # ============================================================ appendix
    deck.section("Appendix")

    def formula(title, equation, rows):
        s = deck.slide(title)
        deck.card(s, 0.5, 1.4, 12.3, 1.0, "", equation, size=18)
        deck.table(s, 0.5, 2.65, 12.3, [["Symbol", "Meaning"]] + rows, [2.5, 9], 14, 0.46, True)

    formula("A1. Treatment effect for each arm", "tau_k(x) = E[ Y(k) - Y(0) | X = x ],  k = 1..K",
            [["tau_k(x)", "Incremental 12-month margin of arm k for profile x"],
             ["Y(k), Y(0)", "Margin with arm k / with nothing, before the incentive cost"],
             ["X", "Pre-intervention features"], ["Assumptions", "No hidden confounding, overlap, no spillover between users"]])
    formula("A2. Double machine learning", "Y - m(X) = sum_k tau_k(X) (1[T=k] - e_k(X)) + error",
            [["m(X)", "Expected margin given features (cross-fitted XGBoost)"], ["e_k(X)", "Propensity of arm k"],
             ["T", "Arm actually received"], ["Orthogonality", "Small errors in m and e have only second-order impact"]])
    formula("A3. DragonNet loss", "L = mean[ (y - Q)^2 + alpha CE(t, g) + beta (y - Q - eps_t / g_t)^2 ]",
            [["Q(t, x)", "Outcome head for the received arm"], ["g(x)", "Propensity head, floored at 0.02"],
             ["eps_t", "Learned perturbation per arm"], ["alpha, beta", f"{CFG['training']['dragonnet']['alpha']}, {CFG['training']['dragonnet']['beta']}"]])
    formula("A4. Budget-constrained policy", "k* = argmax_k [ tau_k - (1 + lambda) c_k r_k ]   s.t.  LB_k > 0,  tau_k - c_k r_k > delta",
            [["c_k, r_k", "Cost of arm k and its redemption probability"], ["LB_k", "Lower bound of the interval"],
             ["delta", "Margin hurdle"], ["lambda", "Shadow price found by bisection so spend stays within budget B"],
             ["Guarantee", "Gap to the optimum is at most lambda x unspent budget"]])
    formula("A5. Off-policy value and Qini", "V(pi) = mean[ 1(T = pi(X)) / e_T(X) x (Y - c_T R) ];   Qini(q) = (Y_T/N_T - Y_C/N_C) x N_T",
            [["pi", "Policy being evaluated"], ["R", "Whether the offer was redeemed"],
             ["Y_T, N_T", "Weighted outcome sum and count of treated in the top share q"],
             ["Y_C, N_C", "The same for control"], ["Note", "With estimated propensities IPW is consistent, not unbiased"]])

    meaning = {
        "checkin_delay_min": "Minutes waited at check-in", "resolution_tickets": "Complaints opened",
        "ticket_severity": "0 none to 3 severe", "review_delta": "Rating minus expectation",
        "days_since_stay": "Days since the first stay", "post_stay_searches_14d": "Searches after the stay",
        "promo_emails_30d": "Marketing emails received", "email_open_rate": "Share of emails opened",
        "used_coupon_stay1": "Used a coupon on stay 1", "stay1_gbv": "Value of the first booking (USD)",
        "market_occupancy": "Share of nights booked locally", "nightly_price": "Host's nightly price",
        "comp_median_price": "Median price of comparables", "bookings_d14": "Bookings by day 14",
        "days_without_booking": "Days with no booking, of 14", "open_days_next_30": "Open nights in next 30",
        "photo_score": "Photo quality, 0 to 100", "inquiry_response_hours": "Hours to answer inquiries",
        "demand_supply_ratio": "Local demand over supply", "tenure_months": "Months as a host",
        "active_listings": "Listings managed", "event_only_listing": "Listed only for one event",
        "instant_book": "Instant Book enabled",
    }
    derived = {"guest": [["guest_friction_severity_index", "0.35 delay + 0.40 ticket load + 0.25 bad review, 0 to 1"],
                         ["post_stay_search_velocity", "Searches per day since the stay"],
                         ["marketing_fatigue", "Emails received times share ignored"]],
               "host": [["host_comp_price_delta_pct", "Price over comparables minus 1"],
                        ["calendar_openness_30d", "Open nights / 30"], ["market_scarcity_index", "ratio / (1 + ratio)"],
                        ["response_latency_log", "log(1 + response hours)"]]}
    for side in SIDES:
        s = deck.slide(f"A. Feature dictionary: {side}s")
        raw = [["Input", "Meaning"]] + [[k, meaning[k]] for k in RAW_SCHEMA[side]]
        if side == "guest":
            raw.append(["trip_type", "Leisure, business, family or event"])
        deck.table(s, 0.5, 1.3, 7.0, raw, [2.8, 3.6], 11, min(0.38, 5.6 / len(raw)), True)
        deck.table(s, 7.8, 1.3, 5.05, [["Derived feature", "Definition"]] + derived[side], [2.6, 2.45], 11, 0.6, True)

    s = deck.slide("A. Configuration parameters")
    deck.table(s, 0.5, 1.35, 12.3, [["Parameter", "Guest", "Host"],
                                    ["Margin hurdle (USD)"] + [CFG[x]["hurdle_delta"] for x in SIDES],
                                    ["Sleeping Dog threshold (USD)"] + [CFG[x]["sleeping_dog_threshold"] for x in SIDES],
                                    ["Evaluation budget per user (USD)"] + [CFG[x]["budget_per_user"] for x in SIDES],
                                    ["Blanket benchmark arm"] + [f"T{CFG[x]['blanket_arm']}" for x in SIDES],
                                    ["Arms blocked in full markets", "T2, T3", "None"],
                                    ["Occupancy cap / interval level", "90% / 95%", "90% / 95%"],
                                    ["Forest trees / depth / min leaf", "200 / 14 / 40", "200 / 14 / 40"],
                                    ["Random seed", CFG["seed"], CFG["seed"]]], [5, 3, 3], 14, 0.48, True)
    for title, path, alt in (
            ("A. Friction and search intent against true guest effect", output_dir("feature_viz") / "guest_friction_vs_cate_heatmap.png", "Heatmap"),
            ("A. Every arm had a chance for every kind of user", output_dir("feature_viz") / "propensity_score_overlap.png", "Propensity overlap"),
            ("A. What drives the estimated effects", output_dir("plots") / "cate_feature_importance_shap.png", "SHAP importance")):
        s = deck.slide(title)
        deck.picture(s, path, 0.4, 1.4, 12.5, 5.4, alt)
    s = deck.slide("A. API endpoints and how to run")
    deck.table(s, 0.5, 1.4, 12.3, [["Method and path", "Purpose"],
                                   ["GET /api/v1/health", "GPU status, model versions, artifact counts"],
                                   ["POST /api/v1/score/guest", "Effects, archetype and offer, single or batch"],
                                   ["POST /api/v1/score/host", "Same for hosts"],
                                   ["POST /api/v1/policy/optimize-batch", "Budget optimization over a batch"],
                                   ["GET /api/v1/metrics", "Saved metrics and artifact paths"]], [4.5, 7], 14, 0.46, True)
    deck.card(s, 0.5, 4.6, 12.3, 1.9, "Run", "bash run_end_to_end.sh\npython -m src.api.app\n"
              "streamlit run src/ui/streamlit_app.py\npython -m presentation.build_presentation", size=15)

    # ============================================================ glossary
    deck.section("Glossary and abbreviations")
    for part, start in enumerate(range(0, len(ABBREVIATIONS), 15), 1):
        s = deck.slide(f"Abbreviations ({part} of 2)")
        deck.table(s, 0.5, 1.3, 12.3, [["Abbreviation", "Stands for", "In plain words"]] +
                   [list(r) for r in ABBREVIATIONS[start:start + 15]], [1.8, 4.2, 5.5], 12, 0.36, True)
    for title, terms in (("Marketplace terms", DOMAIN_TERMS), ("Causal and model terms", CAUSAL_TERMS)):
        for part, start in enumerate(range(0, len(terms), 10), 1):
            s = deck.slide(f"{title} ({part} of 2)")
            deck.table(s, 0.5, 1.35, 12.3, [["Term", "Definition"]] + [list(r) for r in terms[start:start + 10]],
                       [3.3, 8.2], 14, 0.48, True)

    deck.finish(toc, OUT)
    return OUT


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    path = build()
    print(f"wrote {path} ({len(Presentation(path).slides)} slides)")
