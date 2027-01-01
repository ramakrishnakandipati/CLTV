"""Headless Playwright screenshots of Swagger UI and every Streamlit tab."""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config, output_dir  # noqa: E402

TABS = [("1. Live Search", "ui_tab1_search.png"), ("2. Guest Uplift", "ui_tab2_guest_uplift.png"),
        ("3. Host Survival", "ui_tab3_host_survival.png"), ("4. Pareto Tuning", "ui_tab4_pareto.png"),
        ("5. OPE & Switchback", "ui_tab5_ope.png"), ("6. Docs & Math", "ui_tab6_docs.png")]
WIDTH = 1500
FLOW_TAB = "0. End-to-End Flow"
FLOW_STAGES = ["query", "retrieval", "pbook", "margin", "guest_uplift", "host_value", "rerank",
               "page_outcome", "tuning", "overall_metrics"]


def settle(page: Page, pause_ms: int = 2500) -> None:
    """Wait until Streamlit stops running, then give charts time to paint."""
    page.wait_for_timeout(500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120_000)
    page.wait_for_timeout(pause_ms)


def capture_flow(page: Page, out: Path) -> None:
    """One image per stage of the end-to-end tab (the whole tab is too tall to read)."""
    page.get_by_role("tab", name=FLOW_TAB).click()
    page.set_viewport_size({"width": WIDTH, "height": 7000})
    settle(page, 4000)
    errors = page.locator('[data-testid="stException"]')
    if errors.count():
        raise RuntimeError(f"Streamlit exception on {FLOW_TAB}: {errors.first.inner_text()[:800]}")
    for number, name in enumerate(FLOW_STAGES, start=1):
        filename = f"flow_{number:02d}_{name}.png"
        page.locator(f".st-key-flow_stage_{number}").screenshot(path=str(out / filename))
        print(f"saved {filename}")


def main() -> None:
    serving = load_config()["serving"]
    out = output_dir("screenshots")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": 1000})

        page.goto(f"http://127.0.0.1:{serving['api_port']}/apidocs/")
        page.wait_for_selector(".opblock", timeout=60_000)
        page.screenshot(path=str(out / "flask_swagger.png"), full_page=True)
        print("saved flask_swagger.png")

        page.goto(f"http://127.0.0.1:{serving['ui_port']}/")
        page.get_by_role("tab", name=FLOW_TAB).wait_for(timeout=120_000)
        settle(page, 4000)
        capture_flow(page, out)
        for name, filename in TABS:
            page.set_viewport_size({"width": WIDTH, "height": 1000})
            page.get_by_role("tab", name=name).click()
            settle(page)
            height = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
            page.set_viewport_size({"width": WIDTH, "height": min(max(int(height) + 80, 1000), 7000)})
            settle(page)
            errors = page.locator('[data-testid="stException"]')
            if errors.count():
                raise RuntimeError(f"Streamlit exception on {name}: {errors.first.inner_text()[:800]}")
            page.screenshot(path=str(out / filename))
            print(f"saved {filename}")
        browser.close()


if __name__ == "__main__":
    main()
