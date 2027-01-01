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


def settle(page: Page, pause_ms: int = 2500) -> None:
    """Wait until Streamlit stops running, then give charts time to paint."""
    page.wait_for_timeout(500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120_000)
    page.wait_for_timeout(pause_ms)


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
        page.get_by_role("tab", name=TABS[0][0]).wait_for(timeout=120_000)
        settle(page, 4000)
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
