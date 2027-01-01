"""Headless Playwright captures of every end-to-end flow stage, the six other tabs and Swagger UI.

Starts the API and dashboard itself, changes inputs to trigger live scoring, and fails on any
Streamlit exception or error box. Run: ``python tests/capture_screenshots.py``
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playwright.sync_api import Page, sync_playwright  # noqa: E402

from src.evaluation.flow_report import STAGES  # noqa: E402
from src.utils.io_helpers import SIDES, load_config, output_dir  # noqa: E402

WIDTH = 1500
FLOW_TAB = "0. End-to-End Flow"
TABS = [("1. Executive Overview", "ui_tab1_overview.png"), ("2. Guest Second-Stay", "ui_tab2_guest.png"),
        ("3. Host Retention", "ui_tab3_host.png"), ("4. Budget Optimizer", "ui_tab4_optimizer.png"),
        ("5. Evaluation", "ui_tab5_evaluation.png"), ("6. Math Reference", "ui_tab6_math.png")]


def port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, process: subprocess.Popen, seconds: int = 180) -> None:
    for _ in range(seconds):
        if process.poll() is not None:
            raise RuntimeError(f"server exited early; see outputs/logs ({url})")
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"server did not become ready: {url}")


def settle(page: Page, pause_ms: int = 2000) -> None:
    """Wait until Streamlit stops running, then give charts time to paint."""
    page.wait_for_timeout(700)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=180_000)
    page.wait_for_timeout(pause_ms)


def check_no_errors(page: Page, where: str) -> None:
    for selector in ('[data-testid="stException"]', '[data-testid="stAlertContentError"]',
                     '[data-testid="stAlertContentWarning"]'):
        found = page.locator(selector)
        if found.count():
            raise AssertionError(f"UI error on {where}: {found.first.inner_text()[:500]}")
    # Broken LaTeX renders as red source text, not as an exception.
    if page.locator(".katex-error").count():
        raise AssertionError(f"equation failed to render on {where}")


def full_height(page: Page, path: Path) -> None:
    """Streamlit scrolls inside its own container, so grow the viewport to the content."""
    height = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": WIDTH, "height": min(max(int(height) + 20, 900), 16000)})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(path))
    page.set_viewport_size({"width": WIDTH, "height": 1000})


def capture_flow(page: Page, out: Path) -> None:
    """One image per stage and side (a whole flow is too tall to read as one picture)."""
    page.get_by_role("tab", name=FLOW_TAB).click()
    for side, subtab in (("guest", "Guest flow"), ("host", "Host flow"), (None, "Overall metrics")):
        page.set_viewport_size({"width": WIDTH, "height": 1000})
        page.get_by_role("tab", name=subtab).click()
        page.set_viewport_size({"width": WIDTH, "height": 12000})
        settle(page, 3500)
        check_no_errors(page, subtab)
        if side is None:
            page.locator(".st-key-flow_overall").screenshot(path=str(out / "flow_overall.png"))
            print("saved flow_overall.png")
            continue
        for number, (stage, _) in enumerate(STAGES, 1):
            filename = f"flow_{side}_{number:02d}_{stage}.png"
            page.locator(f".st-key-flow_{side}_{number}").screenshot(path=str(out / filename))
            print("saved", filename)
    page.set_viewport_size({"width": WIDTH, "height": 1000})
    page.get_by_role("tab", name="Guest flow").click()
    settle(page)
    page.screenshot(path=str(out / "ui_tab0_flow.png"))
    print("saved ui_tab0_flow.png")


def capture_ui(page: Page, base: str, out: Path) -> None:
    page.goto(base)
    page.get_by_role("tab", name=FLOW_TAB).wait_for(timeout=120_000)
    settle(page, 4000)
    capture_flow(page, out)
    for tab, filename in TABS:
        page.get_by_role("tab", name=tab).click()
        settle(page)
        panel = page.get_by_role("tabpanel")
        if tab[0] in "234":
            # Move a slider so the capture shows a live, non-default request.
            slider = panel.get_by_role("slider").first
            slider.focus()
            for _ in range(6):
                slider.press("ArrowRight")
            settle(page)
            panel.get_by_text("Recommended action" if tab[0] in "23" else "Budget Pareto frontier").first.wait_for()
        check_no_errors(page, tab)
        full_height(page, out / filename)
        print("saved", filename)


def capture_swagger(page: Page, base: str, out: Path) -> None:
    page.goto(f"{base}/apidocs/")
    page.wait_for_selector(".opblock", timeout=60_000)
    page.screenshot(path=str(out / "flask_swagger.png"), full_page=True)
    block = page.locator(".opblock", has_text="/api/v1/score/guest")
    block.locator(".opblock-summary").click()
    block.get_by_role("button", name="Try it out").click()
    block.get_by_role("button", name="Execute").click()
    block.locator(".live-responses-table .response-col_status", has_text="200").wait_for(timeout=60_000)
    block.screenshot(path=str(out / "flask_swagger_score.png"))
    print("saved flask_swagger.png, flask_swagger_score.png")


def main() -> None:
    serving = load_config()["serving"]
    api_port, ui_port = serving["api_port"], serving["ui_port"]
    for port in (api_port, ui_port):
        if port_in_use(port):
            raise SystemExit(f"port {port} is already in use; stop that server first")
    logs, out = output_dir("logs"), output_dir("screenshots")
    env = os.environ | {"UPLIFT_API_URL": f"http://127.0.0.1:{api_port}"}
    with open(logs / "api_server.log", "w") as api_log, open(logs / "ui_server.log", "w") as ui_log:
        servers = []
        try:
            api = subprocess.Popen([sys.executable, "-m", "src.api.app"], cwd=ROOT, env=env, stdout=api_log,
                                   stderr=subprocess.STDOUT)
            servers.append(api)
            wait_for(f"http://127.0.0.1:{api_port}/api/v1/health", api)
            ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
                                   "--server.headless=true", "--server.address=127.0.0.1",
                                   f"--server.port={ui_port}", "--browser.gatherUsageStats=false"],
                                  cwd=ROOT, env=env, stdout=ui_log, stderr=subprocess.STDOUT)
            servers.append(ui)
            wait_for(f"http://127.0.0.1:{ui_port}/_stcore/health", ui)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(viewport={"width": WIDTH, "height": 1000})
                capture_ui(page, f"http://127.0.0.1:{ui_port}", out)
                capture_swagger(page, f"http://127.0.0.1:{api_port}", out)
                browser.close()
        finally:
            for server in reversed(servers):
                server.terminate()
                server.wait(timeout=30)


if __name__ == "__main__":
    main()
