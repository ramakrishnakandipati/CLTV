"""Headless Playwright captures of Swagger UI, every end-to-end flow stage and the other six tabs.

Starts the API and dashboard itself, drives inputs to trigger live predictions,
and fails on any Streamlit exception. Run: ``python tests/capture_screenshots.py``
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playwright.sync_api import Page, sync_playwright  # noqa: E402

from src.bidding.flow import STAGES  # noqa: E402
from src.utils.config import load_config, output_dir  # noqa: E402

WIDTH = 1500
FLOW_TAB = "0. End-to-End Flow"
TABS = [("1. Executive Overview", "ui_tab1_overview.png"), ("2. Guest pLTV & CAPI", "ui_tab2_guest.png"),
        ("3. Host & Scarcity", "ui_tab3_host.png"), ("4. Auction Simulator", "ui_tab4_auction.png"),
        ("5. Diagnostics & SHAP", "ui_tab5_diagnostics.png"), ("6. Adjustments & Math", "ui_tab6_adjustments.png")]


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


def settle(page: Page, pause_ms: int = 2500) -> None:
    """Wait until Streamlit stops running, then give charts time to paint."""
    page.wait_for_timeout(700)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=180_000)
    page.wait_for_timeout(pause_ms)


def interact(page: Page, tab: str) -> None:
    """Change inputs so the capture shows a live, non-default prediction."""
    panel = page.get_by_role("tabpanel")
    if tab.startswith(("2.", "3.", "4.")):
        slider = panel.get_by_role("slider").first
        slider.focus()
        for _ in range(8 if tab.startswith("2.") else 3):
            slider.press("ArrowRight")
        settle(page, 1000)
    if tab.startswith("6."):
        panel.get_by_role("button", name="Trigger adjustment").click()
        settle(page, 1000)
        panel.get_by_text("dV_adj", exact=True).wait_for()


def capture_swagger(page: Page, base: str, out: Path) -> None:
    page.goto(f"{base}/apidocs/")
    page.wait_for_selector(".opblock", timeout=60_000)
    page.screenshot(path=str(out / "flask_swagger.png"), full_page=True)
    # Execute a live guest prediction from Swagger itself.
    block = page.locator(".opblock", has_text="/api/v1/predict/guest")
    block.locator(".opblock-summary").click()
    block.get_by_role("button", name="Try it out").click()
    block.get_by_role("button", name="Execute").click()
    block.locator(".live-responses-table .response-col_status", has_text="200").wait_for(timeout=60_000)
    block.screenshot(path=str(out / "flask_swagger_predict.png"))
    print("saved flask_swagger.png, flask_swagger_predict.png")


def capture_flow(page: Page, out: Path) -> None:
    """One image per stage and side (a whole flow is too tall to read as one picture)."""
    page.get_by_role("tab", name=FLOW_TAB).click()
    for side, subtab in (("guest", "Guest flow"), ("host", "Host flow"), (None, "Overall metrics")):
        page.set_viewport_size({"width": WIDTH, "height": 1000})
        page.get_by_role("tab", name=subtab).click()
        page.set_viewport_size({"width": WIDTH, "height": 12000})
        settle(page, 3500)
        errors = page.locator('[data-testid="stException"]')
        if errors.count():
            raise RuntimeError(f"Streamlit exception on {subtab}: {errors.first.inner_text()[:800]}")
        if side is None:
            page.locator(".st-key-flow_overall").screenshot(path=str(out / "flow_overall.png"))
            print("saved flow_overall.png")
            continue
        for number, (stage, _) in enumerate(STAGES[side], start=1):
            filename = f"flow_{side}_{number:02d}_{stage}.png"
            page.locator(f".st-key-flow_{side}_{number}").screenshot(path=str(out / filename))
            print(f"saved {filename}")


def capture_dashboard(page: Page, base: str, out: Path) -> None:
    page.goto(base)
    page.get_by_role("tab", name=FLOW_TAB).wait_for(timeout=180_000)
    settle(page, 4000)
    capture_flow(page, out)
    for name, filename in TABS:
        page.set_viewport_size({"width": WIDTH, "height": 1000})
        page.get_by_role("tab", name=name).click()
        settle(page)
        interact(page, name)
        height = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
        page.set_viewport_size({"width": WIDTH, "height": min(max(int(height) + 80, 1000), 9000)})
        settle(page)
        errors = page.locator('[data-testid="stException"]')
        if errors.count():
            raise RuntimeError(f"Streamlit exception on {name}: {errors.first.inner_text()[:800]}")
        page.screenshot(path=str(out / filename))
        print(f"saved {filename}")


def main() -> None:
    serving = load_config()["serving"]
    ports = (serving["api_port"], serving["ui_port"])
    for port in ports:
        if socket.socket().connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"port {port} is already in use; stop that process or change config/config.yaml")
    logs, out = output_dir("logs"), output_dir("screenshots")
    api_url, ui_url = (f"http://127.0.0.1:{p}" for p in ports)
    commands = {
        "api_server.log": [sys.executable, "-m", "src.api.app"],
        "ui_server.log": [sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
                          "--server.headless", "true", "--server.address", "127.0.0.1",
                          "--server.port", str(ports[1]), "--browser.gatherUsageStats", "false"]}
    processes = []
    try:
        for log_name, command in commands.items():
            handle = open(logs / log_name, "w", encoding="utf-8")
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
        wait_for(f"{api_url}/health", processes[0])
        wait_for(f"{ui_url}/_stcore/health", processes[1])
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": WIDTH, "height": 1000})
            capture_swagger(page, api_url, out)
            capture_dashboard(page, ui_url, out)
            browser.close()
        for name, process in zip(commands, processes):
            if process.poll() is not None:
                raise RuntimeError(f"server died during capture (exit {process.returncode}): outputs/logs/{name}")
    finally:
        for process in processes:          # stop only the servers this script started
            process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    main()
