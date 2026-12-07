"""Headless browser E2E tests for the Threadex Web UI (Playwright)."""

import os
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

sync_api = pytest.importorskip("playwright.sync_api")

from tests.test_engine_and_api import _build_synthetic_index  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    cfg = _build_synthetic_index(tmp_path)
    cfg.server.auth_passcode = "webpass123"
    cfg_file = tmp_path / "threadex.toml"
    cfg.save(str(cfg_file))

    monkeypatch.setenv("THREADEX_CONFIG", str(cfg_file))
    monkeypatch.setattr("threadex.engine.search.TORCH_AVAILABLE", False)

    port = _free_port()
    config = uvicorn.Config("threadex.server.app:app", host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    # Wait until server is accepting connections
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)

    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(timeout=5)


def test_web_ui_auth_i18n_and_search(live_server):
    page_errors = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # Load with ?lang=uk
        page.goto(f"{live_server}/?lang=uk", wait_until="networkidle")

        # Auth modal should be visible
        auth_modal = page.locator("#auth-gate-modal")
        assert auth_modal.is_visible()

        # Wrong passcode shows error
        page.fill("#auth-passcode-input", "wrong")
        page.click("#auth-send-btn")
        page.wait_for_selector("#auth-error-msg:not(.hidden)")

        # Correct passcode unlocks UI
        page.fill("#auth-passcode-input", "webpass123")
        page.click("#auth-send-btn")
        auth_modal.wait_for(state="hidden")

        # Verify Ukrainian UI
        assert page.locator("#search-btn").inner_text().strip() == "Знайти"

        # Toggle language to English
        page.click("#lang-toggle-btn")
        assert page.locator("#search-btn").inner_text().strip() == "Search"

        # Switch to Exact mode and search
        page.click("#mode-exact")
        page.fill("#query-input", "PQ48")
        page.click("#search-btn")

        page.wait_for_selector("#results > div")
        results_text = page.locator("#results").inner_text()
        assert "PQ48" in results_text
        assert "Semantic:" in results_text
        assert "Lexical:" in results_text

        # Toggle Debug JSON on first card
        page.click("text=Debug JSON")
        assert page.locator("#debug-1").is_visible()

        browser.close()

    assert page_errors == [], f"Uncaught JS errors: {page_errors}"
