"""Unit & integration tests for Roshi's Transcription MCP Rule 12 desktop app, PWA & install modal."""

from __future__ import annotations

import builtins
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from diarization_mcp import cli, desktop_app, hosting, server as srv


def _http_call(
    port: int,
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=3.0) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        return err.code, err.read(), dict(err.headers.items())


def test_manifest_service_worker_and_install_widget() -> None:
    manifest = desktop_app.build_manifest_json()
    assert manifest["name"] == "Roshi's Transcription"
    assert manifest["short_name"] == "Roshi Transcription"
    assert manifest["id"] == "https://roshi.transcription.local/"
    assert manifest["start_url"] == "/"
    assert manifest["display"] == "standalone"
    assert manifest["theme_color"] == "#08101c"
    assert manifest["background_color"] == "#08101c"
    assert manifest["icons"][0]["src"] == "/assets/logo.png"

    assert "skipWaiting" in desktop_app.SERVICE_WORKER_JS
    assert "fetch" in desktop_app.SERVICE_WORKER_JS

    widget = desktop_app.render_app_install_widget("Roshi's Transcription", "https://roshi.transcription.local/")
    assert (
        "Install Roshi&#x27;s Transcription as a Local Desktop App" in widget
        or "Install Roshi's Transcription as a Local Desktop App" in widget
    )
    assert "beforeinstallprompt" in widget
    assert "/api/v1/app/install" in widget
    assert "/api/v1/app/dismiss-install" in widget
    assert "/api/v1/app/status" in widget
    assert "/sw.js" in widget
    assert "Not now" in widget
    assert "Install App" in widget
    assert "http://127.0.0.1:8791" not in widget


def test_png_to_ico_pure_stdlib_fallback(tmp_path: Path) -> None:
    logo = hosting.ASSETS_DIR / "logo.png"
    assert logo.is_file()
    ico_out = tmp_path / "app_icon.ico"

    real_import = builtins.__import__

    def _no_pil(name: str, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("PIL disabled for stdlib test")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=_no_pil):
        res = desktop_app.png_to_ico(logo, ico_out)
    assert res == ico_out
    raw = ico_out.read_bytes()
    assert raw[:4] == b"\x00\x00\x01\x00"
    assert raw[22:30] == b"\x89PNG\r\n\x1a\n"


def test_find_installed_pwa_or_app_state_and_windows_scan(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    fake_appdata = tmp_path / "appdata"
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    with (
        patch.object(sys, "platform", "win32"),
        patch.dict("os.environ", {"APPDATA": str(fake_appdata)}),
        patch.object(Path, "home", return_value=fake_home),
    ):
        info = desktop_app.find_installed_pwa_or_app(state_dir=state_dir)
        assert info["installed"] is False
        assert info["shortcut_path"] is None
        assert info["dismissed"] is False

        chrome_apps = fake_appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Chrome Apps"
        chrome_apps.mkdir(parents=True)
        pwa_lnk = chrome_apps / "Roshi Transcription.lnk"
        pwa_lnk.write_bytes(b"fake-lnk")

        info = desktop_app.find_installed_pwa_or_app(state_dir=state_dir)
        assert info["installed"] is True
        assert info["kind"] == "installed_pwa"
        assert info["shortcut_path"] == str(pwa_lnk)
        assert info["source"] == "windows:Chrome Apps"

        roshi_lnk = tmp_path / "Roshi Transcription Custom.lnk"
        roshi_lnk.write_bytes(b"fake-roshi-lnk")
        desktop_app.save_app_install_state(
            {"installed": True, "kind": "roshi_desktop_app", "shortcut_path": str(roshi_lnk)},
            state_dir=state_dir,
        )
        info = desktop_app.find_installed_pwa_or_app(state_dir=state_dir)
        assert info["installed"] is True
        assert info["source"] == "app_install_state"
        assert info["shortcut_path"] == str(roshi_lnk)


def test_install_local_desktop_app_and_dismiss(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    fake_appdata = tmp_path / "appdata"
    fake_home = tmp_path / "home"
    (fake_home / "Desktop").mkdir(parents=True)

    created_shortcuts: list[dict] = []

    def _fake_lnk(**kwargs):
        p = Path(kwargs["shortcut_path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"lnk-stub")
        created_shortcuts.append(kwargs)
        return p

    with (
        patch.object(sys, "platform", "win32"),
        patch.dict("os.environ", {"APPDATA": str(fake_appdata)}),
        patch.object(Path, "home", return_value=fake_home),
        patch.object(desktop_app, "find_app_mode_browser", return_value=(r"C:\Edge\msedge.exe", "Microsoft Edge")),
        patch.object(desktop_app, "_hostname_resolves", return_value=True),
        patch.object(desktop_app, "_create_windows_lnk", side_effect=_fake_lnk),
    ):
        res = desktop_app.install_local_desktop_app(
            state_dir=state_dir,
            logo_path=hosting.ASSETS_DIR / "logo.png",
            create_desktop_shortcut=True,
        )
        assert res["status"] == "ok"
        assert res["installed"] is True
        assert res["dashboard_url"] == "https://roshi.transcription.local/"
        assert len(created_shortcuts) == 2
        assert "--app=https://roshi.transcription.local/" in created_shortcuts[0]["arguments"]
        assert Path(res["icon_path"]).is_file()
        assert desktop_app.app_install_state_path(state_dir).is_file()

        saved = desktop_app.load_app_install_state(state_dir)
        assert saved["installed"] is True
        assert saved["dismissed"] is False
        assert saved["canonical_url"] == "https://roshi.transcription.local/"

    dres = desktop_app.dismiss_app_install(state_dir=state_dir)
    assert dres["dismissed"] is True
    assert desktop_app.load_app_install_state(state_dir)["dismissed"] is True


def test_open_dashboard_window_prefers_installed_pwa_then_chromeless_and_delegates(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    fake_lnk = tmp_path / "Roshi Transcription.lnk"
    fake_lnk.write_bytes(b"lnk")

    # 1. Prefers installed PWA / app shortcut when present
    with (
        patch.object(desktop_app, "_probe_loopback_health", return_value=False),
        patch.object(
            desktop_app,
            "get_desktop_session_info",
            return_value={"os": "win32", "desktop_name": "Default", "is_interactive_default": True, "warning": ""},
        ),
        patch.object(
            desktop_app,
            "find_installed_pwa_or_app",
            return_value={"installed": True, "kind": "installed_pwa", "shortcut_path": str(fake_lnk)},
        ),
        patch.object(desktop_app, "_launch_installed_shortcut", return_value=None) as mock_launch_sc,
        patch.object(desktop_app, "_promote_app_window"),
        patch.object(desktop_app.subprocess, "Popen") as mock_popen,
    ):
        res = desktop_app.open_dashboard_window(
            port=8791,
            state_dir=state_dir,
            start_server_fn=lambda: {"port": 8791},
        )
        assert res["status"] == "ok"
        assert res["launched"] is True
        assert res["launch_mode"] == "installed_pwa"
        assert res["shortcut_path"] == str(fake_lnk)
        assert res["server_started"] is True
        assert res["dashboard_url"] == "https://roshi.transcription.local/"
        mock_launch_sc.assert_called_once_with(str(fake_lnk))
        mock_popen.assert_not_called()

    # 2. Falls back to chromeless --app=<url> window (1120x840) when not installed
    fake_proc = MagicMock(pid=5151)
    with (
        patch.object(desktop_app, "_probe_loopback_health", return_value=True),
        patch.object(
            desktop_app,
            "get_desktop_session_info",
            return_value={"os": "win32", "desktop_name": "Default", "is_interactive_default": True, "warning": ""},
        ),
        patch.object(
            desktop_app,
            "find_installed_pwa_or_app",
            return_value={"installed": False, "kind": None, "shortcut_path": None},
        ),
        patch.object(desktop_app, "find_app_mode_browser", return_value=(r"C:\Edge\msedge.exe", "Microsoft Edge")),
        patch.object(desktop_app, "_hostname_resolves", return_value=True),
        patch.object(desktop_app, "_promote_app_window"),
        patch.object(desktop_app.subprocess, "Popen", return_value=fake_proc) as mock_popen,
    ):
        res = desktop_app.open_dashboard_window(port=8791, state_dir=state_dir)
        assert res["status"] == "ok"
        assert res["launched"] is True
        assert res["launch_mode"] == "chromeless_app_window"
        assert res["browser"] == "Microsoft Edge"
        assert res["pid"] == 5151
        cmd = mock_popen.call_args[0][0]
        assert "--app=https://roshi.transcription.local/" in cmd
        assert "--window-size=1120,840" in cmd

    # 3. Delegates via loopback POST /api/v1/app/open when on isolated exebox-* desktop
    with (
        patch.object(desktop_app, "_probe_loopback_health", return_value=True),
        patch.object(
            desktop_app,
            "get_desktop_session_info",
            return_value={
                "os": "win32",
                "desktop_name": "exebox-42",
                "is_interactive_default": False,
                "warning": "Isolated desktop exebox-42",
            },
        ),
        patch.object(
            desktop_app,
            "_delegate_open_via_loopback",
            return_value={"status": "ok", "launched": True, "launch_mode": "chromeless_app_window", "delegated": True},
        ) as mock_del,
    ):
        res = desktop_app.open_dashboard_window(port=8791, state_dir=state_dir)
        assert res["launched"] is True
        assert res["delegated"] is True
        mock_del.assert_called_once_with(8791)


def test_http_pwa_and_loopback_app_endpoints(tmp_path: Path) -> None:
    mgr = hosting.HostingManager(state_dir=tmp_path, status_provider=lambda: {"ready": True})
    with patch.object(hosting, "register_async"):
        mgr.start_server(port=0, background=True, sync_sm=False)
        try:
            port = mgr.bound_port
            assert port and port > 0

            # Dashboard HTML includes manifest link and install widget, no raw 127.0.0.1:8791
            code, body, _ = _http_call(port, "/")
            html = body.decode("utf-8")
            assert code == 200
            assert '<link rel="manifest" href="/manifest.webmanifest">' in html
            assert "as a Local Desktop App" in html
            assert "http://127.0.0.1:8791" not in html

            # /manifest.webmanifest
            code, body, hdrs = _http_call(port, "/manifest.webmanifest")
            assert code == 200
            assert "manifest+json" in hdrs.get("Content-Type", "")
            manifest = json.loads(body)
            assert manifest["name"] == "Roshi's Transcription"
            assert manifest["display"] == "standalone"

            # /sw.js
            code, body, hdrs = _http_call(port, "/sw.js")
            assert code == 200
            assert "javascript" in hdrs.get("Content-Type", "")
            assert hdrs.get("Service-Worker-Allowed") == "/"
            assert b"skipWaiting" in body

            # GET /api/v1/app/status
            with patch.object(
                desktop_app,
                "find_installed_pwa_or_app",
                return_value={
                    "installed": False,
                    "dismissed": False,
                    "canonical_url": "https://roshi.transcription.local/",
                },
            ):
                code, body, _ = _http_call(port, "/api/v1/app/status")
                assert code == 200
                st = json.loads(body)
                assert st["status"] == "ok"
                assert st["installed"] is False
                assert "desktop_session" in st

            # POST /api/v1/app/dismiss-install (loopback OK, non-loopback 403)
            code, body, _ = _http_call(port, "/api/v1/app/dismiss-install", method="POST", payload={})
            assert code == 200
            assert json.loads(body)["dismissed"] is True

            code, _, _ = _http_call(
                port,
                "/api/v1/app/dismiss-install",
                method="POST",
                payload={},
                headers={"X-Forwarded-For": "192.168.1.44"},
            )
            assert code == 403

            # POST /api/v1/app/install (loopback OK, non-loopback 403)
            with patch.object(
                desktop_app,
                "install_local_desktop_app",
                return_value={
                    "status": "ok",
                    "installed": True,
                    "dashboard_url": "https://roshi.transcription.local/",
                },
            ) as mock_inst:
                code, body, _ = _http_call(
                    port, "/api/v1/app/install", method="POST", payload={"create_desktop_shortcut": False}
                )
                assert code == 200
                assert json.loads(body)["installed"] is True
                assert mock_inst.call_args.kwargs["create_desktop_shortcut"] is False

            code, _, _ = _http_call(
                port,
                "/api/v1/app/install",
                method="POST",
                payload={},
                headers={"X-Forwarded-For": "192.168.1.44"},
            )
            assert code == 403

            # POST /api/v1/app/open (loopback OK, non-loopback 403)
            with patch.object(
                desktop_app,
                "open_dashboard_window",
                return_value={"status": "ok", "launched": True, "launch_mode": "chromeless_app_window"},
            ) as mock_open:
                code, body, _ = _http_call(port, "/api/v1/app/open", method="POST", payload={})
                assert code == 200
                assert json.loads(body)["launched"] is True
                assert mock_open.call_args.kwargs["allow_delegate"] is False

            code, _, _ = _http_call(
                port,
                "/api/v1/app/open",
                method="POST",
                payload={},
                headers={"X-Forwarded-For": "192.168.1.44"},
            )
            assert code == 403
        finally:
            mgr.stop_server()


def test_mcp_open_dashboard_tool_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    tools = list(srv.mcp._tool_manager._tools.keys())
    assert "open_dashboard" in tools

    with patch.object(
        desktop_app,
        "open_dashboard_window",
        return_value={"status": "ok", "launched": True, "dashboard_url": "https://roshi.transcription.local/"},
    ) as mock_open:
        res = srv.open_dashboard()
        assert res["launched"] is True
        assert res["dashboard_url"] == "https://roshi.transcription.local/"
        mock_open.assert_called_once_with(port=None)

    with patch.object(
        desktop_app,
        "open_dashboard_window",
        return_value={"status": "ok", "launched": True, "launch_mode": "chromeless_app_window"},
    ) as mock_open:
        assert cli.main(["hosting", "open-dashboard"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["launched"] is True
        assert mock_open.call_args.kwargs["detached_server"] is True

    with patch.object(
        desktop_app,
        "install_local_desktop_app",
        return_value={"status": "ok", "installed": True, "dashboard_url": "https://roshi.transcription.local/"},
    ) as mock_inst:
        assert cli.main(["hosting", "install-app", "--no-desktop-shortcut"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["installed"] is True
        assert mock_inst.call_args.kwargs["create_desktop_shortcut"] is False
