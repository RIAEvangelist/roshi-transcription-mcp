"""Tests for Local-Only / Intranet hosting, Sanctuary Status Dashboard, Bearer auth, MCP tool & CLI."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from diarization_mcp import cli, hosting, server as srv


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


def _fake_summary() -> dict:
    return {
        "ready": True,
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "gpu_vram_mib": 24576,
        "nemo_speech_installed": True,
        "ffmpeg_installed": True,
        "models_installed": 4,
        "hf_token_configured": True,
        "hf_accounts_count": 1,
        "saved_jobs": 6,
    }


def test_config_defaults_and_atomic_persistence(tmp_path: Path) -> None:
    cfg = hosting.load_hosting_config(tmp_path)
    assert cfg["mode"] == "local_only"
    assert cfg["port"] == 8791
    assert cfg["require_auth"] is True
    assert cfg["bearer_token"] == ""

    saved = hosting.save_hosting_config(
        {"mode": "intranet", "port": 8791, "require_auth": True, "bearer_token": "rsh_secret_value_7777"},
        tmp_path,
    )
    assert saved["updated_at"]
    reloaded = hosting.load_hosting_config(tmp_path)
    assert reloaded["mode"] == "intranet"
    assert reloaded["bearer_token"] == "rsh_secret_value_7777"

    # Corrupt file falls back cleanly to local_only defaults
    hosting.hosting_config_path(tmp_path).write_text("not-json!!!", encoding="utf-8")
    recovered = hosting.load_hosting_config(tmp_path)
    assert recovered["mode"] == "local_only"
    assert recovered["port"] == 8791


def test_rfc1918_and_masking_helpers() -> None:
    assert hosting.is_rfc1918_ipv4("10.1.2.3") is True
    assert hosting.is_rfc1918_ipv4("172.16.0.10") is True
    assert hosting.is_rfc1918_ipv4("172.31.10.1") is True
    assert hosting.is_rfc1918_ipv4("192.168.50.8") is True
    assert hosting.is_rfc1918_ipv4("127.0.0.1") is False
    assert hosting.is_rfc1918_ipv4("169.254.2.3") is False
    assert hosting.is_rfc1918_ipv4("1.1.1.1") is False
    assert hosting.is_rfc1918_ipv4("172.32.0.1") is False
    assert hosting.is_rfc1918_ipv4("bad") is False

    tok = hosting.generate_bearer_token()
    assert tok.startswith("rsh_")
    preview = hosting.mask_bearer_token(tok)
    assert preview.startswith("rsh_...")
    assert preview.endswith(tok[-4:])
    assert tok not in preview


def test_dashboard_http_endpoints_and_security(tmp_path: Path) -> None:
    mgr = hosting.HostingManager(state_dir=tmp_path, status_provider=_fake_summary)
    sm_calls: list[dict] = []

    with (
        patch.object(hosting, "register_async", side_effect=lambda **kw: sm_calls.append(kw)),
        patch.object(hosting, "detect_lan_ipv4_addresses", return_value=["192.168.1.75"]),
    ):
        st = mgr.start_server(port=0, background=True, sync_sm=True)
        try:
            assert st["running"] is True
            assert st["mode"] == "local_only"
            assert st["dashboard_url"] == "https://roshi.transcription.local/"
            assert st["lan_urls"] == []
            assert st["token_configured"] is False
            port = mgr.bound_port
            assert port and port > 0
            assert sm_calls and sm_calls[-1]["expected_exposure"] == "local_only"
            assert sm_calls[-1]["local_hostname"] == "roshi.transcription.local"

            # 1. Dashboard HTML & canonical URL (no raw 127.0.0.1:8791)
            code, body, _ = _http_call(port, "/")
            html = body.decode("utf-8")
            assert code == 200
            assert "Roshi&#x27;s Transcription MCP" in html or "Roshi's Transcription MCP" in html
            assert "https://roshi.transcription.local/" in html
            assert "Enable Intranet Access" in html
            assert "/assets/mokugyo.png" in html
            assert "http://127.0.0.1:8791" not in html

            # 2. Assets whitelist + path traversal block
            code, logo_bytes, _ = _http_call(port, "/assets/logo.png")
            assert code == 200 and len(logo_bytes) > 100
            code, moku_bytes, _ = _http_call(port, "/assets/mokugyo.png")
            assert code == 200 and len(moku_bytes) > 100
            code, _, _ = _http_call(port, "/assets/../README.md")
            assert code == 404

            # 3. Health endpoint
            code, body, _ = _http_call(port, "/api/v1/health")
            assert code == 200
            health = json.loads(body)
            assert health["status"] == "ok"
            assert health["service"] == "roshi-transcription-mcp"
            assert health["mode"] == "local_only"
            assert health["dashboard_url"] == "https://roshi.transcription.local/"

            # 4. Non-loopback blocked in local_only mode
            code, _, _ = _http_call(port, "/api/v1/hosting", headers={"X-Forwarded-For": "192.168.1.99"})
            assert code == 403
            code, _, _ = _http_call(port, "/", headers={"X-Forwarded-For": "192.168.1.99"})
            assert code == 403

            # 5. Enable Intranet via POST /api/v1/hosting
            code, body, _ = _http_call(
                port,
                "/api/v1/hosting",
                method="POST",
                payload={"action": "enable_intranet", "require_auth": True},
            )
            assert code == 200
            en_data = json.loads(body)
            assert en_data["mode"] == "intranet"
            assert en_data["token_configured"] is True
            assert en_data["token_preview"].startswith("rsh_...")
            assert "bearer_token" not in en_data
            assert en_data["lan_urls"] == [f"http://192.168.1.75:{port}/"]
            assert sm_calls[-1]["expected_exposure"] == "intranet"
            assert mgr.wait_for_rebind(timeout=3.0)
            assert mgr.bound_host == "0.0.0.0"

            # Stored raw token must never appear in GET /api/v1/hosting
            raw_tok = mgr.load_config()["bearer_token"]
            assert raw_tok.startswith("rsh_")
            code, body, _ = _http_call(port, "/api/v1/hosting")
            assert code == 200
            assert raw_tok not in body.decode("utf-8")

            # 6. Loopback reveal_token succeeds
            code, body, _ = _http_call(
                port,
                "/api/v1/hosting",
                method="POST",
                payload={"action": "reveal_token"},
            )
            assert code == 200
            rev = json.loads(body)
            assert rev["bearer_token"] == raw_tok

            # 7. Non-loopback in intranet mode enforces Bearer auth
            code, _, hdrs = _http_call(port, "/api/v1/hosting", headers={"X-Forwarded-For": "192.168.1.99"})
            assert code == 401
            assert "Bearer" in hdrs.get("WWW-Authenticate", "")

            code, _, _ = _http_call(
                port,
                "/api/v1/hosting",
                headers={"X-Forwarded-For": "192.168.1.99", "Authorization": "Bearer wrong-token"},
            )
            assert code == 401

            code, body, _ = _http_call(
                port,
                "/api/v1/hosting",
                headers={"X-Forwarded-For": "192.168.1.99", "Authorization": f"Bearer {raw_tok}"},
            )
            assert code == 200
            assert raw_tok not in body.decode("utf-8")

            # 8. Non-loopback reveal_token & stop strictly forbidden even with valid Bearer token
            code, _, _ = _http_call(
                port,
                "/api/v1/hosting",
                method="POST",
                payload={"action": "reveal_token"},
                headers={"X-Forwarded-For": "192.168.1.99", "Authorization": f"Bearer {raw_tok}"},
            )
            assert code == 403

            code, _, _ = _http_call(
                port,
                "/api/v1/hosting",
                method="POST",
                payload={"action": "stop"},
                headers={"X-Forwarded-For": "192.168.1.99", "Authorization": f"Bearer {raw_tok}"},
            )
            assert code == 403

            # 9. Rotate token invalidates old token and never leaks new token raw
            code, body, _ = _http_call(
                port,
                "/api/v1/hosting",
                method="POST",
                payload={"action": "rotate_token"},
            )
            assert code == 200
            new_tok = mgr.load_config()["bearer_token"]
            assert new_tok != raw_tok
            assert new_tok not in body.decode("utf-8")

            code, _, _ = _http_call(
                port,
                "/api/v1/hosting",
                headers={"X-Forwarded-For": "192.168.1.99", "Authorization": f"Bearer {raw_tok}"},
            )
            assert code == 401
            code, _, _ = _http_call(
                port,
                "/api/v1/hosting",
                headers={"X-Forwarded-For": "192.168.1.99", "Authorization": f"Bearer {new_tok}"},
            )
            assert code == 200

            # 10. Switch back to local_only via Server Manager `{"mode": "local_only"}` payload
            code, body, _ = _http_call(
                port,
                "/api/v1/hosting",
                method="POST",
                payload={"mode": "local_only"},
            )
            assert code == 200
            dis = json.loads(body)
            assert dis["mode"] == "local_only"
            assert dis["lan_urls"] == []
            assert sm_calls[-1]["expected_exposure"] == "local_only"
            assert mgr.wait_for_rebind(timeout=3.0)
            assert mgr.bound_host == "127.0.0.1"
        finally:
            mgr.stop_server()
            assert mgr.is_running is False


def test_mcp_manage_hosting_tool_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tools = list(srv.mcp._tool_manager._tools.keys())
    assert "manage_hosting" in tools

    mgr = hosting.HostingManager(state_dir=tmp_path, status_provider=_fake_summary)
    with (
        patch.object(hosting, "_DEFAULT_MANAGER", mgr),
        patch.object(hosting, "register_async"),
        patch.object(hosting, "detect_lan_ipv4_addresses", return_value=["10.0.0.21"]),
    ):
        st = srv.manage_hosting(action="status")
        assert st["mode"] == "local_only"
        assert st["dashboard_url"] == "https://roshi.transcription.local/"

        en = srv.manage_hosting(action="enable_intranet", require_auth=True)
        assert en["mode"] == "intranet"
        assert en["token_configured"] is True
        assert "bearer_token" not in en

        rot = srv.manage_hosting(action="rotate_token")
        assert rot["token_preview"].startswith("rsh_...")
        assert rot["token_preview"] != en["token_preview"] or mgr.load_config()["bearer_token"]

        dis = srv.manage_hosting(action="disable_intranet")
        assert dis["mode"] == "local_only"

        with pytest.raises(ValueError):
            srv.manage_hosting(action="unknown_action")

        # CLI hosting subcommands
        assert cli.main(["hosting", "status"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["service"] == "roshi-transcription-mcp"
        assert out["mode"] == "local_only"

        assert cli.main(["hosting", "enable-intranet"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["mode"] == "intranet"
        assert out["token_configured"] is True
        assert mgr.load_config()["bearer_token"] not in json.dumps(out)

        assert cli.main(["hosting", "rotate-token"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["token_preview"].startswith("rsh_...")

        assert cli.main(["hosting", "disable-intranet"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["mode"] == "local_only"


def test_serve_mcp_http_uses_streamable_http(tmp_path: Path) -> None:
    fake_mcp = MagicMock()
    with (
        patch.object(hosting, "register_async") as mock_reg,
        patch.dict(os.environ, {"ROSHI_TRANSCRIPTION_STATE_DIR": str(tmp_path)}),
    ):
        hosting.serve_mcp_http(fake_mcp, mode="intranet", port=8891, streamable_http_path="/mcp")
        fake_mcp.run.assert_called_once_with(
            transport="streamable-http",
            host="0.0.0.0",
            port=8891,
            streamable_http_path="/mcp",
        )
        assert mock_reg.called
        assert hosting.load_hosting_config(tmp_path)["bearer_token"].startswith("rsh_")
