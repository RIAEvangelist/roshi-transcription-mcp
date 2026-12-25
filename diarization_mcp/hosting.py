"""Unified Local-Only / Intranet (LAN) Hosting & Sanctuary Status Dashboard for Roshi's Transcription MCP.

Provides:
- Atomic, restrictive (`0600` on POSIX) persistence at `~/.roshi-transcription-mcp/hosting.json`
  (overridable via `ROSHI_TRANSCRIPTION_STATE_DIR` or explicit `state_dir`).
- Strict `local_only` (`127.0.0.1`) default with opt-in `intranet` (`0.0.0.0`) LAN hosting.
- Automatic `rsh_...` Bearer token generation on Intranet enablement, masked previews
  (`rsh_...abcd`) in all status payloads, Bearer auth enforcement on non-loopback requests,
  and loopback-only `reveal_token`.
- Zero-extra-dependency stdlib `ThreadingHTTPServer` serving:
    - `GET /`                : Roshi Sanctuary Status & Hosting Dashboard
    - `GET /api/v1/health`   : Minimal health & canonical URL probe
    - `GET /api/v1/hosting`  : Safe hosting config + GPU/runtime/HF readiness summary
    - `POST /api/v1/hosting` : Live mode switching, token rotation, loopback-only reveal/stop
    - `GET /assets/<file>`   : Whitelisted visual assets (logo, Zen mokugyo loader)
- Automatic exposure sync with `roshi-server-manager-mcp` (`https://roshi.servers.local/`).
- Optional Streamable HTTP MCP transport (`serve_mcp_http`) for remote LAN MCP clients.
"""

from __future__ import annotations

import datetime as _dt
import hmac
import html as _html
import ipaddress
import json
import mimetypes
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .accounts import (
    AccountNotFoundError,
    AccountStore,
    get_state_dir as _accounts_state_dir,
    mask_secret as _mask_hf_secret,
)
from .roshi_ecosystem import (
    SERVER_MANAGER_URL,
    register_async,
    register_with_server_manager,
)

ENV_SETUP_HF_URL = "https://roshi.env.local/setup/hf"
ENV_LOCAL_DAEMON_PORT = 8795

SERVICE_ID = "roshi-transcription-mcp"
SERVICE_NAME = "Roshi's Transcription MCP"
SERVICE_SUBTITLE = "Local GPU Nemotron Diarization & Court-Reporter Transcripts"
SERVICE_BLURB = "Local GPU NVIDIA Nemotron diarization & multi-pass ASR producing court-reporter style transcripts."
SERVICE_CATEGORY = "ai"
SERVICE_AVATAR_PRESET = "ai-shrine"
LOCAL_HOSTNAME = "roshi.transcription.local"
CANONICAL_URL = f"https://{LOCAL_HOSTNAME}/"
DEFAULT_PORT = 8791
DEFAULT_MCP_HTTP_PORT = 8891
CLI_NAME = "roshi-transcription-cli"
VALID_MODES = ("local_only", "intranet")

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ALLOWED_ASSETS = {
    "logo.png",
    "mokugyo.png",
    "mokugyo-mallet.png",
    "roshi-transcription-mcp-header.png",
}

_RFC1918_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def get_state_dir(state_dir: Path | str | None = None) -> Path:
    """Return private state directory for Roshi's Transcription MCP."""
    if state_dir is not None:
        return Path(state_dir).expanduser().resolve()
    return _accounts_state_dir()


def hosting_config_path(state_dir: Path | str | None = None) -> Path:
    return get_state_dir(state_dir) / "hosting.json"


def hosting_pid_path(state_dir: Path | str | None = None) -> Path:
    return get_state_dir(state_dir) / "hosting.pid"


def mask_bearer_token(token: str | None) -> str:
    """Return a non-reversible masked preview such as `rsh_...abcd`."""
    if not token:
        return ""
    s = str(token).strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


def generate_bearer_token() -> str:
    return f"rsh_{secrets.token_urlsafe(24)}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        if os.name != "nt":
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
        if os.name != "nt":
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _default_config() -> dict[str, Any]:
    return {
        "mode": "local_only",
        "port": DEFAULT_PORT,
        "mcp_http_port": DEFAULT_MCP_HTTP_PORT,
        "require_auth": True,
        "bearer_token": "",
        "updated_at": "",
    }


def _normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    base = _default_config()
    if not isinstance(raw, dict):
        return base
    mode = str(raw.get("mode") or "local_only").strip().lower()
    base["mode"] = mode if mode in VALID_MODES else "local_only"
    try:
        port = int(raw.get("port", DEFAULT_PORT))
        base["port"] = port if 0 <= port <= 65535 else DEFAULT_PORT
    except (TypeError, ValueError):
        base["port"] = DEFAULT_PORT
    try:
        mcp_port = int(raw.get("mcp_http_port", DEFAULT_MCP_HTTP_PORT))
        base["mcp_http_port"] = mcp_port if 1 <= mcp_port <= 65535 else DEFAULT_MCP_HTTP_PORT
    except (TypeError, ValueError):
        base["mcp_http_port"] = DEFAULT_MCP_HTTP_PORT
    base["require_auth"] = bool(raw.get("require_auth", True))
    base["bearer_token"] = str(raw.get("bearer_token") or "").strip()
    base["updated_at"] = str(raw.get("updated_at") or "").strip()
    return base


def load_hosting_config(state_dir: Path | str | None = None) -> dict[str, Any]:
    path = hosting_config_path(state_dir)
    if not path.is_file():
        return _default_config()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _default_config()
    return _normalize_config(raw)


def save_hosting_config(cfg: dict[str, Any], state_dir: Path | str | None = None) -> dict[str, Any]:
    normalized = _normalize_config(cfg)
    normalized["updated_at"] = _utc_now_iso()
    _atomic_write_json(hosting_config_path(state_dir), normalized)
    return normalized


def is_rfc1918_ipv4(ip_str: str) -> bool:
    """Return True strictly for RFC 1918 private LAN IPv4 addresses."""
    try:
        addr = ipaddress.IPv4Address(str(ip_str).strip())
    except ValueError:
        return False
    return any(addr in net for net in _RFC1918_NETWORKS)


def detect_lan_ipv4_addresses() -> list[str]:
    """Detect local private RFC 1918 IPv4 addresses without sending external network packets."""
    found: list[str] = []

    def _add(candidate: str) -> None:
        c = str(candidate or "").strip()
        if c and c not in found and is_rfc1918_ipv4(c):
            found.append(c)

    # 1. Primary outbound interface route lookup (UDP connect sends zero packets)
    for target in (("10.255.255.255", 1), ("192.0.2.1", 1)):
        sock: socket.socket | None = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.15)
            sock.connect(target)
            _add(sock.getsockname()[0])
        except OSError:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    # 2. Optional psutil enumeration if installed
    try:
        import psutil  # type: ignore

        for addrs in psutil.net_if_addrs().values():
            for snic in addrs:
                if getattr(snic, "family", None) == socket.AF_INET:
                    _add(getattr(snic, "address", ""))
    except Exception:
        pass

    # 3. Hostname resolution fallback
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info and info[4]:
                _add(info[4][0])
    except OSError:
        pass

    return found


def _is_loopback_ip(ip_str: str) -> bool:
    raw = str(ip_str or "").strip()
    if not raw:
        return False
    if raw.lower() == "localhost":
        return True
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if "%" in raw:
        raw = raw.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def is_loopback_request(client_ip: str, headers: Any = None) -> bool:
    """Return True only when the socket peer AND any forwarded client IP are loopback."""
    if not _is_loopback_ip(client_ip):
        return False
    if headers is not None:
        xff = headers.get("X-Forwarded-For")
        if xff:
            first_hop = str(xff).split(",", 1)[0].strip()
            if first_hop and not _is_loopback_ip(first_hop):
                return False
        xri = headers.get("X-Real-IP")
        if xri and not _is_loopback_ip(str(xri).strip()):
            return False
    return True


def extract_bearer_token(headers: Any) -> str:
    if headers is None:
        return ""
    auth = str(headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    alt = str(headers.get("X-Roshi-Token") or "").strip()
    return alt


def verify_bearer_token(provided: str, expected: str) -> bool:
    p = str(provided or "").strip()
    e = str(expected or "").strip()
    return bool(p and e and hmac.compare_digest(p, e))


def bind_host_for_mode(mode: str) -> str:
    return "0.0.0.0" if mode == "intranet" else "127.0.0.1"


def default_transcription_summary() -> dict[str, Any]:
    """Collect a safe, secret-free runtime summary for Roshi's Transcription MCP."""
    summary: dict[str, Any] = {
        "ready": False,
        "gpu_name": "CPU / Detecting",
        "gpu_vram_mib": None,
        "nemo_speech_installed": False,
        "ffmpeg_installed": False,
        "models_installed": 0,
        "hf_token_configured": False,
        "hf_accounts_count": 0,
        "saved_jobs": 0,
    }
    try:
        from .accounts import get_account_status
        from .jobs import JobManager
        from .runtime import inspect_runtime

        acct_st = get_account_status()
        summary["hf_token_configured"] = bool(acct_st.get("hf_token_configured"))
        summary["hf_accounts_count"] = len(acct_st.get("accounts") or [])

        jm = JobManager()
        summary["saved_jobs"] = len(jm.list_jobs() or [])

        env = inspect_runtime(profile="dual")
        summary["ready"] = bool(env.ready)
        summary["gpu_name"] = env.gpu_name or "CPU only"
        summary["gpu_vram_mib"] = env.gpu_vram_mib
        summary["nemo_speech_installed"] = bool(env.nemo_speech_bin)
        summary["ffmpeg_installed"] = bool(env.ffmpeg_bin)
        installed_models = [m for m in (env.models or []) if getattr(m, "installed", False)]
        summary["models_installed"] = len(installed_models)
        if env.hf_token_configured:
            summary["hf_token_configured"] = True
    except Exception:
        pass
    return summary


def sync_server_manager(
    cfg: dict[str, Any],
    *,
    port_override: int | None = None,
    async_call: bool = True,
) -> dict[str, Any]:
    """Notify `roshi-server-manager-mcp` of current exposure, bind host, port, and canonical hostname."""
    mode = cfg.get("mode", "local_only")
    port = int(port_override if port_override is not None else cfg.get("port", DEFAULT_PORT))
    kwargs: dict[str, Any] = {
        "server_id": SERVICE_ID,
        "name": SERVICE_NAME,
        "blurb": SERVICE_BLURB,
        "local_hostname": LOCAL_HOSTNAME,
        "port": port,
        "bind_host": bind_host_for_mode(mode),
        "expected_exposure": mode,
        "category": SERVICE_CATEGORY,
        "avatar_preset": SERVICE_AVATAR_PRESET,
        "health_url": f"https://{LOCAL_HOSTNAME}/api/v1/health",
        "tags": ["roshi-mcp", "twin", "transcription", mode],
    }
    if async_call:
        register_async(**kwargs)
        return {"queued": True, "expected_exposure": mode, "port": port, "local_hostname": LOCAL_HOSTNAME}
    return register_with_server_manager(**kwargs)


def _render_install_widget() -> str:
    from .desktop_app import APP_NAME, render_app_install_widget

    return render_app_install_widget(APP_NAME, CANONICAL_URL)


def render_dashboard_html() -> str:
    """Render the crisp midnight-navy / gold / cyan Sanctuary Status & Hosting Dashboard."""
    title_esc = _html.escape(SERVICE_NAME)
    sub_esc = _html.escape(SERVICE_SUBTITLE)
    host_esc = _html.escape(LOCAL_HOSTNAME)
    canon_esc = _html.escape(CANONICAL_URL)
    sm_esc = _html.escape(SERVER_MANAGER_URL.rstrip("/") + "/")
    cli_esc = _html.escape(CLI_NAME)
    ver_esc = _html.escape(__version__)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title_esc} — Sanctuary Status &amp; Hosting</title>
  <link rel="manifest" href="/manifest.webmanifest">
  <link rel="icon" type="image/png" href="/assets/logo.png">
  <meta name="theme-color" content="#08101c">
  <style>
    :root {{
      --bg: #08101c;
      --surface: #0f1b2e;
      --surface-2: #14243d;
      --border: rgba(212, 168, 83, 0.24);
      --border-cyan: rgba(56, 189, 248, 0.28);
      --gold: #d4a853;
      --gold-soft: rgba(212, 168, 83, 0.16);
      --cyan: #38bdf8;
      --cyan-soft: rgba(56, 189, 248, 0.14);
      --emerald: #34d399;
      --emerald-soft: rgba(52, 211, 153, 0.14);
      --amber: #fbbf24;
      --amber-soft: rgba(251, 191, 36, 0.16);
      --danger: #f87171;
      --text: #e6eef8;
      --muted: #93a7c2;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: var(--sans);
      color: var(--text);
      background:
        radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.10), transparent 36%),
        radial-gradient(circle at 86% 6%, rgba(212, 168, 83, 0.12), transparent 34%),
        var(--bg);
      padding: 24px 18px 48px;
    }}
    .wrap {{ max-width: 1040px; margin: 0 auto; }}
    .skip-link {{
      position: absolute; top: -64px; inset-inline-start: 16px; z-index: 950;
      padding: 8px 14px; border-radius: 8px; background: var(--gold); color: #060d18;
      font-weight: 700; font-size: 0.86rem; text-decoration: none;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.5); transition: top 120ms ease;
    }}
    .skip-link:focus, .skip-link:focus-visible {{ top: 12px; text-decoration: none; }}
    .sr-only {{
      position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
      overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
    }}
    a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {{
      outline: 2px solid var(--cyan); outline-offset: 2px;
    }}
    .topbar {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; padding: 18px 22px; border-radius: 16px;
      background: linear-gradient(145deg, rgba(15,27,46,0.95), rgba(10,19,34,0.95));
      border: 1px solid var(--border);
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.4);
      margin-bottom: 20px;
    }}
    .brand {{ display: flex; align-items: center; gap: 14px; }}
    .brand img {{ width: 52px; height: 52px; object-fit: contain; }}
    .brand h1 {{ margin: 0; font-size: 1.35rem; color: #fff; letter-spacing: 0.01em; }}
    .brand .sub {{ margin-top: 3px; font-size: 0.88rem; color: var(--muted); }}
    .badges {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
    .pill {{
      display: inline-flex; align-items: center; gap: 7px;
      padding: 6px 13px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
      letter-spacing: 0.05em; text-transform: uppercase; border: 1px solid transparent;
    }}
    .pill.local {{ background: var(--emerald-soft); color: var(--emerald); border-color: rgba(52,211,153,0.4); }}
    .pill.intranet {{ background: var(--amber-soft); color: var(--amber); border-color: rgba(251,191,36,0.45); }}
    .pill.ver {{ background: var(--gold-soft); color: var(--gold); border-color: var(--border); }}
    .dot {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; }}

    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; margin-bottom: 18px; }}
    .card {{
      background: rgba(15, 27, 46, 0.92);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px 22px;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
    }}
    .card h2 {{
      margin: 0 0 14px; font-size: 1.02rem; color: var(--gold);
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
    }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 10px; }}
    .kpi {{
      background: var(--surface-2); border: 1px solid rgba(255,255,255,0.06);
      border-radius: 12px; padding: 12px 13px;
    }}
    .kpi .k {{ font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .v {{ margin-top: 4px; font-size: 1.08rem; font-weight: 700; color: #fff; word-break: break-word; }}

    .row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin: 10px 0; }}
    .mono {{ font-family: var(--mono); font-size: 0.86rem; color: var(--cyan); word-break: break-all; }}
    a {{ color: var(--cyan); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    button {{
      appearance: none; border: 1px solid var(--border); border-radius: 10px;
      padding: 9px 15px; font-size: 0.88rem; font-weight: 600; cursor: pointer;
      color: #fff; background: var(--surface-2); transition: transform 0.12s ease, border-color 0.15s ease, background 0.15s ease;
    }}
    button:hover {{ border-color: var(--gold); background: #1a3052; }}
    button:active {{ transform: translateY(1px); }}
    button.primary {{
      background: linear-gradient(135deg, #d4a853, #b58732); color: #08101c; border-color: #e6be6c;
    }}
    button.primary:hover {{ background: linear-gradient(135deg, #e2b862, #c7963b); }}
    button.cyan {{
      background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(14,116,144,0.32));
      border-color: var(--border-cyan); color: #e0f2fe;
    }}
    button.sm {{ padding: 6px 10px; font-size: 0.78rem; }}

    .url-list {{ list-style: none; padding: 0; margin: 10px 0 0; display: flex; flex-direction: column; gap: 8px; }}
    .url-item {{
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      background: var(--surface-2); border: 1px solid rgba(56,189,248,0.18);
      border-radius: 10px; padding: 8px 12px;
    }}
    .codebox {{
      background: #060c16; border: 1px solid rgba(255,255,255,0.08);
      border-radius: 10px; padding: 11px 13px; font-family: var(--mono);
      font-size: 0.80rem; color: #cbd5e1; overflow-x: auto; white-space: pre-wrap; margin: 8px 0 0;
    }}
    .muted {{ color: var(--muted); font-size: 0.86rem; line-height: 1.5; }}
    .toast {{
      margin-top: 10px; font-size: 0.84rem; min-height: 20px; color: var(--emerald);
    }}
    .toast.err {{ color: var(--danger); }}
    .token-box {{
      margin-top: 10px; padding: 10px 12px; border-radius: 10px;
      background: rgba(212, 168, 83, 0.1); border: 1px dashed var(--gold);
      display: none; align-items: center; justify-content: space-between; gap: 10px;
    }}
    .auth-gate {{
      display: none; margin-bottom: 18px; border-color: rgba(251, 191, 36, 0.45);
      background: rgba(24, 34, 54, 0.96);
    }}
    .auth-gate input {{
      flex: 1; min-width: 220px; padding: 9px 12px; border-radius: 9px;
      border: 1px solid var(--border); background: #070e19; color: #fff; font-family: var(--mono);
    }}

    /* Zen Mokugyo & Mallet Loader */
    .mokugyo-loader {{
      display: none; align-items: center; gap: 12px; padding: 10px 14px;
      border-radius: 12px; background: rgba(15,27,46,0.92); border: 1px solid var(--border);
      margin-bottom: 16px;
    }}
    .mokugyo-loader.active {{ display: inline-flex; }}
    .mokugyo-stage {{ position: relative; width: 48px; height: 42px; flex-shrink: 0; }}
    .mokugyo-body {{
      position: absolute; bottom: 0; left: 4px; width: 38px; height: 30px; object-fit: contain;
      animation: mokugyoPulse 1.1s ease-in-out infinite;
    }}
    .mokugyo-mallet {{
      position: absolute; top: 0; right: 0; width: 32px; height: 26px; object-fit: contain;
      transform-origin: 82% 82%;
      animation: malletTap 1.1s ease-in-out infinite;
    }}
    @keyframes malletTap {{
      0%, 100% {{ transform: rotate(16deg); }}
      45% {{ transform: rotate(-16deg); }}
      60% {{ transform: rotate(6deg); }}
    }}
    @keyframes mokugyoPulse {{
      0%, 42%, 100% {{ transform: scale(1); filter: drop-shadow(0 0 0 rgba(212,168,83,0)); }}
      48% {{ transform: scale(1.05, 0.96); filter: drop-shadow(0 0 8px rgba(56,189,248,0.55)); }}
    }}

    /* Connected Accounts Manager */
    .acct-list {{ display: flex; flex-direction: column; gap: 10px; margin-top: 12px; }}
    .acct-row {{
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
      background: var(--surface-2); border: 1px solid rgba(255,255,255,0.08);
      border-radius: 12px; padding: 12px 14px;
    }}
    .acct-row.is-default {{ border-color: rgba(212,168,83,0.48); }}
    .acct-meta {{ display: flex; flex-direction: column; gap: 4px; }}
    .acct-title {{ font-weight: 700; color: #fff; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .chip {{
      display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px;
      font-size: 0.72rem; font-weight: 600; border: 1px solid rgba(56,189,248,0.32);
      background: rgba(56,189,248,0.12); color: #bae6fd;
    }}
    .chip.gold {{
      border-color: rgba(212,168,83,0.45); background: rgba(212,168,83,0.16); color: var(--gold-bright);
    }}
    .chip.green {{
      border-color: rgba(52,211,153,0.45); background: rgba(16,185,129,0.15); color: #a7f3d0;
    }}
    .acct-banner {{
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
      background: rgba(56,189,248,0.08); border: 1px solid rgba(56,189,248,0.28);
      border-radius: 12px; padding: 12px 14px; margin-top: 10px;
    }}
    .modal-backdrop {{
      position: fixed; inset: 0; background: rgba(4,9,18,0.78); backdrop-filter: blur(6px);
      display: none; align-items: center; justify-content: center; z-index: 900; padding: 18px;
    }}
    .modal-backdrop.open {{ display: flex; }}
    .modal-card {{
      width: 100%; max-width: 500px; background: #0d182b; border: 1px solid var(--border);
      border-radius: 16px; padding: 20px 22px; box-shadow: 0 24px 64px rgba(0,0,0,0.55);
    }}
    .field {{ display: flex; flex-direction: column; gap: 5px; margin-top: 12px; }}
    .field label {{ font-size: 0.80rem; font-weight: 600; color: var(--muted); }}
    .field input[type="text"], .field input[type="password"] {{
      padding: 9px 12px; border-radius: 9px; border: 1px solid rgba(255,255,255,0.14);
      background: #060d18; color: #fff; font-size: 0.90rem;
    }}
    .field input:focus {{ outline: none; border-color: var(--cyan); }}
    .checkbox-row {{ display: flex; align-items: center; gap: 8px; margin-top: 12px; font-size: 0.86rem; color: var(--text); }}
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <div class="wrap">
    <header>
    <div class="topbar">
      <div class="brand">
        <img src="/assets/logo.png" alt="" onerror="this.style.display='none'">
        <div>
          <h1>{title_esc}</h1>
          <div class="sub">{sub_esc}</div>
        </div>
      </div>
      <div class="badges">
        <span id="exposure-pill" class="pill local"><span class="dot"></span><span id="exposure-label">LOCAL ONLY</span></span>
        <span class="pill ver">v{ver_esc}</span>
        <button type="button" class="sm" onclick="refreshState()">Refresh</button>
      </div>
    </div>
    </header>
    <main id="main-content" tabindex="-1">

    <div id="loader" class="mokugyo-loader active" aria-live="polite">
      <div class="mokugyo-stage">
        <img class="mokugyo-body" src="/assets/mokugyo.png" alt="">
        <img class="mokugyo-mallet" src="/assets/mokugyo-mallet.png" alt="">
      </div>
      <div class="muted" id="loader-text">Syncing Sanctuary status…</div>
    </div>

    <div id="auth-gate" class="card auth-gate">
      <h2>Intranet Bearer Authentication Required</h2>
      <p class="muted">You are connecting from another device on the LAN. Paste your Bearer token (shown on the host machine via <code>{cli_esc} hosting status</code> or the local dashboard) to unlock controls.</p>
      <div class="row">
        <input id="lan-token-input" type="password" placeholder="rsh_..." autocomplete="off">
        <button type="button" class="primary" onclick="saveLanToken()">Unlock Dashboard</button>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>
          <span>Hosting &amp; LAN Exposure</span>
          <a class="muted" style="font-size:0.78rem" href="{sm_esc}" target="_blank" rel="noopener">Server Manager ↗</a>
        </h2>
        <p class="muted" id="mode-desc">Defaulting to strict <strong>Local Only</strong> mode. Only this computer can connect.</p>
        <div class="row" style="margin-top:14px;">
          <button id="toggle-mode-btn" type="button" class="primary" onclick="toggleMode()">Enable Intranet Access</button>
          <span class="muted">Canonical URL: <a class="mono" href="{canon_esc}">{canon_esc}</a></span>
        </div>

        <div id="lan-section" style="margin-top:14px; display:none;">
          <div class="muted" style="font-weight:600; color:#fff;">Intranet (LAN) Access URLs</div>
          <ul id="lan-urls" class="url-list"></ul>
        </div>
        <div id="status-toast" class="toast" role="status" aria-live="polite"></div>
      </div>

      <div class="card">
        <h2>Bearer Token &amp; Auth Guard</h2>
        <div class="kpis">
          <div class="kpi"><div class="k">LAN Auth</div><div class="v" id="auth-req">Required</div></div>
          <div class="kpi"><div class="k">Token Preview</div><div class="v mono" id="token-preview" style="font-size:0.95rem;">Not set</div></div>
        </div>
        <div class="row" style="margin-top:14px;">
          <button type="button" class="cyan sm" onclick="revealToken()">Reveal Token (Local Only)</button>
          <button type="button" class="sm" onclick="rotateToken()">Rotate Token</button>
        </div>
        <div id="revealed-box" class="token-box">
          <span id="revealed-token" class="mono"></span>
          <button type="button" class="sm" onclick="copyText(document.getElementById('revealed-token').textContent)">Copy</button>
        </div>
        <p class="muted" style="margin-top:10px;">Bearer authentication is enforced on all non-loopback requests whenever Intranet mode is enabled. Token reveal is strictly restricted to loopback.</p>
      </div>
    </div>

    <div class="card" style="margin-bottom:18px;" id="accounts-card">
      <h2>
        <span>Connected Accounts (Hugging Face)</span>
        <span class="row" style="gap:8px;">
          <button type="button" class="primary sm" onclick="launchHfOAuth()">Sign in with Hugging Face</button>
          <button type="button" class="cyan sm" onclick="openAddAccountModal()">+ Add Account</button>
        </span>
      </h2>
      <p class="muted">
        Authenticate once via <strong>Roshi PKCE OAuth</strong> (<a class="mono" href="https://roshi.env.local/setup/hf" target="_blank" rel="noopener">https://roshi.env.local/setup/hf</a>) or save multiple named Hugging Face Read tokens locally for gated PyAnnote, NeMo &amp; Whisper checkpoints. Raw tokens stay strictly on disk and are never exposed to AI models or LAN clients.
      </p>
      <div id="acct-active-banner" class="acct-banner">
        <div>
          <div style="font-weight:700; color:#fff;" id="acct-active-title">Checking active Hugging Face credentials…</div>
          <div class="muted" id="acct-active-sub">Shared across Antigravity, Codex, Hermes, Claude Code, VS Code &amp; CLI</div>
        </div>
        <span id="acct-active-chip" class="chip">Loading</span>
      </div>
      <div id="acct-list" class="acct-list"></div>
      <div id="acct-toast" class="toast" role="status" aria-live="polite"></div>
    </div>

    <div id="add-account-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="add-acct-heading">
      <div class="modal-card">
        <h2 id="add-acct-heading" style="margin-bottom:6px;">
          <span>+ Add Hugging Face Account</span>
          <button type="button" class="sm" onclick="closeAddAccountModal()">Close</button>
        </h2>
        <p class="muted">Store a named Hugging Face Read token in <code>~/.roshi-transcription-mcp/accounts.json</code> (loopback-only write; raw tokens are never echoed back).</p>
        <div class="field">
          <label for="acct-alias">Account Alias (e.g. personal, work, court)</label>
          <input id="acct-alias" type="text" placeholder="personal" autocomplete="off">
        </div>
        <div class="field">
          <label for="acct-username">Hugging Face Username (optional)</label>
          <input id="acct-username" type="text" placeholder="your-hf-handle" autocomplete="off">
        </div>
        <div class="field">
          <label for="acct-labels">Lookup Labels (optional, comma-separated)</label>
          <input id="acct-labels" type="text" placeholder="work, gated-models" autocomplete="off">
        </div>
        <div class="field">
          <label for="acct-token">Hugging Face Read Token (<code>hf_...</code>)</label>
          <input id="acct-token" type="password" placeholder="hf_..." autocomplete="off">
        </div>
        <label class="checkbox-row">
          <input id="acct-default" type="checkbox" checked>
          <span>Set as default Hugging Face account</span>
        </label>
        <div class="row" style="margin-top:16px; justify-content:flex-end;">
          <button type="button" class="sm" onclick="closeAddAccountModal()">Cancel</button>
          <button type="button" class="primary" onclick="submitAddAccount()">Save Account</button>
        </div>
      </div>
    </div>

    <div class="card" style="margin-bottom:18px;">
      <h2>GPU &amp; Transcription Runtime Summary <span class="muted" style="font-size:0.76rem; font-weight:400;">Safe telemetry · zero tokens or audio exposed</span></h2>
      <div class="kpis" id="summary-kpis">
        <div class="kpi"><div class="k">Runtime</div><div class="v" id="sum-ready">—</div></div>
        <div class="kpi"><div class="k">GPU</div><div class="v" id="sum-gpu">—</div></div>
        <div class="kpi"><div class="k">NeMo-Speech</div><div class="v" id="sum-nemo">—</div></div>
        <div class="kpi"><div class="k">Cached Models</div><div class="v" id="sum-models">—</div></div>
        <div class="kpi"><div class="k">HF Credentials</div><div class="v" id="sum-hf">—</div></div>
        <div class="kpi"><div class="k">Saved Jobs</div><div class="v" id="sum-jobs">—</div></div>
      </div>
    </div>

    <div class="card">
      <h2>Multi-Device Connect Instructions</h2>
      <p class="muted"><strong>1. Browser from another device on your LAN:</strong> Enable Intranet Access above, open one of the LAN URLs (or <span class="mono">{canon_esc}</span> via Roshi Server Manager), and paste your Bearer token when prompted.</p>
      <p class="muted"><strong>2. API / Health check from a peer machine:</strong></p>
      <div id="curl-snippet" class="codebox">curl -H "Authorization: Bearer &lt;YOUR_TOKEN&gt;" https://{host_esc}/api/v1/hosting</div>
      <p class="muted" style="margin-top:12px;"><strong>3. Remote Streamable HTTP MCP client (Hermes, Codex, Claude, Cursor, Antigravity):</strong></p>
      <div id="mcp-snippet" class="codebox">{cli_esc} hosting serve --mcp-http --intranet</div>
    </div>
    </main>
  </div>

  <script>
    function syncSanctuaryDocumentLocale() {{
      const root = document.documentElement;
      if (!root) return;
      let lang = '';
      try {{
        const q = new URLSearchParams(window.location.search || '').get('lang') || '';
        if (q.trim()) lang = q.trim();
      }} catch {{}}
      if (!lang && Array.isArray(navigator.languages) && navigator.languages.length) {{
        lang = String(navigator.languages[0] || '');
      }}
      if (!lang && navigator.language) lang = String(navigator.language);
      let base = 'en';
      if (lang) {{
        try {{
          base = (typeof Intl !== 'undefined' && Intl.Locale)
            ? (new Intl.Locale(lang).language || 'en')
            : lang.toLowerCase().split(/[-_]/)[0];
        }} catch {{
          base = lang.toLowerCase().split(/[-_]/)[0] || 'en';
        }}
      }}
      root.setAttribute('lang', base || 'en');
      root.setAttribute('dir', base === 'ar' ? 'rtl' : 'ltr');
    }}
    syncSanctuaryDocumentLocale();
    let currentState = null;

    function getStoredToken() {{
      try {{ return sessionStorage.getItem('roshi_transcription_token') || ''; }} catch {{ return ''; }}
    }}
    function setStoredToken(tok) {{
      try {{
        if (tok) sessionStorage.setItem('roshi_transcription_token', tok);
        else sessionStorage.removeItem('roshi_transcription_token');
      }} catch {{}}
    }}
    function authHeaders(extra) {{
      const h = Object.assign({{}}, extra || {{}});
      const tok = getStoredToken();
      if (tok) h['Authorization'] = 'Bearer ' + tok;
      return h;
    }}
    function setLoading(active, msg) {{
      const el = document.getElementById('loader');
      if (msg) document.getElementById('loader-text').textContent = msg;
      el.classList.toggle('active', !!active);
    }}
    function showToast(msg, isErr) {{
      const el = document.getElementById('status-toast');
      el.textContent = msg || '';
      el.className = 'toast' + (isErr ? ' err' : '');
    }}
    async function copyText(text) {{
      try {{
        await navigator.clipboard.writeText(text);
        showToast('Copied to clipboard.', false);
      }} catch {{
        showToast('Copy failed — please select and copy manually.', true);
      }}
    }}
    function saveLanToken() {{
      const val = document.getElementById('lan-token-input').value.trim();
      setStoredToken(val);
      refreshState();
    }}
    function renderState(data) {{
      currentState = data;
      const isLan = data.mode === 'intranet';
      const pill = document.getElementById('exposure-pill');
      pill.className = 'pill ' + (isLan ? 'intranet' : 'local');
      document.getElementById('exposure-label').textContent = isLan ? 'INTRANET (LAN)' : 'LOCAL ONLY';
      document.getElementById('mode-desc').innerHTML = isLan
        ? 'Serving on your <strong>private LAN (Intranet)</strong> with Bearer authentication enforced for non-loopback clients.'
        : 'Defaulting to strict <strong>Local Only</strong> mode. Only this computer can connect.';
      const btn = document.getElementById('toggle-mode-btn');
      btn.textContent = isLan ? 'Switch to Local Only' : 'Enable Intranet Access';
      btn.className = isLan ? 'cyan' : 'primary';

      document.getElementById('auth-req').textContent = data.require_auth ? 'Required' : 'Optional';
      document.getElementById('token-preview').textContent = data.token_preview || 'Not generated';

      const lanSec = document.getElementById('lan-section');
      const ul = document.getElementById('lan-urls');
      ul.innerHTML = '';
      if (isLan && Array.isArray(data.lan_urls) && data.lan_urls.length) {{
        lanSec.style.display = 'block';
        data.lan_urls.forEach((u) => {{
          const li = document.createElement('li');
          li.className = 'url-item';
          const a = document.createElement('a');
          a.href = u; a.target = '_blank'; a.rel = 'noopener'; a.className = 'mono'; a.textContent = u;
          const b = document.createElement('button');
          b.type = 'button'; b.className = 'sm'; b.textContent = 'Copy';
          b.onclick = () => copyText(u);
          li.appendChild(a); li.appendChild(b); ul.appendChild(li);
        }});
        document.getElementById('curl-snippet').textContent =
          'curl -H "Authorization: Bearer <YOUR_TOKEN>" ' + data.lan_urls[0] + 'api/v1/hosting';
      }} else {{
        lanSec.style.display = isLan ? 'block' : 'none';
        if (isLan) {{
          const li = document.createElement('li');
          li.className = 'muted';
          li.textContent = 'No RFC 1918 LAN IPv4 address detected on this host.';
          ul.appendChild(li);
        }}
        document.getElementById('curl-snippet').textContent =
          'curl -H "Authorization: Bearer <YOUR_TOKEN>" https://{host_esc}/api/v1/hosting';
      }}

      const s = data.summary || {{}};
      document.getElementById('sum-ready').textContent = s.ready ? 'Ready' : 'Setup Needed';
      const vram = s.gpu_vram_mib ? ' (' + Math.round(s.gpu_vram_mib / 1024) + ' GiB)' : '';
      document.getElementById('sum-gpu').textContent = (s.gpu_name || 'CPU only') + vram;
      document.getElementById('sum-nemo').textContent = s.nemo_speech_installed ? 'Installed' : 'Missing';
      document.getElementById('sum-models').textContent = String(s.models_installed ?? 0);
      document.getElementById('sum-hf').textContent = s.hf_token_configured
        ? ('Configured (' + (s.hf_accounts_count ?? 0) + ' saved)')
        : 'Not configured';
      document.getElementById('sum-jobs').textContent = String(s.saved_jobs ?? 0);
    }}
    async function refreshState() {{
      setLoading(true, 'Syncing Sanctuary status…');
      try {{
        const resp = await fetch('/api/v1/hosting', {{ headers: authHeaders() }});
        if (resp.status === 401) {{
          document.getElementById('auth-gate').style.display = 'block';
          showToast('Bearer token required for LAN access.', true);
          return;
        }}
        const data = await resp.json();
        document.getElementById('auth-gate').style.display = 'none';
        renderState(data);
      }} catch (err) {{
        showToast('Could not reach hosting API: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    async function toggleMode() {{
      if (!currentState) return;
      const targetAction = currentState.mode === 'intranet' ? 'disable_intranet' : 'enable_intranet';
      setLoading(true, targetAction === 'enable_intranet' ? 'Enabling Intranet (LAN) access…' : 'Switching to Local Only…');
      try {{
        const resp = await fetch('/api/v1/hosting', {{
          method: 'POST',
          headers: authHeaders({{ 'Content-Type': 'application/json' }}),
          body: JSON.stringify({{ action: targetAction, require_auth: true }})
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          showToast(data.error || 'Mode change failed.', true);
          return;
        }}
        renderState(data);
        showToast(targetAction === 'enable_intranet'
          ? 'Intranet (LAN) access enabled with Bearer auth.'
          : 'Switched back to strict Local Only mode.', false);
      }} catch (err) {{
        showToast('Mode switch failed: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    async function revealToken() {{
      setLoading(true, 'Requesting local loopback token reveal…');
      try {{
        const resp = await fetch('/api/v1/hosting', {{
          method: 'POST',
          headers: authHeaders({{ 'Content-Type': 'application/json' }}),
          body: JSON.stringify({{ action: 'reveal_token' }})
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          showToast(data.error || 'Reveal denied.', true);
          return;
        }}
        if (!data.bearer_token) {{
          showToast('No token generated yet — enable Intranet Access or rotate token first.', false);
          return;
        }}
        document.getElementById('revealed-token').textContent = data.bearer_token;
        document.getElementById('revealed-box').style.display = 'flex';
        showToast('Token revealed locally (never exposed to remote LAN clients).', false);
      }} catch (err) {{
        showToast('Reveal failed: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    async function rotateToken() {{
      setLoading(true, 'Rotating Bearer token…');
      try {{
        const resp = await fetch('/api/v1/hosting', {{
          method: 'POST',
          headers: authHeaders({{ 'Content-Type': 'application/json' }}),
          body: JSON.stringify({{ action: 'rotate_token' }})
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          showToast(data.error || 'Rotate failed.', true);
          return;
        }}
        document.getElementById('revealed-box').style.display = 'none';
        renderState(data);
        showToast('Bearer token rotated. Click Reveal Token locally to view the new token.', false);
      }} catch (err) {{
        showToast('Rotate failed: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    function showAcctToast(msg, isErr) {{
      const el = document.getElementById('acct-toast');
      if (!el) return;
      el.textContent = msg || '';
      el.className = 'toast' + (isErr ? ' err' : '');
    }}
    function openAddAccountModal() {{
      document.getElementById('acct-alias').value = '';
      document.getElementById('acct-username').value = '';
      document.getElementById('acct-labels').value = '';
      document.getElementById('acct-token').value = '';
      document.getElementById('acct-default').checked = true;
      document.getElementById('add-account-modal').classList.add('open');
      setTimeout(() => document.getElementById('acct-alias').focus(), 40);
    }}
    function closeAddAccountModal() {{
      document.getElementById('add-account-modal').classList.remove('open');
    }}
    function renderAccounts(data) {{
      const titleEl = document.getElementById('acct-active-title');
      const subEl = document.getElementById('acct-active-sub');
      const chipEl = document.getElementById('acct-active-chip');
      const listEl = document.getElementById('acct-list');
      if (!titleEl || !listEl) return;

      const oauth = data.shared_oauth || {{}};
      if (data.hf_token_configured) {{
        const src = data.active_source || 'configured';
        const preview = data.active_token_preview ? (' · ' + data.active_token_preview) : '';
        titleEl.textContent = 'Active Hugging Face Access Ready' + preview;
        subEl.textContent = 'Resolved from ' + src + (oauth.connected ? (' · Shared Roshi OAuth: @' + (oauth.username || 'signed-in')) : '');
        chipEl.className = 'chip green';
        chipEl.textContent = 'CONNECTED';
      }} else {{
        titleEl.textContent = 'No Hugging Face credentials configured yet';
        subEl.textContent = 'Click "Sign in with Hugging Face" (PKCE OAuth) or "+ Add Account" to unlock gated PyAnnote / NeMo checkpoints.';
        chipEl.className = 'chip';
        chipEl.textContent = 'OPTIONAL';
      }}

      listEl.innerHTML = '';
      const accts = Array.isArray(data.accounts) ? data.accounts : [];
      if (!accts.length) {{
        const empty = document.createElement('div');
        empty.className = 'muted';
        empty.style.padding = '6px 2px';
        empty.textContent = oauth.connected
          ? 'Using shared Roshi PKCE OAuth session (@' + (oauth.username || 'user') + '). Add named token profiles above if you need separate work/personal HF accounts.'
          : 'No named token profiles saved yet.';
        listEl.appendChild(empty);
        return;
      }}

      accts.forEach((a) => {{
        const row = document.createElement('div');
        row.className = 'acct-row' + (a.is_default ? ' is-default' : '');

        const meta = document.createElement('div');
        meta.className = 'acct-meta';

        const top = document.createElement('div');
        top.className = 'acct-title';
        const nameSpan = document.createElement('span');
        nameSpan.textContent = a.alias || 'default';
        top.appendChild(nameSpan);
        if (a.username) {{
          const uSpan = document.createElement('span');
          uSpan.className = 'muted mono';
          uSpan.textContent = '@' + a.username;
          top.appendChild(uSpan);
        }}
        if (a.is_default) {{
          const defChip = document.createElement('span');
          defChip.className = 'chip gold';
          defChip.textContent = 'DEFAULT';
          top.appendChild(defChip);
        }}
        (a.labels || []).forEach((lbl) => {{
          const lc = document.createElement('span');
          lc.className = 'chip';
          lc.textContent = lbl;
          top.appendChild(lc);
        }});
        meta.appendChild(top);

        const detail = document.createElement('div');
        detail.className = 'muted mono';
        detail.style.fontSize = '0.78rem';
        detail.textContent = 'Token: ' + (a.token_preview || 'configured') + (a.added_at ? (' · added ' + a.added_at) : '');
        meta.appendChild(detail);

        const actions = document.createElement('div');
        actions.className = 'row';
        actions.style.gap = '6px';
        if (!a.is_default) {{
          const bDef = document.createElement('button');
          bDef.type = 'button'; bDef.className = 'sm cyan'; bDef.textContent = 'Set Default';
          bDef.onclick = () => runAccountAction('set_default', a.alias);
          actions.appendChild(bDef);
        }}
        const bLbl = document.createElement('button');
        bLbl.type = 'button'; bLbl.className = 'sm'; bLbl.textContent = '+ Label';
        bLbl.onclick = () => {{
          const lbl = prompt('Add lookup label for ' + a.alias + ' (e.g. personal, work, court):');
          if (lbl && lbl.trim()) runAccountAction('add_label', a.alias, lbl.trim());
        }};
        actions.appendChild(bLbl);

        const bRem = document.createElement('button');
        bRem.type = 'button'; bRem.className = 'sm'; bRem.textContent = 'Remove';
        bRem.onclick = () => {{
          if (confirm('Remove saved Hugging Face profile "' + a.alias + '"? Local transcripts and cached models are untouched.')) {{
            runAccountAction('remove', a.alias);
          }}
        }};
        actions.appendChild(bRem);

        row.appendChild(meta);
        row.appendChild(actions);
        listEl.appendChild(row);
      }});
    }}
    async function refreshAccounts() {{
      try {{
        const resp = await fetch('/api/v1/accounts', {{ headers: authHeaders() }});
        if (!resp.ok) return;
        const data = await resp.json();
        renderAccounts(data);
      }} catch {{}}
    }}
    async function launchHfOAuth() {{
      setLoading(true, 'Opening Roshi Hugging Face PKCE OAuth window…');
      try {{
        const resp = await fetch('/api/v1/accounts/oauth', {{
          method: 'POST',
          headers: authHeaders({{ 'Content-Type': 'application/json' }}),
          body: JSON.stringify({{}})
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          showAcctToast(data.error || 'Could not launch Hugging Face OAuth window.', true);
          return;
        }}
        if (data.launched) {{
          showAcctToast('Opened Roshi Hugging Face OAuth setup window. Refreshing after sign-in…', false);
        }} else {{
          window.open(data.setup_url || 'https://roshi.env.local/setup/hf', '_blank', 'noopener');
          showAcctToast('Opened ' + (data.setup_url || 'https://roshi.env.local/setup/hf') + ' in browser.', false);
        }}
      }} catch (err) {{
        showAcctToast('OAuth launch failed: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    async function submitAddAccount() {{
      const alias = document.getElementById('acct-alias').value.trim();
      const username = document.getElementById('acct-username').value.trim();
      const labelsRaw = document.getElementById('acct-labels').value.trim();
      const token = document.getElementById('acct-token').value.trim();
      const makeDefault = document.getElementById('acct-default').checked;
      if (!alias || !token) {{
        showAcctToast('Both Account Alias and Hugging Face Token are required.', true);
        return;
      }}
      const labels = labelsRaw ? labelsRaw.split(',').map(s => s.trim()).filter(Boolean) : [];
      setLoading(true, 'Saving Hugging Face account locally…');
      try {{
        const resp = await fetch('/api/v1/accounts/add', {{
          method: 'POST',
          headers: authHeaders({{ 'Content-Type': 'application/json' }}),
          body: JSON.stringify({{ alias, username, labels, token, make_default: makeDefault }})
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          showAcctToast(data.error || 'Failed to save account.', true);
          return;
        }}
        closeAddAccountModal();
        if (data.accounts_status) renderAccounts(data.accounts_status);
        showAcctToast('Saved Hugging Face account "' + alias + '" safely on disk.', false);
        refreshState();
      }} catch (err) {{
        showAcctToast('Save failed: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    async function runAccountAction(action, account, label) {{
      setLoading(true, 'Updating Hugging Face accounts…');
      try {{
        const payload = {{ action, account }};
        if (label) payload.label = label;
        const resp = await fetch('/api/v1/accounts/action', {{
          method: 'POST',
          headers: authHeaders({{ 'Content-Type': 'application/json' }}),
          body: JSON.stringify(payload)
        }});
        const data = await resp.json();
        if (!resp.ok) {{
          showAcctToast(data.error || 'Account update failed.', true);
          return;
        }}
        if (data.accounts_status) renderAccounts(data.accounts_status);
        showAcctToast('Updated account "' + account + '".', false);
        refreshState();
      }} catch (err) {{
        showAcctToast('Account action failed: ' + err, true);
      }} finally {{
        setLoading(false);
      }}
    }}
    refreshState();
    refreshAccounts();
  </script>
""" + _render_install_widget() + """
</body>
</html>
"""


class _SanctuaryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"


class HostingManager:
    """Manages persistent hosting config, live HTTP status dashboard, and Server Manager sync."""

    def __init__(
        self,
        *,
        state_dir: Path | str | None = None,
        status_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._state_dir = state_dir
        self._status_provider = status_provider or default_transcription_summary
        self._lock = threading.RLock()
        self._server: _SanctuaryHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_host: str | None = None
        self._bound_port: int | None = None
        self._rebind_done = threading.Event()
        self._rebind_done.set()

    def wait_for_rebind(self, timeout: float = 3.0) -> bool:
        """Wait until any in-flight background bind-host switch completes."""
        return self._rebind_done.wait(timeout=timeout)

    @property
    def state_dir(self) -> Path:
        return get_state_dir(self._state_dir)

    def load_config(self) -> dict[str, Any]:
        return load_hosting_config(self.state_dir)

    def save_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return save_hosting_config(cfg, self.state_dir)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._server is not None and self._thread is not None and self._thread.is_alive()

    @property
    def bound_port(self) -> int | None:
        with self._lock:
            return self._bound_port

    @property
    def bound_host(self) -> str | None:
        with self._lock:
            return self._bound_host

    def _safe_summary(self) -> dict[str, Any]:
        try:
            res = self._status_provider()
            return res if isinstance(res, dict) else {}
        except Exception:
            return {}

    def accounts_payload(self) -> dict[str, Any]:
        """Return safe Hugging Face account inventory & shared PKCE OAuth status (never raw tokens)."""
        store = AccountStore(state_dir=self.state_dir)
        status = store.get_status()
        shared_oauth: dict[str, Any] = {
            "connected": False,
            "username": None,
            "token_preview": None,
            "setup_url": ENV_SETUP_HF_URL,
        }
        env_hf_path = Path.home() / ".roshi-environment-mcp" / "hf_auth.json"
        if env_hf_path.is_file():
            try:
                rec = json.loads(env_hf_path.read_text(encoding="utf-8"))
                if isinstance(rec, dict):
                    exp = rec.get("expires_at")
                    expired = bool(exp and time.time() >= float(exp))
                    tok = str(rec.get("access_token") or "").strip()
                    if tok and not expired:
                        user = rec.get("user") if isinstance(rec.get("user"), dict) else {}
                        shared_oauth["connected"] = True
                        shared_oauth["username"] = user.get("preferred_username") or user.get("name") or "oauth"
                        shared_oauth["token_preview"] = _mask_hf_secret(tok)
            except Exception:
                pass
        status["status"] = "ok"
        status["shared_oauth"] = shared_oauth
        status["setup_url"] = ENV_SETUP_HF_URL
        return status

    def trigger_hf_oauth_window(self) -> dict[str, Any]:
        """Ask Roshi's Environment daemon to pop open the native Hugging Face PKCE OAuth window."""
        launched = False
        detail = ""
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(
                f"http://127.0.0.1:{ENV_LOCAL_DAEMON_PORT}/api/v1/hf/open-setup",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=1.5) as resp:
                if 200 <= resp.status < 300:
                    launched = True
                    detail = "Launched native Roshi Hugging Face OAuth setup window."
        except Exception:
            launched = False
            detail = "Roshi Environment daemon is not running; open the canonical setup URL directly."
        return {
            "status": "ok",
            "launched": launched,
            "setup_url": ENV_SETUP_HF_URL,
            "message": detail,
        }

    def health_payload(self) -> dict[str, Any]:
        cfg = self.load_config()
        return {
            "status": "ok",
            "service": SERVICE_ID,
            "name": SERVICE_NAME,
            "mode": cfg["mode"],
            "running": self.is_running,
            "dashboard_url": CANONICAL_URL,
        }

    def hosting_status(self, *, include_summary: bool = True) -> dict[str, Any]:
        cfg = self.load_config()
        mode = cfg["mode"]
        active_port = self._bound_port if self.is_running and self._bound_port else cfg["port"]
        active_host = self._bound_host if self.is_running and self._bound_host else bind_host_for_mode(mode)
        lan_ips = detect_lan_ipv4_addresses()
        lan_urls = [f"http://{ip}:{active_port}/" for ip in lan_ips] if mode == "intranet" else []
        mcp_http_port = cfg["mcp_http_port"]
        mcp_http_urls = [f"http://{ip}:{mcp_http_port}/mcp" for ip in lan_ips] if mode == "intranet" else []
        token_configured = bool(cfg.get("bearer_token"))
        token_preview = mask_bearer_token(cfg.get("bearer_token"))

        payload: dict[str, Any] = {
            "status": "ok",
            "service": SERVICE_ID,
            "name": SERVICE_NAME,
            "version": __version__,
            "mode": mode,
            "expected_exposure": mode,
            "running": self.is_running,
            "bind_host": active_host,
            "port": active_port,
            "mcp_http_port": mcp_http_port,
            "local_hostname": LOCAL_HOSTNAME,
            "dashboard_url": CANONICAL_URL,
            "canonical_url": CANONICAL_URL,
            "health_url": f"https://{LOCAL_HOSTNAME}/api/v1/health",
            "hosting_api_url": f"https://{LOCAL_HOSTNAME}/api/v1/hosting",
            "lan_ips": lan_ips,
            "lan_urls": lan_urls,
            "mcp_http_urls": mcp_http_urls,
            "require_auth": bool(cfg["require_auth"]),
            "token_configured": token_configured,
            "token_preview": token_preview,
            "auth": {
                "require_auth": bool(cfg["require_auth"]),
                "token_configured": token_configured,
                "token_preview": token_preview,
            },
            "server_manager_url": SERVER_MANAGER_URL.rstrip("/") + "/",
            "config_path": str(hosting_config_path(self.state_dir)),
            "updated_at": cfg.get("updated_at", ""),
        }
        if include_summary:
            payload["summary"] = self._safe_summary()
        return payload

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        mgr = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover - keep stdio clean
                return

            def _send_bytes(self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, payload: dict[str, Any], status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", raw, extra_headers=extra_headers)

            def _drain_request_body(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if 0 < length <= 262_144:
                        self.rfile.read(length)
                except Exception:
                    pass

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return {}
                if length > 262_144:
                    raise ValueError("Request body too large.")
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object.")
                return data

            def _check_access(self) -> tuple[bool, bool]:
                """Return (allowed, is_loopback); writes 401/403 response if disallowed."""
                cfg = mgr.load_config()
                loopback = is_loopback_request(self.client_address[0], self.headers)
                if loopback:
                    return True, True
                if cfg["mode"] != "intranet":
                    self._send_json(
                        {"status": "error", "error": "Service is in local_only mode; non-loopback requests are forbidden."},
                        status=403,
                    )
                    return False, False
                if cfg.get("require_auth", True):
                    provided = extract_bearer_token(self.headers)
                    if not verify_bearer_token(provided, cfg.get("bearer_token", "")):
                        self._send_json(
                            {"status": "error", "error": "Bearer authentication required for Intranet (LAN) access."},
                            status=401,
                            extra_headers={"WWW-Authenticate": 'Bearer realm="Roshi Transcription MCP"'},
                        )
                        return False, False
                return True, False

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path

                if path == "/api/v1/health":
                    self._send_json(mgr.health_payload(), status=200)
                    return

                if path in ("/", "/index.html"):
                    cfg = mgr.load_config()
                    loopback = is_loopback_request(self.client_address[0], self.headers)
                    if not loopback and cfg["mode"] != "intranet":
                        self._send_json(
                            {"status": "error", "error": "Service is in local_only mode."},
                            status=403,
                        )
                        return
                    html_bytes = render_dashboard_html().encode("utf-8")
                    self._send_bytes(200, "text/html; charset=utf-8", html_bytes)
                    return

                if path == "/manifest.webmanifest":
                    cfg = mgr.load_config()
                    loopback = is_loopback_request(self.client_address[0], self.headers)
                    if not loopback and cfg["mode"] != "intranet":
                        self._send_json(
                            {"status": "error", "error": "Service is in local_only mode."},
                            status=403,
                        )
                        return
                    from .desktop_app import build_manifest_json

                    manifest_bytes = json.dumps(build_manifest_json(), indent=2, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/manifest+json; charset=utf-8", manifest_bytes)
                    return

                if path == "/sw.js":
                    cfg = mgr.load_config()
                    loopback = is_loopback_request(self.client_address[0], self.headers)
                    if not loopback and cfg["mode"] != "intranet":
                        self._send_json(
                            {"status": "error", "error": "Service is in local_only mode."},
                            status=403,
                        )
                        return
                    from .desktop_app import SERVICE_WORKER_JS

                    self._send_bytes(
                        200,
                        "application/javascript; charset=utf-8",
                        SERVICE_WORKER_JS.encode("utf-8"),
                        extra_headers={"Service-Worker-Allowed": "/"},
                    )
                    return

                if path == "/api/v1/app/status":
                    allowed, _ = self._check_access()
                    if not allowed:
                        return
                    from .desktop_app import find_installed_pwa_or_app, get_desktop_session_info

                    info = find_installed_pwa_or_app(state_dir=mgr.state_dir)
                    info["status"] = "ok"
                    info["desktop_session"] = get_desktop_session_info()
                    self._send_json(info, status=200)
                    return

                if path.startswith("/assets/"):
                    fname = path[len("/assets/"):]
                    if "/" in fname or "\\" in fname or fname not in ALLOWED_ASSETS:
                        self._send_json({"status": "error", "error": "Asset not found."}, status=404)
                        return
                    asset_path = ASSETS_DIR / fname
                    if not asset_path.is_file():
                        self._send_json({"status": "error", "error": "Asset not found."}, status=404)
                        return
                    ctype, _ = mimetypes.guess_type(str(asset_path))
                    self._send_bytes(200, ctype or "application/octet-stream", asset_path.read_bytes())
                    return

                if path == "/api/v1/hosting":
                    allowed, _ = self._check_access()
                    if not allowed:
                        return
                    self._send_json(mgr.hosting_status(), status=200)
                    return

                if path == "/api/v1/accounts":
                    allowed, _ = self._check_access()
                    if not allowed:
                        return
                    self._send_json(mgr.accounts_payload(), status=200)
                    return

                self._send_json({"status": "error", "error": "Not found."}, status=404)

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path

                if path in ("/api/v1/app/install", "/api/v1/app/dismiss-install", "/api/v1/app/open"):
                    if not is_loopback_request(self.client_address[0], self.headers):
                        self._drain_request_body()
                        self._send_json(
                            {"status": "error", "error": f"{path} is strictly restricted to loopback requests."},
                            status=403,
                        )
                        return
                    try:
                        body = self._read_json()
                    except Exception as exc:
                        self._send_json({"status": "error", "error": f"Invalid JSON payload: {exc}"}, status=400)
                        return
                    from . import desktop_app as dapp

                    cfg = mgr.load_config()
                    active_port = mgr.bound_port or cfg["port"]

                    if path == "/api/v1/app/dismiss-install":
                        self._send_json(dapp.dismiss_app_install(state_dir=mgr.state_dir), status=200)
                        return

                    if path == "/api/v1/app/install":
                        create_desk = bool(body.get("create_desktop_shortcut", True))
                        res = dapp.install_local_desktop_app(
                            port=active_port,
                            logo_path=ASSETS_DIR / "logo.png",
                            state_dir=mgr.state_dir,
                            create_desktop_shortcut=create_desk,
                        )
                        self._send_json(res, status=200 if res.get("status") == "ok" else 400)
                        return

                    if path == "/api/v1/app/open":
                        res = dapp.open_dashboard_window(
                            port=active_port,
                            state_dir=mgr.state_dir,
                            start_server_fn=lambda: mgr.hosting_status(),
                            allow_delegate=False,
                        )
                        self._send_json(res, status=200)
                        return

                if path in ("/api/v1/accounts/oauth", "/api/v1/accounts/add", "/api/v1/accounts/action"):
                    if not is_loopback_request(self.client_address[0], self.headers):
                        self._drain_request_body()
                        self._send_json(
                            {"status": "error", "error": f"{path} is strictly restricted to loopback requests."},
                            status=403,
                        )
                        return
                    try:
                        body = self._read_json()
                    except Exception as exc:
                        self._send_json({"status": "error", "error": f"Invalid JSON payload: {exc}"}, status=400)
                        return

                    if path == "/api/v1/accounts/oauth":
                        self._send_json(mgr.trigger_hf_oauth_window(), status=200)
                        return

                    store = AccountStore(state_dir=mgr.state_dir)
                    if path == "/api/v1/accounts/add":
                        alias = str(body.get("alias") or "").strip()
                        token = str(body.get("token") or "").strip() or None
                        username = str(body.get("username") or "").strip()
                        raw_labels = body.get("labels")
                        labels = raw_labels if isinstance(raw_labels, list) else None
                        make_default = bool(body.get("make_default", False))
                        try:
                            saved = store.upsert_account(
                                alias,
                                token,
                                username=username,
                                labels=labels,
                                make_default=make_default,
                            )
                        except ValueError as exc:
                            self._send_json({"status": "error", "error": str(exc)}, status=400)
                            return
                        self._send_json(
                            {
                                "status": "ok",
                                "account": saved,
                                "accounts_status": mgr.accounts_payload(),
                            },
                            status=200,
                        )
                        return

                    if path == "/api/v1/accounts/action":
                        act = str(body.get("action") or "").strip().lower()
                        acct = str(body.get("account") or "").strip()
                        lbl = str(body.get("label") or "").strip()
                        try:
                            if act == "set_default":
                                result = store.set_default_account(acct)
                            elif act == "add_label":
                                result = store.add_label(acct, lbl)
                            elif act == "remove_label":
                                result = store.remove_label(acct, lbl)
                            elif act == "remove":
                                result = store.remove_account(acct)
                            else:
                                self._send_json(
                                    {
                                        "status": "error",
                                        "error": f"Unknown account action {act!r}. Expected set_default, add_label, remove_label, or remove.",
                                    },
                                    status=400,
                                )
                                return
                        except AccountNotFoundError as exc:
                            self._send_json({"status": "error", "error": str(exc)}, status=404)
                            return
                        except ValueError as exc:
                            self._send_json({"status": "error", "error": str(exc)}, status=400)
                            return
                        self._send_json(
                            {
                                "status": "ok",
                                "result": result,
                                "accounts_status": mgr.accounts_payload(),
                            },
                            status=200,
                        )
                        return

                if path != "/api/v1/hosting":
                    self._send_json({"status": "error", "error": "Not found."}, status=404)
                    return

                allowed, loopback = self._check_access()
                if not allowed:
                    return

                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json({"status": "error", "error": f"Invalid JSON payload: {exc}"}, status=400)
                    return

                action = str(body.get("action") or "").strip().lower()
                mode_arg = str(body.get("mode") or body.get("expected_exposure") or "").strip().lower()
                if not action and mode_arg:
                    if mode_arg == "intranet":
                        action = "enable_intranet"
                    elif mode_arg == "local_only":
                        action = "disable_intranet"
                    else:
                        self._send_json(
                            {"status": "error", "error": f"Unsupported mode: {mode_arg!r}"},
                            status=400,
                        )
                        return
                if not action:
                    action = "status"

                if action == "reveal_token":
                    if not loopback:
                        self._send_json(
                            {"status": "error", "error": "reveal_token is strictly restricted to loopback requests."},
                            status=403,
                        )
                        return
                    cfg = mgr.load_config()
                    raw_tok = cfg.get("bearer_token", "")
                    self._send_json(
                        {
                            "status": "ok",
                            "bearer_token": raw_tok,
                            "token_configured": bool(raw_tok),
                            "token_preview": mask_bearer_token(raw_tok),
                        },
                        status=200,
                    )
                    return

                if action == "stop":
                    if not loopback:
                        self._send_json(
                            {"status": "error", "error": "stop is strictly restricted to loopback requests."},
                            status=403,
                        )
                        return
                    self._send_json({"status": "ok", "stopping": True, "service": SERVICE_ID}, status=200)
                    threading.Thread(target=mgr._deferred_stop, daemon=True, name="roshi-transcription-stop").start()
                    return

                if action == "status":
                    self._send_json(mgr.hosting_status(), status=200)
                    return

                if action == "enable_intranet":
                    req_auth = bool(body.get("require_auth", True))
                    res, need_rebind = mgr._apply_mode_change("intranet", require_auth=req_auth, rebind_now=False)
                    if need_rebind:
                        mgr._rebind_done.clear()
                    self._send_json(res, status=200)
                    if need_rebind:
                        threading.Thread(target=mgr._deferred_rebind, daemon=True, name="roshi-transcription-rebind").start()
                    return

                if action == "disable_intranet":
                    res, need_rebind = mgr._apply_mode_change("local_only", require_auth=True, rebind_now=False)
                    if need_rebind:
                        mgr._rebind_done.clear()
                    self._send_json(res, status=200)
                    if need_rebind:
                        threading.Thread(target=mgr._deferred_rebind, daemon=True, name="roshi-transcription-rebind").start()
                    return

                if action == "rotate_token":
                    res = mgr.rotate_token()
                    self._send_json(res, status=200)
                    return

                self._send_json(
                    {
                        "status": "error",
                        "error": (
                            f"Unknown action {action!r}. Expected one of: status, enable_intranet, "
                            "disable_intranet, rotate_token, reveal_token, stop."
                        ),
                    },
                    status=400,
                )

        return _Handler

    def _deferred_stop(self) -> None:
        time.sleep(0.08)
        self.stop_server()

    def _deferred_rebind(self) -> None:
        try:
            time.sleep(0.03)
            with self._lock:
                if not self.is_running:
                    return
                cfg = self.load_config()
                target_port = self._bound_port or cfg["port"]
                self.stop_server()
                try:
                    self.start_server(port=target_port, background=True, sync_sm=True)
                except OSError:
                    pass
        finally:
            self._rebind_done.set()

    def _apply_mode_change(
        self,
        new_mode: str,
        *,
        require_auth: bool = True,
        rebind_now: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        with self._lock:
            cfg = self.load_config()
            cfg["mode"] = new_mode
            if new_mode == "intranet":
                cfg["require_auth"] = bool(require_auth)
                if not cfg.get("bearer_token"):
                    cfg["bearer_token"] = generate_bearer_token()
            cfg = self.save_config(cfg)

            desired_host = bind_host_for_mode(new_mode)
            need_rebind = bool(self.is_running and self._bound_host != desired_host)
            if need_rebind and rebind_now:
                target_port = self._bound_port or cfg["port"]
                self.stop_server()
                self.start_server(port=target_port, background=True, sync_sm=False)
                need_rebind = False

            sync_server_manager(cfg, port_override=self._bound_port or cfg["port"], async_call=True)
            status = self.hosting_status()
            status["bind_host"] = desired_host
            return status, need_rebind

    def enable_intranet(self, *, require_auth: bool = True) -> dict[str, Any]:
        status, _ = self._apply_mode_change("intranet", require_auth=require_auth, rebind_now=True)
        return status

    def disable_intranet(self) -> dict[str, Any]:
        status, _ = self._apply_mode_change("local_only", require_auth=True, rebind_now=True)
        return status

    def rotate_token(self) -> dict[str, Any]:
        with self._lock:
            cfg = self.load_config()
            cfg["bearer_token"] = generate_bearer_token()
            self.save_config(cfg)
            return self.hosting_status()

    def start_server(
        self,
        *,
        port: int | None = None,
        background: bool = True,
        sync_sm: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            cfg = self.load_config()
            bind_host = bind_host_for_mode(cfg["mode"])
            target_port = int(cfg["port"] if port is None else port)

            if self.is_running:
                if self._bound_host == bind_host and (port is None or self._bound_port == target_port):
                    if sync_sm:
                        sync_server_manager(cfg, port_override=self._bound_port, async_call=True)
                    return self.hosting_status()
                self.stop_server()

            if port is not None and port > 0 and cfg["port"] != target_port:
                cfg["port"] = target_port
                cfg = self.save_config(cfg)

            handler_cls = self._build_handler()
            from .lan_share import wrap_handler_with_lan_share

            def _lan_state(_h: Any) -> dict[str, Any]:
                c = self.load_config()
                mode_v = c.get("mode") if isinstance(c, dict) else getattr(c, "mode", "local_only")
                req_v = c.get("require_auth", True) if isinstance(c, dict) else getattr(c, "require_auth", True)
                tok_v = c.get("bearer_token", "") if isinstance(c, dict) else getattr(c, "bearer_token", "")
                port_v = self._bound_port or (c.get("port") if isinstance(c, dict) else getattr(c, "port", target_port))
                return {
                    "intranet_enabled": str(mode_v or "local_only") == "intranet" or bind_host in ("0.0.0.0", "::"),
                    "require_auth": bool(req_v),
                    "bearer_token": str(tok_v or "").strip(),
                    "port": int(port_v or target_port),
                }

            handler_cls = wrap_handler_with_lan_share(
                handler_cls,
                service_name=SERVICE_NAME,
                local_hostname=LOCAL_HOSTNAME,
                get_state_fn=_lan_state,
            )
            from .lan_share import bind_http_server_with_fallback

            httpd, _actual_p, _fell_back = bind_http_server_with_fallback(
                _SanctuaryHTTPServer, bind_host, target_port, handler_cls
            )
            actual_port = int(httpd.server_address[1])
            self._server = httpd
            self._bound_host = bind_host
            self._bound_port = actual_port

            if sync_sm:
                sync_server_manager(cfg, port_override=actual_port, async_call=True)

            if background:
                t = threading.Thread(
                    target=httpd.serve_forever,
                    kwargs={"poll_interval": 0.25},
                    daemon=True,
                    name=f"{SERVICE_ID}-hosting",
                )
                self._thread = t
                t.start()
                return self.hosting_status()

        # Foreground blocking mode
        try:
            self._write_pid_file(actual_port)
            httpd.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_server()
            self._clear_pid_file()
        return self.hosting_status()

    def stop_server(self) -> dict[str, Any]:
        with self._lock:
            srv = self._server
            th = self._thread
            self._server = None
            self._thread = None
            self._bound_host = None
            self._bound_port = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if th is not None and th is not threading.current_thread():
            try:
                th.join(timeout=2.0)
            except Exception:
                pass
        return self.hosting_status()

    def _write_pid_file(self, port: int) -> None:
        try:
            _atomic_write_json(
                hosting_pid_path(self.state_dir),
                {"pid": os.getpid(), "port": port, "service": SERVICE_ID, "started_at": _utc_now_iso()},
            )
        except Exception:
            pass

    def _clear_pid_file(self) -> None:
        try:
            hosting_pid_path(self.state_dir).unlink(missing_ok=True)
        except OSError:
            pass

    def manage(self, action: str = "status", *, require_auth: bool = True, port: int | None = None) -> dict[str, Any]:
        act = str(action or "status").strip().lower()
        if act == "status":
            return self.hosting_status()
        if act == "enable_intranet":
            return self.enable_intranet(require_auth=require_auth)
        if act == "disable_intranet":
            return self.disable_intranet()
        if act == "start":
            return self.start_server(port=port, background=True, sync_sm=True)
        if act == "stop":
            return self.stop_server()
        if act == "rotate_token":
            return self.rotate_token()
        raise ValueError(
            "action must be one of: 'status', 'enable_intranet', 'disable_intranet', 'start', 'stop', 'rotate_token'."
        )


_DEFAULT_MANAGER = HostingManager()


def get_default_manager() -> HostingManager:
    return _DEFAULT_MANAGER


def hosting_status() -> dict[str, Any]:
    return _DEFAULT_MANAGER.hosting_status()


def start_hosting_server(*, port: int | None = None, background: bool = True) -> dict[str, Any]:
    return _DEFAULT_MANAGER.start_server(port=port, background=background)


def stop_hosting_server() -> dict[str, Any]:
    return _DEFAULT_MANAGER.stop_server()


def enable_intranet(*, require_auth: bool = True) -> dict[str, Any]:
    return _DEFAULT_MANAGER.enable_intranet(require_auth=require_auth)


def disable_intranet() -> dict[str, Any]:
    return _DEFAULT_MANAGER.disable_intranet()


def rotate_token() -> dict[str, Any]:
    return _DEFAULT_MANAGER.rotate_token()


def manage_hosting_action(
    action: str = "status",
    *,
    require_auth: bool = True,
    port: int | None = None,
) -> dict[str, Any]:
    return _DEFAULT_MANAGER.manage(action=action, require_auth=require_auth, port=port)


def start_detached_hosting_process(
    *,
    port: int | None = None,
    state_dir: Path | str | None = None,
    wait_seconds: float = 3.0,
) -> dict[str, Any]:
    """Launch the Sanctuary Status & Hosting Dashboard as a detached background process (for CLI `hosting start`)."""
    sdir = get_state_dir(state_dir)
    cfg = load_hosting_config(sdir)
    target_port = int(cfg["port"] if port is None else port)
    if port is not None and port > 0 and cfg["port"] != target_port:
        cfg["port"] = target_port
        save_hosting_config(cfg, sdir)

    live = _probe_loopback_hosting(target_port)
    if live is not None:
        return live

    _launch_py = sys.executable
    _brand_env: dict[str, str] = {}
    try:
        from .process_identity import ensure_branded_launcher as _ebl
        _vd = Path(sys.executable).resolve().parent.parent
        if not (_vd / "pyvenv.cfg").exists():
            _cand = Path.home() / ".cache" / "roshi-transcription-mcp" / "venv"
            if (_cand / "pyvenv.cfg").exists():
                _vd = _cand
        _logo = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
        _bexe, _benv = _ebl(plugin_id="roshi-transcription-mcp", display_name="Roshi's Transcription MCP", venv_dir=_vd, logo_png_path=_logo if _logo.exists() else None)
        if _bexe.exists():
            _launch_py = str(_bexe)
            _brand_env.update(_benv)
    except Exception:
        pass
    cmd = [_launch_py, "-m", "diarization_mcp.cli", "hosting", "serve", "--port", str(target_port)]
    env = os.environ.copy()
    env.update(_brand_env)
    env["ROSHI_TRANSCRIPTION_STATE_DIR"] = str(sdir)
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": env,
    }
    if os.name == "nt":
        creation = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        kwargs["creationflags"] = creation
    else:
        kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **kwargs)
    deadline = time.monotonic() + max(0.5, wait_seconds)
    while time.monotonic() < deadline:
        live = _probe_loopback_hosting(target_port)
        if live is not None:
            live["pid"] = proc.pid
            return live
        if proc.poll() is not None:
            break
        time.sleep(0.1)

    st = HostingManager(state_dir=sdir).hosting_status()
    st["pid"] = proc.pid
    return st


def stop_detached_hosting_process(*, state_dir: Path | str | None = None) -> dict[str, Any]:
    """Stop either an in-process or detached Sanctuary Hosting server cleanly."""
    _DEFAULT_MANAGER.stop_server()
    sdir = get_state_dir(state_dir)
    cfg = load_hosting_config(sdir)
    pid_file = hosting_pid_path(sdir)
    port = cfg["port"]
    recorded_pid: int | None = None
    if pid_file.is_file():
        try:
            pdata = json.loads(pid_file.read_text(encoding="utf-8"))
            recorded_pid = int(pdata.get("pid")) if pdata.get("pid") else None
            if pdata.get("port"):
                port = int(pdata["port"])
        except Exception:
            pass

    stopped_via_http = False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v1/hosting",
            data=json.dumps({"action": "stop"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=0.8) as resp:
            stopped_via_http = 200 <= resp.status < 300
    except Exception:
        stopped_via_http = False

    if not stopped_via_http and recorded_pid and recorded_pid != os.getpid():
        try:
            os.kill(recorded_pid, signal.SIGTERM)
        except OSError:
            pass

    try:
        pid_file.unlink(missing_ok=True)
    except OSError:
        pass

    st = HostingManager(state_dir=sdir).hosting_status()
    st["stopped"] = True
    return st


def _probe_loopback_hosting(port: int) -> dict[str, Any] | None:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1/hosting", method="GET")
        with opener.open(req, timeout=0.45) as resp:
            if 200 <= resp.status < 300:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def serve_mcp_http(
    mcp_server: Any,
    *,
    mode: str | None = None,
    port: int | None = None,
    streamable_http_path: str = "/mcp",
    require_auth: bool = True,
    state_dir: Path | str | None = None,
) -> None:
    """Run the MCP server over Streamable HTTP for local or Intranet (LAN) MCP clients."""
    sdir = get_state_dir(state_dir)
    cfg = load_hosting_config(sdir)
    active_mode = mode if mode in VALID_MODES else cfg["mode"]
    if active_mode != cfg["mode"] or (active_mode == "intranet" and not cfg.get("bearer_token")):
        cfg["mode"] = active_mode
        cfg["require_auth"] = bool(require_auth)
        if active_mode == "intranet" and not cfg.get("bearer_token"):
            cfg["bearer_token"] = generate_bearer_token()
        cfg = save_hosting_config(cfg, sdir)

    bind_host = bind_host_for_mode(active_mode)
    target_port = int(cfg["mcp_http_port"] if port is None else port)
    sync_server_manager(cfg, port_override=target_port, async_call=True)

    print(
        f"[{SERVICE_ID}] Starting Streamable HTTP MCP server "
        f"(mode={active_mode}, port={target_port}, path={streamable_http_path}, canonical={CANONICAL_URL})",
        file=sys.stderr,
    )
    mcp_server.run(
        transport="streamable-http",
        host=bind_host,
        port=target_port,
        streamable_http_path=streamable_http_path,
    )
