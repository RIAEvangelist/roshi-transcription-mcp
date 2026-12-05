"""Zero-dependency Roshi / TWiN ecosystem discovery & Server/Model Manager integration.

Behavior:
  - Automatically detects if `roshi-server-manager-mcp` (https://roshi.servers.local) is running and
    self-registers this MCP's service, port, and canonical `https://roshi.<service>.local` hostname.
  - If the user opts NOT to install `roshi-server-manager-mcp` (or `roshi-model-manager-mcp` /
    sibling Roshi MCPs), degrades gracefully with zero errors and continues standalone.
  - The moment `roshi-server-manager-mcp` becomes available later, subsequent startups or doctor
    calls automatically register and use it.
"""

from __future__ import annotations

import json
import os
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SERVER_MANAGER_URL = os.environ.get("ROSHI_SERVER_MANAGER_URL", "https://roshi.servers.local").rstrip("/")
MODEL_MANAGER_URL = os.environ.get("ROSHI_MODEL_MANAGER_URL", "https://roshi.models.local").rstrip("/")
SPEECH_DAEMON_URL = os.environ.get("ROSHI_SPEECH_DAEMON_URL", "https://roshi.speech.local").rstrip("/")
AGENT_BOARD_URL = os.environ.get("ROSHI_AGENT_BOARD_URL", "https://roshi.board.local").rstrip("/")

CANONICAL_HOSTNAMES: dict[str, str] = {
    "roshi-server-manager-mcp": "roshi.servers.local",
    "roshi-model-manager-mcp": "roshi.models.local",
    "roshi-agent-board-mcp": "roshi.board.local",
    "roshi-speech-mcp": "roshi.speech.local",
    "roshi-environment-mcp": "roshi.env.local",
    "roshi-recorder-mcp": "roshi.recorder.local",
    "roshi-signal-mcp": "roshi.signal.local",
    "roshi-google-chat-mcp": "roshi.chat.local",
    "roshi-google-messages-mcp": "roshi.messages.local",
    "roshi-transcription-mcp": "roshi.transcription.local",
    "roshi-one-legal-mcp": "roshi.onelegal.local",
}

# Internal-only loopback ports used strictly as a silent fallback if a machine does not yet
# have Server Manager HTTPS (.local) TLS routing configured. Never surfaced in outputs or docs.
_FALLBACK_LOOPBACK_PORTS: dict[str, int] = {
    "roshi.servers.local": 8790,
    "roshi.models.local": 8780,
    "roshi.speech.local": 8765,
    "roshi.board.local": 8785,
    "roshi.env.local": 8795,
}

_OPENER_CACHE: tuple[str, int | None, urllib.request.OpenerDirector] | None = None


def _local_ca_path() -> Path:
    return Path.home() / ".roshi-server-manager-mcp" / "certs" / "roshi-local-ca.crt"


def _local_ssl_context(ca_path: Path | None = None) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    target = ca_path or _local_ca_path()
    if target.is_file():
        try:
            ctx.load_verify_locations(cafile=str(target))
        except Exception:
            pass
    return ctx


def _get_local_opener() -> urllib.request.OpenerDirector:
    """Return an opener that bypasses HTTP proxies and trusts Roshi's local CA when present."""
    global _OPENER_CACHE
    ca_path = _local_ca_path()
    try:
        mtime_ns: int | None = ca_path.stat().st_mtime_ns if ca_path.is_file() else None
    except OSError:
        mtime_ns = None
    key_path = str(ca_path)
    if _OPENER_CACHE is not None and _OPENER_CACHE[0] == key_path and _OPENER_CACHE[1] == mtime_ns:
        return _OPENER_CACHE[2]
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=_local_ssl_context(ca_path)),
    )
    _OPENER_CACHE = (key_path, mtime_ns, opener)
    return opener


# Backward-compatible module-level opener (always bypasses system/env HTTP proxies)
_LOCAL_OPENER = _get_local_opener()


def _loopback_fallback_url(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        return None
    host = (parsed.hostname or "").lower()
    port = _FALLBACK_LOOPBACK_PORTS.get(host)
    if not port:
        return None
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return f"http://127.0.0.1:{port}{path}"


def _open_json(
    opener: urllib.request.OpenerDirector,
    method: str,
    url: str,
    data: bytes | None,
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any] | None:
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with opener.open(req, timeout=timeout) as resp:
        if 200 <= resp.status < 300:
            return json.loads(resp.read().decode("utf-8"))
    return None


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 0.6) -> dict[str, Any] | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    opener = _get_local_opener()
    try:
        return _open_json(opener, method, url, data, headers, timeout)
    except urllib.error.HTTPError:
        return None
    except Exception:
        fallback_url = _loopback_fallback_url(url)
        if not fallback_url:
            return None
        try:
            return _open_json(opener, method, fallback_url, data, headers, timeout)
        except Exception:
            return None


def is_server_manager_running() -> bool:
    res = _http_json("GET", f"{SERVER_MANAGER_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_model_manager_running() -> bool:
    res = _http_json("GET", f"{MODEL_MANAGER_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_agent_board_running() -> bool:
    res = _http_json("GET", f"{AGENT_BOARD_URL}/api/health", timeout=0.45)
    return bool(isinstance(res, dict) and (res.get("status") == "ok" or res.get("ok") is True))


def publish_agent_board_event(
    *,
    subject: str,
    body: str,
    topic: str = "ecosystem.event",
    channel_name: str = "announcements",
    priority: str = "normal",
) -> dict[str, Any]:
    """Publish a cross-AI/cross-project/cross-machine event to Roshi's Agent Board when running."""
    if not is_agent_board_running():
        return {"published": False, "agent_board_online": False, "opted_out_ok": True}
    res = _http_json(
        "POST",
        f"{AGENT_BOARD_URL}/api/messages",
        payload={
            "scope": "channel",
            "channel_name": channel_name,
            "topic": topic,
            "priority": priority,
            "subject": subject,
            "body": body,
        },
        timeout=1.2,
    )
    return {"published": bool(res), "agent_board_online": True, "url": AGENT_BOARD_URL, "local_hostname": "roshi.board.local"}


def is_sibling_installed(plugin_name: str) -> bool:
    return (Path.home() / ".gemini" / "config" / "plugins" / plugin_name).exists()


def register_with_server_manager(
    *,
    server_id: str,
    name: str,
    blurb: str,
    local_hostname: str,
    port: int | None = None,
    bind_host: str = "127.0.0.1",
    expected_exposure: str = "local_only",
    category: str = "mcp",
    avatar_preset: str = "mcp-bridge",
    health_url: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Self-register this Roshi MCP with `roshi-server-manager-mcp` when present; no-op cleanly if absent."""
    alias = local_hostname[:-6] + ".localhost" if local_hostname.endswith(".local") else f"{local_hostname}.localhost"
    if not is_server_manager_running():
        return {
            "registered": False,
            "server_manager_online": False,
            "opted_out_ok": True,
            "local_hostname": local_hostname,
            "localhost_alias": alias,
            "recommendation": (
                "Optional: install roshi-server-manager-mcp (https://roshi.servers.local) for centralized server/port management, "
                f"https://{local_hostname} hostname routing, traffic monitoring, and Keisaku security alerts. "
                "Continuing standalone without it."
            ),
        }

    exp = expected_exposure if expected_exposure in ("local_only", "intranet", "exposed_internet") else "local_only"
    payload: dict[str, Any] = {
        "server_id": server_id,
        "name": name,
        "blurb": blurb,
        "local_hostname": local_hostname,
        "port": port,
        "bind_host": bind_host,
        "expected_exposure": exp,
        "category": category,
        "avatar_kind": "preset",
        "avatar_value": avatar_preset,
        "health_url": health_url,
        "tags": list(tags or ["roshi-mcp", "twin"]),
        "managed": False,
        "allow_port_conflict": True,
    }
    res = _http_json("POST", f"{SERVER_MANAGER_URL}/api/v1/servers", payload=payload, timeout=1.2)
    return {
        "registered": bool(res and res.get("status") == "ok"),
        "server_manager_online": True,
        "server_manager_url": SERVER_MANAGER_URL,
        "local_hostname": local_hostname,
        "localhost_alias": alias,
    }


def register_async(**kwargs: Any) -> None:
    """Fire-and-forget registration on startup so MCP handshake is never delayed."""
    threading.Thread(
        target=lambda: register_with_server_manager(**kwargs),
        daemon=True,
        name=f"roshi-reg-{kwargs.get('server_id', 'mcp')}",
    ).start()


def ecosystem_status(
    *,
    server_id: str,
    name: str,
    blurb: str,
    local_hostname: str,
    port: int | None = None,
    category: str = "mcp",
    avatar_preset: str = "mcp-bridge",
    health_url: str = "",
    uses_local_models: bool = False,
    preferred_siblings: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Return unified Roshi / TWiN ecosystem connectivity & graceful recommendations."""
    sm = register_with_server_manager(
        server_id=server_id,
        name=name,
        blurb=blurb,
        local_hostname=local_hostname,
        port=port,
        category=category,
        avatar_preset=avatar_preset,
        health_url=health_url,
    )
    ab_up = is_agent_board_running()
    out: dict[str, Any] = {
        "local_hostname": local_hostname,
        "localhost_alias": sm["localhost_alias"],
        "server_manager": sm,
        "agent_board": {
            "online": ab_up,
            "installed": ab_up or is_sibling_installed("roshi-agent-board-mcp"),
            "url": AGENT_BOARD_URL,
            "local_hostname": "roshi.board.local",
            "recommendation": (
                ""
                if ab_up
                else "Optional: install/start roshi-agent-board-mcp (https://roshi.board.local) for cross-AI, cross-project, and Git-synced cross-machine/team messaging & handoffs."
            ),
        },
    }
    if uses_local_models:
        mm_up = is_model_manager_running()
        out["model_manager"] = {
            "online": mm_up,
            "installed": mm_up or is_sibling_installed("roshi-model-manager-mcp"),
            "url": MODEL_MANAGER_URL,
            "local_hostname": "roshi.models.local",
            "recommendation": (
                ""
                if mm_up
                else "Optional: install/start roshi-model-manager-mcp (https://roshi.models.local) for shared GPU VRAM leases and local model reuse."
            ),
        }
    if preferred_siblings:
        out["preferred_siblings"] = {
            sib: {
                "installed": is_sibling_installed(sib),
                "local_hostname": CANONICAL_HOSTNAMES.get(sib, ""),
            }
            for sib in preferred_siblings
        }
    return out
