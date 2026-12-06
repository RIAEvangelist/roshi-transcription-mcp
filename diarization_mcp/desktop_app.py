"""Native Chromeless Desktop App, Installed PWA Preference & Local App Install for Roshi's Transcription MCP.

Implements Roshi Ecosystem Rule 12 with zero extra third-party pip dependencies:
- Detects Windows interactive desktop vs isolated sandbox desktops (`exebox-*`) and headless Linux.
- Locates installed Chrome/Edge PWAs and Roshi Local Desktop App shortcuts before falling back
  to chromeless Edge/Chrome/Brave `--app=<url>` windows (`1120x840` centered, briefly promoted
  then released with `HWND_NOTOPMOST` so they behave like normal desktop windows).
- Installs OS-native Start Menu + Desktop `.lnk` (with `.ico` generated from `assets/logo.png`)
  on Windows, `~/Applications/*.app` on macOS, or `~/.local/share/applications/*.desktop` on Linux,
  persisting state to `~/.roshi-transcription-mcp/app_install.json` (`0600` on POSIX).
- Serves a real PWA Web App Manifest (`/manifest.webmanifest`), Service Worker (`/sw.js`), and
  an unobtrusive Roshi-themed install modal ("Install Roshi's Transcription as a Local Desktop App").
"""

from __future__ import annotations

import datetime as _dt
import html as _html
import json
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

APP_NAME = "Roshi's Transcription"
SHORT_NAME = "Roshi Transcription"
CANONICAL_HOSTNAME = "roshi.transcription.local"
CANONICAL_URL = f"https://{CANONICAL_HOSTNAME}/"
DEFAULT_PORT = 8791
DEFAULT_DESCRIPTION = (
    "Local GPU NVIDIA Nemotron diarization & court-reporter transcripts — Sanctuary Status & Hosting Dashboard."
)
DEFAULT_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo.png"

SERVICE_WORKER_JS = """/* Roshi's Transcription MCP — Minimal Pass-Through PWA Service Worker */
self.addEventListener('install', (event) => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  event.respondWith(fetch(event.request));
});
"""


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _resolve_state_dir(state_dir: Path | str | None = None) -> Path:
    if state_dir is not None:
        return Path(state_dir).expanduser().resolve()
    from .hosting import get_state_dir

    return get_state_dir()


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


def app_install_state_path(state_dir: Path | str | None = None) -> Path:
    return _resolve_state_dir(state_dir) / "app_install.json"


def load_app_install_state(state_dir: Path | str | None = None) -> dict[str, Any]:
    path = app_install_state_path(state_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_app_install_state(data: dict[str, Any], state_dir: Path | str | None = None) -> dict[str, Any]:
    path = app_install_state_path(state_dir)
    payload = dict(data)
    payload["updated_at"] = _utc_now_iso()
    _atomic_write_json(path, payload)
    return payload


def dismiss_app_install(state_dir: Path | str | None = None) -> dict[str, Any]:
    """Persist user's choice to dismiss the local desktop app install popup."""
    existing = load_app_install_state(state_dir)
    existing["dismissed"] = True
    existing["dismissed_at"] = _utc_now_iso()
    saved = save_app_install_state(existing, state_dir)
    return {
        "status": "ok",
        "dismissed": True,
        "dismissed_at": saved["dismissed_at"],
        "installed": bool(saved.get("installed", False)),
        "state_path": str(app_install_state_path(state_dir)),
    }


def get_desktop_session_info() -> dict[str, Any]:
    """Detect whether the current process runs on the interactive user desktop."""
    info: dict[str, Any] = {
        "os": sys.platform,
        "desktop_name": "Default",
        "is_interactive_default": True,
        "warning": "",
    }
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            u = ctypes.windll.user32
            k = ctypes.windll.kernel32
            hdesk = u.GetThreadDesktop(k.GetCurrentThreadId())
            buf = ctypes.create_unicode_buffer(256)
            needed = wintypes.DWORD()
            if u.GetUserObjectInformationW(hdesk, 2, buf, ctypes.sizeof(buf), ctypes.byref(needed)):
                dname = buf.value or "Default"
                info["desktop_name"] = dname
                if dname.lower() != "default":
                    info["is_interactive_default"] = False
                    info["warning"] = (
                        f"Process is running inside an isolated Windows desktop ('{dname}'), "
                        "so GUI windows spawned here cannot appear on your main Default desktop."
                    )
        except Exception:
            pass
    elif sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        info["desktop_name"] = "headless"
        info["is_interactive_default"] = False
        info["warning"] = "No DISPLAY/WAYLAND_DISPLAY detected (headless Linux session)."
    return info


def find_app_mode_browser() -> tuple[str | None, str]:
    """Locate Edge/Chrome/Brave/Chromium supporting chromeless `--app=<url>` windows."""
    if sys.platform == "win32":
        candidates = [
            (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "Microsoft Edge"),
            (r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", "Microsoft Edge"),
            (r"C:\Program Files\Google\Chrome\Application\chrome.exe", "Google Chrome"),
            (r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", "Google Chrome"),
            (str(Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe"), "Google Chrome"),
            (r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe", "Brave"),
            (str(Path.home() / r"AppData\Local\BraveSoftware\Brave-Browser\Application\brave.exe"), "Brave"),
        ]
        for exe, label in candidates:
            if Path(exe).exists():
                return (exe, label)
        for bin_name, label in (
            ("msedge.exe", "Microsoft Edge"),
            ("chrome.exe", "Google Chrome"),
            ("brave.exe", "Brave"),
        ):
            found = shutil.which(bin_name)
            if found:
                return (found, label)
    elif sys.platform == "darwin":
        candidates = [
            ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "Google Chrome"),
            ("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge", "Microsoft Edge"),
            ("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser", "Brave"),
            ("/Applications/Chromium.app/Contents/MacOS/Chromium", "Chromium"),
        ]
        for exe, label in candidates:
            if Path(exe).exists():
                return (exe, label)
    else:
        for bin_name, label in (
            ("google-chrome", "Google Chrome"),
            ("google-chrome-stable", "Google Chrome"),
            ("microsoft-edge", "Microsoft Edge"),
            ("chromium", "Chromium"),
            ("chromium-browser", "Chromium"),
            ("brave-browser", "Brave"),
        ):
            found = shutil.which(bin_name)
            if found:
                return (found, label)
    return (None, "")


def _hostname_resolves(hostname: str) -> bool:
    try:
        socket.getaddrinfo(hostname, None)
        return True
    except OSError:
        return False


def _probe_loopback_health(port: int, timeout: float = 0.45) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(f"http://127.0.0.1:{int(port)}/api/v1/health", method="GET")
        with opener.open(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _normalize_match_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _candidate_match_keys(app_name: str, short_name: str, canonical_hostname: str) -> list[str]:
    raw = [
        app_name,
        short_name,
        f"{app_name} MCP",
        f"{short_name} MCP",
        canonical_hostname,
        canonical_hostname.split(".")[1] if canonical_hostname.count(".") >= 2 else "",
    ]
    keys: list[str] = []
    for item in raw:
        norm = _normalize_match_key(item)
        if norm and len(norm) >= 5 and norm not in keys:
            keys.append(norm)
    return keys


def _name_matches(candidate: str, keys: list[str]) -> bool:
    norm = _normalize_match_key(candidate)
    if not norm:
        return False
    for key in keys:
        if norm == key or key in norm:
            return True
    return False


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    return slug or "roshi-app"


def png_to_ico(png_path: Path, ico_path: Path) -> Path:
    """Convert a PNG logo to a valid Windows `.ico` file using zero required third-party deps.

    Uses Pillow multi-size ICO encoding if Pillow happens to be installed, otherwise writes a
    standard Vista+ PNG-in-ICO container directly from Python stdlib (`struct`).
    """
    src = Path(png_path)
    if not src.is_file():
        raise FileNotFoundError(f"Logo PNG not found: {src}")
    ico_path.parent.mkdir(parents=True, exist_ok=True)

    # Optional Pillow enhancement if present in the active venv
    try:
        from PIL import Image  # type: ignore

        with Image.open(src) as img:
            rgba = img.convert("RGBA")
            rgba.save(
                ico_path,
                format="ICO",
                sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
            )
        return ico_path
    except Exception:
        pass

    png_bytes = src.read_bytes()
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG file: {src}")
    width, height = struct.unpack(">II", png_bytes[16:24])
    bw = 0 if width >= 256 else width
    bh = 0 if height >= 256 else height
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", bw, bh, 0, 0, 1, 32, len(png_bytes), 22)
    ico_path.write_bytes(header + entry + png_bytes)
    return ico_path


def _windows_search_dirs() -> list[tuple[Path, str]]:
    appdata = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    programs = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    dirs: list[tuple[Path, str]] = [
        (programs / "Chrome Apps", "installed_pwa"),
        (programs / "Edge Apps", "installed_pwa"),
        (programs / "Roshi Apps", "roshi_desktop_app"),
        (programs, "roshi_desktop_app"),
        (Path.home() / "Desktop", "roshi_desktop_app"),
    ]
    onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
    if onedrive_desktop.is_dir():
        dirs.append((onedrive_desktop, "roshi_desktop_app"))
    return dirs


def find_installed_pwa_or_app(
    app_name: str = APP_NAME,
    short_name: str = SHORT_NAME,
    canonical_hostname: str = CANONICAL_HOSTNAME,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Detect whether a local PWA or Roshi Local Desktop App shortcut is already installed."""
    sdir = _resolve_state_dir(state_dir)
    saved = load_app_install_state(sdir)
    canonical_url = f"https://{canonical_hostname}/"

    base: dict[str, Any] = {
        "installed": False,
        "kind": None,
        "shortcut_path": None,
        "start_menu_path": saved.get("start_menu_path") or None,
        "desktop_shortcut_path": saved.get("desktop_shortcut_path") or None,
        "app_name": app_name,
        "short_name": short_name,
        "canonical_hostname": canonical_hostname,
        "canonical_url": canonical_url,
        "dashboard_url": canonical_url,
        "dismissed": bool(saved.get("dismissed", False)),
        "dismissed_at": str(saved.get("dismissed_at") or ""),
        "installed_at": str(saved.get("installed_at") or ""),
        "source": None,
    }

    keys = _candidate_match_keys(app_name, short_name, canonical_hostname)

    # 1. Check persisted app_install.json first (verifying shortcut still exists on disk)
    if saved.get("installed"):
        for field in ("shortcut_path", "start_menu_path", "desktop_shortcut_path"):
            candidate_str = str(saved.get(field) or "").strip()
            if candidate_str and Path(candidate_str).exists():
                base["installed"] = True
                base["kind"] = str(saved.get("kind") or "roshi_desktop_app")
                base["shortcut_path"] = candidate_str
                base["source"] = "app_install_state"
                return base

    # 2. Scan OS-native PWA & desktop app locations
    if sys.platform == "win32":
        for folder, default_kind in _windows_search_dirs():
            if not folder.is_dir():
                continue
            try:
                entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for entry in entries:
                if entry.suffix.lower() != ".lnk" or not entry.is_file():
                    continue
                if _name_matches(entry.stem, keys):
                    base["installed"] = True
                    base["kind"] = default_kind
                    base["shortcut_path"] = str(entry)
                    if "Desktop" in str(folder):
                        base["desktop_shortcut_path"] = str(entry)
                    else:
                        base["start_menu_path"] = str(entry)
                    base["source"] = f"windows:{folder.name}"
                    return base
    elif sys.platform == "darwin":
        mac_dirs: list[tuple[Path, str]] = [
            (Path.home() / "Applications" / "Chrome Apps.localized", "installed_pwa"),
            (Path.home() / "Applications" / "Edge Apps.localized", "installed_pwa"),
            (Path.home() / "Applications", "roshi_desktop_app"),
            (Path("/Applications"), "roshi_desktop_app"),
        ]
        for folder, default_kind in mac_dirs:
            if not folder.is_dir():
                continue
            try:
                entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for entry in entries:
                if entry.suffix.lower() != ".app" or not entry.is_dir():
                    continue
                if _name_matches(entry.stem, keys):
                    base["installed"] = True
                    base["kind"] = default_kind
                    base["shortcut_path"] = str(entry)
                    base["source"] = f"macos:{folder.name}"
                    return base
    else:
        linux_dirs = [
            Path.home() / ".local" / "share" / "applications",
            Path.home() / "Desktop",
        ]
        for folder in linux_dirs:
            if not folder.is_dir():
                continue
            try:
                entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for entry in entries:
                if entry.suffix.lower() != ".desktop" or not entry.is_file():
                    continue
                matched = _name_matches(entry.stem, keys)
                kind = "roshi_desktop_app"
                if not matched:
                    try:
                        txt = entry.read_text(encoding="utf-8", errors="ignore")
                        if canonical_hostname.lower() in txt.lower() or _name_matches(txt, keys):
                            matched = True
                        if "--app-id=" in txt:
                            kind = "installed_pwa"
                    except OSError:
                        pass
                else:
                    try:
                        if "--app-id=" in entry.read_text(encoding="utf-8", errors="ignore"):
                            kind = "installed_pwa"
                    except OSError:
                        pass
                if matched:
                    base["installed"] = True
                    base["kind"] = kind
                    base["shortcut_path"] = str(entry)
                    base["source"] = f"linux:{folder.name}"
                    return base

    return base


def _ps_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _create_windows_lnk(
    *,
    shortcut_path: Path,
    target_path: str,
    arguments: str,
    icon_location: str | None = None,
    description: str = "",
    working_dir: str = "",
) -> Path:
    shortcut_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "$ws = New-Object -ComObject WScript.Shell",
        f"$s = $ws.CreateShortcut({_ps_quote(str(shortcut_path))})",
        f"$s.TargetPath = {_ps_quote(target_path)}",
        f"$s.Arguments = {_ps_quote(arguments)}",
        f"$s.Description = {_ps_quote(description)}",
    ]
    if working_dir:
        lines.append(f"$s.WorkingDirectory = {_ps_quote(working_dir)}")
    if icon_location:
        lines.append(f"$s.IconLocation = {_ps_quote(icon_location)}")
    lines.append("$s.Save()")
    script = "; ".join(lines)
    res = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    if res.returncode != 0 or not shortcut_path.exists():
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Failed to create Windows shortcut {shortcut_path}: {err}")
    return shortcut_path


def install_local_desktop_app(
    app_name: str = APP_NAME,
    short_name: str = SHORT_NAME,
    canonical_hostname: str = CANONICAL_HOSTNAME,
    port: int = DEFAULT_PORT,
    logo_path: Path | str | None = None,
    state_dir: Path | str | None = None,
    create_desktop_shortcut: bool = True,
) -> dict[str, Any]:
    """Install OS-native local desktop app shortcuts and persist `app_install.json` (`0600`)."""
    sdir = _resolve_state_dir(state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    logo = Path(logo_path) if logo_path is not None else DEFAULT_LOGO_PATH
    canonical_url = f"https://{canonical_hostname}/"

    # Prefer canonical HTTPS hostname when DNS/Server Manager resolves it; fallback internally only
    launch_url = canonical_url if _hostname_resolves(canonical_hostname) else f"http://127.0.0.1:{int(port)}/"
    browser_exe, browser_name = find_app_mode_browser()
    profile_dir = sdir / "desktop_app_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    icon_path_str: str | None = None
    start_menu_path: Path | None = None
    desktop_path: Path | None = None
    primary_shortcut: Path | None = None

    if sys.platform == "win32":
        if logo.is_file():
            ico_out = png_to_ico(logo, sdir / "app_icon.ico")
            icon_path_str = str(ico_out)
        if not browser_exe:
            return {
                "status": "error",
                "installed": False,
                "reason": "no_app_browser_found",
                "dashboard_url": canonical_url,
                "message": "No Chromium-based browser (Edge, Chrome, or Brave) found to host the local desktop app.",
            }
        args = (
            f'--app={launch_url} '
            f'--user-data-dir="{profile_dir}" '
            '--window-size=1120,840 --new-window --no-first-run --no-default-browser-check --no-proxy-server'
        )
        icon_loc = f"{icon_path_str},0" if icon_path_str else None
        appdata = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        start_menu_dir = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Roshi Apps"
        start_menu_path = _create_windows_lnk(
            shortcut_path=start_menu_dir / f"{short_name}.lnk",
            target_path=browser_exe,
            arguments=args,
            icon_location=icon_loc,
            description=f"{app_name} — Local Sanctuary Dashboard",
            working_dir=str(Path(browser_exe).parent),
        )
        primary_shortcut = start_menu_path
        if create_desktop_shortcut:
            desk_dir = Path.home() / "Desktop"
            if not desk_dir.is_dir() and (Path.home() / "OneDrive" / "Desktop").is_dir():
                desk_dir = Path.home() / "OneDrive" / "Desktop"
            desktop_path = _create_windows_lnk(
                shortcut_path=desk_dir / f"{short_name}.lnk",
                target_path=browser_exe,
                arguments=args,
                icon_location=icon_loc,
                description=f"{app_name} — Local Sanctuary Dashboard",
                working_dir=str(Path(browser_exe).parent),
            )
    elif sys.platform == "darwin":
        apps_dir = Path.home() / "Applications"
        bundle = apps_dir / f"{short_name}.app"
        contents = bundle / "Contents"
        macos_dir = contents / "MacOS"
        res_dir = contents / "Resources"
        macos_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)
        if logo.is_file():
            dst_icon = res_dir / "icon.png"
            shutil.copy2(logo, dst_icon)
            icon_path_str = str(dst_icon)
        slug = _slugify(short_name)
        plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>{_html.escape(short_name)}</string>
  <key>CFBundleDisplayName</key><string>{_html.escape(app_name)}</string>
  <key>CFBundleIdentifier</key><string>local.roshi.{slug}</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleExecutable</key><string>launcher</string>
  <key>CFBundlePackageType</key><string>APPL</string>
</dict>
</plist>
"""
        (contents / "Info.plist").write_text(plist, encoding="utf-8")
        launcher = macos_dir / "launcher"
        if browser_exe:
            launch_cmd = (
                f'exec {shlex.quote(browser_exe)} '
                f'--app={shlex.quote(launch_url)} '
                f'--user-data-dir={shlex.quote(str(profile_dir))} '
                '--window-size=1120,840 --new-window --no-first-run --no-default-browser-check\n'
            )
        else:
            launch_cmd = f"exec open {shlex.quote(launch_url)}\n"
        launcher.write_text("#!/usr/bin/env bash\n" + launch_cmd, encoding="utf-8")
        os.chmod(launcher, 0o755)
        start_menu_path = bundle
        primary_shortcut = bundle
    else:
        if logo.is_file():
            dst_icon = sdir / "app_icon.png"
            shutil.copy2(logo, dst_icon)
            icon_path_str = str(dst_icon)
        slug = _slugify(short_name)
        if browser_exe:
            exec_line = (
                f'{shlex.quote(browser_exe)} '
                f'--app={shlex.quote(launch_url)} '
                f'--user-data-dir={shlex.quote(str(profile_dir))} '
                '--window-size=1120,840 --new-window --no-first-run --no-default-browser-check'
            )
        else:
            exec_line = f"xdg-open {shlex.quote(launch_url)}"
        desktop_entry = (
            "[Desktop Entry]\n"
            "Version=1.0\n"
            "Type=Application\n"
            f"Name={short_name}\n"
            f"Comment={app_name} — Local Sanctuary Dashboard\n"
            f"Exec={exec_line}\n"
            + (f"Icon={icon_path_str}\n" if icon_path_str else "")
            + "Terminal=false\n"
            "Categories=Utility;Network;\n"
            f"StartupWMClass={slug}\n"
        )
        apps_dir = Path.home() / ".local" / "share" / "applications"
        apps_dir.mkdir(parents=True, exist_ok=True)
        start_menu_path = apps_dir / f"{slug}.desktop"
        start_menu_path.write_text(desktop_entry, encoding="utf-8")
        os.chmod(start_menu_path, 0o755)
        primary_shortcut = start_menu_path
        if create_desktop_shortcut and (Path.home() / "Desktop").is_dir():
            desktop_path = Path.home() / "Desktop" / f"{slug}.desktop"
            desktop_path.write_text(desktop_entry, encoding="utf-8")
            os.chmod(desktop_path, 0o755)

    now_iso = _utc_now_iso()
    record: dict[str, Any] = {
        "installed": True,
        "dismissed": False,
        "dismissed_at": "",
        "installed_at": now_iso,
        "kind": "roshi_desktop_app",
        "app_name": app_name,
        "short_name": short_name,
        "canonical_hostname": canonical_hostname,
        "canonical_url": canonical_url,
        "browser": browser_name,
        "browser_exe": browser_exe or "",
        "icon_path": icon_path_str or "",
        "shortcut_path": str(primary_shortcut) if primary_shortcut else "",
        "start_menu_path": str(start_menu_path) if start_menu_path else "",
        "desktop_shortcut_path": str(desktop_path) if desktop_path else "",
    }
    save_app_install_state(record, sdir)
    return {
        "status": "ok",
        "installed": True,
        "kind": "roshi_desktop_app",
        "app_name": app_name,
        "short_name": short_name,
        "canonical_hostname": canonical_hostname,
        "canonical_url": canonical_url,
        "dashboard_url": canonical_url,
        "browser": browser_name,
        "icon_path": icon_path_str,
        "shortcut_path": str(primary_shortcut) if primary_shortcut else None,
        "start_menu_path": str(start_menu_path) if start_menu_path else None,
        "desktop_shortcut_path": str(desktop_path) if desktop_path else None,
        "state_path": str(app_install_state_path(sdir)),
        "installed_at": now_iso,
    }


def _win32_promote_app_window(title_markers: tuple[str, ...]) -> None:
    """Center the desktop app window (1120x840) and briefly bring to foreground, then release HWND_NOTOPMOST."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        upper_markers = tuple(m.upper() for m in title_markers if m)

        for _ in range(32):
            time.sleep(0.25)
            found: list[int] = []

            def _cb(hwnd: int, _lparam: int) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                n = user32.GetWindowTextLengthW(hwnd)
                if n <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                upper = buf.value.upper()
                if any(marker in upper for marker in upper_markers):
                    found.append(hwnd)
                return True

            user32.EnumWindows(EnumWindowsProc(_cb), 0)
            if found:
                hwnd = found[0]
                sw = user32.GetSystemMetrics(0)
                sh = user32.GetSystemMetrics(1)
                w = min(1120, max(760, sw - 80))
                h = min(840, max(680, sh - 80))
                x = max(20, (sw - w) // 2)
                y = max(20, (sh - h) // 2)
                fg = user32.GetForegroundWindow()
                fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
                cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
                attached = False
                if fg_tid and fg_tid != cur_tid:
                    attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
                try:
                    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                    # Briefly promote to top so Windows brings the app window to foreground,
                    # then release HWND_NOTOPMOST so it behaves like a normal desktop app window.
                    user32.SetWindowPos(hwnd, -1, x, y, w, h, 0x0040)  # HWND_TOPMOST | SWP_SHOWWINDOW
                    user32.SetWindowPos(
                        hwnd, -2, 0, 0, 0, 0, 0x0043
                    )  # HWND_NOTOPMOST | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW
                    user32.BringWindowToTop(hwnd)
                    user32.SetForegroundWindow(hwnd)
                finally:
                    if attached:
                        user32.AttachThreadInput(fg_tid, cur_tid, False)
                return
    except Exception:
        pass


def _promote_app_window(proc_pid: int | None, title_markers: tuple[str, ...]) -> None:
    if sys.platform == "win32":
        _win32_promote_app_window(title_markers)
        return
    if sys.platform == "darwin" and proc_pid and shutil.which("osascript"):
        for _ in range(12):
            time.sleep(0.3)
            try:
                res = subprocess.run(
                    [
                        "osascript",
                        "-e",
                        f'tell application "System Events" to set frontmost of first process whose unix id is {int(proc_pid)} to true',
                    ],
                    capture_output=True,
                    timeout=2.0,
                )
                if res.returncode == 0:
                    return
            except Exception:
                return
    elif sys.platform.startswith("linux"):
        wmctrl = shutil.which("wmctrl")
        xdotool = shutil.which("xdotool")
        marker = title_markers[0] if title_markers else APP_NAME
        for _ in range(15):
            time.sleep(0.3)
            try:
                if wmctrl:
                    r = subprocess.run([wmctrl, "-a", marker], capture_output=True, timeout=2.0)
                    if r.returncode == 0:
                        return
                elif xdotool:
                    r = subprocess.run(
                        [xdotool, "search", "--name", marker, "windowactivate"],
                        capture_output=True,
                        timeout=2.0,
                    )
                    if r.returncode == 0:
                        return
            except Exception:
                return


def _launch_installed_shortcut(shortcut_path: str) -> int | None:
    """Launch an installed PWA or OS desktop app shortcut directly."""
    p = Path(shortcut_path)
    if sys.platform == "win32":
        os.startfile(str(p))  # type: ignore[attr-defined]
        return None
    if sys.platform == "darwin":
        proc = subprocess.Popen(
            ["open", "-a", str(p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        return proc.pid
    # Linux .desktop launcher
    gtk_launch = shutil.which("gtk-launch")
    if gtk_launch and p.suffix == ".desktop" and p.parent == (Path.home() / ".local" / "share" / "applications"):
        proc = subprocess.Popen(
            [gtk_launch, p.stem],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        return proc.pid
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("Exec="):
            raw = re.sub(r"\s+%[a-zA-Z]", "", line[5:].strip())
            parts = shlex.split(raw)
            if parts:
                proc = subprocess.Popen(
                    parts,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return proc.pid
    raise RuntimeError(f"Could not launch desktop shortcut: {shortcut_path}")


def _delegate_open_via_loopback(port: int) -> dict[str, Any] | None:
    """Delegate opening the native desktop window to the running dashboard daemon via loopback."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            f"http://127.0.0.1:{int(port)}/api/v1/app/open",
            data=json.dumps({"allow_delegate": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=4.0) as resp:
            if 200 <= resp.status < 300:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    data["delegated"] = True
                    return data
    except Exception:
        return None
    return None


def open_dashboard_window(
    *,
    app_name: str = APP_NAME,
    short_name: str = SHORT_NAME,
    canonical_hostname: str = CANONICAL_HOSTNAME,
    port: int | None = None,
    state_dir: Path | str | None = None,
    start_server_fn: Callable[[], dict[str, Any]] | None = None,
    detached_server: bool = False,
    prefer_https: bool = True,
    wait_for_promote: bool = False,
    allow_delegate: bool = True,
) -> dict[str, Any]:
    """Ensure the Sanctuary Dashboard server is running and open it as a native desktop app window.

    Preference order:
    1. If called from an isolated Windows desktop (`exebox-*`), delegate via loopback `POST /api/v1/app/open`.
    2. If an installed local PWA or Roshi Local Desktop App shortcut exists, launch THAT directly.
    3. Otherwise launch Edge/Chrome/Brave in chromeless `--app=<url>` mode (`1120x840` centered).
    """
    from . import hosting

    sdir = _resolve_state_dir(state_dir)
    cfg = hosting.load_hosting_config(sdir)
    target_port = int(cfg["port"] if port is None else port)
    canonical_url = f"https://{canonical_hostname}/"

    # 1. Start the Sanctuary Status & Hosting Dashboard server if not already running
    server_started = False
    active_port = target_port
    if not _probe_loopback_health(target_port):
        if start_server_fn is not None:
            st = start_server_fn() or {}
        elif detached_server:
            st = hosting.start_detached_hosting_process(port=target_port, state_dir=sdir)
        else:
            st = hosting.start_hosting_server(port=target_port, background=True)
        server_started = True
        if isinstance(st, dict) and st.get("port"):
            active_port = int(st["port"])

    # 2. Check interactive desktop session; delegate via loopback if running inside exebox-*
    desk = get_desktop_session_info()
    if not desk.get("is_interactive_default", True):
        if allow_delegate:
            delegated = _delegate_open_via_loopback(active_port)
            if delegated is not None and delegated.get("launched"):
                return delegated
        return {
            "status": "isolated_desktop",
            "launched": False,
            "delegated": False,
            "dashboard_url": canonical_url,
            "canonical_url": canonical_url,
            "server_started": server_started,
            "desktop_session": desk,
            "message": desk.get("warning") or "Current process cannot open GUI windows on the interactive desktop.",
        }

    title_markers = (app_name, short_name, f"{app_name} MCP", canonical_hostname)

    # 3. Prefer installed local PWA or Roshi Desktop App shortcut directly
    installed_info = find_installed_pwa_or_app(
        app_name=app_name,
        short_name=short_name,
        canonical_hostname=canonical_hostname,
        state_dir=sdir,
    )
    if installed_info.get("installed") and installed_info.get("shortcut_path"):
        shortcut_path = str(installed_info["shortcut_path"])
        try:
            pid = _launch_installed_shortcut(shortcut_path)
            t = threading.Thread(
                target=_promote_app_window,
                args=(pid, title_markers),
                daemon=True,
                name="roshi-transcription-app-promote",
            )
            t.start()
            if wait_for_promote:
                t.join(timeout=2.5)
            return {
                "status": "ok",
                "launched": True,
                "launch_mode": installed_info.get("kind") or "installed_pwa",
                "shortcut_path": shortcut_path,
                "dashboard_url": canonical_url,
                "canonical_url": canonical_url,
                "server_started": server_started,
                "installed_app": installed_info,
            }
        except Exception:
            pass

    # 4. Launch chromeless Edge/Chrome/Brave --app=<url> window (1120x840)
    exe, browser_name = find_app_mode_browser()
    if not exe:
        return {
            "status": "error",
            "launched": False,
            "reason": "no_app_browser_found",
            "dashboard_url": canonical_url,
            "canonical_url": canonical_url,
            "server_started": server_started,
            "installed_app": installed_info,
            "message": f"No Chromium app-mode browser found. Open {canonical_url} manually.",
        }

    launch_url = (
        canonical_url
        if (prefer_https and _hostname_resolves(canonical_hostname))
        else f"http://127.0.0.1:{active_port}/"
    )
    profile_dir = sdir / "desktop_app_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        exe,
        f"--app={launch_url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1120,840",
        "--new-window",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-proxy-server",
        "--disable-extensions",
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
    }
    kwargs: dict[str, Any] = {
        "env": env,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 1  # SW_SHOWNORMAL
        kwargs["startupinfo"] = si
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **kwargs)
        t = threading.Thread(
            target=_promote_app_window,
            args=(proc.pid, title_markers),
            daemon=True,
            name="roshi-transcription-app-promote",
        )
        t.start()
        if wait_for_promote:
            t.join(timeout=2.5)
        return {
            "status": "ok",
            "launched": True,
            "launch_mode": "chromeless_app_window",
            "browser": browser_name,
            "pid": proc.pid,
            "dashboard_url": canonical_url,
            "canonical_url": canonical_url,
            "server_started": server_started,
            "installed_app": installed_info,
        }
    except Exception as exc:
        return {
            "status": "error",
            "launched": False,
            "reason": str(exc),
            "dashboard_url": canonical_url,
            "canonical_url": canonical_url,
            "server_started": server_started,
            "installed_app": installed_info,
        }


def build_manifest_json(
    app_name: str = APP_NAME,
    short_name: str = SHORT_NAME,
    canonical_hostname: str = CANONICAL_HOSTNAME,
    description: str = DEFAULT_DESCRIPTION,
) -> dict[str, Any]:
    """Build a valid installable PWA Web App Manifest dictionary."""
    return {
        "id": f"https://{canonical_hostname}/",
        "name": app_name,
        "short_name": short_name,
        "description": description,
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "display_override": ["window-controls-overlay", "standalone"],
        "background_color": "#08101c",
        "theme_color": "#08101c",
        "orientation": "any",
        "icons": [
            {
                "src": "/assets/logo.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any maskable",
            }
        ],
    }


def render_app_install_widget(
    app_name: str = APP_NAME,
    canonical_url: str = CANONICAL_URL,
) -> str:
    """Render the Roshi-themed Local Desktop App Install Modal & subtle Install App pill."""
    name_esc = _html.escape(app_name)
    url_esc = _html.escape(canonical_url)
    return f"""
  <!-- Roshi Local Desktop App Install Modal & Subtle Pill -->
  <style>
    .roshi-install-pill {{
      position: fixed;
      right: 18px;
      bottom: 18px;
      z-index: 900;
      display: none;
      align-items: center;
      gap: 8px;
      padding: 8px 14px;
      border-radius: 999px;
      background: linear-gradient(135deg, rgba(15, 27, 46, 0.96), rgba(20, 36, 61, 0.96));
      border: 1px solid rgba(212, 168, 83, 0.55);
      color: #d4a853;
      font-size: 0.80rem;
      font-weight: 700;
      letter-spacing: 0.02em;
      cursor: pointer;
      box-shadow: 0 10px 26px rgba(0, 0, 0, 0.48);
    }}
    .roshi-install-pill:hover {{
      border-color: #38bdf8;
      color: #e6eef8;
    }}
    .roshi-install-pill.visible {{
      display: inline-flex;
    }}
    .roshi-install-pill img {{
      width: 18px;
      height: 18px;
      object-fit: contain;
    }}
    .roshi-install-backdrop {{
      position: fixed;
      inset: 0;
      z-index: 1000;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 18px;
      background: rgba(4, 9, 18, 0.76);
      backdrop-filter: blur(6px);
    }}
    .roshi-install-backdrop.open {{
      display: flex;
    }}
    .roshi-install-modal {{
      width: 100%;
      max-width: 480px;
      border-radius: 18px;
      padding: 22px 24px;
      background: linear-gradient(155deg, #0f1b2e, #08101c);
      border: 1px solid rgba(212, 168, 83, 0.42);
      box-shadow: 0 22px 60px rgba(0, 0, 0, 0.65);
      color: #e6eef8;
    }}
    .roshi-install-head {{
      display: flex;
      align-items: center;
      gap: 14px;
      margin-bottom: 12px;
    }}
    .roshi-install-head img {{
      width: 46px;
      height: 46px;
      object-fit: contain;
      flex: 0 0 auto;
    }}
    .roshi-install-kicker {{
      font-size: 0.70rem;
      font-weight: 700;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      color: #38bdf8;
      margin-bottom: 3px;
    }}
    .roshi-install-title {{
      margin: 0;
      font-size: 1.08rem;
      color: #fff;
      line-height: 1.3;
    }}
    .roshi-install-body {{
      margin: 0 0 14px;
      font-size: 0.87rem;
      line-height: 1.52;
      color: #93a7c2;
    }}
    .roshi-install-body code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: #38bdf8;
      font-size: 0.82rem;
    }}
    .roshi-install-check {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 16px;
      font-size: 0.84rem;
      color: #cbd5e1;
      cursor: pointer;
    }}
    .roshi-install-actions {{
      display: flex;
      flex-wrap: wrap;
      justify-content: flex-end;
      gap: 10px;
    }}
    .roshi-install-status {{
      margin-top: 10px;
      font-size: 0.82rem;
      min-height: 18px;
      color: #34d399;
    }}
    .roshi-install-status.err {{
      color: #f87171;
    }}
  </style>

  <button id="roshi-install-app-pill" type="button" class="roshi-install-pill" onclick="roshiOpenInstallModal()">
    <img src="/assets/logo.png" alt="" onerror="this.style.display='none'">
    <span>Install App</span>
  </button>

  <div id="roshi-install-backdrop" class="roshi-install-backdrop" role="dialog" aria-modal="true" aria-labelledby="roshi-install-title">
    <div class="roshi-install-modal">
      <div class="roshi-install-head">
        <img src="/assets/logo.png" alt="{name_esc}" onerror="this.style.display='none'">
        <div>
          <div class="roshi-install-kicker">Roshi Local Desktop App</div>
          <h3 id="roshi-install-title" class="roshi-install-title">Install {name_esc} as a Local Desktop App</h3>
        </div>
      </div>
      <p class="roshi-install-body">
        Launch <strong>{name_esc}</strong> in its own clean, chromeless desktop window directly from your
        Start Menu or Desktop — 100% local on your machine at <code>{url_esc}</code>.
      </p>
      <label class="roshi-install-check">
        <input id="roshi-install-desktop-shortcut" type="checkbox" checked>
        <span>Also create a Desktop shortcut</span>
      </label>
      <div class="roshi-install-actions">
        <button type="button" class="sm" onclick="roshiDismissInstallModal()">Not now</button>
        <button id="roshi-install-confirm-btn" type="button" class="primary" onclick="roshiInstallDesktopApp()">Install Desktop App</button>
      </div>
      <div id="roshi-install-status" class="roshi-install-status"></div>
    </div>
  </div>

  <script>
    (function() {{
      let deferredInstallPrompt = null;
      const pill = document.getElementById('roshi-install-app-pill');
      const backdrop = document.getElementById('roshi-install-backdrop');
      const statusEl = document.getElementById('roshi-install-status');
      const confirmBtn = document.getElementById('roshi-install-confirm-btn');

      if ('serviceWorker' in navigator) {{
        navigator.serviceWorker.register('/sw.js').catch(() => {{}});
      }}

      window.addEventListener('beforeinstallprompt', (ev) => {{
        ev.preventDefault();
        deferredInstallPrompt = ev;
      }});

      window.roshiOpenInstallModal = function() {{
        if (statusEl) {{
          statusEl.textContent = '';
          statusEl.className = 'roshi-install-status';
        }}
        if (backdrop) backdrop.classList.add('open');
      }};

      window.roshiDismissInstallModal = async function() {{
        if (backdrop) backdrop.classList.remove('open');
        if (pill) pill.classList.add('visible');
        try {{
          await fetch('/api/v1/app/dismiss-install', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: '{{}}'
          }});
        }} catch (_) {{}}
      }};

      window.roshiInstallDesktopApp = async function() {{
        if (confirmBtn) confirmBtn.disabled = true;
        if (statusEl) {{
          statusEl.className = 'roshi-install-status';
          statusEl.textContent = 'Installing local desktop app shortcut…';
        }}
        try {{
          if (deferredInstallPrompt) {{
            try {{
              deferredInstallPrompt.prompt();
              await deferredInstallPrompt.userChoice;
            }} catch (_) {{}}
            deferredInstallPrompt = null;
          }}
          const desktopChk = document.getElementById('roshi-install-desktop-shortcut');
          const resp = await fetch('/api/v1/app/install', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{ create_desktop_shortcut: desktopChk ? !!desktopChk.checked : true }})
          }});
          const data = await resp.json().catch(() => ({{}}));
          if (!resp.ok || !data.installed) {{
            throw new Error(data.error || data.message || ('HTTP ' + resp.status));
          }}
          if (statusEl) statusEl.textContent = 'Installed! You can now launch {name_esc} directly as a desktop app.';
          if (pill) pill.classList.remove('visible');
          setTimeout(() => {{
            if (backdrop) backdrop.classList.remove('open');
          }}, 1100);
        }} catch (err) {{
          if (statusEl) {{
            statusEl.className = 'roshi-install-status err';
            statusEl.textContent = 'Install failed: ' + err.message;
          }}
        }} finally {{
          if (confirmBtn) confirmBtn.disabled = false;
        }}
      }};

      async function checkAppInstallStatus() {{
        try {{
          const headers = (typeof authHeaders === 'function') ? authHeaders() : {{}};
          const resp = await fetch('/api/v1/app/status', {{ headers }});
          if (!resp.ok) return;
          const data = await resp.json();
          if (data.installed) {{
            if (pill) pill.classList.remove('visible');
            if (backdrop) backdrop.classList.remove('open');
            return;
          }}
          if (pill) pill.classList.add('visible');
          if (!data.dismissed && backdrop) {{
            backdrop.classList.add('open');
          }}
        }} catch (_) {{}}
      }}

      checkAppInstallStatus();
    }})();
  </script>
"""
