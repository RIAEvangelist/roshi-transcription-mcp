"""Secure local multi-account Hugging Face credential management for Roshi's Transcription MCP.

Stores named Hugging Face access tokens outside source repositories at
`~/.roshi-transcription-mcp/accounts.json` (overridable via `ROSHI_TRANSCRIPTION_STATE_DIR`)
with atomic writes and `0600` permissions on POSIX systems.

SECURITY CONTRACT:
- Never return, log, or print raw Hugging Face tokens from any public API,
  status payload, or error message. Only masked previews (e.g. `hf_...abcd`)
  and booleans are ever exposed to callers.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import time
import tempfile
from pathlib import Path
from typing import Any

PROVIDER_HUGGINGFACE = "huggingface"
HF_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")


class AccountNotFoundError(KeyError):
    """Raised when a requested Hugging Face account alias/username/label cannot be found."""


def get_state_dir() -> Path:
    """Return the private state directory for Roshi's Transcription MCP."""
    env_dir = os.environ.get("ROSHI_TRANSCRIPTION_STATE_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".roshi-transcription-mcp").resolve()


def get_model_manager_state_dir() -> Path:
    """Return the sibling Roshi Model Manager state directory."""
    env_dir = os.environ.get("ROSHI_MODEL_STATE_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".roshi-model-manager-mcp").resolve()


def mask_secret(token: str | None) -> str:
    """Return a non-reversible masked preview of a secret token (e.g. `hf_...abcd`)."""
    if not token:
        return ""
    s = str(token).strip()
    if not s:
        return ""
    if len(s) <= 4:
        return "****"
    if len(s) <= 8:
        return f"{s[:2]}...{s[-2:]}"
    return f"{s[:3]}...{s[-4:]}"


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_labels(labels: list[str] | None) -> list[str]:
    if not labels:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in labels:
        val = str(raw).strip()
        if not val:
            continue
        low = val.lower()
        if low not in seen:
            seen.add(low)
            cleaned.append(val)
    return cleaned


def _atomic_write_secret_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with restrictive 0600 file permissions on POSIX."""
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
            os.fsync(fh.fileno())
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


def _parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Safely parse simple KEY=VALUE lines from a `.env` file without executing code."""
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return {}
    result: dict[str, str] = {}
    try:
        content = dotenv_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and "=" in line:
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key or not all(ch.isalnum() or ch == "_" for ch in key):
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif "#" in val:
            # Strip unquoted inline comment preceded by whitespace
            parts = val.split(" #", 1)
            val = parts[0].strip()
        if val:
            result[key] = val
    return result


def _extract_token_from_record(rec: dict[str, Any]) -> str | None:
    for field_name in ("token", "api_key", "key", "hf_token", "secret"):
        val = rec.get(field_name)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _load_external_hf_accounts(accounts_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Read Hugging Face accounts from a sibling Roshi MCP accounts.json (tolerant schema)."""
    if not accounts_path.exists() or not accounts_path.is_file():
        return [], None
    try:
        raw = json.loads(accounts_path.read_text(encoding="utf-8"))
    except Exception:
        return [], None
    if not isinstance(raw, dict):
        return [], None

    default_alias: str | None = None
    if isinstance(raw.get("default_account"), str) and raw["default_account"].strip():
        default_alias = raw["default_account"].strip()
    elif isinstance(raw.get("defaults"), dict):
        hf_def = raw["defaults"].get(PROVIDER_HUGGINGFACE)
        if isinstance(hf_def, str) and hf_def.strip():
            default_alias = hf_def.strip()

    raw_accounts = raw.get("accounts")
    normalized: list[dict[str, Any]] = []

    def _maybe_append(item: Any, fallback_alias: str = "") -> None:
        if not isinstance(item, dict):
            return
        prov = str(item.get("provider") or PROVIDER_HUGGINGFACE).strip().lower()
        if prov not in (PROVIDER_HUGGINGFACE, "hf"):
            return
        tok = _extract_token_from_record(item)
        if not tok:
            return
        alias = str(item.get("alias") or item.get("name") or fallback_alias or "default").strip()
        normalized.append({
            "alias": alias,
            "provider": PROVIDER_HUGGINGFACE,
            "username": str(item.get("username") or "").strip(),
            "labels": _normalize_labels(item.get("labels") if isinstance(item.get("labels"), list) else []),
            "token": tok,
            "is_default": bool(item.get("is_default")) or (
                default_alias is not None and alias.lower() == default_alias.lower()
            ),
        })

    if isinstance(raw_accounts, list):
        for entry in raw_accounts:
            _maybe_append(entry)
    elif isinstance(raw_accounts, dict):
        # Could be {alias: {...}} or {"huggingface": [...]}
        if PROVIDER_HUGGINGFACE in raw_accounts and isinstance(raw_accounts[PROVIDER_HUGGINGFACE], (list, dict)):
            hf_bucket = raw_accounts[PROVIDER_HUGGINGFACE]
            if isinstance(hf_bucket, list):
                for entry in hf_bucket:
                    _maybe_append(entry)
            elif isinstance(hf_bucket, dict):
                for k, entry in hf_bucket.items():
                    _maybe_append(entry, fallback_alias=str(k))
        else:
            for k, entry in raw_accounts.items():
                _maybe_append(entry, fallback_alias=str(k))

    return normalized, default_alias


def _match_account(records: list[dict[str, Any]], selector: str) -> dict[str, Any] | None:
    """Match an account by alias (priority 1), username (priority 2), or label (priority 3)."""
    needle = selector.strip().lower()
    if not needle:
        return None

    # 1. Exact alias match (case-insensitive)
    for rec in records:
        if str(rec.get("alias") or "").strip().lower() == needle:
            return rec

    # 2. Exact username match (case-insensitive)
    username_matches = [
        rec for rec in records if str(rec.get("username") or "").strip().lower() == needle
    ]
    if username_matches:
        for rec in username_matches:
            if rec.get("is_default"):
                return rec
        return username_matches[0]

    # 3. Label match (case-insensitive)
    label_matches = [
        rec
        for rec in records
        if any(str(lbl).strip().lower() == needle for lbl in (rec.get("labels") or []))
    ]
    if label_matches:
        for rec in label_matches:
            if rec.get("is_default"):
                return rec
        return label_matches[0]

    return None


def _sanitize_account(rec: dict[str, Any], default_alias: str | None) -> dict[str, Any]:
    """Strip raw token and return only safe metadata + masked preview."""
    alias = str(rec.get("alias") or "")
    tok = str(rec.get("token") or "")
    is_def = bool(rec.get("is_default")) or (
        default_alias is not None and alias.lower() == default_alias.lower()
    )
    return {
        "alias": alias,
        "provider": str(rec.get("provider") or PROVIDER_HUGGINGFACE),
        "username": str(rec.get("username") or ""),
        "labels": list(rec.get("labels") or []),
        "added_at": str(rec.get("added_at") or ""),
        "is_default": is_def,
        "token_configured": bool(tok.strip()),
        "token_preview": mask_secret(tok),
    }


class AccountStore:
    """Local multi-account Hugging Face credential store with safe fallback resolution."""

    def __init__(
        self,
        state_dir: Path | None = None,
        *,
        model_manager_state_dir: Path | None = None,
        dotenv_path: Path | None = None,
    ) -> None:
        self.state_dir = Path(state_dir).expanduser().resolve() if state_dir else get_state_dir()
        self.accounts_path = self.state_dir / "accounts.json"
        self.model_manager_state_dir = (
            Path(model_manager_state_dir).expanduser().resolve()
            if model_manager_state_dir is not None
            else get_model_manager_state_dir()
        )
        self.dotenv_path = (
            Path(dotenv_path).expanduser().resolve()
            if dotenv_path is not None
            else (Path.home() / ".env").resolve()
        )

    def _load_raw(self) -> tuple[list[dict[str, Any]], str | None]:
        if not self.accounts_path.exists():
            return [], None
        try:
            data = json.loads(self.accounts_path.read_text(encoding="utf-8"))
        except Exception:
            return [], None
        if not isinstance(data, dict):
            return [], None

        default_alias = data.get("default_account")
        if not isinstance(default_alias, str) or not default_alias.strip():
            default_alias = None
        else:
            default_alias = default_alias.strip()

        raw_list = data.get("accounts")
        records: list[dict[str, Any]] = []
        if isinstance(raw_list, list):
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                alias = str(item.get("alias") or "").strip()
                if not alias:
                    continue
                is_def = bool(item.get("is_default"))
                if is_def and default_alias is None:
                    default_alias = alias
                records.append({
                    "alias": alias,
                    "provider": str(item.get("provider") or PROVIDER_HUGGINGFACE).strip().lower(),
                    "username": str(item.get("username") or "").strip(),
                    "labels": _normalize_labels(item.get("labels") if isinstance(item.get("labels"), list) else []),
                    "token": str(item.get("token") or "").strip(),
                    "added_at": str(item.get("added_at") or ""),
                    "is_default": is_def,
                })

        # Synchronize is_default with default_alias
        if default_alias:
            matched_default = False
            for rec in records:
                if rec["alias"].lower() == default_alias.lower():
                    rec["is_default"] = True
                    default_alias = rec["alias"]
                    matched_default = True
                else:
                    rec["is_default"] = False
            if not matched_default:
                default_alias = None

        return records, default_alias

    def _save_raw(self, records: list[dict[str, Any]], default_alias: str | None) -> None:
        if default_alias:
            for rec in records:
                rec["is_default"] = rec["alias"].lower() == default_alias.lower()
        else:
            for rec in records:
                rec["is_default"] = False

        payload = {
            "version": 1,
            "default_account": default_alias,
            "accounts": records,
        }
        _atomic_write_secret_json(self.accounts_path, payload)

    def list_accounts(self) -> list[dict[str, Any]]:
        """Return sanitized list of stored Hugging Face accounts (never raw tokens)."""
        records, default_alias = self._load_raw()
        return [_sanitize_account(rec, default_alias) for rec in records]

    def upsert_account(
        self,
        alias: str,
        token: str | None = None,
        *,
        token_env: str | None = None,
        username: str = "",
        labels: list[str] | None = None,
        make_default: bool = False,
        provider: str = PROVIDER_HUGGINGFACE,
    ) -> dict[str, Any]:
        """Add or update a named Hugging Face account and return sanitized metadata."""
        clean_alias = str(alias or "").strip()
        if not clean_alias:
            raise ValueError("Account alias must be a non-empty string.")
        if any(ch in clean_alias for ch in ("\n", "\r", "\t")):
            raise ValueError("Account alias must not contain control characters.")

        clean_provider = str(provider or PROVIDER_HUGGINGFACE).strip().lower()
        if clean_provider not in (PROVIDER_HUGGINGFACE, "hf"):
            raise ValueError(f"Unsupported provider '{provider}'. Only 'huggingface' is supported.")
        clean_provider = PROVIDER_HUGGINGFACE

        resolved_token: str | None = None
        if token is not None and str(token).strip():
            resolved_token = str(token).strip()
        elif token_env is not None and str(token_env).strip():
            env_key = str(token_env).strip()
            env_val = (os.environ.get(env_key) or "").strip()
            if not env_val:
                raise ValueError(f"Environment variable '{env_key}' is not set or empty.")
            resolved_token = env_val

        records, default_alias = self._load_raw()
        existing: dict[str, Any] | None = None
        for rec in records:
            if rec["alias"].lower() == clean_alias.lower():
                existing = rec
                break

        now = _utc_now_iso()
        if existing is not None:
            if resolved_token is not None:
                existing["token"] = resolved_token
            if username is not None and str(username).strip():
                existing["username"] = str(username).strip()
            if labels is not None:
                existing["labels"] = _normalize_labels(list(existing.get("labels") or []) + list(labels))
            existing["provider"] = clean_provider
            if make_default or default_alias is None:
                default_alias = existing["alias"]
            target = existing
        else:
            if not resolved_token:
                raise ValueError("A Hugging Face token is required when adding a new account.")
            is_first = len(records) == 0
            should_default = bool(make_default or is_first or default_alias is None)
            target = {
                "alias": clean_alias,
                "provider": clean_provider,
                "username": str(username or "").strip(),
                "labels": _normalize_labels(labels),
                "token": resolved_token,
                "added_at": now,
                "is_default": should_default,
            }
            records.append(target)
            if should_default:
                default_alias = clean_alias

        self._save_raw(records, default_alias)
        return _sanitize_account(target, default_alias)

    def set_default_account(self, account: str) -> dict[str, Any]:
        """Set the default stored account by alias, username, or label."""
        records, _ = self._load_raw()
        found = _match_account(records, account)
        if not found:
            raise AccountNotFoundError(f"Account '{account}' not found.")
        default_alias = found["alias"]
        self._save_raw(records, default_alias)
        return _sanitize_account(found, default_alias)

    def add_label(self, account: str, label: str) -> dict[str, Any]:
        """Attach a lookup label (e.g. 'personal', 'work', 'court') to an account."""
        clean_label = str(label or "").strip()
        if not clean_label:
            raise ValueError("Label must be a non-empty string.")
        records, default_alias = self._load_raw()
        found = _match_account(records, account)
        if not found:
            raise AccountNotFoundError(f"Account '{account}' not found.")
        found["labels"] = _normalize_labels(list(found.get("labels") or []) + [clean_label])
        self._save_raw(records, default_alias)
        return _sanitize_account(found, default_alias)

    def remove_label(self, account: str, label: str) -> dict[str, Any]:
        """Remove a lookup label from an account."""
        clean_label = str(label or "").strip().lower()
        if not clean_label:
            raise ValueError("Label must be a non-empty string.")
        records, default_alias = self._load_raw()
        found = _match_account(records, account)
        if not found:
            raise AccountNotFoundError(f"Account '{account}' not found.")
        found["labels"] = [
            lbl for lbl in (found.get("labels") or []) if str(lbl).strip().lower() != clean_label
        ]
        self._save_raw(records, default_alias)
        return _sanitize_account(found, default_alias)

    def remove_account(self, account: str) -> dict[str, Any]:
        """Remove an account by alias, username, or label. Promotes next account if default."""
        records, default_alias = self._load_raw()
        found = _match_account(records, account)
        if not found:
            raise AccountNotFoundError(f"Account '{account}' not found.")
        removed_alias = found["alias"]
        remaining = [rec for rec in records if rec["alias"].lower() != removed_alias.lower()]
        new_default = default_alias
        if default_alias and default_alias.lower() == removed_alias.lower():
            new_default = remaining[0]["alias"] if remaining else None
        self._save_raw(remaining, new_default)
        return {
            "removed": True,
            "alias": removed_alias,
            "default_account": new_default,
            "remaining_count": len(remaining),
        }

    def resolve_hf_token_details(
        self,
        account: str | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Resolve `(token, source, matched_alias)` following strict 5-tier priority.

        Priority:
        1) Explicit `account` or `ROSHI_ACCOUNT` / `AGY_ACCOUNT` matching alias, username, or label.
        2) Active `os.environ` (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACE_TOKEN`).
        3) Default stored account in `~/.roshi-transcription-mcp/accounts.json`.
        4) Shared fallback from `~/.roshi-model-manager-mcp/accounts.json` (default HF account).
        5) Safe key-value fallback from `~/.env`.
        """
        records, default_alias = self._load_raw()
        mm_path = self.model_manager_state_dir / "accounts.json"

        # 1) Explicit account or ROSHI_ACCOUNT / AGY_ACCOUNT
        selector = (
            (account or "").strip()
            or (os.environ.get("ROSHI_ACCOUNT") or "").strip()
            or (os.environ.get("AGY_ACCOUNT") or "").strip()
            or None
        )
        if selector:
            matched = _match_account(records, selector)
            if matched and matched.get("token"):
                return str(matched["token"]), f"store:{matched['alias']}", str(matched["alias"])
            mm_records, _ = _load_external_hf_accounts(mm_path)
            mm_matched = _match_account(mm_records, selector)
            if mm_matched and mm_matched.get("token"):
                return (
                    str(mm_matched["token"]),
                    f"model_manager:{mm_matched['alias']}",
                    str(mm_matched["alias"]),
                )

        # 2) Active process environment (picks up Antigravity auth.json delivery & shell exports)
        for env_key in HF_ENV_VARS:
            val = (os.environ.get(env_key) or "").strip()
            if val:
                return val, f"env:{env_key}", None

        # 3) Default stored account in ~/.roshi-transcription-mcp/accounts.json
        if records:
            if default_alias:
                for rec in records:
                    if rec["alias"].lower() == default_alias.lower() and rec.get("token"):
                        return str(rec["token"]), f"store:{rec['alias']}", str(rec["alias"])
            for rec in records:
                if rec.get("is_default") and rec.get("token"):
                    return str(rec["token"]), f"store:{rec['alias']}", str(rec["alias"])
            for rec in records:
                if rec.get("token"):
                    return str(rec["token"]), f"store:{rec['alias']}", str(rec["alias"])

        # 4) Shared fallback from ~/.roshi-model-manager-mcp/accounts.json
        mm_records, mm_default = _load_external_hf_accounts(mm_path)
        if mm_records:
            if mm_default:
                for rec in mm_records:
                    if rec["alias"].lower() == mm_default.lower() and rec.get("token"):
                        return (
                            str(rec["token"]),
                            f"model_manager:{rec['alias']}",
                            str(rec["alias"]),
                        )
            for rec in mm_records:
                if rec.get("is_default") and rec.get("token"):
                    return (
                        str(rec["token"]),
                        f"model_manager:{rec['alias']}",
                        str(rec["alias"]),
                    )
            for rec in mm_records:
                if rec.get("token"):
                    return (
                        str(rec["token"]),
                        f"model_manager:{rec['alias']}",
                        str(rec["alias"]),
                    )

        # 4b) Shared Roshi Environment PKCE OAuth vault (~/.roshi-environment-mcp/hf_auth.json)
        env_hf_path = Path.home() / ".roshi-environment-mcp" / "hf_auth.json"
        if env_hf_path.exists():
            try:
                rec = json.loads(env_hf_path.read_text(encoding="utf-8"))
                if isinstance(rec, dict):
                    exp = rec.get("expires_at")
                    expired = bool(exp and time.time() >= float(exp))
                    tok = str(rec.get("access_token") or "").strip()
                    if tok and not expired:
                        uname = (rec.get("user") or {}).get("preferred_username") or "oauth"
                        return tok, f"roshi_env_oauth:{uname}", str(uname)
            except Exception:
                pass

        # 5) Safe key-value fallback from ~/.env
        dotenv_vals = _parse_dotenv_file(self.dotenv_path)
        for env_key in HF_ENV_VARS:
            val = (dotenv_vals.get(env_key) or "").strip()
            if val:
                return val, f"dotenv:{env_key}", None

        return None, None, None

    def resolve_hf_token(self, account: str | None = None) -> str | None:
        """Resolve the active Hugging Face token for internal subprocess injection only."""
        token, _source, _alias = self.resolve_hf_token_details(account=account)
        return token

    def get_status(self, account: str | None = None) -> dict[str, Any]:
        """Return safe account inventory and resolution status (never raw tokens)."""
        records, default_alias = self._load_raw()
        sanitized = [_sanitize_account(rec, default_alias) for rec in records]
        token, source, active_alias = self.resolve_hf_token_details(account=account)
        return {
            "provider": PROVIDER_HUGGINGFACE,
            "state_path": str(self.accounts_path),
            "default_account": default_alias,
            "account_count": len(sanitized),
            "accounts": sanitized,
            "hf_token_configured": bool(token),
            "active_source": source,
            "active_account": active_alias,
            "active_token_preview": mask_secret(token) if token else None,
        }


# ----------------------------------------------------------------------
# Module-level convenience functions (default AccountStore)
# ----------------------------------------------------------------------


def list_accounts(state_dir: Path | None = None) -> list[dict[str, Any]]:
    return AccountStore(state_dir=state_dir).list_accounts()


def upsert_account(
    alias: str,
    token: str | None = None,
    *,
    token_env: str | None = None,
    username: str = "",
    labels: list[str] | None = None,
    make_default: bool = False,
    provider: str = PROVIDER_HUGGINGFACE,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    return AccountStore(state_dir=state_dir).upsert_account(
        alias,
        token,
        token_env=token_env,
        username=username,
        labels=labels,
        make_default=make_default,
        provider=provider,
    )


def set_default_account(account: str, *, state_dir: Path | None = None) -> dict[str, Any]:
    return AccountStore(state_dir=state_dir).set_default_account(account)


def add_label(account: str, label: str, *, state_dir: Path | None = None) -> dict[str, Any]:
    return AccountStore(state_dir=state_dir).add_label(account, label)


def remove_label(account: str, label: str, *, state_dir: Path | None = None) -> dict[str, Any]:
    return AccountStore(state_dir=state_dir).remove_label(account, label)


def remove_account(account: str, *, state_dir: Path | None = None) -> dict[str, Any]:
    return AccountStore(state_dir=state_dir).remove_account(account)


def resolve_hf_token(account: str | None = None, *, state_dir: Path | None = None) -> str | None:
    return AccountStore(state_dir=state_dir).resolve_hf_token(account=account)


def resolve_hf_token_details(
    account: str | None = None,
    *,
    state_dir: Path | None = None,
) -> tuple[str | None, str | None, str | None]:
    return AccountStore(state_dir=state_dir).resolve_hf_token_details(account=account)


def get_account_status(account: str | None = None, *, state_dir: Path | None = None) -> dict[str, Any]:
    return AccountStore(state_dir=state_dir).get_status(account=account)


def build_hf_subprocess_env(
    account: str | None = None,
    *,
    base_env: dict[str, str] | None = None,
    state_dir: Path | None = None,
) -> dict[str, str]:
    """Build a subprocess environment dict with resolved HF_TOKEN injected when available."""
    sub_env = dict(os.environ if base_env is None else base_env)
    token = resolve_hf_token(account=account, state_dir=state_dir)
    if token:
        sub_env["HF_TOKEN"] = token
        sub_env["HUGGING_FACE_HUB_TOKEN"] = token
    return sub_env
