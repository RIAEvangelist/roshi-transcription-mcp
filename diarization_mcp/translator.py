"""100% local multilingual transcript translation & bilingual formatting helpers.

Preserves untouched original (`raw_text` / `turns.json`) source records, delegates
automated translation only to an already-running local LLM discovered via
Roshi Environment / Model Manager (never silently calling third-party cloud APIs
or fabricating fake translations offline), and prepares bilingual/translated turns
for PDF, DOCX, Court TXT/MD, Timestamped Review MD, and SRT/VTT outputs.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import ssl
import urllib.request
from pathlib import Path
from typing import Any


SUPPORTED_TRANSLATION_LANGUAGES: dict[str, dict[str, Any]] = {
    "en": {"name": "English", "native": "English", "rtl": False},
    "es": {"name": "Spanish", "native": "Español", "rtl": False},
    "zh": {"name": "Chinese (Simplified)", "native": "简体中文", "rtl": False},
    "hi": {"name": "Hindi", "native": "हिन्दी", "rtl": False},
    "ar": {"name": "Arabic", "native": "العربية", "rtl": True},
    "pt": {"name": "Portuguese", "native": "Português", "rtl": False},
    "fr": {"name": "French", "native": "Français", "rtl": False},
    "ja": {"name": "Japanese", "native": "日本語", "rtl": False},
    "de": {"name": "German", "native": "Deutsch", "rtl": False},
    "ko": {"name": "Korean", "native": "한국어", "rtl": False},
    "vi": {"name": "Vietnamese", "native": "Tiếng Việt", "rtl": False},
    "tl": {"name": "Tagalog", "native": "Tagalog", "rtl": False},
    "ru": {"name": "Russian", "native": "Русский", "rtl": False},
    "uk": {"name": "Ukrainian", "native": "Українська", "rtl": False},
    "it": {"name": "Italian", "native": "Italiano", "rtl": False},
    "nl": {"name": "Dutch", "native": "Nederlands", "rtl": False},
    "pl": {"name": "Polish", "native": "Polski", "rtl": False},
    "tr": {"name": "Turkish", "native": "Türkçe", "rtl": False},
    "id": {"name": "Indonesian", "native": "Bahasa Indonesia", "rtl": False},
}

_LANGUAGE_NAME_ALIASES: dict[str, str] = {
    "english": "en",
    "spanish": "es",
    "espanol": "es",
    "español": "es",
    "chinese": "zh",
    "mandarin": "zh",
    "hindi": "hi",
    "arabic": "ar",
    "portuguese": "pt",
    "french": "fr",
    "francais": "fr",
    "français": "fr",
    "japanese": "ja",
    "german": "de",
    "deutsch": "de",
    "korean": "ko",
    "vietnamese": "vi",
    "tagalog": "tl",
    "filipino": "tl",
    "fil": "tl",
    "russian": "ru",
    "ukrainian": "uk",
    "italian": "it",
    "dutch": "nl",
    "polish": "pl",
    "turkish": "tr",
    "indonesian": "id",
}


def normalize_language_code(language: str | None) -> tuple[str, str, bool]:
    """Normalize a BCP-47 tag or language name -> `(code, display_name, is_rtl)`."""
    raw = str(language or "").strip()
    if not raw:
        raise ValueError("target_language is required.")
    low = raw.lower().replace("_", "-")
    if low in _LANGUAGE_NAME_ALIASES:
        code = _LANGUAGE_NAME_ALIASES[low]
    else:
        primary = low.split("-", 1)[0]
        code = _LANGUAGE_NAME_ALIASES.get(primary, primary)
    info = SUPPORTED_TRANSLATION_LANGUAGES.get(code)
    if info:
        return code, str(info["name"]), bool(info["rtl"])
    safe_code = re.sub(r"[^a-z0-9-]+", "-", low).strip("-") or "custom"
    return safe_code, raw, safe_code in {"ar", "he", "fa", "ur"}


def discover_running_local_llm() -> dict[str, Any] | None:
    """Discover an already-running local LLM from Roshi Environment or Model Manager."""
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl._create_unverified_context()),
    )
    urls = (
        "https://roshi.env.local/api/v1/models/status",
        "http://127.0.0.1:8795/api/v1/models/status",
        "https://roshi.models.local/api/v1/status",
        "http://127.0.0.1:8794/api/v1/status",
    )
    for url in urls:
        try:
            with opener.open(urllib.request.Request(url, method="GET"), timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            continue
        for item in models:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status") or ("running" if item.get("running") else "")).lower()
            if status not in ("running", "ready", "loaded", "online"):
                continue
            ep = str(item.get("endpoint") or item.get("base_url") or "").strip().rstrip("/")
            if not ep and item.get("port"):
                ep = f"http://127.0.0.1:{int(item['port'])}"
            role = str(item.get("role") or item.get("kind") or "llm").lower()
            mname = str(item.get("served_model") or item.get("model_id") or item.get("name") or "").strip()
            if ep and mname and ("llm" in role or "chat" in role or "text" in role or role == ""):
                return {
                    "endpoint": ep,
                    "model": mname,
                    "display_name": str(item.get("display_name") or item.get("name") or mname),
                }
    return None


def _extract_json_payload(raw_text: str) -> dict[str, Any] | list[Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    for loader_txt in (text,):
        try:
            parsed = json.loads(loader_txt)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        s, e = text.find(open_c), text.rfind(close_c)
        if s != -1 and e > s:
            try:
                parsed = json.loads(text[s : e + 1])
                if isinstance(parsed, (dict, list)):
                    return parsed
            except Exception:
                continue
    return None


def _call_local_llm_translate_batch(
    llm: dict[str, Any],
    batch: list[dict[str, Any]],
    *,
    source_language: str,
    target_code: str,
    target_name: str,
    timeout: float = 90.0,
) -> dict[str, str]:
    ep = str(llm["endpoint"]).rstrip("/")
    chat_url = (
        ep
        if ep.endswith("/chat/completions")
        else (f"{ep}/v1/chat/completions" if not ep.endswith("/v1") else f"{ep}/chat/completions")
    )
    src_note = source_language if source_language and source_language != "auto" else "auto-detected source language"
    system_prompt = (
        "You are a precise legal and courtroom transcript translator inside Roshi's Transcription MCP.\n"
        f"Translate every turn verbatim from {src_note} into {target_name} ({target_code}).\n"
        "Strict accuracy rules:\n"
        "- Preserve exact legal meaning, names, numbers, dates, case numbers, exhibits, and speaker register.\n"
        "- Never summarize, skip, add commentary, fabricate testimony, or alter facts.\n"
        "- Return ONLY valid JSON matching: "
        '{"translations": {"T0001": "translated text", ...}}'
    )
    items_payload = [
        {"turn_id": str(t.get("turn_id") or f"T{idx + 1:04d}"), "text": str(t.get("text") or "")}
        for idx, t in enumerate(batch)
    ]
    payload = {
        "model": llm["model"],
        "temperature": 0.1,
        "max_tokens": max(1000, len(batch) * 260),
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps({"turns": items_payload}, ensure_ascii=False)},
        ],
    }
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl._create_unverified_context()),
    )
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = str(body["choices"][0]["message"].get("content") or "").strip()
    parsed = _extract_json_payload(content)
    if isinstance(parsed, dict):
        inner = parsed.get("translations") if isinstance(parsed.get("translations"), dict) else parsed
        if isinstance(inner, dict):
            return {str(k): str(v).strip() for k, v in inner.items() if str(v or "").strip()}
    if isinstance(parsed, list) and len(parsed) == len(batch):
        out: dict[str, str] = {}
        for idx, val in enumerate(parsed):
            tid = str(batch[idx].get("turn_id") or f"T{idx + 1:04d}")
            if isinstance(val, dict):
                txt = str(val.get("translated_text") or val.get("text") or "").strip()
                k_tid = str(val.get("turn_id") or tid)
                if txt:
                    out[k_tid] = txt
            elif str(val or "").strip():
                out[tid] = str(val).strip()
        return out
    return {}


def compute_turns_sha256(turns: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        [{"turn_id": t.get("turn_id"), "text": t.get("text")} for t in turns],
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def translate_turns(
    turns: list[dict[str, Any]],
    target_language: str,
    *,
    source_language: str = "auto",
    translations: dict[str, str] | list[str] | None = None,
    translated_by: str | None = None,
    batch_size: int = 12,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Translate transcript turns using supplied map/list or an active local LLM."""
    code, name, is_rtl = normalize_language_code(target_language)
    src_sha = compute_turns_sha256(turns)

    turn_map: dict[str, str] = {}
    provider = "supplied"
    model_used = None

    if translations is not None:
        if isinstance(translations, dict):
            for idx, t in enumerate(turns):
                tid = str(t.get("turn_id") or f"T{idx + 1:04d}")
                val = translations.get(tid)
                if val is None and str(idx) in translations:
                    val = translations[str(idx)]
                if val is not None and str(val).strip():
                    turn_map[tid] = str(val).strip()
        elif isinstance(translations, list):
            for idx, t in enumerate(turns):
                tid = str(t.get("turn_id") or f"T{idx + 1:04d}")
                if idx < len(translations) and str(translations[idx] or "").strip():
                    turn_map[tid] = str(translations[idx]).strip()
        else:
            raise ValueError("translations must be a dict mapping turn_id -> text or a list aligned to turns.")
    else:
        llm = discover_running_local_llm()
        if not llm:
            return {
                "status": "model_unavailable",
                "target_language": code,
                "target_language_name": name,
                "rtl": is_rtl,
                "error": (
                    "No running local LLM found in Roshi Model Manager (https://roshi.models.local/) "
                    "or Roshi Environment (https://roshi.env.local/), and no explicit translations were provided."
                ),
                "remediation": (
                    "Start a local LLM in Roshi Model Manager (https://roshi.models.local/) "
                    "or supply explicit segment translations."
                ),
            }
        provider = "local_llm"
        model_used = llm.get("display_name") or llm.get("model")
        step = max(1, min(32, int(batch_size)))
        for start_i in range(0, len(turns), step):
            chunk = [t for t in turns[start_i : start_i + step] if str(t.get("text") or "").strip()]
            if not chunk:
                continue
            try:
                batch_res = _call_local_llm_translate_batch(
                    llm,
                    chunk,
                    source_language=source_language,
                    target_code=code,
                    target_name=name,
                    timeout=timeout,
                )
            except Exception as exc:
                return {
                    "status": "translation_error",
                    "target_language": code,
                    "target_language_name": name,
                    "model": model_used,
                    "error": f"Local LLM translation request failed: {exc}",
                }
            turn_map.update(batch_res)

    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries: dict[str, dict[str, Any]] = {}
    missing_turns: list[str] = []
    for idx, t in enumerate(turns):
        tid = str(t.get("turn_id") or f"T{idx + 1:04d}")
        src_txt = str(t.get("text") or "").strip()
        tr_txt = str(turn_map.get(tid) or "").strip()
        if src_txt and not tr_txt:
            missing_turns.append(tid)
        entries[tid] = {
            "turn_id": tid,
            "source_text": src_txt,
            "translated_text": tr_txt,
        }

    if provider == "local_llm" and turns and len(missing_turns) == len([t for t in turns if str(t.get("text") or "").strip()]):
        return {
            "status": "translation_error",
            "target_language": code,
            "target_language_name": name,
            "model": model_used,
            "error": "Local LLM returned no valid translations for any transcript turns.",
        }

    return {
        "status": "ok",
        "source_sha256": src_sha,
        "source_language": source_language or "auto",
        "target_language": code,
        "target_language_name": name,
        "rtl": is_rtl,
        "provider": provider,
        "model": model_used,
        "translated_by": translated_by or (f"Local LLM ({model_used})" if model_used else "Supplied Translation Draft"),
        "translated_utc": now,
        "turn_count": len(entries),
        "translated_count": sum(1 for v in entries.values() if v["translated_text"]),
        "missing_turns": missing_turns,
        "turn_translations": entries,
    }


def apply_translation_to_turns(
    turns: list[dict[str, Any]],
    translation_payload: dict[str, Any],
    *,
    bilingual_mode: str = "bilingual",
) -> list[dict[str, Any]]:
    """Return non-mutating turn copies annotated for `source_only`, `bilingual`, or `translated_only` rendering."""
    mode = str(bilingual_mode or "bilingual").strip().lower()
    if mode not in ("source_only", "bilingual", "translated_only"):
        raise ValueError("bilingual_mode must be one of: source_only, bilingual, translated_only.")

    entries = translation_payload.get("turn_translations") or {}
    t_code = str(translation_payload.get("target_language") or "").upper()
    s_code = str(translation_payload.get("source_language") or "SRC").upper()
    out: list[dict[str, Any]] = []
    for idx, t in enumerate(turns):
        tid = str(t.get("turn_id") or f"T{idx + 1:04d}")
        rec = dict(t)
        tr_entry = entries.get(tid) or {}
        src_txt = str(t.get("text") or tr_entry.get("source_text") or "").strip()
        tr_txt = str(tr_entry.get("translated_text") or "").strip()
        rec["source_language"] = s_code
        rec["target_language"] = t_code
        rec["source_text"] = src_txt
        rec["translated_text"] = tr_txt
        rec["bilingual_mode"] = mode
        if mode == "translated_only" and tr_txt:
            rec["text"] = tr_txt
        elif mode == "bilingual":
            rec["text"] = src_txt
        out.append(rec)
    return out


def save_translation_artifact(job_dir: Path, payload: dict[str, Any]) -> Path:
    code = str(payload.get("target_language") or "tr").strip().lower()
    out_path = job_dir / "translations" / f"{code}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def load_translation_artifact(job_dir: Path, target_language: str) -> dict[str, Any] | None:
    code, _, _ = normalize_language_code(target_language)
    cand = job_dir / "translations" / f"{code}.json"
    if not cand.is_file():
        return None
    return json.loads(cand.read_text(encoding="utf-8"))
