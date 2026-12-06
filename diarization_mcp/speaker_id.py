"""Speaker identification by name, title, or both for Roshi's Diarization MCP.

Combines:
1. Self-introduction extraction ("My name is ...", "I am a retired Superior Court judge",
   "This is George Davis calling", "Eric Riviera-Jurado, counsel for ...")
2. Direct-address -> next-turn response pairing ("Ms. Borges, any objection?" -> next speaker)
3. Courtroom / institutional role signals (THE COURT, THE CLERK, THE REPORTER, COUNSEL, etc.)
4. Optional user-supplied roster / appearances / minute-order matching
5. Contradiction / mixed-cluster detection (prevents blindly mapping a mixed diarization
   cluster that contains both judicial speech and "Your Honor" replies)
"""

from __future__ import annotations

import json
import re
import ssl
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Canonical MCP System Control Prompt for contextual speaker identification (name, title, or both).
# Governs both local LLM inference passes (via Roshi Environment / Model Manager) and AI agents
# orchestrating transcription / diarization jobs.
SPEAKER_INFERENCE_SYSTEM_PROMPT = (
    "You are an objective forensic & conversational speaker-identification analyst inside Roshi's Transcription MCP. "
    "You MUST always do your best to infer the name, title/role, or both for every speaker cluster based on full context: "
    "spoken self-introductions (including first-name-only intros like 'Hi, I'm Brandon' or 'Thank you for calling X, this is Sarah'), "
    "greetings and direct-address reply pairing across nearby turns ('Hey Isaac, how are you?' -> replying cluster), "
    "courtroom/legal/police/medical/counseling/family/customer-service role cues (e.g., Judge, Court Clerk, Attorney/Counsel, "
    "Officer/Dispatcher, Doctor/Clinician, Therapist/Advisor, Representative/Intake, Father/Mother/Parent), "
    "recording title/metadata, and any supplied roster. "
    "Never leave a speaker as a generic placeholder ('SPEAKER 1', 'D1') when conversational context supports an honest "
    "inferred name, title/role, or both (e.g. 'Brandon', 'Isaac (Advisor)', 'Officer Ramirez', 'THE COURT', 'Intake Representative'). "
    "CRITICAL DIRECTIONALITY RULE: When cluster X greets or addresses someone by name (e.g. X says 'Hey Isaac, how are you?'), "
    "that name ('Isaac') belongs to the OTHER cluster replying to X — NEVER to cluster X itself! "
    "Never fabricate a proper name that is not spoken, directly addressed, or supplied in metadata/roster; when only a role/title "
    "is supported by context, provide that accurate role/title and cite exact turn evidence."
)


HONORIFICS = {
    "mr": "MR.",
    "mr.": "MR.",
    "ms": "MS.",
    "ms.": "MS.",
    "mrs": "MRS.",
    "mrs.": "MRS.",
    "miss": "MISS",
    "dr": "DR.",
    "dr.": "DR.",
    "doctor": "DR.",
    "judge": "JUDGE",
    "hon": "HON.",
    "hon.": "HON.",
    "honorable": "HON.",
    "commissioner": "COMMISSIONER",
    "justice": "JUSTICE",
    "magistrate": "MAGISTRATE",
    "officer": "OFFICER",
    "deputy": "DEPUTY",
    "detective": "DETECTIVE",
    "sergeant": "SERGEANT",
    "sgt": "SGT.",
    "sgt.": "SGT.",
    "lieutenant": "LT.",
    "lt": "LT.",
    "lt.": "LT.",
    "captain": "CAPT.",
    "capt": "CAPT.",
    "capt.": "CAPT.",
    "chief": "CHIEF",
    "prof": "PROF.",
    "prof.": "PROF.",
    "professor": "PROF.",
    "attorney": "ATTORNEY",
    "counsel": "COUNSEL",
}

NON_NAME_WORDS = {
    "the", "a", "an", "my", "your", "our", "this", "that", "here", "there", "yes", "no",
    "okay", "ok", "well", "good", "morning", "afternoon", "evening", "ma", "am", "sir",
    "honor", "court", "judge", "counsel", "please", "thank", "you", "calling", "speaking",
    "representing", "present", "today", "in", "for", "from", "with", "on", "of", "and",
    "retired", "superior", "temporary", "assigned", "pro", "per", "se", "not", "just",
    "going", "trying", "asking", "saying", "sorry", "hi", "hello", "hey", "everyone",
    "really", "actually", "literally", "fine", "great", "sure", "maybe", "doing", "ready",
    "yeah", "yep", "yup", "nope", "nah", "uh", "um", "man", "dude", "bro", "guys", "folks",
    "honestly", "seriously", "probably", "definitely", "absolutely", "exactly", "anyway",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december",
}

# Everyday, legal, police, medical, counseling, family & service contextual role heuristics
_CONTEXTUAL_ROLE_PATTERNS: list[tuple[re.Pattern[str], str, str, float, str]] = [
    (
        re.compile(
            r"\b(thank you for calling|how can i help you|how may i (?:help|assist|direct)|"
            r"this call (?:is|may be) recorded|recorded line|can i get your (?:account|case|policy|order) number|"
            r"let me pull up your (?:account|file|record)|transfer you to|billing department|cancel(?:lation)? department)\b",
            re.IGNORECASE,
        ),
        "Representative",
        "Representative",
        4.5,
        "institutional call-handling phrasing",
    ),
    (
        re.compile(
            r"\b(police department|this is dispatch|we can send an officer|badge number|watch commander|"
            r"precinct \d+|incident report number|internal affairs|law enforcement|officer on duty)\b",
            re.IGNORECASE,
        ),
        "Police / Dispatch",
        "Officer / Dispatcher",
        5.0,
        "law-enforcement / dispatch phrasing",
    ),
    (
        re.compile(
            r"\b(my client|opposing counsel|on behalf of my client|our firm|retainer agreement|"
            r"i will file (?:a |an )?(?:motion|ex parte|subpoena|brief)|legal representation|"
            r"attorney[- ]client|discovery request)\b",
            re.IGNORECASE,
        ),
        "Counsel",
        "Attorney",
        5.0,
        "legal counsel phrasing",
    ),
    (
        re.compile(
            r"\b(what is it that you feel like i can do|how are you (?:coping|holding up|feeling)|"
            r"let's talk through|safety plan|support session|advocate|as your counselor|as your therapist)\b",
            re.IGNORECASE,
        ),
        "Advisor / Counselor",
        "Advisor / Counselor",
        4.0,
        "counseling / advisory phrasing",
    ),
    (
        re.compile(
            r"\b(your prescription|dosage|milligrams|diagnosis|lab results|your symptoms|"
            r"follow[- ]up appointment|medical chart|let's schedule your (?:exam|scan|visit))\b",
            re.IGNORECASE,
        ),
        "Clinician",
        "Doctor / Clinician",
        4.5,
        "clinical / medical phrasing",
    ),
    (
        re.compile(
            r"\b(supervised visitation|visitation (?:report|notes|supervisor)|monitoring the visit|"
            r"exchange location|pick[- ]up and drop[- ]off)\b",
            re.IGNORECASE,
        ),
        "Visitation Supervisor",
        "Supervisor",
        4.0,
        "visitation supervision phrasing",
    ),
]


def _extract_llm_json(raw_text: str) -> dict[str, Any] | None:
    """Strip <think>...</think> reasoning blocks and code fences, then parse outer JSON object."""
    text = str(raw_text or "").strip()
    if not text:
        return None
    # Strip Qwen / DeepSeek / reasoning-model thinking tags
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    # Handle unclosed <think> if model hit token limit before closing tag
    if "<think>" in text.lower() and "</think>" not in text.lower():
        after = re.split(r"</think>", text, flags=re.I)[-1]
        text = after.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    # Fallback: locate outermost JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _is_codec_or_non_chat_model(inst: dict[str, Any]) -> bool:
    name = " ".join(
        str(inst.get(k) or "") for k in ("display_name", "model_id", "api_model", "file_path")
    ).lower()
    return any(tok in name for tok in ("codec", "nanocodec", "magpie", "kokoro", "diarization", "parakeet", "whisper"))


def _discover_running_local_llm() -> dict[str, str] | None:
    """Query Roshi Environment / Model Manager for any currently running local OpenAI-compatible LLM."""
    ctx = ssl._create_unverified_context()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ctx),
    )
    candidates: list[dict[str, str]] = []
    for url in (
        "https://roshi.env.local/api/v1/models/status",
        "https://roshi.models.local/api/v1/status",
    ):
        try:
            with opener.open(url, timeout=12.0) as resp:
                if resp.status != 200:
                    continue
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        instances = data.get("managed_instances") or data.get("instances") or []
        for inst in instances:
            if not isinstance(inst, dict) or _is_codec_or_non_chat_model(inst):
                continue
            status = str(inst.get("status") or "running").lower()
            if status in ("stopped", "error", "failed", "exited"):
                continue
            mod = str(inst.get("modality") or "").lower()
            tags = [str(t).lower() for t in (inst.get("task_tags") or [])]
            if mod in ("llm", "chat", "text") or any(t in ("llm", "chat", "summarize") for t in tags):
                ep = str(
                    inst.get("endpoint_url") or inst.get("endpoint") or inst.get("base_url") or inst.get("url") or ""
                ).rstrip("/")
                if ep:
                    candidates.append(
                        {
                            "endpoint": ep,
                            "model": str(inst.get("api_model") or inst.get("model_name") or inst.get("model_id") or inst.get("display_name") or "local"),
                            "display_name": str(inst.get("model_name") or inst.get("display_name") or inst.get("model_id") or "Local LLM"),
                        }
                    )
        if candidates:
            # Prefer flagship reasoning models (Qwen3.8 / Gemma 4 / larger) when multiple are running
            candidates.sort(
                key=lambda c: (
                    1 if any(k in c["display_name"].lower() for k in ("qwen3.8", "qwen3.6", "qwen3.5", "gemma-4", "27b", "31b", "35b")) else 0
                ),
                reverse=True,
            )
            return candidates[0]
    return None


def _build_representative_excerpt(turns: list[dict[str, Any]], max_chars: int = 16000) -> str:
    """Sample opening, middle, and closing turns so long recordings keep full context."""
    total = len(turns)
    if total <= 150:
        indices = list(range(total))
    else:
        mid_start = max(85, total // 2 - 20)
        indices = (
            list(range(0, 85))
            + list(range(mid_start, min(total - 25, mid_start + 40)))
            + list(range(max(0, total - 25), total))
        )
    lines: list[str] = []
    prev_i = -1
    for i in indices:
        if prev_i >= 0 and i > prev_i + 1:
            lines.append(f"... ({i - prev_i - 1} turns omitted) ...")
        prev_i = i
        t = turns[i]
        cid = str(t.get("cluster_id") or "UNASSIGNED")
        txt = " ".join(str(t.get("text") or "").split())
        if txt:
            lines.append(f"#{i + 1} [{cid}] {txt[:260]}")
    return "\n".join(lines)[:max_chars]


def _infer_speakers_via_local_llm(
    turns: list[dict[str, Any]],
    unresolved_clusters: list[str],
    *,
    known_identities: dict[str, dict[str, Any]],
    roster_entries: list[RosterEntry],
    recording_context: str = "",
) -> dict[str, dict[str, Any]]:
    """Ask a running local LLM (via Roshi Model Manager) to infer name/title/role for clusters."""
    if not unresolved_clusters or not turns:
        return {}
    llm = _discover_running_local_llm()
    if not llm:
        return {}
    excerpt = _build_representative_excerpt(turns, max_chars=6500)
    roster_str = ", ".join(
        " ".join(x for x in (e.honorific, e.name, f"({e.role or e.title})" if (e.role or e.title) else "") if x)
        for e in roster_entries
    )
    known_str = ", ".join(
        f"{cid}={info.get('name') or info.get('title') or info.get('role')}"
        for cid, info in known_identities.items()
        if info.get("name") or info.get("title") or info.get("role")
    )
    user_prompt = (
        f"Context: {recording_context or 'Audio recording'}\n"
        f"Roster hints: {roster_str or 'None'}\n"
        f"Already identified: {known_str or 'None'}\n"
        f"Target clusters to identify/refine: {', '.join(unresolved_clusters)}\n\n"
        "Carefully analyze greetings, replies, self-introductions, who asks vs. answers, and professional/legal/personal roles.\n"
        "Never fabricate a proper name that does not appear in the transcript, title, or roster, and never swap clusters.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"reasoning": "2-4 concise sentences tracing which cluster greets whom, who replies, and each speaker\'s actual role", '
        '"clusters": {"<cluster_id>": {"name": "string or null", "title": "string or null", "role": "string or null", '
        '"evidence": "short quote"}}}\n\n'
        "Transcript excerpt:\n" + excerpt
    )
    ep = llm["endpoint"]
    chat_url = ep if ep.endswith("/chat/completions") else (f"{ep}/v1/chat/completions" if not ep.endswith("/v1") else f"{ep}/chat/completions")
    payload = {
        "model": llm["model"],
        "temperature": 0.1,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SPEAKER_INFERENCE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    ctx = ssl._create_unverified_context()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ctx),
    )
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=60.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        content = str(msg.get("content") or "").strip()
        parsed = _extract_llm_json(content)
        if not isinstance(parsed, dict):
            return {}
        if isinstance(parsed.get("clusters"), dict):
            return parsed["clusters"]
        return parsed
    except Exception:
        return {}


@dataclass
class RosterEntry:
    name: str | None = None
    title: str | None = None
    role: str | None = None
    honorific: str | None = None
    affiliation: str | None = None
    court_label: str | None = None
    aliases: list[str] = field(default_factory=list)

    def surname(self) -> str | None:
        if not self.name:
            return None
        parts = [p for p in re.split(r"\s+", self.name.strip()) if p and p.lower().rstrip(".") not in ("jr", "sr", "ii", "iii", "iv", "esq")]
        return parts[-1] if parts else None

    def first_name(self) -> str | None:
        if not self.name:
            return None
        parts = [p for p in re.split(r"\s+", self.name.strip()) if p]
        return parts[0] if parts else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpeakerIdentity:
    cluster_id: str
    court_label: str
    name: str | None = None
    title: str | None = None
    role: str | None = None
    honorific: str | None = None
    affiliation: str | None = None
    confidence: str = "unidentified"  # high, medium, low, manual, unidentified
    source: str = "auto"  # self_intro, direct_address, role_heuristic, roster_match, manual, unidentified
    turn_count: int = 0
    word_count: int = 0
    speaking_seconds: float = 0.0
    mixed_cluster_warning: bool = False
    conflicting_turn_ids: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    sample_quotes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_person_name(raw: str) -> str | None:
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]*\.?", raw.strip())
    cleaned: list[str] = []
    for tok in tokens:
        low = tok.lower().rstrip(".")
        # Reject English contractions like I'll, we'll, you're, he's, don't
        if re.search(r"'(?:ll|re|ve|m|d|s|t)$", low):
            if cleaned:
                break
            continue
        if low in NON_NAME_WORDS or low in HONORIFICS:
            if cleaned:
                break
            continue
        cleaned.append(tok.rstrip(".,;:?!"))
        if len(cleaned) >= 4:
            break
    if not cleaned:
        return None
    # Require at least one capitalized or multi-letter name token
    if all(len(c) == 1 for c in cleaned):
        return None
    return " ".join(c if any(ch.isupper() for ch in c[1:]) else c.capitalize() for c in cleaned)


def parse_roster_hints(
    roster: list[dict[str, Any] | str] | None = None,
    roster_text: str | None = None,
    roster_file: str | Path | None = None,
) -> list[RosterEntry]:
    """Parse structured roster dicts, string hints, or a minute-order/appearances text file."""
    entries: list[RosterEntry] = []

    if roster:
        for item in roster:
            if isinstance(item, dict):
                entries.append(
                    RosterEntry(
                        name=item.get("name"),
                        title=item.get("title"),
                        role=item.get("role"),
                        honorific=item.get("honorific"),
                        affiliation=item.get("affiliation"),
                        court_label=item.get("court_label"),
                        aliases=list(item.get("aliases") or []),
                    )
                )
            elif isinstance(item, str) and item.strip():
                entries.append(_parse_roster_line(item.strip()))

    combined_text = roster_text or ""
    if roster_file:
        p = Path(roster_file).expanduser()
        if p.exists():
            combined_text = combined_text + "\n" + p.read_text(encoding="utf-8", errors="replace")

    if combined_text.strip():
        entries.extend(_extract_roster_from_document_text(combined_text))

    # Deduplicate by normalized name+title
    deduped: list[RosterEntry] = []
    seen: set[tuple[str, str]] = set()
    for e in entries:
        key = ((e.name or "").strip().lower(), (e.title or e.role or "").strip().lower())
        if key == ("", ""):
            continue
        if key not in seen:
            seen.add(key)
            deduped.append(e)
    return deduped


def _parse_roster_line(line: str) -> RosterEntry:
    # Support patterns like "Judge Stephen A. Sillman (Department 21)" or "Brandon Miller - Respondent"
    affiliation: str | None = None
    role: str | None = None
    title: str | None = None
    honorific: str | None = None

    paren = re.search(r"\(([^)]+)\)", line)
    if paren:
        role_hint = paren.group(1).strip()
        line_main = (line[: paren.start()] + " " + line[paren.end() :]).strip()
        if any(k in role_hint.lower() for k in ("dcss", "dept", "department", "firm", "associates", "office", "police")):
            affiliation = role_hint
        else:
            role = role_hint
    elif " - " in line or " — " in line or ": " in line:
        parts = re.split(r"\s+[—-]\s+|:\s+", line, maxsplit=1)
        if any(
            k in parts[0].lower()
            for k in ("judge", "court", "petitioner", "respondent", "counsel", "attorney", "clerk", "reporter", "witness", "dcss", "father", "mother", "plaintiff", "defendant")
        ):
            role = parts[0].strip()
            line_main = parts[1].strip()
        else:
            line_main = parts[0].strip()
            role = parts[1].strip()
    else:
        line_main = line

    words = line_main.split()
    if words and words[0].lower().rstrip(".") in HONORIFICS:
        hon_key = words[0].lower().rstrip(".")
        honorific = HONORIFICS[hon_key]
        if hon_key in ("judge", "hon", "honorable", "commissioner", "justice", "magistrate"):
            title = "Judge" if hon_key in ("judge", "hon", "honorable") else honorific.title()
            role = role or "THE COURT"
        elif hon_key in ("dr", "doctor", "officer", "deputy", "detective", "sergeant", "sgt", "professor", "prof"):
            title = honorific.rstrip(".").title()
        line_main = " ".join(words[1:]).strip()

    name = line_main or None
    return RosterEntry(
        name=name,
        title=title or role,
        role=role,
        honorific=honorific,
        affiliation=affiliation,
    )


def _extract_roster_from_document_text(text: str) -> list[RosterEntry]:
    found: list[RosterEntry] = []
    # Match judicial headers: "HON. HEIDI K. WHILDEN, JUDGE" / "Judge Stephen A. Sillman"
    for m in re.finditer(
        r"(?i:\b(?:hon\.|honorable|judge|commissioner))\s+([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3})",
        text,
    ):
        raw_j = m.group(1).strip().rstrip(",")
        norm_j = " ".join(w.capitalize() if w.isupper() and len(w) > 2 else w for w in raw_j.split())
        found.append(
            RosterEntry(
                name=norm_j,
                title="Judge",
                role="THE COURT",
                honorific="HON.",
            )
        )

    # Match labeled lines in minute orders / appearances: "Petitioner: ...", "Respondent: ...", "Clerk: ..."
    role_patterns = [
        (r"(?im)^\s*(?:For\s+the\s+)?Petitioner(?:'s\s+Counsel)?\s*[:\-]\s*(.+)$", "Petitioner"),
        (r"(?im)^\s*(?:For\s+the\s+)?Respondent(?:'s\s+Counsel)?\s*[:\-]\s*(.+)$", "Respondent"),
        (r"(?im)^\s*(?:For\s+)?DCSS\s*[:\-]\s*(.+)$", "DCSS Counsel"),
        (r"(?im)^\s*(?:Court\s+)?Clerk\s*[:\-]\s*(.+)$", "Court Clerk"),
        (r"(?im)^\s*(?:Court\s+)?Reporter\s*[:\-]\s*(.+)$", "Court Reporter"),
        (r"(?im)^\s*By\s*[:\-]\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3})", "Counsel"),
    ]
    for pat, role_label in role_patterns:
        for m in re.finditer(pat, text):
            val = m.group(1).strip()
            if val.lower() in ("pro per", "pro se", "in propria persona", "none"):
                continue
            cleaned = _clean_person_name(val)
            if cleaned and len(cleaned.split()) >= 2:
                found.append(RosterEntry(name=cleaned, title=role_label, role=role_label))
    return found


def extract_speech_context_phrases(roster_entries: list[RosterEntry]) -> list[str]:
    """Build ASR `--speech-context` boost phrases from roster names, titles, and affiliations."""
    phrases: list[str] = []
    seen: set[str] = set()
    for e in roster_entries:
        for candidate in [e.name, e.surname(), e.title, e.affiliation, *e.aliases]:
            if not candidate:
                continue
            c = candidate.strip()
            if len(c) >= 3 and c.lower() not in seen:
                seen.add(c.lower())
                phrases.append(c)
    return phrases


def format_court_label(
    *,
    cluster_id: str,
    name: str | None = None,
    title: str | None = None,
    role: str | None = None,
    honorific: str | None = None,
    affiliation: str | None = None,
    label_style: str = "court_standard",
    fallback_index: int = 1,
) -> str:
    """Format an inline court-reporter speaker label according to the chosen style.

    Styles:
      - `court_standard`: Classic California court reporter style:
          THE COURT, THE CLERK, THE REPORTER, THE WITNESS, MR. MILLER, MS. BORGES,
          DR. SMITH, OFFICER JONES, or SPEAKER 1.
      - `title_and_name`: Includes BOTH title/role and name inline:
          THE COURT (JUDGE SILLMAN), MS. BORGES (DCSS), MR. MILLER (RESPONDENT).
      - `name_only`: Full or surname in ALL CAPS (BRANDON MILLER, CLAIRE BORGES).
      - `title_only`: Role/title in ALL CAPS (THE COURT, RESPONDENT, DCSS COUNSEL).
    """
    style = (label_style or "court_standard").strip().lower()
    role_up = (role or "").strip().upper()
    title_up = (title or "").strip().upper()
    name_up = (name or "").strip().upper()
    aff_up = (affiliation or "").strip().upper()

    surname = ""
    if name_up:
        parts = [p for p in re.split(r"\s+", name_up) if p and p.rstrip(".") not in ("JR", "SR", "II", "III", "ESQ")]
        surname = parts[-1] if parts else name_up

    is_court = any(k in f"{role_up} {title_up}" for k in ("THE COURT", "JUDGE", "COMMISSIONER", "MAGISTRATE", "JUSTICE"))
    is_clerk = "CLERK" in f"{role_up} {title_up}"
    is_bailiff = "BAILIFF" in f"{role_up} {title_up}"
    is_reporter = "REPORTER" in f"{role_up} {title_up}"

    if style == "name_only":
        if name_up:
            return name_up
        if title_up or role_up:
            return role_up or title_up
        return f"SPEAKER {fallback_index}"

    if style == "title_only":
        if is_court:
            return "THE COURT"
        if is_clerk:
            return "THE CLERK"
        if is_bailiff:
            return "THE BAILIFF"
        if is_reporter:
            return "THE REPORTER"
        if role_up:
            return role_up
        if title_up:
            return title_up
        return f"SPEAKER {fallback_index}"

    if style == "title_and_name":
        if is_court:
            if surname:
                return f"THE COURT (JUDGE {surname})"
            return "THE COURT"
        if is_clerk:
            return f"THE CLERK ({name_up})" if name_up else "THE CLERK"
        if is_reporter:
            return f"THE REPORTER ({name_up})" if name_up else "THE REPORTER"
        if is_bailiff:
            return f"THE BAILIFF ({name_up})" if name_up else "THE BAILIFF"

        hon = (honorific or "").strip().upper()
        base_name = f"{hon} {surname}".strip() if (hon and surname) else name_up
        tag = role_up or aff_up or title_up
        if base_name and tag and tag not in base_name:
            return f"{base_name} ({tag})"
        if base_name:
            return base_name
        if tag:
            return tag
        return f"SPEAKER {fallback_index}"

    # Default: court_standard
    if is_court:
        return "THE COURT"
    if is_clerk:
        return "THE CLERK"
    if is_bailiff:
        return "THE BAILIFF"
    if is_reporter:
        return "THE REPORTER"
    if honorific and surname:
        return f"{honorific.strip().upper()} {surname}"
    if title_up in ("DR", "DR.", "DOCTOR", "OFFICER", "DEPUTY", "DETECTIVE", "SERGEANT", "SGT.", "PROFESSOR", "CAPTAIN") and surname:
        pref = "DR." if title_up in ("DR", "DR.", "DOCTOR") else title_up
        return f"{pref} {surname}"
    if name_up:
        return name_up
    if role_up:
        return role_up
    if title_up:
        return title_up
    return f"SPEAKER {fallback_index}"


def _match_roster(
    roster_entries: list[RosterEntry],
    *,
    name: str | None = None,
    surname: str | None = None,
    title_hint: str | None = None,
    role_hint: str | None = None,
) -> RosterEntry | None:
    if not roster_entries:
        return None

    name_low = (name or "").strip().lower()
    sur_low = (surname or "").strip().lower()
    role_low = (role_hint or title_hint or "").strip().lower()

    # 1. Exact full name or alias match
    for e in roster_entries:
        aliases = [a.lower() for a in e.aliases]
        if name_low and ((e.name and e.name.lower() == name_low) or name_low in aliases):
            return e

    # 2. Surname or first-name match
    for e in roster_entries:
        esur = (e.surname() or "").lower()
        efirst = (e.first_name() or "").lower()
        if sur_low and esur and (sur_low == esur or sur_low in esur or esur in sur_low):
            return e
        if name_low and len(name_low.split()) == 1 and (name_low == esur or name_low == efirst):
            return e
        if name_low and esur and esur in name_low.split():
            return e

    # 3. Role / title match (only when unambiguous in roster)
    if role_low:
        role_matches = [
            e
            for e in roster_entries
            if role_low in f"{e.role or ''} {e.title or ''} {e.affiliation or ''}".lower()
        ]
        if len(role_matches) == 1:
            return role_matches[0]

    return None


def identify_speakers(
    turns: list[dict[str, Any]],
    *,
    roster: list[dict[str, Any] | str] | None = None,
    roster_text: str | None = None,
    roster_file: str | Path | None = None,
    label_style: str = "court_standard",
    recording_context: str = "",
    use_local_llm: bool = True,
) -> dict[str, dict[str, Any]]:
    """Infer speaker names, titles, and court-reporter labels from turns + optional roster.

    Returns a dict keyed by `cluster_id` (e.g., `D1`, `D2`, ...) with `SpeakerIdentity` dicts.
    """
    roster_entries = parse_roster_hints(roster=roster, roster_text=roster_text, roster_file=roster_file)

    # Aggregate cluster stats & sample quotes
    stats: dict[str, dict[str, Any]] = {}
    for t in turns:
        cid = str(t.get("cluster_id") or "UNASSIGNED")
        st = stats.setdefault(
            cid,
            {"turn_count": 0, "word_count": 0, "speaking_seconds": 0.0, "samples": []},
        )
        st["turn_count"] += 1
        st["word_count"] += int(t.get("word_count") or len(str(t.get("text", "")).split()))
        st["speaking_seconds"] += max(0.0, float(t.get("end", 0.0)) - float(t.get("start", 0.0)))
        if len(st["samples"]) < 4 and len(str(t.get("text", "")).split()) >= 3:
            st["samples"].append({
                "turn_id": t.get("turn_id"),
                "start": t.get("start"),
                "text": str(t.get("text", ""))[:220],
            })

    # Per-cluster candidate evidence accumulators
    # Each vote: (score, kind, fields_dict, evidence_str)
    votes: dict[str, list[tuple[float, str, dict[str, str | None], str]]] = defaultdict(list)
    says_your_honor_turns: dict[str, list[str]] = defaultdict(list)
    judicial_turns: dict[str, list[str]] = defaultdict(list)

    # Scan turns for self-introductions, role heuristics, and direct-address -> reply pairs
    for idx, t in enumerate(turns):
        cid = str(t.get("cluster_id") or "UNASSIGNED")
        tid = str(t.get("turn_id") or f"T{idx + 1:04d}")
        text = str(t.get("text") or "").strip()
        if not text:
            continue
        low = text.lower()

        # --- A. Self-introductions ---
        # Pattern 1: "My name is <Name>" / "This is <Name>" / "I'm <Name>" / "Thank you for calling X, this is <Name>"
        for pat, desc in [
            (r"\b(?i:my name is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z'-]+){0,3})", "self-introduction ('My name is ...')"),
            (r"\b(?i:this is)\s+(?:((?i:dr\.?|doctor|officer|detective|deputy|sergeant|sgt\.?|lieutenant|lt\.?|judge|commissioner|attorney))\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z'-]+){0,2})(?:\s+(?i:calling|speaking|here|with|from)\b|[.,!?]|$)", "self-introduction ('This is ...')"),
            (r"\b(?i:(?:good (?:morning|afternoon|evening)[,.]?\s+(?:your honor[,.]?\s+)?)?)([A-Z][a-z]+(?:\s+[A-Z][a-z'-]+){1,2})[,]?\s+(?i:counsel for|attorney for|representing|pro per|pro se|in pro per|on behalf of|with ms\.|with mr\.)", "appearance introduction"),
            (r"\b(?i:i am|i'm)\s+(?:((?i:dr\.?|doctor|officer|detective|deputy|sergeant|sgt\.?|lieutenant|lt\.?|judge|commissioner))\s+)?([A-Z][a-z]{2,18}(?:\s+[A-Z][a-z'-]{2,18}){0,2})\b", "self-introduction ('I am / I'm ...')"),
        ]:
            m = re.search(pat, text)
            if m:
                if m.lastindex and m.lastindex >= 2:
                    hon_raw = m.group(1)
                    name_raw = m.group(2)
                else:
                    hon_raw = None
                    name_raw = m.group(1)
                cleaned = _clean_person_name(name_raw or "")
                if cleaned:
                    extra_role = None
                    if re.search(r"\b(pro per|pro se|representing myself|in propria persona)\b", low):
                        extra_role = "Respondent (Pro Per)" if "respondent" in low else "Self-Represented Party"
                    elif re.search(r"\b(counsel for|attorney for|on behalf of)\b", low):
                        extra_role = "Counsel"
                    elif re.search(r"\b(license number|csr|court reporter)\b", low):
                        extra_role = "THE REPORTER"
                    hon_norm = HONORIFICS.get((hon_raw or "").lower().rstrip(".")) if hon_raw else None
                    votes[cid].append((
                        10.0,
                        "self_intro",
                        {"name": cleaned, "honorific": hon_norm, "title": hon_raw.title() if hon_raw else extra_role, "role": extra_role},
                        f"{tid} ({t.get('start')}s): {desc} -> '{cleaned}'",
                    ))

        # Pattern 2: Self-identified judicial role
        if re.search(
            r"\b(i am a (?:retired )?(?:superior court )?judge|i will be serving as a temporary judge|the matter before me is|this court (?:finds|orders|denies|grants|intentionally)|court (?:is in|of) recess|recall the (?:settlement conference|matter|calendar)|counsel, if you'd like to make your appearance|any objection to (?:my |me )?sitting as a temporary judge)\b",
            low,
        ):
            judicial_turns[cid].append(tid)
            votes[cid].append((
                8.0,
                "role_heuristic",
                {"role": "THE COURT", "title": "Judge"},
                f"{tid} ({t.get('start')}s): judicial authority phrasing",
            ))
        elif re.search(
            r"\b(the court always makes|department \d+|on today's calendar|please be seated|without prejudice|we cannot make, change, modify|thank you\. good (?:morning|afternoon) and welcome)\b",
            low,
        ):
            judicial_turns[cid].append(tid)
            votes[cid].append((
                4.0,
                "role_heuristic",
                {"role": "THE COURT", "title": "Judge"},
                f"{tid} ({t.get('start')}s): courtroom presiding phrasing",
            ))

        # Pattern 3: Swearing-in (Clerk / Bailiff)
        if re.search(
            r"\b(please raise your right hand|do you solemnly (?:swear|say|affirm)|we will swear you in|truth, the whole truth, and nothing but the truth)\b",
            low,
        ):
            votes[cid].append((
                7.5,
                "role_heuristic",
                {"role": "THE CLERK", "title": "Court Clerk"},
                f"{tid} ({t.get('start')}s): witness oath administration",
            ))

        # Pattern 4: Court reporter licensure
        if re.search(r"\b(my license number is|csr number|certified shorthand reporter)\b", low):
            votes[cid].append((
                9.5,
                "role_heuristic",
                {"role": "THE REPORTER", "title": "Court Reporter"},
                f"{tid} ({t.get('start')}s): court reporter licensure statement",
            ))

        # Pattern 5: Everyday / legal / police / medical / counseling / customer-service contextual roles
        for role_pat, role_val, title_val, role_score, role_desc in _CONTEXTUAL_ROLE_PATTERNS:
            if role_pat.search(text):
                votes[cid].append((
                    role_score,
                    "role_heuristic",
                    {"role": role_val, "title": title_val},
                    f"{tid} ({t.get('start')}s): {role_desc}",
                ))

        # Track speakers who address "Your Honor" (cannot be the Judge in that turn!)
        if re.search(r"\byour honor\b", low):
            says_your_honor_turns[cid].append(tid)

        # --- B. Direct-address -> First distinct-cluster reply pairing (lookahead 1..4 turns) ---
        nxt = None
        nxt_cid = "UNASSIGNED"
        nxt_tid = ""
        gap = 999.0
        for look_idx in range(idx + 1, min(len(turns), idx + 5)):
            cand_turn = turns[look_idx]
            cand_cid = str(cand_turn.get("cluster_id") or "UNASSIGNED")
            if cand_cid != cid and cand_cid != "UNASSIGNED":
                cand_gap = float(cand_turn.get("start", 0.0)) - float(t.get("end", 0.0))
                if -1.0 <= cand_gap <= 20.0:
                    nxt = cand_turn
                    nxt_cid = cand_cid
                    nxt_tid = str(cand_turn.get("turn_id") or f"T{look_idx + 1:04d}")
                    gap = cand_gap
                break

        if nxt is not None and nxt_cid != cid and nxt_cid != "UNASSIGNED":
            # Honorific + Surname direct address: "Ms. Borges, any objection?" / "Mr. Miller, if you'd like..."
            # Guard against 3rd-person mentions ("Judge Weldon said...", "Officer Smith was...") and long monologues!
            addr_matches = list(
                re.finditer(
                    r"\b((?i:mr\.?|ms\.?|mrs\.?|miss|dr\.?|doctor|officer|detective|deputy|sergeant|judge))\s+([A-Z][a-z'-]{2,})\b",
                    text,
                )
            )
            if addr_matches and len(text.split()) <= 35 and (
                text.endswith("?")
                or re.search(r"\b(any objection|your appearance|go ahead|do you agree|any questions|your turn|please state|tell me|would you)\b", low)
                or len(text.split()) <= 16
            ):
                am = addr_matches[-1]
                after_match = text[am.end():].lstrip()
                is_third_person = bool(
                    re.match(
                        r"^(?:said|says|told|was|is|were|had|has|did|does|would|will|ordered|ruled|gave|made|sent|got|put|went|came|called|filed|denied|granted|signed|wrote|and\s+|'s\b)",
                        after_match,
                        re.IGNORECASE,
                    )
                )
                before_match = text[:am.start()].rstrip().lower()
                is_about_prep = bool(
                    re.search(r"\b(?:with|about|from|before|to|for|told|asked|saw|met|of|by|that|where|when)\s*$", before_match)
                )
                hon = HONORIFICS.get(am.group(1).lower().rstrip("."), am.group(1).upper())
                sur = am.group(2)
                if (
                    not is_third_person
                    and not is_about_prep
                    and sur.lower() not in NON_NAME_WORDS
                    and not re.search(r"'(?:ll|re|ve|m|d|s|t)$", sur, re.I)
                ):
                    votes[nxt_cid].append((
                        6.5,
                        "direct_address",
                        {"name": sur, "honorific": hon},
                        f"{tid} addressed '{hon} {sur}' -> {nxt_tid} ({nxt.get('start')}s) replied after {gap:.1f}s",
                    ))

            # Greeting / direct address by first name: "Hello, hey, Isaac, how are you?" / "Thanks, Sarah" / "Brandon, did you..."
            greet = re.search(
                r"\b(?i:(?:hello|hi|hey)(?:,?\s+(?:hey|hi|there))?|thanks|thank you|listen|okay|ok),?\s+([A-Z][a-z'-]{2,18})\b",
                text,
            )
            if (
                greet
                and greet.group(1).lower() not in NON_NAME_WORDS
                and not re.search(r"'(?:ll|re|ve|m|d|s|t)$", greet.group(1), re.I)
            ):
                fname = greet.group(1)
                is_opening_greet = bool(re.search(r"\b(?:hello|hi|hey)\b", greet.group(0), re.I)) and idx <= 10
                votes[nxt_cid].append((
                    8.0 if is_opening_greet else 5.5,
                    "direct_address",
                    {"name": fname},
                    f"{tid} addressed '{fname}' -> {nxt_tid} ({nxt.get('start')}s) replied after {gap:.1f}s",
                ))

            # Role direct address: "Father, any objection?" / "Mother, your full name." / "Counsel, ..."
            role_addr = re.search(
                r"\b(father|mother|dad|mom|counsel|petitioner|respondent|witness|doctor|officer|sergeant|detective)\b[,.]?\s+(?:any |if you|do you|what |how |your |go ahead|please |can you|could you)",
                low,
            )
            if role_addr:
                rword = role_addr.group(1).capitalize()
                votes[nxt_cid].append((
                    5.0,
                    "direct_address",
                    {"role": rword, "title": rword},
                    f"{tid} addressed '{rword}' -> {nxt_tid} replied after {gap:.1f}s",
                ))

            # If current turn says "Your Honor", next speaker replying quickly is likely THE COURT
            if re.search(r"\byour honor\b", low) and not re.search(r"\byour honor\b", str(nxt.get("text", "")).lower()):
                votes[nxt_cid].append((
                    3.0,
                    "direct_address",
                    {"role": "THE COURT", "title": "Judge"},
                    f"{tid} addressed 'Your Honor' -> {nxt_tid} responded",
                ))

    # Build final SpeakerIdentity per cluster
    ordered_clusters = sorted(
        stats.keys(),
        key=lambda c: (c == "UNASSIGNED", int(c[1:]) if re.fullmatch(r"D\d+", c) else 9999, c),
    )

    identities: dict[str, dict[str, Any]] = {}
    used_roster_names: set[str] = set()

    for fallback_idx, cid in enumerate(ordered_clusters, start=1):
        st = stats[cid]
        c_votes = votes.get(cid, [])

        # Aggregate scored attributes
        name_scores: dict[str, float] = defaultdict(float)
        role_scores: dict[str, float] = defaultdict(float)
        title_scores: dict[str, float] = defaultdict(float)
        hon_scores: dict[str, float] = defaultdict(float)
        evidence_lines: list[str] = []
        best_source = "unidentified"
        best_score = 0.0

        for score, kind, fields, ev in c_votes:
            if score > best_score:
                best_score = score
                best_source = kind
            if len(evidence_lines) < 8:
                evidence_lines.append(ev)
            if fields.get("name"):
                name_scores[fields["name"]] += score
            if fields.get("role"):
                role_scores[fields["role"]] += score
            if fields.get("title"):
                title_scores[fields["title"]] += score
            if fields.get("honorific"):
                hon_scores[fields["honorific"]] += score

        top_name = max(name_scores.items(), key=lambda kv: (kv[1], len(kv[0])))[0] if name_scores else None
        top_role = max(role_scores.items(), key=lambda kv: kv[1])[0] if role_scores else None
        top_title = max(title_scores.items(), key=lambda kv: kv[1])[0] if title_scores else None
        top_hon = max(hon_scores.items(), key=lambda kv: kv[1])[0] if hon_scores else None
        top_aff: str | None = None

        # Detect mixed-cluster conflict (e.g., both judicial speech and "Your Honor" replies in same cluster!)
        mixed_warning = False
        conflicting_turns: list[str] = []
        if judicial_turns.get(cid) and says_your_honor_turns.get(cid):
            mixed_warning = True
            conflicting_turns = says_your_honor_turns[cid][:10]
            evidence_lines.append(
                f"WARNING: Cluster {cid} has {len(judicial_turns[cid])} judicial turn(s) AND "
                f"{len(says_your_honor_turns[cid])} turn(s) addressing 'Your Honor' ({', '.join(conflicting_turns[:5])}). "
                "Review/override conflicting turns."
            )
            # If the cluster overwhelmingly says "Your Honor" rather than presiding, demote THE COURT role
            if len(says_your_honor_turns[cid]) > len(judicial_turns[cid]) and top_role == "THE COURT":
                top_role = None
                if top_title == "Judge":
                    top_title = None

        # Reconcile against user-provided roster / minute order
        surname_candidate = top_name.split()[-1] if top_name else None
        matched_roster = _match_roster(
            roster_entries,
            name=top_name,
            surname=surname_candidate,
            title_hint=top_title,
            role_hint=top_role,
        )
        if matched_roster:
            r_key = (matched_roster.name or matched_roster.role or "").lower()
            if r_key not in used_roster_names or matched_roster.role == "THE COURT":
                used_roster_names.add(r_key)
                if matched_roster.name and (not top_name or len(matched_roster.name) > len(top_name)):
                    evidence_lines.append(
                        f"Roster match supplied full name '{matched_roster.name}' (contextual roster spelling, not necessarily spoken aloud)."
                    )
                    top_name = matched_roster.name
                top_title = matched_roster.title or top_title
                top_role = matched_roster.role or top_role
                top_hon = matched_roster.honorific or top_hon
                top_aff = matched_roster.affiliation or top_aff
                if best_source == "unidentified":
                    best_source = "roster_match"

        # Determine confidence level
        total_top_score = max(
            name_scores.get(top_name or "", 0.0),
            role_scores.get(top_role or "", 0.0),
            best_score,
        )
        if cid == "UNASSIGNED":
            confidence = "unidentified"
        elif total_top_score >= 9.5 and not mixed_warning:
            confidence = "high"
        elif total_top_score >= 5.0:
            confidence = "medium"
        elif total_top_score > 0:
            confidence = "low"
        else:
            confidence = "unidentified"

        # Build court-reporter label
        if matched_roster and matched_roster.court_label:
            court_label = matched_roster.court_label.strip().upper()
        elif cid == "UNASSIGNED":
            court_label = "UNIDENTIFIED SPEAKER"
        else:
            court_label = format_court_label(
                cluster_id=cid,
                name=top_name,
                title=top_title,
                role=top_role,
                honorific=top_hon,
                affiliation=top_aff,
                label_style=label_style,
                fallback_index=fallback_idx,
            )

        identities[cid] = SpeakerIdentity(
            cluster_id=cid,
            court_label=court_label,
            name=top_name,
            title=top_title,
            role=top_role,
            honorific=top_hon,
            affiliation=top_aff,
            confidence=confidence,
            source=best_source,
            turn_count=st["turn_count"],
            word_count=st["word_count"],
            speaking_seconds=round(st["speaking_seconds"], 2),
            mixed_cluster_warning=mixed_warning,
            conflicting_turn_ids=conflicting_turns,
            evidence=evidence_lines,
            sample_quotes=st["samples"],
        ).to_dict()

    # Optional contextual LLM inference pass via Roshi Model Manager for any non-high-confidence or mixed clusters
    if use_local_llm:
        unresolved = [
            cid
            for cid, info in identities.items()
            if cid != "UNASSIGNED"
            and (
                info.get("confidence") in ("unidentified", "low")
                or (info.get("confidence") == "medium" and not info.get("name"))
                or bool(info.get("mixed_cluster_warning"))
            )
        ]
        if unresolved:
            llm_inferred = _infer_speakers_via_local_llm(
                turns,
                unresolved,
                known_identities=identities,
                roster_entries=roster_entries,
                recording_context=recording_context,
            )
            for idx_u, cid in enumerate(unresolved, start=1):
                guess = llm_inferred.get(cid)
                if not isinstance(guess, dict):
                    continue
                g_name = _clean_person_name(str(guess.get("name") or "")) if guess.get("name") else None
                g_title = str(guess.get("title") or "").strip() or None
                g_role = str(guess.get("role") or "").strip() or None
                if not (g_name or g_title or g_role):
                    continue
                info = identities[cid]
                info["name"] = info.get("name") or g_name
                info["title"] = info.get("title") or g_title
                info["role"] = info.get("role") or g_role
                info["source"] = "context_llm"
                info["confidence"] = "medium"
                ev_txt = str(guess.get("evidence") or "inferred from conversational context via local LLM").strip()
                info["evidence"] = list(info.get("evidence") or []) + [f"Local LLM context inference: {ev_txt}"]
                info["court_label"] = format_court_label(
                    cluster_id=cid,
                    name=info.get("name"),
                    title=info.get("title"),
                    role=info.get("role"),
                    honorific=info.get("honorific"),
                    affiliation=info.get("affiliation"),
                    label_style=label_style,
                    fallback_index=idx_u,
                )

    return identities


def extract_case_metadata(
    turns: list[dict[str, Any]],
    *,
    roster_text: str | None = None,
    roster_file: str | Path | None = None,
) -> dict[str, Any]:
    """Best-effort extraction of court/case caption metadata from spoken turns and optional roster/minute-order text.

    Returns a dict of discovered fields plus `auto_extracted_sources` documenting where each value came from.
    """
    doc_text = roster_text or ""
    if roster_file:
        p = Path(roster_file).expanduser()
        if p.exists():
            doc_text = doc_text + "\n" + p.read_text(encoding="utf-8", errors="replace")

    spoken_text = "\n".join(str(t.get("text") or "") for t in turns[:60])
    meta: dict[str, Any] = {}
    sources: dict[str, str] = {}

    # 1. Court & County (prefer document text first, then spoken audio)
    for label, blob in (("roster/document", doc_text), ("spoken audio", spoken_text)):
        if not blob.strip():
            continue
        if "court_name" not in meta:
            m = re.search(r"(?i)\b(superior court of (?:the state of )?[A-Za-z ]{3,30}|united states district court[^\n,.]*)", blob)
            if m:
                meta["court_name"] = m.group(1).strip().upper()
                sources["court_name"] = label
        if "county" not in meta:
            m = re.search(r"(?i)\b((?:in and for the )?county of [A-Za-z ]{3,30})", blob)
            if m:
                val = m.group(1).strip().upper()
                if not val.startswith("IN AND FOR"):
                    val = f"IN AND FOR THE {val}"
                meta["county"] = val
                sources["county"] = label
        if "department" not in meta:
            m = re.search(r"(?i)\bdepartment\s+(\d+[A-Za-z]?)\b", blob)
            if m:
                meta["department"] = f"DEPARTMENT {m.group(1).upper()}"
                sources["department"] = label
        if "case_number" not in meta:
            m = re.search(r"(?i)\b(?:case\s*(?:no\.?|number)\s*[:#]?\s*|matter\s+before\s+me\s+is\s+)([0-9]{2}\s*[A-Z]{2,4}\s*[0-9]{3,7})\b", blob)
            if not m:
                m = re.search(r"\b(\d{2}[A-Z]{2,3}\d{4,7})\b", blob)
            if m:
                meta["case_number"] = re.sub(r"\s+", "", m.group(1)).upper()
                sources["case_number"] = label
        if "judge" not in meta:
            m = re.search(r"(?i:\b(?:hon\.|honorable|judge|commissioner))\s+([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3})", blob)
            if m:
                raw_j = m.group(1).strip().rstrip(",")
                meta["judge"] = f"HON. {raw_j.upper()}, JUDGE"
                sources["judge"] = label
        if "case_name" not in meta:
            m = re.search(r"(?i)\b(in re (?:the )?marriage of [A-Za-z'-]+|marriage of [A-Za-z'-]+)\b", blob)
            if m:
                meta["case_name"] = m.group(1).strip().upper()
                sources["case_name"] = label
        if "session" not in meta:
            m = re.search(r"(?i)\b(morning session|afternoon session)\b", blob)
            if m:
                meta["session"] = m.group(1).strip().upper()
                sources["session"] = label

    if sources:
        meta["_auto_extracted_sources"] = sources
    return meta
