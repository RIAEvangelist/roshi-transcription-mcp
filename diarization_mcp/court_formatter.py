"""Court-reporter transcript formatter & document generator.

Modeled directly on California Superior Court / CSR certified transcript conventions
(25 or 28 numbered lines per page, 12pt Courier monospace, vertical framed text box,
cover/caption & appearances page, speaker identification key, inline ALL-CAPS speaker
colloquy indentation, alphabetical page:line word index, and transparent source/method
provenance record).

Renders:
- PDF (ReportLab) — visual court-reporter transcript with exact line numbering & borders
- DOCX (python-docx) — editable court-reporter Word document
- Court TXT — fixed-width monospace line-numbered transcript matching exact PDF page:line
- Court Markdown — page-by-page line-numbered Markdown
- Timestamped Review Markdown — elapsed-time review transcript with model disagreement notes
- SRT & VTT — speaker-labeled subtitles
"""

from __future__ import annotations

import datetime as _dt
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .engine import format_elapsed, format_hms
from .speaker_id import format_court_label


STOPWORDS = {
    "about", "after", "again", "also", "and", "any", "are", "because", "been", "before",
    "being", "between", "both", "but", "can", "could", "did", "does", "doing", "done",
    "down", "each", "even", "for", "from", "get", "getting", "got", "had", "has", "have",
    "having", "her", "here", "hers", "him", "his", "how", "into", "its", "just", "know",
    "like", "make", "many", "may", "more", "most", "much", "must", "not", "now", "off",
    "one", "only", "other", "our", "out", "over", "own", "really", "right", "said", "same",
    "say", "see", "she", "should", "some", "such", "take", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "things", "think", "this", "those",
    "through", "too", "two", "under", "very", "want", "was", "way", "well", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "would", "yeah", "yes", "you",
    "your", "youre", "thats", "dont", "cant", "wont", "didnt", "isnt", "wasnt", "werent",
    "okay", "uh", "um", "huh", "going", "gonna", "kind", "sort", "actually",
}


@dataclass
class TranscriptMetadata:
    title: str = "TRANSCRIPT OF RECORDING"
    subtitle: str | None = None
    court_name: str | None = None
    county: str | None = None
    department: str | None = None
    judge: str | None = None
    case_name: str | None = None
    petitioner: str | None = None
    petitioner_role: str = "Petitioner"
    respondent: str | None = None
    respondent_role: str = "Respondent"
    case_number: str | None = None
    location: str | None = None
    date: str | None = None
    session: str | None = None
    prepared_by: str = "Roshi's Transcription MCP (Local GPU)"
    source_kind: str = "universal_audio"
    source_language: str | None = None
    bilingual_mode: str = "source_only"  # source_only, bilingual, translated_only
    transcribed_by: str | None = None
    translated_to: str | None = None
    translated_by: str | None = None
    reviewer_name: str | None = None
    reviewer_license: str | None = None
    review_status: str = "draft_unofficial"
    status_banner: str = "AUTOMATED TRANSCRIPT"
    show_status_badge: bool = True
    lines_per_page: int = 28
    chars_per_line: int = 56
    speaker_indent: int = 10
    label_style: str = "court_standard"  # court_standard, title_and_name, name_only, title_only
    include_timestamps: bool = False
    include_word_index: bool = True
    include_provenance_page: bool = True
    include_system_specs: bool = True
    include_model_details: bool = True
    appearances: list[dict[str, str]] = field(default_factory=list)


_REVIEW_STATUSES = {"draft_unofficial", "csr_reviewed", "translator_reviewed_official"}


def resolve_attribution_summary(meta: TranscriptMetadata) -> dict[str, Any]:
    """Resolve configurable CSR/studio & translator-review attribution cleanly and fail closed.

    Official/reviewed attribution NEVER fires without an explicit human `reviewer_name`;
    otherwise status fails closed to `draft_unofficial` with an explicit UNOFFICIAL notice.
    """
    requested = str(meta.review_status or "draft_unofficial").strip().lower()
    if requested not in _REVIEW_STATUSES:
        requested = "draft_unofficial"

    reviewer_name = (meta.reviewer_name or "").strip() or None
    reviewer_license = (meta.reviewer_license or "").strip() or None
    transcribed_by = (meta.transcribed_by or "").strip() or None
    translated_to = (meta.translated_to or "").strip() or None
    translated_by = (meta.translated_by or "").strip() or None
    prepared_by = (meta.prepared_by or "").strip() or "Roshi's Transcription MCP (Local GPU)"

    fail_closed_reason: str | None = None
    if requested in {"csr_reviewed", "translator_reviewed_official"} and not reviewer_name:
        effective_status = "draft_unofficial"
        fail_closed_reason = (
            "Human reviewer_name is required before claiming CSR or translator-reviewed status; "
            "failing closed to unofficial automated draft."
        )
    else:
        effective_status = requested

    if fail_closed_reason:
        effective_banner = (
            "UNOFFICIAL TRANSLATION DRAFT" if (translated_to or translated_by) else "UNOFFICIAL AUTOMATED TRANSCRIPT"
        )
    else:
        effective_banner = (meta.status_banner or "AUTOMATED TRANSCRIPT").strip() or "AUTOMATED TRANSCRIPT"

    rev_parts = [p for p in [reviewer_name, reviewer_license] if p]
    reviewer_display = " — ".join(rev_parts) if rev_parts else None
    if effective_status == "translator_reviewed_official" and reviewer_display:
        lang_suffix = f" ({translated_to})" if translated_to else ""
        review_label = f"Translator-Reviewed{lang_suffix}: {reviewer_display}"
    elif effective_status == "csr_reviewed" and reviewer_display:
        review_label = f"CSR-Reviewed: {reviewer_display}"
    else:
        review_label = "Unofficial Automated Draft — Requires Human CSR / Translator Review"

    return {
        "source_kind": (meta.source_kind or "universal_audio").strip() or "universal_audio",
        "source_language": (meta.source_language or "").strip() or None,
        "bilingual_mode": (meta.bilingual_mode or "source_only").strip().lower(),
        "prepared_by": prepared_by,
        "transcribed_by": transcribed_by or prepared_by,
        "transcribed_by_explicit": transcribed_by,
        "translated_to": translated_to,
        "translated_by": translated_by,
        "reviewer_name": reviewer_name,
        "reviewer_license": reviewer_license,
        "reviewer_display": reviewer_display,
        "requested_review_status": requested,
        "effective_review_status": effective_status,
        "effective_status_banner": effective_banner,
        "review_label": review_label,
        "fail_closed_reason": fail_closed_reason,
    }


@dataclass
class TranscriptPage:
    page_number: int
    kind: str  # "cover", "index", "body", "word_index", "provenance"
    lines: list[str]
    show_line_numbers: bool = True


def _resolve_turn_label(
    turn: dict[str, Any],
    speaker_map: dict[str, dict[str, Any]],
    label_style: str,
) -> tuple[str, dict[str, Any]]:
    override = turn.get("speaker_override")
    if override:
        return str(override).strip().upper(), {}

    cid = str(turn.get("cluster_id") or "UNASSIGNED")
    info = speaker_map.get(cid) or {}
    if info:
        if label_style == "court_standard" and info.get("court_label"):
            return str(info["court_label"]).strip().upper(), info
        label = format_court_label(
            cluster_id=cid,
            name=info.get("name"),
            title=info.get("title"),
            role=info.get("role"),
            honorific=info.get("honorific"),
            affiliation=info.get("affiliation"),
            label_style=label_style,
            fallback_index=int(cid[1:]) if re.fullmatch(r"D\d+", cid) else 1,
        )
        return label, info

    if cid == "UNASSIGNED":
        return "UNIDENTIFIED SPEAKER", {}
    if re.fullmatch(r"D\d+", cid):
        return f"SPEAKER {cid[1:]}", {}
    return cid.upper(), {}


def _pad_page(lines: list[str], lines_per_page: int) -> list[str]:
    out = list(lines[:lines_per_page])
    while len(out) < lines_per_page:
        out.append("")
    return out


def _center(text: str, width: int) -> str:
    s = text.strip()
    if len(s) >= width:
        return s[:width]
    pad = (width - len(s)) // 2
    return (" " * pad) + s


_MIN_INLINE_TURN_CHARS = 8


def _wrap_preserving_words(
    text: str,
    *,
    width: int,
    initial_indent: str = "",
    subsequent_indent: str = "",
) -> list[str]:
    """Wrap text to <= width without splitting normal words across lines.

    Tokens longer than the remaining line width are hard-wrapped only as a last
    resort so no line ever exceeds `width`.
    """
    wrapped = textwrap.wrap(
        text,
        width=width,
        initial_indent=initial_indent,
        subsequent_indent=subsequent_indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    safe_lines: list[str] = []
    for line in wrapped:
        if len(line) <= width:
            safe_lines.append(line)
            continue
        line_indent = subsequent_indent if safe_lines else initial_indent
        trimmed_body = line[len(line_indent) :] if line.startswith(line_indent) else line.lstrip()
        if not safe_lines and initial_indent and len(initial_indent) >= width:
            safe_lines.append(initial_indent[:width].rstrip())
            line_indent = subsequent_indent
        chunked = textwrap.wrap(
            trimmed_body,
            width=width,
            initial_indent=line_indent,
            subsequent_indent=subsequent_indent,
            break_long_words=True,
            break_on_hyphens=False,
        )
        safe_lines.extend(chunked or [line[:width]])
    return safe_lines


def _wrap_speaker_turn_with_header_count(
    label: str,
    text: str,
    *,
    width: int,
    indent: int,
    repeat_label: bool = True,
    timestamp_prefix: str | None = None,
) -> tuple[list[str], int]:
    """Wrap a turn in court-reporter style and return `(lines, standalone_header_lines)`."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        cleaned = "(Unintelligible.)"

    prefix_parts: list[str] = []
    if repeat_label:
        prefix_parts.append(f"{label}:")
    if timestamp_prefix:
        prefix_parts.append(timestamp_prefix)

    header_indent = " " * indent
    if not prefix_parts:
        first_token = cleaned.split(" ", 1)[0]
        cont_avail = width - len(header_indent)
        if len(cleaned) > max(0, cont_avail) and (
            cont_avail < _MIN_INLINE_TURN_CHARS
            or (len(first_token) <= width and cont_avail < len(first_token))
        ):
            return _wrap_preserving_words(cleaned, width=width), 0
        lines = _wrap_preserving_words(cleaned, width=width, initial_indent=header_indent)
        if len(lines) > 1:
            first_inline = lines[0][len(header_indent) :].strip()
            if len(first_inline) <= 2:
                return _wrap_preserving_words(cleaned, width=width), 0
        return lines, 0

    prefix_body = "  ".join(prefix_parts)
    header_line = f"{header_indent}{prefix_body}"
    first_prefix = f"{header_line}  "
    remaining = width - len(first_prefix)
    first_token = cleaned.split(" ", 1)[0]

    inline_fits_all = len(cleaned) <= remaining
    inline_clean = remaining > 0 and (
        inline_fits_all
        or (
            remaining >= _MIN_INLINE_TURN_CHARS
            and (remaining >= len(first_token) or len(first_token) > width)
        )
    )

    if inline_clean:
        lines = _wrap_preserving_words(cleaned, width=width, initial_indent=first_prefix)
        if len(lines) <= 1:
            return lines or [header_line[:width]], 0
        first_inline = lines[0][len(first_prefix) :].strip()
        if len(first_inline) > 2 and not (len(first_prefix) > indent + 20 and len(first_inline) < _MIN_INLINE_TURN_CHARS):
            return lines, 0

    if len(header_line) <= width:
        header_lines = [header_line]
    elif " " not in prefix_body and len(prefix_body) <= width:
        header_lines = [(" " * (width - len(prefix_body))) + prefix_body]
    else:
        safe_sub_indent = " " * min(indent, max(2, width // 4))
        safe_init_indent = header_indent if len(header_indent) < width - 8 else ""
        header_lines = _wrap_preserving_words(
            prefix_body,
            width=width,
            initial_indent=safe_init_indent,
            subsequent_indent=safe_sub_indent,
        )

    body_lines = _wrap_preserving_words(cleaned, width=width)
    return header_lines + body_lines, len(header_lines)


def _wrap_speaker_turn(
    label: str,
    text: str,
    *,
    width: int,
    indent: int,
    repeat_label: bool = True,
    timestamp_prefix: str | None = None,
) -> list[str]:
    """Wrap a single turn in classic court-reporter style:
    Line 1: <indent spaces><LABEL>:  <text...>
    Lines 2+: flush left at column 0 inside the transcript frame.
    """
    lines, _ = _wrap_speaker_turn_with_header_count(
        label,
        text,
        width=width,
        indent=indent,
        repeat_label=repeat_label,
        timestamp_prefix=timestamp_prefix,
    )
    return lines


def _build_body_pages(
    turns: list[dict[str, Any]],
    speaker_map: dict[str, dict[str, Any]],
    meta: TranscriptMetadata,
    start_page_num: int,
) -> tuple[list[TranscriptPage], dict[str, list[str]]]:
    """Build line-numbered body pages and simultaneously record exact Page:Line citations."""
    lpp = max(20, min(32, int(meta.lines_per_page)))
    width = max(48, min(64, int(meta.chars_per_line)))
    indent = max(4, min(14, int(meta.speaker_indent)))

    body_lines: list[tuple[str, bool]] = []  # (line_text, indexable)

    # Opening session header (like Monterey Page 3)
    if meta.location or meta.date:
        loc_date = "; ".join(p for p in [meta.location, meta.date] if p).upper()
        body_lines.append((_center(loc_date, width), False))
    if meta.session:
        body_lines.append((_center(meta.session.upper(), width), False))
    if meta.department or meta.judge:
        dept_judge = "   ".join(p for p in [meta.department, meta.judge] if p).upper()
        body_lines.append((_center(dept_judge, width), False))
    elif not meta.court_name and meta.title:
        body_lines.append((_center(f"(Transcription of: {meta.title})", width), False))
    body_lines.append((_center("--o0o--", width), False))

    prev_label: str | None = None
    prev_end: float = -10.0

    for t in turns:
        label, _ = _resolve_turn_label(t, speaker_map, meta.label_style)
        text = str(t.get("text") or "").strip()
        start = float(t.get("start", 0.0))
        end = float(t.get("end", start))

        same_speaker_cont = (
            prev_label == label
            and not meta.include_timestamps
            and (start - prev_end) <= 6.0
        )
        ts_prefix = f"[{format_hms(start)}]" if meta.include_timestamps else None

        if t.get("overlap_detected") and not same_speaker_cont and label != prev_label:
            # Keep court-reporter conventions clean; only note simultaneous colloquy when overlap flagged
            pass

        wrapped, header_line_count = _wrap_speaker_turn_with_header_count(
            label,
            text,
            width=width,
            indent=indent,
            repeat_label=not same_speaker_cont,
            timestamp_prefix=ts_prefix,
        )
        for line_idx_in_turn, line in enumerate(wrapped):
            body_lines.append((line, line_idx_in_turn >= header_line_count))

        if (meta.bilingual_mode or "").strip().lower() == "bilingual":
            tr_txt = re.sub(r"\s+", " ", str(t.get("translated_text") or "")).strip()
            if tr_txt:
                tr_tag = str(t.get("target_language") or meta.translated_to or "TR").strip().upper()[:8]
                tr_prefix = f"  [{tr_tag}] "
                tr_sub = " " * min(indent, len(tr_prefix))
                for tr_line in _wrap_preserving_words(
                    tr_txt,
                    width=width,
                    initial_indent=tr_prefix,
                    subsequent_indent=tr_sub,
                ):
                    body_lines.append((tr_line, True))

        prev_label = label
        prev_end = end

    # Closing marker
    body_lines.append(("", False))
    closing_text = "(Proceedings concluded.)" if meta.court_name else "(End of recording.)"
    body_lines.append((_center(closing_text, width), False))
    body_lines.append((_center("--o0o--", width), False))

    # Paginate & collect word index
    pages: list[TranscriptPage] = []
    word_refs: dict[str, list[tuple[int, int]]] = defaultdict(list)

    page_num = start_page_num
    for offset in range(0, len(body_lines), lpp):
        chunk = body_lines[offset : offset + lpp]
        page_lines: list[str] = []
        for line_idx, (text_line, indexable) in enumerate(chunk, start=1):
            page_lines.append(text_line)
            if indexable:
                # Strip leading speaker label before indexing words so speaker tags don't flood index
                body_part = re.sub(r"^\s+(?:\[[A-Z0-9_-]{2,8}\]\s+|[A-Z0-9 .()\[\]'/&,-]+:\s*(?:\[\d{2}:\d{2}:\d{2}\]\s*)?)", "", text_line)
                for tok in re.findall(r"[^\W\d_][^\W\d_'-]{2,}", body_part, re.UNICODE):
                    low = tok.lower().strip("'-")
                    if len(low) < 4 or low in STOPWORDS:
                        continue
                    ref = (page_num, line_idx)
                    if not word_refs[low] or word_refs[low][-1] != ref:
                        word_refs[low].append(ref)
        pages.append(
            TranscriptPage(
                page_number=page_num,
                kind="body",
                lines=_pad_page(page_lines, lpp),
                show_line_numbers=True,
            )
        )
        page_num += 1

    # Format word index entries cleanly: {"visitation": ["3:21,23", "5:6"]}
    formatted_index: dict[str, list[str]] = {}
    for word in sorted(word_refs.keys()):
        by_page: dict[int, list[int]] = defaultdict(list)
        for p, ln in word_refs[word]:
            if ln not in by_page[p]:
                by_page[p].append(ln)
        refs_str = [f"{p}:{','.join(str(x) for x in lns)}" for p, lns in sorted(by_page.items())]
        formatted_index[word] = refs_str

    return pages, formatted_index


def _build_cover_page(
    meta: TranscriptMetadata,
    speaker_map: dict[str, dict[str, Any]],
    total_body_end_page: int,
    source_name: str,
) -> TranscriptPage:
    lpp = max(20, min(32, int(meta.lines_per_page)))
    width = max(48, min(64, int(meta.chars_per_line)))
    lines: list[str] = []

    if meta.court_name:
        lines.append(_center(meta.court_name.upper(), width))
        if meta.county:
            lines.append(_center(meta.county.upper(), width))
        if meta.judge or meta.department:
            hd = ", ".join(p for p in [meta.judge, meta.department] if p).upper()
            lines.append(_center(hd, width))
        lines.append(_center("--o0o--", width))
        lines.append("")
    else:
        lines.append(_center(meta.title.upper(), width))
        if meta.subtitle:
            lines.append(_center(meta.subtitle, width))
        lines.append(_center(source_name[:width], width))
        lines.append(_center("--o0o--", width))
        lines.append("")

    # Caption block (if court case parties or case_name provided)
    if meta.petitioner or meta.respondent or meta.case_number:
        left_w = 24
        rule = "_" * left_w
        lines.append(f"{rule})")
        left_rows = [
            (meta.petitioner or "").upper() + ("," if meta.petitioner else ""),
            f"    {meta.petitioner_role}," if meta.petitioner else "",
            "         vs." if (meta.petitioner and meta.respondent) else "",
            (meta.respondent or "").upper() + ("," if meta.respondent else ""),
            f"    {meta.respondent_role}." if meta.respondent else "",
        ]
        right_rows = [
            f"Pages 1 - {total_body_end_page}",
            f"Case No. {meta.case_number}" if meta.case_number else "",
            meta.location or "",
            (meta.date or "").upper(),
            "",
        ]
        for lr, rr in zip(left_rows, right_rows):
            lines.append(f"{lr[:left_w]:<{left_w}})  {rr[: max(1, width - left_w - 3)]}")
        lines.append(f"{rule})")
        lines.append("")
    else:
        if meta.date:
            lines.append(f"Date:      {meta.date}")
        if meta.location:
            lines.append(f"Location:  {meta.location}")
        lines.append(f"Pages:     1 - {total_body_end_page}")
        lines.append("")

    lines.append(_center(meta.title.upper(), width))
    lines.append("")
    lines.append("")
    lines.append(_center("APPEARANCES / IDENTIFIED SPEAKERS:", width))
    lines.append("")

    # Render user-supplied appearances or identified speakers (deduplicated)
    if meta.appearances:
        for app in meta.appearances[:5]:
            role_txt = app.get("role") or app.get("title") or "Participant"
            name_txt = app.get("name") or ""
            aff_txt = app.get("affiliation") or ""
            entry = f"{role_txt}: {name_txt}" + (f" ({aff_txt})" if aff_txt else "")
            for wline in textwrap.wrap(entry, width=width - 2):
                lines.append(f"  {wline}")
    else:
        seen_entries: set[str] = set()
        for cid, info in speaker_map.items():
            label = info.get("court_label") or cid
            name = info.get("name")
            title = info.get("title") or info.get("role")
            parts = [p for p in [name, title] if p]
            desc = " — ".join(parts) if parts else "Unidentified speaker"
            entry = f"{label}: {desc}"
            if entry.lower() in seen_entries:
                continue
            seen_entries.add(entry.lower())
            if len(seen_entries) > 6:
                break
            for wline in textwrap.wrap(entry, width=width - 2):
                lines.append(f"  {wline}")

    attr = resolve_attribution_summary(meta)
    # Place Prepared By / Attribution near bottom
    footer_lines = [f"Prepared By:  {attr['prepared_by']}"[:width]]
    if attr["transcribed_by_explicit"] and attr["transcribed_by_explicit"] != attr["prepared_by"]:
        footer_lines.append(f"Transcribed By: {attr['transcribed_by_explicit']}"[:width])
    if attr["translated_to"] or attr["translated_by"]:
        tr_txt = " / ".join(p for p in [attr["translated_to"], attr["translated_by"]] if p)
        if attr.get("bilingual_mode") and attr["bilingual_mode"] != "source_only":
            tr_txt = f"{tr_txt} ({attr['bilingual_mode']})"
        footer_lines.append(f"Translation:  {tr_txt}"[:width])
    if attr["reviewer_display"]:
        footer_lines.append(f"Reviewer:     {attr['reviewer_display']}"[:width])
    footer_lines.append(f"Source File:  {source_name}"[:width])
    max_top = max(0, lpp - len(footer_lines) - 1)
    lines = lines[:max_top]
    while len(lines) < max_top:
        lines.append("")
    lines.append("")
    lines.extend(footer_lines)

    return TranscriptPage(
        page_number=1,
        kind="cover",
        lines=_pad_page(lines, lpp),
        show_line_numbers=True,
    )


def _build_index_and_speaker_key_page(
    meta: TranscriptMetadata,
    speaker_map: dict[str, dict[str, Any]],
    body_start_page: int,
    word_index_start_page: int | None,
    provenance_page: int | None,
) -> TranscriptPage:
    lpp = max(20, min(32, int(meta.lines_per_page)))
    width = max(48, min(64, int(meta.chars_per_line)))
    lines: list[str] = []

    lines.append(_center("INDEX & SPEAKER IDENTIFICATION KEY", width))
    lines.append("")
    lines.append(f"{'SECTION':<{width - 6}}{'PAGE':>6}")
    lines.append("-" * width)
    session_label = meta.session.upper() if meta.session else "TRANSCRIPT OF PROCEEDINGS / RECORDING"
    lines.append(f"{session_label[:width - 6]:<{width - 6}}{body_start_page:>6}")
    if word_index_start_page:
        lines.append(f"{'WORD INDEX (CONCORDANCE)':<{width - 6}}{word_index_start_page:>6}")
    if provenance_page:
        lines.append(f"{'SOURCE, METHOD & ATTRIBUTION RECORD':<{width - 6}}{provenance_page:>6}")
    lines.append("")
    lines.append("SPEAKER IDENTIFICATION KEY:")
    lines.append("-" * width)

    for cid, info in speaker_map.items():
        if len(lines) >= lpp - 1:
            break
        label = str(info.get("court_label") or cid)
        name = info.get("name") or "(Unidentified)"
        title = info.get("title") or info.get("role") or ""
        conf = str(info.get("confidence") or "unidentified").upper()
        warn = " [MIXED]" if info.get("mixed_cluster_warning") else ""
        head = f"{label}  [{cid} | {conf}{warn}]"
        detail = f"    Name/Title: {name}" + (f" — {title}" if title else "")
        for wline in textwrap.wrap(head, width=width):
            if len(lines) < lpp:
                lines.append(wline)
        for wline in textwrap.wrap(detail, width=width, subsequent_indent="      "):
            if len(lines) < lpp:
                lines.append(wline)

    return TranscriptPage(
        page_number=2,
        kind="index",
        lines=_pad_page(lines, lpp),
        show_line_numbers=True,
    )


def _build_word_index_pages(
    word_index: dict[str, list[str]],
    meta: TranscriptMetadata,
    start_page_num: int,
) -> list[TranscriptPage]:
    """Build 2-column alphabetical Word Index pages (like Heaven Duvall-Cox pages 15-17)."""
    if not word_index:
        return []
    lpp = max(20, min(32, int(meta.lines_per_page)))
    width = max(48, min(64, int(meta.chars_per_line)))
    col_w = (width - 2) // 2

    entries: list[str] = []
    current_letter = ""
    for word, refs in word_index.items():
        letter = word[0].upper()
        if letter != current_letter:
            current_letter = letter
            if entries:
                entries.append("")
            entries.append(f"--- {letter} ---")
        line_str = f"{word}  {' '.join(refs)}"
        wrapped = textwrap.wrap(line_str, width=col_w, subsequent_indent="  ")
        entries.extend(wrapped)

    rows_per_page = lpp - 2  # reserve 2 header lines
    per_page_capacity = rows_per_page * 2
    pages: list[TranscriptPage] = []
    page_num = start_page_num

    for offset in range(0, len(entries), per_page_capacity):
        batch = entries[offset : offset + per_page_capacity]
        left_col = batch[:rows_per_page]
        right_col = batch[rows_per_page:]
        page_lines = [_center("WORD INDEX (PAGE:LINE)", width), ""]
        for r in range(rows_per_page):
            lc = left_col[r] if r < len(left_col) else ""
            rc = right_col[r] if r < len(right_col) else ""
            page_lines.append(f"{lc:<{col_w}}  {rc:<{col_w}}".rstrip())
        pages.append(
            TranscriptPage(
                page_number=page_num,
                kind="word_index",
                lines=_pad_page(page_lines, lpp),
                show_line_numbers=False,
            )
        )
        page_num += 1
    return pages


def _build_provenance_page(
    job_meta: dict[str, Any],
    speaker_map: dict[str, dict[str, Any]],
    meta: TranscriptMetadata,
    page_num: int,
) -> TranscriptPage:
    lpp = max(20, min(32, int(meta.lines_per_page)))
    width = max(48, min(64, int(meta.chars_per_line)))
    probe = job_meta.get("probe") or {}
    passes = job_meta.get("passes") or []
    specs = job_meta.get("system_specs") or {}

    lines: list[str] = [
        _center("SOURCE, METHOD & ATTRIBUTION RECORD", width),
        _center("--o0o--", width),
        "",
    ]

    def add_wrapped(text: str, sub: str = "  ") -> None:
        for wl in textwrap.wrap(text, width=width, subsequent_indent=sub):
            if len(lines) < lpp:
                lines.append(wl)

    attr = resolve_attribution_summary(meta)
    if attr["effective_status_banner"]:
        add_wrapped(f"Status: {attr['effective_status_banner']}.")
    add_wrapped(f"Review Status: {attr['review_label']}")
    if attr["fail_closed_reason"]:
        add_wrapped(f"Notice: {attr['fail_closed_reason']}")
    add_wrapped(f"Prepared By: {attr['prepared_by']}")
    if attr["transcribed_by_explicit"]:
        add_wrapped(f"Transcribed By: {attr['transcribed_by_explicit']}")
    if attr["translated_to"] or attr["translated_by"]:
        tr_txt = " / ".join(p for p in [attr["translated_to"], attr["translated_by"]] if p)
        if attr.get("bilingual_mode") and attr["bilingual_mode"] != "source_only":
            tr_txt = f"{tr_txt} ({attr['bilingual_mode']})"
        add_wrapped(f"Translation: {tr_txt}")
    if attr["reviewer_display"]:
        add_wrapped(f"Reviewer: {attr['reviewer_display']}")
    add_wrapped(f"Source Kind: {attr['source_kind']}")
    lines.append("")
    add_wrapped(f"Source File: {Path(str(probe.get('path', 'unknown'))).name}")
    if probe.get("sha256"):
        add_wrapped(f"Source SHA-256: {probe['sha256']}")
    if probe.get("duration_seconds") is not None:
        add_wrapped(
            f"Duration: {format_elapsed(float(probe['duration_seconds']))} "
            f"({probe.get('sample_rate') or '?'} Hz, {probe.get('channels') or '?'} ch)"
        )

    if meta.include_system_specs and specs:
        lines.append("")
        gpu_txt = specs.get("gpu_name") or "CPU-only"
        if specs.get("gpu_vram_mib"):
            gpu_txt += f" ({specs['gpu_vram_mib'] / 1024.0:.1f} GiB VRAM)"
        add_wrapped(f"GPU: {gpu_txt}")
        if specs.get("cpu_name"):
            add_wrapped(f"CPU: {specs['cpu_name']}")
        if specs.get("os_platform"):
            add_wrapped(f"OS: {specs['os_platform']}")
        if specs.get("nemo_speech_version"):
            add_wrapped(f"Runtime: {specs['nemo_speech_version']} | Precision: {specs.get('selected_precision', 'auto')}")

    if meta.include_model_details:
        lines.append("")
        add_wrapped(f"Pipeline Profile: {job_meta.get('profile', 'unknown')}  |  Primary Pass: {job_meta.get('primary_pass', 'unknown')}")
        add_wrapped("Executed Passes:")
        for p in passes[:6]:
            add_wrapped(
                f"- {p.get('pass_name')}: {Path(str(p.get('model', ''))).name} "
                f"[{p.get('channel')}] ({p.get('item_count')} items, {p.get('elapsed_seconds')}s)",
                sub="    ",
            )

    mixed = [cid for cid, info in speaker_map.items() if info.get("mixed_cluster_warning")]
    if mixed:
        lines.append("")
        add_wrapped(f"Mixed-Cluster Warnings: {', '.join(mixed)} — review turns flagged in speaker_map.json.")

    lines.append("")
    add_wrapped(f"Generated UTC: {_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}")

    return TranscriptPage(
        page_number=page_num,
        kind="provenance",
        lines=_pad_page(lines, lpp),
        show_line_numbers=True,
    )


def paginate_court_transcript(
    turns: list[dict[str, Any]],
    speaker_map: dict[str, dict[str, Any]],
    job_meta: dict[str, Any],
    meta: TranscriptMetadata,
) -> tuple[list[TranscriptPage], dict[str, list[str]]]:
    """Produce the complete paginated list of TranscriptPage objects shared across all outputs."""
    body_start_page = 3
    body_pages, word_index = _build_body_pages(turns, speaker_map, meta, start_page_num=body_start_page)
    last_body_page = body_pages[-1].page_number if body_pages else body_start_page

    next_page = last_body_page + 1
    word_index_pages: list[TranscriptPage] = []
    word_index_start: int | None = None
    if meta.include_word_index and word_index:
        word_index_start = next_page
        word_index_pages = _build_word_index_pages(word_index, meta, start_page_num=next_page)
        next_page = word_index_pages[-1].page_number + 1

    provenance_pages: list[TranscriptPage] = []
    provenance_start: int | None = None
    if meta.include_provenance_page:
        provenance_start = next_page
        provenance_pages = [_build_provenance_page(job_meta, speaker_map, meta, page_num=next_page)]

    source_name = Path(str((job_meta.get("probe") or {}).get("path") or "audio")).name
    cover = _build_cover_page(meta, speaker_map, total_body_end_page=last_body_page, source_name=source_name)
    index_page = _build_index_and_speaker_key_page(
        meta,
        speaker_map,
        body_start_page=body_start_page,
        word_index_start_page=word_index_start,
        provenance_page=provenance_start,
    )

    all_pages = [cover, index_page, *body_pages, *word_index_pages, *provenance_pages]
    return all_pages, word_index


def _resolve_pdf_fonts() -> dict[str, str]:
    """Register Unicode-capable TrueType fonts for ReportLab with safe Type-1 fallback."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    registered = set(pdfmetrics.getRegisteredFontNames())
    resolved = {
        "mono": "Courier",
        "sans": "Helvetica",
        "sans_bold": "Helvetica-Bold",
        "cjk": "",
        "indic": "",
        "arabic": "",
    }

    candidates = (
        ("mono", "RoshiCourtMono", [
            (r"C:\Windows\Fonts\cour.ttf", None),
            (r"C:\Windows\Fonts\consola.ttf", None),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", None),
            ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", None),
            ("/System/Library/Fonts/Supplemental/Courier New.ttf", None),
        ]),
        ("sans", "RoshiCourtSans", [
            (r"C:\Windows\Fonts\arial.ttf", None),
            (r"C:\Windows\Fonts\segoeui.ttf", None),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None),
            ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", None),
            ("/System/Library/Fonts/Supplemental/Arial.ttf", None),
        ]),
        ("sans_bold", "RoshiCourtSansBold", [
            (r"C:\Windows\Fonts\arialbd.ttf", None),
            (r"C:\Windows\Fonts\segoeuib.ttf", None),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", None),
            ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", None),
            ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None),
        ]),
        ("cjk", "RoshiCourtCJK", [
            (r"C:\Windows\Fonts\malgun.ttf", None),
            (r"C:\Windows\Fonts\simsun.ttc", 0),
        ]),
        ("indic", "RoshiCourtIndic", [
            (r"C:\Windows\Fonts\Nirmala.ttc", 0),
        ]),
        ("arabic", "RoshiCourtArabic", [
            (r"C:\Windows\Fonts\arial.ttf", None),
            (r"C:\Windows\Fonts\segoeui.ttf", None),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", None),
        ]),
    )
    for role, reg_name, paths in candidates:
        if reg_name in registered:
            resolved[role] = reg_name
            continue
        for font_path, sub_idx in paths:
            fp = Path(font_path)
            if not fp.is_file():
                continue
            try:
                kwargs = {"subfontIndex": sub_idx} if sub_idx is not None else {}
                pdfmetrics.registerFont(TTFont(reg_name, str(fp), **kwargs))
                resolved[role] = reg_name
                break
            except Exception:
                continue
    return resolved


def _prepare_pdf_line(text: str) -> str:
    """Apply optional RTL visual ordering for Arabic/Hebrew runs when rendering PDFs."""
    if not text or not re.search(r"[\u0590-\u08FF]", text):
        return text
    try:
        from bidi.algorithm import get_display  # type: ignore[import-not-found]

        try:
            import arabic_reshaper  # type: ignore[import-not-found]

            text = arabic_reshaper.reshape(text)
        except Exception:
            pass
        return str(get_display(text))
    except Exception:
        return text


def _pick_pdf_body_font(text: str, fonts: dict[str, str]) -> str:
    if re.search(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", text) and fonts.get("arabic"):
        return fonts["arabic"]
    if re.search(r"[\u0900-\u097F]", text) and fonts.get("indic"):
        return fonts["indic"]
    if re.search(r"[\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]", text) and fonts.get("cjk"):
        return fonts["cjk"]
    return fonts["mono"]


def render_court_pdf(
    pages: list[TranscriptPage],
    meta: TranscriptMetadata,
    output_pdf: Path,
) -> Path:
    """Render an authentic California court-reporter style PDF using ReportLab with Unicode TTF support."""
    from reportlab.lib.colors import HexColor, black, white
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    fonts = _resolve_pdf_fonts()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_pdf), pagesize=letter)
    page_w, page_h = letter  # 612 x 792 pt

    # Exact court-reporter geometry (mirrors Monterey County Superior Court / Cypress CSR PDFs)
    box_left = 90.0    # 1.25 in
    box_right = 576.0  # 8.00 in
    box_bottom = 58.0  # 0.80 in
    box_top = 730.0    # 10.14 in (leaving 0.86 in top header)
    num_x = 76.0       # right-aligned line numbers in left gutter
    text_x = 104.0     # inner left text margin inside frame

    lpp = max(20, min(32, int(meta.lines_per_page)))
    usable_h = (box_top - 16.0) - (box_bottom + 14.0)
    line_step = usable_h / max(1, lpp - 1) if lpp > 1 else 22.0
    first_baseline = box_top - 22.0

    header_left_1 = (meta.case_name or meta.title).upper()[:46]
    header_left_2 = (meta.case_number or "").upper()[:30]
    header_date = meta.date or _dt.date.today().strftime("%B %d, %Y")
    footer_center_1 = meta.court_name or meta.prepared_by
    footer_center_2 = meta.county or meta.prepared_by
    footer_right = _dt.datetime.now().strftime("%m-%d-%Y %I:%M%p")

    c.setTitle(meta.title)
    c.setAuthor(meta.prepared_by)

    for pg in pages:
        # Running Header (above box)
        c.setFillColor(black)
        c.setFont(fonts["sans_bold"], 9.0)
        c.drawString(box_left, box_top + 22, _prepare_pdf_line(header_left_1))
        if header_left_2:
            c.setFont(fonts["sans"], 8.5)
            c.drawString(box_left, box_top + 10, _prepare_pdf_line(header_left_2))
        c.setFont(fonts["sans"], 9.0)
        c.drawCentredString((box_left + box_right) / 2.0, box_top + 10, _prepare_pdf_line(header_date))
        c.drawRightString(box_right, box_top + 10, f"Page {pg.page_number}")

        # Outer court-reporter box border
        c.setStrokeColor(black)
        c.setLineWidth(0.75)
        c.rect(box_left, box_bottom, box_right - box_left, box_top - box_bottom)

        # Optional status pill on cover page (disabled by default for clean court layout)
        banner_txt = resolve_attribution_summary(meta)["effective_status_banner"]
        if pg.kind == "cover" and meta.show_status_badge and banner_txt:
            pill_w, pill_h = 158.0, 26.0
            pill_x = box_right - pill_w - 18.0
            pill_y = box_top - 384.0
            c.setFillColor(HexColor("#1E3A5F"))
            c.roundRect(pill_x, pill_y, pill_w, pill_h, 5.0, stroke=0, fill=1)
            c.setFillColor(white)
            c.setFont(fonts["sans_bold"], 8.0)
            parts = banner_txt.upper().split(" ", 1)
            if len(parts) == 2:
                c.drawCentredString(pill_x + pill_w / 2.0, pill_y + 14.5, parts[0][:24])
                c.drawCentredString(pill_x + pill_w / 2.0, pill_y + 5.0, parts[1][:24])
            else:
                c.drawCentredString(pill_x + pill_w / 2.0, pill_y + 9.5, parts[0][:24])
            c.setFillColor(black)

        # Transcript lines + left gutter line numbers
        font_size = 11.5 if pg.kind != "word_index" else 9.5
        for idx, line in enumerate(pg.lines[:lpp]):
            y = first_baseline - idx * line_step
            if pg.show_line_numbers:
                c.setFont(fonts["mono"], 10.5)
                c.drawRightString(num_x, y, str(idx + 1))
            if line:
                line_font = _pick_pdf_body_font(line, fonts)
                c.setFont(line_font, font_size)
                c.drawString(text_x, y, _prepare_pdf_line(line))

        # Running Footer (below box)
        c.setFont(fonts["sans"], 8.0)
        c.drawCentredString((box_left + box_right) / 2.0, box_bottom - 16, _prepare_pdf_line(footer_center_1[:72]))
        c.drawCentredString((box_left + box_right) / 2.0, box_bottom - 26, _prepare_pdf_line(footer_center_2[:72]))
        c.drawRightString(box_right, box_bottom - 26, footer_right)

        c.showPage()

    c.save()
    return output_pdf


def render_court_docx(
    pages: list[TranscriptPage],
    meta: TranscriptMetadata,
    output_docx: Path,
) -> Path:
    """Render an editable Courier New 12pt court-reporter DOCX matching exact page:line layout."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.95)
    section.right_margin = Inches(0.75)

    # Header & Footer
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hdr_run = hdr.add_run(
        f"{(meta.case_name or meta.title).upper()}   |   {meta.case_number or ''}   |   {meta.date or ''}".strip(" |")
    )
    hdr_run.font.name = "Courier New"
    hdr_run.font.size = Pt(9)

    attr = resolve_attribution_summary(meta)
    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ftr_parts = [meta.court_name or attr["transcribed_by"], attr["effective_status_banner"]]
    if attr["reviewer_display"] and attr["effective_review_status"] != "draft_unofficial":
        ftr_parts.append(attr["review_label"])
    ftr_run = ftr.add_run("  —  ".join(ftr_parts))
    ftr_run.font.name = "Courier New"
    ftr_run.font.size = Pt(8.5)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Courier New"
    normal_style.font.size = Pt(11)

    for pg_idx, pg in enumerate(pages):
        if pg_idx > 0:
            doc.add_page_break()

        top_p = doc.add_paragraph()
        top_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        top_p.paragraph_format.space_before = Pt(0)
        top_p.paragraph_format.space_after = Pt(4)
        tr = top_p.add_run(f"Page {pg.page_number}")
        tr.font.name = "Courier New"
        tr.font.size = Pt(9.5)
        tr.bold = True

        font_pt = Pt(11) if pg.kind != "word_index" else Pt(9.5)
        for line_idx, line in enumerate(pg.lines, start=1):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = Pt(21.5 if meta.lines_per_page <= 28 else 19.5)
            prefix = f"{line_idx:>2}  |  " if pg.show_line_numbers else "       "
            run = p.add_run(prefix + line)
            run.font.name = "Courier New"
            run.font.size = font_pt

    doc.save(str(output_docx))
    return output_docx


def render_court_txt(
    pages: list[TranscriptPage],
    meta: TranscriptMetadata,
    output_txt: Path,
) -> Path:
    """Render fixed-width line-numbered court transcript plain text matching exact PDF Page:Line."""
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    header_title = (meta.case_name or meta.title).upper()
    out: list[str] = []
    for pg in pages:
        out.append(f"{header_title:<54} Page {pg.page_number}")
        out.append("=" * 64)
        for idx, line in enumerate(pg.lines, start=1):
            if pg.show_line_numbers:
                out.append(f"{idx:>2} | {line}")
            else:
                out.append(f"     {line}")
        out.append("=" * 64)
        out.append("")
    output_txt.write_text("\n".join(out), encoding="utf-8")
    return output_txt


def render_court_markdown(
    pages: list[TranscriptPage],
    meta: TranscriptMetadata,
    output_md: Path,
) -> Path:
    """Render page-by-page line-numbered Markdown matching the court-reporter transcript MD convention."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    header_title = (meta.case_name or meta.title).upper()
    attr = resolve_attribution_summary(meta)
    out: list[str] = [
        f"# {meta.title}",
        "",
        f"- **Status**: {attr['effective_status_banner']}",
        f"- **Review Status**: {attr['review_label']}",
        f"- **Case / Subject**: {meta.case_name or meta.title}" + (f" (`{meta.case_number}`)" if meta.case_number else ""),
        f"- **Pages**: {len(pages)} ({meta.lines_per_page} lines/page)",
        f"- **Prepared By**: {attr['prepared_by']}",
        f"- **Source Kind**: `{attr['source_kind']}`",
    ]
    if attr["transcribed_by_explicit"]:
        out.append(f"- **Transcribed By**: {attr['transcribed_by_explicit']}")
    if attr["translated_to"] or attr["translated_by"]:
        tr_txt = " / ".join(p for p in [attr["translated_to"], attr["translated_by"]] if p)
        out.append(f"- **Translation**: {tr_txt}")
    if attr["reviewer_display"]:
        out.append(f"- **Reviewer**: {attr['reviewer_display']}")
    if attr["fail_closed_reason"]:
        out.append(f"- **Notice**: {attr['fail_closed_reason']}")
    out.append("")
    for pg in pages:
        out.append(f"## Page {pg.page_number}")
        out.append("")
        out.append("```text")
        out.append(f"{header_title:<54} Page {pg.page_number}")
        for idx, line in enumerate(pg.lines, start=1):
            if pg.show_line_numbers:
                out.append(f"{idx:>2}  {line}".rstrip())
            else:
                out.append(f"    {line}".rstrip())
        out.append("```")
        out.append("")
        out.append("---")
        out.append("")

    output_md.write_text("\n".join(out), encoding="utf-8")
    return output_md


def render_timestamped_markdown(
    turns: list[dict[str, Any]],
    speaker_map: dict[str, dict[str, Any]],
    job_meta: dict[str, Any],
    meta: TranscriptMetadata,
    output_md: Path,
) -> Path:
    """Render elapsed-timestamp review Markdown modeled on FTR TRANSCRIPT_REV07.md."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    probe = job_meta.get("probe") or {}
    attr = resolve_attribution_summary(meta)
    out: list[str] = [
        f"# {meta.title} — Timestamped Review Transcript",
        "",
        f"Prepared by {attr['prepared_by']}. **{attr['effective_status_banner']}.** ({attr['review_label']})",
        "",
        f"- **Source**: `{probe.get('path', 'unknown')}` (`{attr['source_kind']}`)",
        f"- **Duration**: `{format_elapsed(float(probe.get('duration_seconds') or 0.0))}`",
        f"- **Profile**: `{job_meta.get('profile', 'unknown')}` (primary: `{job_meta.get('primary_pass', 'unknown')}`)",
    ]
    if attr["transcribed_by_explicit"]:
        out.append(f"- **Transcribed By**: {attr['transcribed_by_explicit']}")
    if attr["translated_to"] or attr["translated_by"]:
        tr_txt = " / ".join(p for p in [attr["translated_to"], attr["translated_by"]] if p)
        out.append(f"- **Translation**: {tr_txt}")
    if attr["reviewer_display"]:
        out.append(f"- **Reviewer**: {attr['reviewer_display']}")
    if attr["fail_closed_reason"]:
        out.append(f"- **Notice**: {attr['fail_closed_reason']}")
    out.extend([
        "",
        "## Identified Speakers",
        "",
        "| Cluster | Court Label | Name | Title / Role | Confidence |",
        "|---|---|---|---|---|",
    ])
    for cid, info in speaker_map.items():
        warn = " (mixed warning)" if info.get("mixed_cluster_warning") else ""
        out.append(
            f"| `{cid}` | **{info.get('court_label') or cid}** | {info.get('name') or '—'} | "
            f"{info.get('title') or info.get('role') or '—'} | {info.get('confidence', 'unidentified')}{warn} |"
        )
    out.extend(["", "## Transcript", ""])

    for t in turns:
        label, info = _resolve_turn_label(t, speaker_map, meta.label_style)
        start_s = format_elapsed(float(t.get("start", 0.0)))
        end_s = format_elapsed(float(t.get("end", 0.0)))
        full_name = info.get("name")
        heading_speaker = f"{label} ({full_name})" if (full_name and full_name.upper() not in label.upper()) else label
        flag = " *(review: model disagreement)*" if t.get("uncertain") else ""
        out.append(f"**{start_s}–{end_s} — {heading_speaker}** `{t.get('turn_id')}`{flag}")
        out.append("")
        out.append(str(t.get("text") or "").strip())
        if (meta.bilingual_mode or "").strip().lower() == "bilingual" and t.get("translated_text"):
            tr_tag = str(t.get("target_language") or meta.translated_to or "TR").strip().upper()
            out.append(f"> **[{tr_tag}]** {str(t['translated_text']).strip()}")
        if t.get("alternatives"):
            out.append("")
            for alt in t["alternatives"][:2]:
                out.append(f"> *Alt ({alt.get('pass_name')}, sim={alt.get('similarity')}):* {alt.get('text')}")
        out.append("")

    output_md.write_text("\n".join(out), encoding="utf-8")
    return output_md


def _srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _vtt_time(seconds: float) -> str:
    return _srt_time(seconds).replace(",", ".")


def render_subtitles(
    turns: list[dict[str, Any]],
    speaker_map: dict[str, dict[str, Any]],
    meta: TranscriptMetadata,
    output_srt: Path | None = None,
    output_vtt: Path | None = None,
) -> dict[str, str]:
    written: dict[str, str] = {}
    srt_lines: list[str] = []
    vtt_lines: list[str] = ["WEBVTT", ""]

    for idx, t in enumerate(turns, start=1):
        label, _ = _resolve_turn_label(t, speaker_map, meta.label_style)
        start = float(t.get("start", 0.0))
        end = max(start + 0.1, float(t.get("end", start + 0.1)))
        text = f"{label}: {str(t.get('text') or '').strip()}"
        if (meta.bilingual_mode or "").strip().lower() == "bilingual" and t.get("translated_text"):
            tr_tag = str(t.get("target_language") or meta.translated_to or "TR").strip().upper()
            text += f"\n[{tr_tag}] {str(t['translated_text']).strip()}"

        srt_lines.extend([str(idx), f"{_srt_time(start)} --> {_srt_time(end)}", text, ""])
        vtt_lines.extend([f"{_vtt_time(start)} --> {_vtt_time(end)}", text, ""])

    if output_srt:
        output_srt.parent.mkdir(parents=True, exist_ok=True)
        output_srt.write_text("\n".join(srt_lines), encoding="utf-8")
        written["srt"] = str(output_srt)
    if output_vtt:
        output_vtt.parent.mkdir(parents=True, exist_ok=True)
        output_vtt.write_text("\n".join(vtt_lines), encoding="utf-8")
        written["vtt"] = str(output_vtt)
    return written


def render_all_formats(
    turns: list[dict[str, Any]],
    speaker_map: dict[str, dict[str, Any]],
    job_meta: dict[str, Any],
    meta: TranscriptMetadata,
    output_dir: Path,
    *,
    stem: str = "transcript",
    formats: list[str] | None = None,
) -> dict[str, Any]:
    """Render requested court-reporter formats into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    req_formats = [f.strip().lower() for f in (formats or ["pdf", "docx", "md", "txt", "timestamped_md", "srt"])]

    pages, word_index = paginate_court_transcript(turns, speaker_map, job_meta, meta)
    files: dict[str, str] = {}
    warnings: list[str] = []

    if "pdf" in req_formats:
        try:
            pdf_path = render_court_pdf(pages, meta, output_dir / f"{stem}_COURT.pdf")
            files["pdf"] = str(pdf_path)
        except Exception as exc:
            warnings.append(f"PDF rendering skipped/failed: {exc}")

    if "docx" in req_formats:
        try:
            docx_path = render_court_docx(pages, meta, output_dir / f"{stem}_COURT.docx")
            files["docx"] = str(docx_path)
        except Exception as exc:
            warnings.append(f"DOCX rendering skipped/failed: {exc}")

    if "txt" in req_formats:
        files["txt"] = str(render_court_txt(pages, meta, output_dir / f"{stem}_COURT.txt"))

    if "md" in req_formats:
        files["md"] = str(render_court_markdown(pages, meta, output_dir / f"{stem}_COURT.md"))

    if "timestamped_md" in req_formats:
        files["timestamped_md"] = str(
            render_timestamped_markdown(turns, speaker_map, job_meta, meta, output_dir / f"{stem}_TIMESTAMPED.md")
        )

    sub_res = render_subtitles(
        turns,
        speaker_map,
        meta,
        output_srt=(output_dir / f"{stem}.srt") if "srt" in req_formats else None,
        output_vtt=(output_dir / f"{stem}.vtt") if "vtt" in req_formats else None,
    )
    files.update(sub_res)

    return {
        "page_count": len(pages),
        "lines_per_page": meta.lines_per_page,
        "indexed_words": len(word_index),
        "attribution": resolve_attribution_summary(meta),
        "files": files,
        "warnings": warnings,
    }
