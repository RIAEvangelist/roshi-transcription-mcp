"""Roshi's Transcription MCP — Antigravity / MCP 2.x Server for Nemotron Diarization & Court-Reporter Transcripts.

Capabilities:
- Local GPU speaker diarization (NVIDIA Nemotron-3-Diarization / Sortformer v2 via NeMo-Speech.cpp)
- Fast, Dual (Nemotron-3.5 + Parakeet TDT v3), and Court (FTR-style multi-pass + stereo L/R split) ASR
- Automatic speaker identification by name, title, or both (self-introductions, direct-address reply
  pairing, courtroom role heuristics, roster/minute-order reconciliation, mixed-cluster warnings)
- Court-reporter transcript document generation (PDF, DOCX, line-numbered MD/TXT, timestamped MD, SRT/VTT)
  with 25/28 numbered lines per page, caption/appearances cover, speaker key, word index, and provenance
- Persistent jobs with non-destructive listening corrections and instant re-rendering
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from . import LICENSE_SPDX, OPTIONAL_BUNDLE_SKU_ID, SERVICE_ID, SKU_ID, SUPPORTED_SOURCE_KINDS, __version__

from .accounts import (
    AccountNotFoundError,
    add_label,
    get_account_status,
    remove_account,
    remove_label,
    set_default_account,
    upsert_account,
)
from .engine import pull_nemo_model, run_standalone_diarization
from .hosting import (
    DEFAULT_PORT as HOSTING_DEFAULT_PORT,
    bind_host_for_mode,
    load_hosting_config,
    manage_hosting_action,
)
from .jobs import JobManager
from .runtime import (
    MissingDependenciesError,
    check_readiness,
    ensure_dependencies,
    inspect_runtime,
    is_model_installed,
    prepare_wav_inputs,
    probe_audio,
)

jobs = JobManager()

mcp = MCPServer(
    name="roshi-transcription-mcp",
    instructions=(
        "Local GPU speaker diarization (NVIDIA Nemotron-3-Diarization) and multi-pass transcription "
        "(Nemotron-3.5 ASR, Parakeet TDT v3, optional Whisper) with automatic speaker identification "
        "by name and/or title and court-reporter style transcript generation (PDF, DOCX, line-numbered "
        "Markdown/TXT, timestamped review Markdown, SRT/VTT). "
        "MANDATORY SPEAKER INFERENCE POLICY: Always do your best to infer the title, name, or both for "
        "every speaker based on full conversational context (self-introductions, greeting and direct-address "
        "reply pairing across nearby turns, legal/courtroom/police/medical/counseling/family/service role cues, "
        "recording title/metadata, and supplied roster). Never leave speakers as generic placeholders "
        "('SPEAKER 1', 'D1') when context supports an honest inferred name, title/role, or both; pass any known "
        "names/roles via `roster` and follow up with `update_speakers` / `reidentify_speakers` when context "
        "reveals a speaker's identity. Never fabricate a proper name not supported by context or roster, and "
        "always disclose provenance (`self_intro`, `direct_address`, `role_heuristic`, `context_llm`, `roster_match`, "
        "`manual`). "
        "If any tool returns status='missing_dependencies', alert the user about the missing runtimes/models and "
        "either call setup_dependencies(...) to install/pull them automatically or share the manual commands."
    ),
)


# ----------------------------------------------------------------------
# Runtime & Model Management
# ----------------------------------------------------------------------


@mcp.tool(
    title="Diarization Runtime Doctor",
    description=(
        "Inspect local GPU hardware, NeMo-Speech.cpp binary, cached diarization and ASR models "
        "(Nemotron-3-Diarization, Nemotron-3.5, Parakeet TDT v3, Whisper), FFmpeg, and PDF/DOCX renderers. "
        "Includes ready flag, missing_dependencies list, and agent_guidance if anything needs setup."
    ),
    annotations=ToolAnnotations(
        title="Diarization Runtime Doctor",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def diarization_doctor(profile: str = "dual") -> dict[str, Any]:
    """Return full local runtime and model readiness report (plus missing dependency alerts if any)."""
    env = inspect_runtime(profile=profile)
    payload = env.to_dict()
    payload.update(
        {
            "service_id": SERVICE_ID,
            "version": __version__,
            "sku": SKU_ID,
            "optional_bundle_sku": OPTIONAL_BUNDLE_SKU_ID,
            "standalone_mode": True,
            "requires_ftr_mcp": False,
            "license_spdx": LICENSE_SPDX,
            "supported_source_kinds": list(SUPPORTED_SOURCE_KINDS),
        }
    )
    return payload


@mcp.tool(
    title="Setup & Install Missing Dependencies",
    description=(
        "Automatically install missing local dependencies for Roshi's Transcription MCP: "
        "installs NVIDIA NeMo-Speech.cpp (official no-admin installer), ensures FFmpeg is available "
        "(zero-admin bundled imageio-ffmpeg or system package manager), and pulls required models "
        "(Nemotron-3-Diarization, Nemotron-3.5 ASR, Parakeet TDT v3) into the local cache."
    ),
    annotations=ToolAnnotations(
        title="Setup & Install Missing Dependencies",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
def setup_dependencies(
    profile: str = "dual",
    install_nemo_speech: bool = True,
    install_ffmpeg: bool = True,
    pull_models: list[str] | None = None,
    account: str | None = None,
) -> dict[str, Any]:
    """Install missing NeMo-Speech.cpp runtime, FFmpeg, and required models automatically.

    Args:
        profile: Target profile ('fast', 'dual', or 'court') determining which models to pull when pull_models is None.
        install_nemo_speech: Run NVIDIA's official NeMo-Speech.cpp installer if nemo-speech is missing (default True).
        install_ffmpeg: Install bundled imageio-ffmpeg / system FFmpeg if ffmpeg is missing (default True).
        pull_models: Optional explicit list of model aliases/repos to pull; omit to pull all models required by profile.
        account: Optional Hugging Face account alias, username, or label for gated model pulls.
    """
    return ensure_dependencies(
        profile=profile,
        install_nemo_speech=install_nemo_speech,
        install_ffmpeg=install_ffmpeg,
        pull_models=pull_models,
        account=account,
    )


@mcp.tool(
    title="Pull NeMoSpeech Model",
    description=(
        "Download a pinned model into the local NeMoSpeech cache (for example 'parakeet-tdt', "
        "'nemotron-3.5', 'nemotron-3-diarization', or 'sortformer'). Optionally specify a named "
        "Hugging Face account alias, username, or label for gated models. Returns a structured "
        "missing_dependencies alert if NeMo-Speech.cpp is not installed."
    ),
    annotations=ToolAnnotations(
        title="Pull NeMoSpeech Model",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
def pull_model(model_name: str, account: str | None = None) -> dict[str, Any]:
    """Pull an indexed NeMoSpeech model via `nemo-speech pull`."""
    try:
        return pull_nemo_model(model_name, account=account)
    except MissingDependenciesError as exc:
        return exc.payload


# ----------------------------------------------------------------------
# Hugging Face Multi-Account Credential Management
# ----------------------------------------------------------------------


@mcp.tool(
    title="List Hugging Face Accounts",
    description=(
        "List configured local Hugging Face accounts (aliases, usernames, labels, default flag, "
        "and masked token previews) plus active token resolution status (env / auth.json / local store / "
        "sibling Model Manager / ~/.env). Never returns raw HF_TOKEN values."
    ),
    annotations=ToolAnnotations(
        title="List Hugging Face Accounts",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def list_accounts() -> dict[str, Any]:
    """Return sanitized Hugging Face account inventory and active credential status."""
    return get_account_status()


@mcp.tool(
    title="Manage Hugging Face Accounts",
    description=(
        "Manage named local Hugging Face accounts in ~/.roshi-transcription-mcp/accounts.json "
        "for gated diarization and ASR models. Actions: 'list', 'add' (or 'upsert'), "
        "'default' (or 'set_default'), 'label' (or 'add_label'), 'unlabel' (or 'remove_label'), "
        "and 'remove' (or 'delete'). Never returns raw HF_TOKEN values."
    ),
    annotations=ToolAnnotations(
        title="Manage Hugging Face Accounts",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
def manage_accounts(
    action: str = "list",
    alias: str | None = None,
    token: str | None = None,
    token_env: str | None = None,
    username: str = "",
    label: str | None = None,
    make_default: bool = False,
) -> dict[str, Any]:
    """Add, update, label, switch default, or remove local Hugging Face accounts (never returning raw tokens)."""
    act = (action or "list").strip().lower()
    try:
        if act == "list":
            return {"status": "ok", "action": "list", **get_account_status()}

        if act in ("add", "upsert"):
            if not alias or not alias.strip():
                return {"status": "error", "error": "alias is required for action='add'."}
            labels_list = [label.strip()] if (label and label.strip()) else None
            rec = upsert_account(
                alias=alias,
                token=token,
                token_env=token_env,
                username=username,
                labels=labels_list,
                make_default=make_default,
            )
            status = get_account_status()
            return {
                "status": "ok",
                "action": "add",
                "account": rec,
                "default_account": status["default_account"],
                "hf_token_configured": status["hf_token_configured"],
            }

        if act in ("default", "set_default"):
            if not alias or not alias.strip():
                return {"status": "error", "error": "alias (or username/label) is required for action='default'."}
            rec = set_default_account(alias)
            return {
                "status": "ok",
                "action": "default",
                "account": rec,
                "default_account": rec["alias"],
            }

        if act in ("label", "add_label"):
            if not alias or not alias.strip() or not label or not label.strip():
                return {"status": "error", "error": "Both alias and label are required for action='label'."}
            rec = add_label(alias, label)
            return {"status": "ok", "action": "label", "account": rec}

        if act in ("unlabel", "remove_label"):
            if not alias or not alias.strip() or not label or not label.strip():
                return {"status": "error", "error": "Both alias and label are required for action='unlabel'."}
            rec = remove_label(alias, label)
            return {"status": "ok", "action": "unlabel", "account": rec}

        if act in ("remove", "delete"):
            if not alias or not alias.strip():
                return {"status": "error", "error": "alias (or username/label) is required for action='remove'."}
            res = remove_account(alias)
            return {"status": "ok", "action": "remove", **res}

        return {
            "status": "error",
            "error": (
                f"Unsupported action '{action}'. Use one of: "
                "'list', 'add', 'default', 'label', 'unlabel', 'remove'."
            ),
        }
    except (ValueError, AccountNotFoundError) as exc:
        return {"status": "error", "error": str(exc)}



# ----------------------------------------------------------------------
# Diarization & Multi-Pass Transcription
# ----------------------------------------------------------------------


@mcp.tool(
    title="Diarize Audio Only",
    description=(
        "Run standalone NVIDIA Nemotron-3-Diarization (or Sortformer v2) on any audio or video file "
        "and return timestamped speaker segments (D1, D2, ...) plus speaking-time summary."
    ),
    annotations=ToolAnnotations(
        title="Diarize Audio Only",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def diarize_audio(
    audio_path: str,
    diar_model: str = "nvidia/Nemotron-3-Diarization",
    device: str = "auto",
    offline: bool = False,
    onset: float | None = None,
    offset: float | None = None,
    min_duration_on: float | None = None,
    min_duration_off: float | None = None,
    auto_pull_models: bool = True,
    auto_install_runtime: bool = False,
) -> dict[str, Any]:
    """Run standalone speaker diarization on an audio/video file.

    Returns a structured `status='missing_dependencies'` alert (with exact `recommended_tool_call`
    and `manual_commands`) if required runtimes or models are missing and auto-setup is disabled or fails.
    """
    import tempfile

    src = Path(audio_path).expanduser().resolve()
    env = inspect_runtime()
    need_ffmpeg = src.suffix.lower() != ".wav"
    if not env.nemo_speech_bin or (need_ffmpeg and not env.ffmpeg_bin):
        if auto_install_runtime:
            setup_res = ensure_dependencies(
                profile="fast",
                install_nemo_speech=(not env.nemo_speech_bin),
                install_ffmpeg=(need_ffmpeg and not env.ffmpeg_bin),
                pull_models=[diar_model] if auto_pull_models else [],
                diar_model=diar_model,
            )
            env = inspect_runtime()
            if not env.nemo_speech_bin or (need_ffmpeg and not env.ffmpeg_bin):
                return setup_res
        else:
            return check_readiness(env, profile="fast", diar_model=diar_model, require_ffmpeg=need_ffmpeg)

    if not is_model_installed(diar_model, "diarization", env):
        if auto_pull_models:
            res = pull_nemo_model(diar_model, env=env)
            if not res.get("ok"):
                payload = check_readiness(env, profile="fast", diar_model=diar_model, require_ffmpeg=need_ffmpeg)
                payload["pull_error"] = res.get("stderr") or res.get("stdout")
                return payload
            env = inspect_runtime()
        else:
            return check_readiness(env, profile="fast", diar_model=diar_model, require_ffmpeg=need_ffmpeg)

    probe = probe_audio(src)
    try:
        with tempfile.TemporaryDirectory(prefix="roshi_diar_") as td:
            tmp_dir = Path(td)
            wavs = prepare_wav_inputs(src, tmp_dir, split_stereo_channels=False)
            segments, pass_rec = run_standalone_diarization(
                wavs["mix"],
                tmp_dir / "diarization.json",
                env=env,
                diar_model=diar_model,
                device=device,
                offline=offline,
                onset=onset,
                offset=offset,
                min_duration_on=min_duration_on,
                min_duration_off=min_duration_off,
            )
    except MissingDependenciesError as exc:
        return exc.payload


    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for s in segments:
        totals[s.cluster_id] = round(totals.get(s.cluster_id, 0.0) + max(0.0, s.end - s.start), 2)
        counts[s.cluster_id] = counts.get(s.cluster_id, 0) + 1

    return {
        "source_file": str(src),
        "duration_seconds": probe.duration_seconds,
        "model": pass_rec.model,
        "elapsed_seconds": pass_rec.elapsed_seconds,
        "speaker_summary": [
            {"cluster_id": cid, "segments": counts[cid], "speaking_seconds": totals[cid]}
            for cid in sorted(totals.keys())
        ],
        "segment_count": len(segments),
        "segments": [
            {"start": s.start, "end": s.end, "cluster_id": s.cluster_id}
            for s in segments
        ],
    }


@mcp.tool(
    title="Transcribe, Diarize & Build Court Transcript",
    description=(
        "End-to-end local GPU pipeline: converts audio/video via FFmpeg, runs Nemotron-3-Diarization "
        "plus Fast / Dual (Nemotron-3.5 + Parakeet TDT v3) / Court (multi-pass + stereo L/R split) ASR, "
        "infers speaker names and/or titles, saves a persistent job under ~/RoshiTranscripts/, and "
        "generates court-reporter formatted documents (PDF, DOCX, line-numbered MD/TXT, timestamped MD, SRT)."
    ),
    annotations=ToolAnnotations(
        title="Transcribe, Diarize & Build Court Transcript",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
def transcribe_and_diarize(
    audio_path: str,
    profile: str = "dual",
    primary_asr: str | None = None,
    diar_model: str = "nvidia/Nemotron-3-Diarization",
    device: str = "auto",
    precision: str = "auto",
    language: str | None = None,
    split_stereo_channels: bool | None = None,
    include_whisper: bool = False,
    offline_diarization: bool = False,
    auto_pull_models: bool = True,
    auto_install_runtime: bool = False,
    roster: list[dict[str, Any] | str] | None = None,
    roster_text: str | None = None,
    roster_file: str | None = None,
    speech_context: list[str] | None = None,
    label_style: str = "court_standard",
    render_formats: list[str] | None = None,
    show_status_badge: bool | None = None,
    status_banner: str | None = None,
    source_kind: str | None = None,
    prepared_by: str | None = None,
    transcribed_by: str | None = None,
    translated_to: str | None = None,
    translated_by: str | None = None,
    reviewer_name: str | None = None,
    reviewer_license: str | None = None,
    review_status: str | None = None,
    metadata: dict[str, Any] | None = None,
    output_dir: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """Run diarization, multi-pass transcription, speaker name/title inference, and court-reporter rendering.

    Automatically pulls missing NeMoSpeech models when `auto_pull_models=True` (default).
    If NeMo-Speech.cpp or FFmpeg is missing (or model pull fails), returns a structured
    `status='missing_dependencies'` alert telling the calling model exactly what is missing
    and how to install it via `setup_dependencies(...)` (or set `auto_install_runtime=True`).
    Set `show_status_badge=False` to omit the Page 1 cover badge, `status_banner="..."` to customize its text,
    and configure `transcribed_by` / translator-review fields (`translated_to`, `translated_by`, `reviewer_name`,
    `reviewer_license`, `review_status`) cleanly without altering non-destructive raw transcripts.
    """
    merged_meta = dict(metadata or {})
    for key, val in (
        ("show_status_badge", show_status_badge),
        ("status_banner", status_banner),
        ("source_kind", source_kind),
        ("prepared_by", prepared_by),
        ("transcribed_by", transcribed_by),
        ("translated_to", translated_to),
        ("translated_by", translated_by),
        ("reviewer_name", reviewer_name),
        ("reviewer_license", reviewer_license),
        ("review_status", review_status),
    ):
        if val is not None:
            merged_meta[key] = val
    try:
        return jobs.create_and_run_job(
            audio_path,
            output_dir=output_dir,
            job_name=job_name,
            profile=profile,
            primary_asr=primary_asr,
            diar_model=diar_model,
            device=device,
            precision=precision,
            language=language,
            split_stereo_channels=split_stereo_channels,
            include_whisper=include_whisper,
            offline_diarization=offline_diarization,
            auto_pull_models=auto_pull_models,
            auto_install_runtime=auto_install_runtime,
            roster=roster,
            roster_text=roster_text,
            roster_file=roster_file,
            speech_context=speech_context,
            label_style=label_style,
            render_formats=render_formats,
            metadata=merged_meta or None,
        )
    except MissingDependenciesError as exc:
        return exc.payload



# ----------------------------------------------------------------------
# Job Inspection, Speaker Identification, Corrections & Rendering
# ----------------------------------------------------------------------


@mcp.tool(
    title="List Transcription Jobs",
    description="List saved diarization/transcription jobs in ~/RoshiTranscripts/ ordered newest first.",
    annotations=ToolAnnotations(
        title="List Transcription Jobs",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
    """List saved transcription jobs."""
    return jobs.list_jobs(limit=limit)


@mcp.tool(
    title="Get Transcription Job Details",
    description=(
        "Inspect a saved job's metadata, executed model passes, identified speakers (with evidence "
        "and sample quotes), uncertain turn count, and rendered output file paths."
    ),
    annotations=ToolAnnotations(
        title="Get Transcription Job Details",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def get_job(job_id: str, include_sample_turns: int = 12) -> dict[str, Any]:
    """Get summary, speaker map, and sample turns for a saved transcription job."""
    loaded = jobs.load_job(job_id)
    turns = loaded["turns"]
    return {
        "job": loaded["job"],
        "speakers": loaded["speaker_map"],
        "sample_turns": turns[: max(0, include_sample_turns)],
    }


@mcp.tool(
    title="Identify Speakers (Name & Title Inference)",
    description=(
        "Run or re-run automatic speaker identification by name, title, or both on an existing job, "
        "optionally supplying a participant roster, appearances text, or minute-order file."
    ),
    annotations=ToolAnnotations(
        title="Identify Speakers (Name & Title Inference)",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def identify_job_speakers(
    job_id: str,
    roster: list[dict[str, Any] | str] | None = None,
    roster_text: str | None = None,
    roster_file: str | None = None,
    label_style: str = "court_standard",
    preserve_manual: bool = True,
) -> dict[str, Any]:
    """Re-run speaker name/title inference on a saved job."""
    return jobs.reidentify_speakers(
        job_id,
        roster=roster,
        roster_text=roster_text,
        roster_file=roster_file,
        label_style=label_style,
        preserve_manual=preserve_manual,
    )


@mcp.tool(
    title="Update & Correct Speaker Identities",
    description=(
        "Correct or confirm speaker names, titles, roles, honorifics, affiliations, or court labels "
        "by diarization cluster ID (e.g. D1, D2), merge split clusters (e.g. {'D3': 'D2'}), and/or "
        "override specific turns or time ranges. Automatically re-renders updated transcript files by default."
    ),
    annotations=ToolAnnotations(
        title="Update & Correct Speaker Identities",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def update_speakers(
    job_id: str,
    speaker_updates: dict[str, dict[str, Any]] | None = None,
    turn_overrides: dict[str, str] | None = None,
    time_range_overrides: list[dict[str, Any]] | None = None,
    merge_clusters: dict[str, str] | None = None,
    label_style: str | None = None,
    auto_render: bool = True,
) -> dict[str, Any]:
    """Correct speaker identities, merge split diarization clusters, or reassign individual turns/time ranges.

    Args:
        job_id: Job ID or job directory path.
        speaker_updates: Map of cluster_id (e.g. 'D1') -> dict of fields:
                         name, title, role, honorific, affiliation, court_label, note.
        turn_overrides: Optional map of turn_id (e.g. 'T0007') -> exact court label string (e.g. 'THE COURT').
        time_range_overrides: Optional list of {'start_seconds': float, 'end_seconds': float, 'speaker': 'MR. MILLER'}.
        merge_clusters: Optional map of split cluster_id -> target cluster_id (e.g. {'D3': 'D2'}).
        label_style: Optional label style ('court_standard', 'title_and_name', 'name_only', 'title_only').
        auto_render: Automatically re-render existing output PDF/DOCX/MD/TXT/SRT after updating (default True).
    """
    return jobs.update_speakers(
        job_id,
        speaker_updates,
        turn_overrides=turn_overrides,
        time_range_overrides=time_range_overrides,
        merge_clusters=merge_clusters,
        label_style=label_style,
        auto_render=auto_render,
    )


@mcp.tool(
    title="Apply Listening Corrections (Turn-Level)",
    description=(
        "Correct misheard words, spelling, or speaker labels on specific turns in a saved job "
        "(preserves raw ASR text and full correction history). Auto re-renders output documents by default."
    ),
    annotations=ToolAnnotations(
        title="Apply Listening Corrections (Turn-Level)",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
def apply_corrections(
    job_id: str,
    corrections: list[dict[str, Any]],
    auto_render: bool = True,
) -> dict[str, Any]:
    """Apply wording or speaker corrections to specific turn IDs.

    Args:
        job_id: Job ID or job directory path.
        corrections: List of dicts with 'turn_id' plus either 'new_text' or ('find' + 'replace'),
                     optional 'speaker_override', 'reason', and 'mark_resolved' (bool, default True).
        auto_render: Automatically re-render existing output files after applying corrections (default True).
    """
    return jobs.apply_corrections(job_id, corrections, auto_render=auto_render)


@mcp.tool(
    title="Replace Misheard Words or Names Globally",
    description=(
        "Find and replace recurring misheard words or misspelled proper names across an entire "
        "transcript job (e.g., 'Ms. Barry' -> 'Ms. Mayberry', 'score you in' -> 'swear you in'), "
        "preserving raw ASR text and full audit history. Supports dry_run preview and auto re-render."
    ),
    annotations=ToolAnnotations(
        title="Replace Misheard Words or Names Globally",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
def replace_transcript_terms(
    job_id: str,
    replacements: list[dict[str, str]],
    case_sensitive: bool = False,
    whole_word: bool = False,
    regex: bool = False,
    reason: str = "Global word/spelling correction",
    dry_run: bool = False,
    auto_render: bool = True,
) -> dict[str, Any]:
    """Fix recurring ASR misspellings or misheard phrases across all turns of a job.

    Args:
        job_id: Job ID or job directory path.
        replacements: List of {'find': 'wrong text', 'replace': 'correct text'} dicts.
        case_sensitive: Match exact casing (default False).
        whole_word: Match whole words only when regex=False (default False).
        regex: Treat 'find' as a regular expression (default False).
        reason: Audit note recorded in correction_history.
        dry_run: Preview all matching changes without modifying files (default False).
        auto_render: Automatically re-render existing output files after applying changes (default True).
    """
    return jobs.replace_transcript_terms(
        job_id,
        replacements,
        case_sensitive=case_sensitive,
        whole_word=whole_word,
        regex=regex,
        reason=reason,
        dry_run=dry_run,
        auto_render=auto_render,
    )


@mcp.tool(
    title="Extract Audio Clip for Speaker or Word Verification",
    description=(
        "Cut playable short audio clips (.mp3 or .wav) from the original recording for a specific turn, "
        "a specific speaker cluster, a time range, or automatically for every unidentified / low-confidence / "
        "mixed-cluster speaker (unsure_only=True) so the user can listen and identify who is speaking."
    ),
    annotations=ToolAnnotations(
        title="Extract Audio Clip for Speaker or Word Verification",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def extract_audio_clip(
    job_id: str,
    turn_id: str | None = None,
    cluster_id: str | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    unsure_only: bool = True,
    pad_seconds: float = 1.0,
    audio_format: str = "mp3",
    max_clips_per_speaker: int = 2,
) -> dict[str, Any]:
    """Extract short audio clip(s) into <job_dir>/clips/ for listening & speaker identification.

    Args:
        job_id: Job ID or job directory path.
        turn_id: Optional exact turn ID (e.g. 'T0007') to clip.
        cluster_id: Optional speaker cluster ID (e.g. 'D4') — extracts cleanest sample clips for that speaker.
        start_seconds: Optional custom clip start time in seconds (requires end_seconds).
        end_seconds: Optional custom clip end time in seconds (requires start_seconds).
        unsure_only: When neither turn_id, cluster_id, nor time range is passed, only clip unidentified,
                     low-confidence, or mixed-cluster speakers (default True; set False to clip all speakers).
        pad_seconds: Context padding before and after the turn in seconds (default 1.0).
        audio_format: Output clip format: 'mp3' (default) or 'wav'.
        max_clips_per_speaker: Max sample clips extracted per speaker cluster (default 2).
    """
    try:
        return jobs.extract_audio_clips(
            job_id,
            turn_id=turn_id,
            cluster_id=cluster_id,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            unsure_only=unsure_only,
            pad_seconds=pad_seconds,
            audio_format=audio_format,
            max_clips_per_speaker=max_clips_per_speaker,
        )
    except MissingDependenciesError as exc:
        return exc.payload


@mcp.tool(
    title="Listen to a Transcript Section",
    description=(
        "Cut and optionally play a section of the original audio recording—specified by timestamps "
        "('00:01:10' to '00:01:35' or seconds), turn ID range ('T0005' to 'T0008'), or a spoken phrase "
        "query—returning the clip path, speakers, text, and secondary model alternatives."
    ),
    annotations=ToolAnnotations(
        title="Listen to a Transcript Section",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def listen_to_section(
    job_id: str,
    start_time: str | float | None = None,
    end_time: str | float | None = None,
    start_turn_id: str | None = None,
    end_turn_id: str | None = None,
    query: str | None = None,
    pad_seconds: float = 1.0,
    audio_format: str = "mp3",
    open_player: bool = True,
) -> dict[str, Any]:
    """Extract and optionally play an audio clip for a specific section of a transcript job.

    Args:
        job_id: Job ID or job directory path.
        start_time: Start timestamp as 'HH:MM:SS', 'MM:SS', or float seconds (e.g. '01:10' or 70.0).
        end_time: Optional end timestamp (defaults to start_time + 20s if omitted).
        start_turn_id: Optional starting turn ID (e.g. 'T0005').
        end_turn_id: Optional ending turn ID (e.g. 'T0008'; defaults to start_turn_id).
        query: Optional spoken phrase to locate and clip (with ±1 surrounding turns).
        pad_seconds: Context padding before and after the section in seconds (default 1.0).
        audio_format: 'mp3' (default) or 'wav'.
        open_player: Open the extracted clip immediately in the OS audio player (default True).
    """
    try:
        return jobs.listen_to_section(
            job_id,
            start_time=start_time,
            end_time=end_time,
            start_turn_id=start_turn_id,
            end_turn_id=end_turn_id,
            query=query,
            pad_seconds=pad_seconds,
            audio_format=audio_format,
            open_player=open_player,
        )
    except MissingDependenciesError as exc:
        return exc.payload


@mcp.tool(
    title="Search Transcript Turns",
    description=(
        "Search or filter turns in a saved job by keyword, regex, speaker name/cluster, time window, "
        "or model-disagreement flag (uncertain_only=True) with surrounding turn context."
    ),
    annotations=ToolAnnotations(
        title="Search Transcript Turns",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def search_transcript(
    job_id: str,
    query: str | None = None,
    regex: bool = False,
    speaker: str | None = None,
    uncertain_only: bool = False,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    context_turns: int = 1,
    offset: int = 0,
    limit: int = 40,
) -> dict[str, Any]:
    """Search or browse turns in a saved transcription job."""
    return jobs.search_transcript(
        job_id,
        query=query,
        regex=regex,
        speaker=speaker,
        uncertain_only=uncertain_only,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        context_turns=context_turns,
        offset=offset,
        limit=limit,
    )


@mcp.tool(
    title="Render Court-Reporter Transcript",
    description=(
        "Render (or re-render after speaker/wording edits) a saved job into court-reporter documents: "
        "PDF (25/28 numbered lines/page, caption cover, speaker key, word index, provenance), DOCX, "
        "line-numbered TXT/MD, timestamped review MD, and SRT/VTT subtitles."
    ),
    annotations=ToolAnnotations(
        title="Render Court-Reporter Transcript",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def render_court_transcript(
    job_id: str,
    formats: list[str] | None = None,
    output_dir: str | None = None,
    stem: str | None = None,
    label_style: str | None = None,
    show_status_badge: bool | None = None,
    status_banner: str | None = None,
    include_provenance_page: bool | None = None,
    include_system_specs: bool | None = None,
    include_model_details: bool | None = None,
    source_kind: str | None = None,
    prepared_by: str | None = None,
    transcribed_by: str | None = None,
    translated_to: str | None = None,
    translated_by: str | None = None,
    reviewer_name: str | None = None,
    reviewer_license: str | None = None,
    review_status: str | None = None,
    target_language: str | None = None,
    bilingual_mode: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate court-reporter formatted output documents from a saved job without re-running ASR.

    All provenance/badge/hardware/model/CSR/translator-review fields are independently configurable,
    while failing closed to UNOFFICIAL draft status if reviewed status is requested without `reviewer_name`.
    """
    merged = dict(metadata or {})
    for key, val in (
        ("show_status_badge", show_status_badge),
        ("status_banner", status_banner),
        ("include_provenance_page", include_provenance_page),
        ("include_system_specs", include_system_specs),
        ("include_model_details", include_model_details),
        ("source_kind", source_kind),
        ("prepared_by", prepared_by),
        ("transcribed_by", transcribed_by),
        ("translated_to", translated_to),
        ("translated_by", translated_by),
        ("reviewer_name", reviewer_name),
        ("reviewer_license", reviewer_license),
        ("review_status", review_status),
    ):
        if val is not None:
            merged[key] = val
    return jobs.render_job(
        job_id,
        formats=formats,
        output_dir=output_dir,
        stem=stem,
        metadata=merged or None,
        label_style=label_style,
        target_language=target_language,
        bilingual_mode=bilingual_mode,
    )


@mcp.tool(
    title="Translate Transcript & Render Multilingual Documents",
    description=(
        "Non-destructively translate a saved job's turns into a target language (e.g. es, fr, de, zh, ja, ko, "
        "ar, pt, hi, vi, tl) using an active local LLM from Roshi Model Manager or supplied segment translations, "
        "preserving raw `turns.json` untouched and rendering bilingual (`original + translation`) or translated-only "
        "PDF, DOCX, TXT, MD, Timestamped MD, and SRT/VTT outputs with fail-closed unofficial-draft attribution."
    ),
    annotations=ToolAnnotations(
        title="Translate Transcript & Render Multilingual Documents",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def translate_transcript(
    job_id: str,
    target_language: str,
    source_language: str = "auto",
    bilingual_mode: str = "bilingual",
    translations: dict[str, str] | list[str] | None = None,
    translated_by: str | None = None,
    reviewer_name: str | None = None,
    reviewer_license: str | None = None,
    review_status: str | None = None,
    formats: list[str] | None = None,
    output_dir: str | None = None,
    stem: str | None = None,
    label_style: str | None = None,
) -> dict[str, Any]:
    """Translate a saved job and render bilingual or target-language court documents."""
    return jobs.translate_job(
        job_id,
        target_language,
        source_language=source_language,
        bilingual_mode=bilingual_mode,
        translations=translations,
        translated_by=translated_by,
        reviewer_name=reviewer_name,
        reviewer_license=reviewer_license,
        review_status=review_status,
        formats=formats,
        output_dir=output_dir,
        stem=stem,
        label_style=label_style,
    )



@mcp.tool(
    title="Manage Local-Only / Intranet Hosting & Sanctuary Dashboard",
    description=(
        "Inspect or control Roshi's Transcription MCP hosting exposure (`local_only` default vs opt-in "
        "`intranet` LAN access), start/stop the built-in Sanctuary Status & Hosting Dashboard "
        "(`https://roshi.transcription.local/`), or rotate the Intranet Bearer token. Never returns raw tokens."
    ),
    annotations=ToolAnnotations(
        title="Manage Local-Only / Intranet Hosting & Sanctuary Dashboard",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
def manage_hosting(
    action: str = "status",
    require_auth: bool = True,
) -> dict[str, Any]:
    """Manage Local-Only / Intranet hosting & Sanctuary Status Dashboard.

    Args:
        action: One of 'status', 'enable_intranet', 'disable_intranet', 'start', 'stop', 'rotate_token'.
        require_auth: Require Bearer token authentication on non-loopback requests when enabling Intranet (default True).
    """
    return manage_hosting_action(action=action, require_auth=require_auth)


@mcp.tool(
    title="Open Roshi's Transcription Local Desktop App Dashboard",
    description=(
        "Start the built-in Sanctuary Status & Hosting Dashboard (`https://roshi.transcription.local/`) "
        "if needed and open it on the user's desktop as a standalone chromeless native app window. "
        "Prefers launching the installed local PWA or Roshi Desktop App shortcut if already installed."
    ),
    annotations=ToolAnnotations(
        title="Open Roshi's Transcription Local Desktop App Dashboard",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def open_dashboard(port: int | None = None) -> dict[str, Any]:
    """Open Roshi's Transcription Sanctuary Dashboard as a native chromeless desktop app window.

    Args:
        port: Optional internal port override (defaults to configured port 8791).
    """
    from .desktop_app import open_dashboard_window

    return open_dashboard_window(port=port)


# Roshi / TWiN ecosystem auto-registration (non-blocking; no-op if roshi-server-manager-mcp not installed)
def _register_roshi_ecosystem() -> None:
    try:
        from .roshi_ecosystem import register_async

        hcfg = load_hosting_config()
        mode = hcfg.get("mode", "local_only")
        port = int(hcfg.get("port", HOSTING_DEFAULT_PORT))
        register_async(
            server_id='roshi-transcription-mcp',
            name="Roshi's Transcription MCP",
            blurb='Local GPU NVIDIA Nemotron diarization & multi-pass ASR producing court-reporter style transcripts.',
            local_hostname='roshi.transcription.local',
            port=port,
            bind_host=bind_host_for_mode(mode),
            expected_exposure=mode,
            category='ai',
            avatar_preset='ai-shrine',
            health_url='https://roshi.transcription.local/api/v1/health',
        )
    except Exception:
        pass

def main() -> None:
    try:
        from .process_identity import apply_current_process_identity
        apply_current_process_identity("roshi-transcription-mcp", "Roshi's Transcription MCP")
    except Exception:
        pass
    _register_roshi_ecosystem()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
