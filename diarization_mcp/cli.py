"""Standalone CLI for Roshi's Transcription MCP."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from typing import Any

from .accounts import (
    AccountNotFoundError,
    add_label,
    get_account_status,
    remove_account,
    remove_label,
    set_default_account,
    upsert_account,
)
from .engine import pull_nemo_model
from .jobs import JobManager
from .runtime import MissingDependenciesError, ensure_dependencies, inspect_runtime


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="roshi-transcription-cli",
        description="Roshi's Transcription CLI — Local GPU Nemotron diarization, multi-pass ASR, speaker ID & court transcripts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect local GPU, NeMoSpeech binary, models, FFmpeg, and renderers.")

    p_setup = sub.add_parser("setup", help="Automatically install missing NeMo-Speech.cpp, FFmpeg, and models.")
    p_setup.add_argument("--profile", choices=["fast", "dual", "court"], default="dual")
    p_setup.add_argument("--no-nemo", action="store_true", help="Skip installing NeMo-Speech.cpp")
    p_setup.add_argument("--no-ffmpeg", action="store_true", help="Skip installing FFmpeg fallback")
    p_setup.add_argument("--models", nargs="*", default=None, help="Explicit model list to pull")
    p_setup.add_argument("--account", default=None, help="Hugging Face account alias, username, or label")

    p_pull = sub.add_parser("pull", help="Pull a NeMoSpeech model (e.g. parakeet-tdt, sortformer).")
    p_pull.add_argument("model", help="Model alias or HF repo ID")
    p_pull.add_argument("--account", default=None, help="Hugging Face account alias, username, or label")

    p_acct = sub.add_parser("accounts", help="Manage local multi-account Hugging Face credentials.")
    acct_sub = p_acct.add_subparsers(dest="accounts_command", required=True)
    acct_sub.add_parser("list", help="List configured Hugging Face accounts (masked previews only).")

    p_acct_add = acct_sub.add_parser("add", help="Add or update a named Hugging Face account.")
    p_acct_add.add_argument("alias", help="Short account alias (e.g. personal, work)")
    p_acct_add.add_argument("--token-env", default=None, help="Read token from this environment variable (e.g. HF_TOKEN)")
    p_acct_add.add_argument("--token-stdin", action="store_true", help="Read token from stdin")
    p_acct_add.add_argument("--username", default="", help="Optional Hugging Face username")
    p_acct_add.add_argument("--label", action="append", default=[], help="Optional lookup label (repeatable)")
    p_acct_add.add_argument("--default", dest="make_default", action="store_true", help="Make this the default account")

    p_acct_def = acct_sub.add_parser("default", help="Set the default Hugging Face account.")
    p_acct_def.add_argument("account", help="Account alias, username, or label")

    p_acct_lbl = acct_sub.add_parser("label", help="Add a lookup label to an account.")
    p_acct_lbl.add_argument("account", help="Account alias, username, or label")
    p_acct_lbl.add_argument("label", help="Label to add")

    p_acct_unlbl = acct_sub.add_parser("unlabel", help="Remove a lookup label from an account.")
    p_acct_unlbl.add_argument("account", help="Account alias, username, or label")
    p_acct_unlbl.add_argument("label", help="Label to remove")

    p_acct_rm = acct_sub.add_parser("remove", help="Remove a stored Hugging Face account.")
    p_acct_rm.add_argument("account", help="Account alias, username, or label")

    sub.add_parser("jobs", help="List saved transcription jobs.")

    p_run = sub.add_parser("transcribe", help="Run diarization + transcription + speaker ID + court transcript.")
    p_run.add_argument("audio", help="Input audio or video file path")
    p_run.add_argument("--profile", choices=["fast", "dual", "court"], default="dual")
    p_run.add_argument("--device", default="auto", help="auto, cuda:0, or cpu")
    p_run.add_argument("--precision", default="auto", help="Precision/quantization: auto, f32, bf16, f16, q8_0, q6_k, q4_k")
    p_run.add_argument("--language", default=None)
    p_run.add_argument("--roster", action="append", default=[], help="Participant hint (repeatable)")
    p_run.add_argument("--roster-file", default=None, help="Minute order / appearances file path")
    p_run.add_argument("--label-style", choices=["court_standard", "title_and_name", "name_only", "title_only"], default="court_standard")
    p_run.add_argument("--court", default=None, help="Court name for cover page")
    p_run.add_argument("--county", default=None)
    p_run.add_argument("--department", default=None)
    p_run.add_argument("--judge", default=None)
    p_run.add_argument("--case-name", default=None)
    p_run.add_argument("--case-number", default=None)
    p_run.add_argument("--petitioner", default=None)
    p_run.add_argument("--respondent", default=None)
    p_run.add_argument("--date", default=None)
    p_run.add_argument("--location", default=None)
    p_run.add_argument("--session", default=None)
    p_run.add_argument("--lines-per-page", type=int, default=None)
    p_run.add_argument("--timestamps", action="store_true", help="Include inline timestamps in court transcript")
    p_run.add_argument("--no-badge", action="store_true", help="Omit the cover page status badge")
    p_run.add_argument("--badge-text", default=None, help="Custom cover badge text (default: AUTOMATED TRANSCRIPT)")
    p_run.add_argument("--prepared-by", default=None, help="Custom Prepared By text on cover/provenance")
    p_run.add_argument("--source-kind", default=None, help="Input source category (universal_audio, google_recorder, ftr_export, document_transcript)")
    p_run.add_argument("--transcribed-by", default=None, help="CSR or transcription studio attribution")
    p_run.add_argument("--translated-to", default=None, help="Target language if translated/bilingual review")
    p_run.add_argument("--translated-by", default=None, help="Translator or studio name")
    p_run.add_argument("--reviewer-name", default=None, help="Human CSR or certified translator reviewer name")
    p_run.add_argument("--reviewer-license", default=None, help="Reviewer certification / CSR or court interpreter license ID")
    p_run.add_argument("--review-status", choices=["draft_unofficial", "csr_reviewed", "translator_reviewed_official"], default=None, help="Review status (fails closed to draft_unofficial unless --reviewer-name is set)")
    p_run.add_argument("--no-provenance", action="store_true", help="Omit the end provenance page")
    p_run.add_argument("--no-system-specs", action="store_true", help="Omit GPU/CPU/OS specs on provenance page")
    p_run.add_argument("--no-model-details", action="store_true", help="Omit ASR/diarization model pass details on provenance page")
    p_run.add_argument("--whisper", action="store_true", help="Include optional local Whisper pass")
    p_run.add_argument("--auto-install-runtime", action="store_true", help="Auto-install NeMo-Speech.cpp/FFmpeg if missing")
    p_run.add_argument("--no-auto-pull", action="store_true", help="Do not automatically pull missing models")
    p_run.add_argument("--output-dir", default=None)

    p_render = sub.add_parser("render", help="Re-render a saved job to court-reporter formats.")
    p_render.add_argument("job_id", help="Job ID or job folder path")
    p_render.add_argument("--formats", nargs="+", default=["pdf", "docx", "md", "txt", "timestamped_md", "srt"])
    p_render.add_argument("--label-style", default=None)
    p_render.add_argument("--lines-per-page", type=int, default=None)
    p_render.add_argument("--timestamps", action="store_true")
    p_render.add_argument("--no-badge", action="store_true", help="Omit the cover page status badge")
    p_render.add_argument("--badge-text", default=None, help="Custom cover badge text (default: AUTOMATED TRANSCRIPT)")
    p_render.add_argument("--prepared-by", default=None, help="Custom Prepared By text")
    p_render.add_argument("--source-kind", default=None, help="Input source category (universal_audio, google_recorder, ftr_export, document_transcript)")
    p_render.add_argument("--transcribed-by", default=None, help="CSR or transcription studio attribution")
    p_render.add_argument("--translated-to", default=None, help="Target language if translated/bilingual review")
    p_render.add_argument("--translated-by", default=None, help="Translator or studio name")
    p_render.add_argument("--reviewer-name", default=None, help="Human CSR or certified translator reviewer name")
    p_render.add_argument("--reviewer-license", default=None, help="Reviewer certification / CSR or court interpreter license ID")
    p_render.add_argument("--review-status", choices=["draft_unofficial", "csr_reviewed", "translator_reviewed_official"], default=None, help="Review status (fails closed to draft_unofficial unless --reviewer-name is set)")
    p_render.add_argument("--no-provenance", action="store_true", help="Omit the end provenance page")
    p_render.add_argument("--no-system-specs", action="store_true", help="Omit GPU/CPU/OS specs")
    p_render.add_argument("--no-model-details", action="store_true", help="Omit model pass details")
    p_render.add_argument("--target-language", default=None, help="Saved translation language code to render")
    p_render.add_argument("--bilingual-mode", choices=["source_only", "bilingual", "translated_only"], default=None)

    p_tr = sub.add_parser("translate", help="Translate a saved job non-destructively and render bilingual/translated documents.")
    p_tr.add_argument("job_id", help="Job ID or job folder path")
    p_tr.add_argument("--to", dest="target_language", required=True, help="Target language code or name (e.g. es, fr, zh, ar)")
    p_tr.add_argument("--source-language", default="auto", help="Source language code (default auto)")
    p_tr.add_argument("--bilingual-mode", choices=["source_only", "bilingual", "translated_only"], default="bilingual")
    p_tr.add_argument("--translations-file", default=None, help="Optional JSON file mapping turn_id -> translated text")
    p_tr.add_argument("--formats", nargs="+", default=["pdf", "docx", "md", "txt", "timestamped_md", "srt", "vtt"])
    p_tr.add_argument("--translated-by", default=None)
    p_tr.add_argument("--reviewer-name", default=None)
    p_tr.add_argument("--reviewer-license", default=None)
    p_tr.add_argument("--review-status", choices=["draft_unofficial", "csr_reviewed", "translator_reviewed_official"], default=None)
    p_tr.add_argument("--output-dir", default=None)
    p_tr.add_argument("--stem", default=None)

    p_clip = sub.add_parser("clip", help="Extract playable audio clip(s) for unsure speakers, a cluster, or a turn.")
    p_clip.add_argument("job_id", help="Job ID or job folder path")
    p_clip.add_argument("--turn", default=None, help="Specific turn ID (e.g. T0007)")
    p_clip.add_argument("--cluster", default=None, help="Specific speaker cluster ID (e.g. D4)")
    p_clip.add_argument("--start", type=float, default=None, help="Custom start seconds")
    p_clip.add_argument("--end", type=float, default=None, help="Custom end seconds")
    p_clip.add_argument("--all-speakers", action="store_true", help="Clip all speakers, not just unsure ones")
    p_clip.add_argument("--pad", type=float, default=1.0, help="Context padding in seconds (default 1.0)")
    p_clip.add_argument("--format", choices=["mp3", "wav"], default="mp3")

    p_listen = sub.add_parser("listen", help="Cut and optionally play a section by timestamp, turn range, or phrase.")
    p_listen.add_argument("job_id", help="Job ID or job folder path")
    p_listen.add_argument("--start", default=None, help="Start time (HH:MM:SS, MM:SS, or seconds)")
    p_listen.add_argument("--end", default=None, help="End time (HH:MM:SS, MM:SS, or seconds)")
    p_listen.add_argument("--from-turn", default=None, help="Starting turn ID (e.g. T0005)")
    p_listen.add_argument("--to-turn", default=None, help="Ending turn ID (e.g. T0008)")
    p_listen.add_argument("--query", default=None, help="Spoken phrase to locate and play")
    p_listen.add_argument("--pad", type=float, default=1.0)
    p_listen.add_argument("--format", choices=["mp3", "wav"], default="mp3")
    p_listen.add_argument("--no-play", action="store_true", help="Save clip without launching media player")

    p_spk = sub.add_parser("fix-speaker", help="Update speaker name/title/label, merge split clusters, or override turns.")
    p_spk.add_argument("job_id", help="Job ID or job folder path")
    p_spk.add_argument("--cluster", default=None, help="Speaker cluster ID (e.g. D4)")
    p_spk.add_argument("--name", default=None)
    p_spk.add_argument("--title", default=None)
    p_spk.add_argument("--role", default=None)
    p_spk.add_argument("--honorific", default=None)
    p_spk.add_argument("--label", default=None, help="Explicit inline court label (e.g. 'MS. MAYBERRY')")
    p_spk.add_argument("--merge", action="append", default=[], help="Merge cluster SRC=DST (e.g. D3=D2)")
    p_spk.add_argument("--turn", action="append", default=[], help="Override turn TURN=LABEL (e.g. T0007=THE COURT)")
    p_spk.add_argument("--no-render", action="store_true")

    p_repl = sub.add_parser("replace", help="Find and replace a misheard word or misspelled name across the whole job.")
    p_repl.add_argument("job_id", help="Job ID or job folder path")
    p_repl.add_argument("--find", required=True)
    p_repl.add_argument("--replace", required=True)
    p_repl.add_argument("--case-sensitive", action="store_true")
    p_repl.add_argument("--whole-word", action="store_true")
    p_repl.add_argument("--regex", action="store_true")
    p_repl.add_argument("--dry-run", action="store_true")
    p_repl.add_argument("--no-render", action="store_true")

    p_corr = sub.add_parser("correct", help="Correct text or speaker on a specific turn ID.")
    p_corr.add_argument("job_id", help="Job ID or job folder path")
    p_corr.add_argument("--turn", required=True, help="Turn ID (e.g. T0001)")
    p_corr.add_argument("--text", default=None, help="Full replacement text for the turn")
    p_corr.add_argument("--find", default=None)
    p_corr.add_argument("--replace", default=None)
    p_corr.add_argument("--speaker", default=None, help="Speaker override label (e.g. 'THE CLERK')")
    p_corr.add_argument("--reason", default="CLI correction")
    p_corr.add_argument("--no-render", action="store_true")

    p_host = sub.add_parser(
        "hosting",
        help="Manage Local-Only / Intranet (LAN) hosting, Sanctuary Status Dashboard, and optional Streamable HTTP MCP.",
    )
    h_sub = p_host.add_subparsers(dest="hosting_command", required=True)
    h_sub.add_parser("status", help="Show hosting mode, canonical URL, LAN URLs, and masked Bearer auth status.")

    p_hstart = h_sub.add_parser("start", help="Start the Sanctuary Status & Hosting Dashboard server.")
    p_hstart.add_argument("--port", type=int, default=None, help="Override internal dashboard port (default 8791).")
    p_hstart.add_argument("--foreground", action="store_true", help="Run in foreground instead of detached background.")

    h_sub.add_parser("stop", help="Stop the running Sanctuary Status & Hosting Dashboard server.")

    p_hen = h_sub.add_parser("enable-intranet", help="Opt into Intranet (LAN) hosting with Bearer auth.")
    p_hen.add_argument("--no-auth", action="store_true", help="Disable Bearer auth enforcement (not recommended).")

    h_sub.add_parser("disable-intranet", help="Return to strict Local-Only hosting mode.")
    h_sub.add_parser("rotate-token", help="Generate a new Intranet Bearer token (never prints raw token).")

    p_hopen = h_sub.add_parser(
        "open-dashboard",
        help="Start the Sanctuary Dashboard if needed and open it as a native chromeless desktop app window.",
    )
    p_hopen.add_argument("--port", type=int, default=None, help="Override internal dashboard port (default 8791).")

    p_hinst = h_sub.add_parser(
        "install-app",
        help="Install Roshi's Transcription as a local desktop app (Start Menu / Desktop shortcut).",
    )
    p_hinst.add_argument("--port", type=int, default=None, help="Override internal dashboard port (default 8791).")
    p_hinst.add_argument(
        "--no-desktop-shortcut",
        action="store_true",
        help="Skip creating a Desktop shortcut (Start Menu / Applications entry only).",
    )

    p_hserve = h_sub.add_parser(
        "serve",
        help="Run the Sanctuary Status Dashboard (or Streamable HTTP MCP with --mcp-http) in the foreground.",
    )
    p_hserve.add_argument("--port", type=int, default=None, help="Override port.")
    p_hserve.add_argument("--intranet", action="store_true", help="Enable Intranet (LAN) mode before serving.")
    p_hserve.add_argument("--no-auth", action="store_true", help="Disable Bearer auth when enabling Intranet.")
    p_hserve.add_argument("--mcp-http", action="store_true", help="Serve the MCP server over Streamable HTTP (/mcp).")
    p_hserve.add_argument("--path", default="/mcp", help="Streamable HTTP path when using --mcp-http (default /mcp).")

    args = parser.parse_args(argv)
    jm = JobManager()

    if args.command == "doctor":
        _print_json(inspect_runtime().to_dict())
        return 0

    if args.command == "setup":
        res = ensure_dependencies(
            profile=args.profile,
            install_nemo_speech=not args.no_nemo,
            install_ffmpeg=not args.no_ffmpeg,
            pull_models=args.models,
            account=args.account,
        )
        _print_json(res)
        return 0 if res.get("ready") else 1

    if args.command == "pull":
        try:
            res = pull_nemo_model(args.model, account=args.account)
            _print_json(res)
            return 0 if res.get("ok") else 1
        except MissingDependenciesError as exc:
            _print_json(exc.payload)
            return 2

    if args.command == "accounts":
        try:
            if args.accounts_command == "list":
                _print_json(get_account_status())
                return 0
            if args.accounts_command == "add":
                token_val: str | None = None
                token_env_name: str | None = args.token_env
                if not token_env_name:
                    if args.token_stdin:
                        token_val = sys.stdin.read().strip()
                    else:
                        token_val = getpass.getpass(f"Hugging Face token for '{args.alias}': ").strip()
                rec = upsert_account(
                    alias=args.alias,
                    token=token_val,
                    token_env=token_env_name,
                    username=args.username,
                    labels=args.label or None,
                    make_default=args.make_default,
                )
                _print_json({"status": "ok", "account": rec})
                return 0
            if args.accounts_command == "default":
                rec = set_default_account(args.account)
                _print_json({"status": "ok", "account": rec})
                return 0
            if args.accounts_command == "label":
                rec = add_label(args.account, args.label)
                _print_json({"status": "ok", "account": rec})
                return 0
            if args.accounts_command == "unlabel":
                rec = remove_label(args.account, args.label)
                _print_json({"status": "ok", "account": rec})
                return 0
            if args.accounts_command == "remove":
                res = remove_account(args.account)
                _print_json({"status": "ok", **res})
                return 0
        except (ValueError, AccountNotFoundError) as exc:
            _print_json({"status": "error", "error": str(exc)})
            return 1

    if args.command == "jobs":
        _print_json(jm.list_jobs())
        return 0

    if args.command == "transcribe":
        meta: dict[str, Any] = {
            k: v
            for k, v in {
                "court_name": args.court,
                "county": args.county,
                "department": args.department,
                "judge": args.judge,
                "case_name": args.case_name,
                "case_number": args.case_number,
                "petitioner": args.petitioner,
                "respondent": args.respondent,
                "date": args.date,
                "location": args.location,
                "session": args.session,
                "lines_per_page": args.lines_per_page,
                "include_timestamps": args.timestamps,
                "show_status_badge": False if args.no_badge else None,
                "status_banner": args.badge_text,
                "source_kind": args.source_kind,
                "prepared_by": args.prepared_by,
                "transcribed_by": args.transcribed_by,
                "translated_to": args.translated_to,
                "translated_by": args.translated_by,
                "reviewer_name": args.reviewer_name,
                "reviewer_license": args.reviewer_license,
                "review_status": args.review_status,
                "include_provenance_page": False if args.no_provenance else None,
                "include_system_specs": False if args.no_system_specs else None,
                "include_model_details": False if args.no_model_details else None,
            }.items()
            if v is not None
        }
        try:
            res = jm.create_and_run_job(
                args.audio,
                output_dir=args.output_dir,
                profile=args.profile,
                device=args.device,
                precision=args.precision,
                language=args.language,
                include_whisper=args.whisper,
                auto_pull_models=not args.no_auto_pull,
                auto_install_runtime=args.auto_install_runtime,
                roster=args.roster or None,
                roster_file=args.roster_file,
                label_style=args.label_style,
                metadata=meta,
            )
            _print_json(res)
            return 0
        except MissingDependenciesError as exc:
            _print_json(exc.payload)
            return 2

    if args.command == "render":
        meta = {}
        if args.lines_per_page:
            meta["lines_per_page"] = args.lines_per_page
        if args.timestamps:
            meta["include_timestamps"] = True
        if args.no_badge:
            meta["show_status_badge"] = False
        if args.badge_text:
            meta["status_banner"] = args.badge_text
            meta["show_status_badge"] = True
        if args.prepared_by:
            meta["prepared_by"] = args.prepared_by
        for key, val in (
            ("source_kind", args.source_kind),
            ("transcribed_by", args.transcribed_by),
            ("translated_to", args.translated_to),
            ("translated_by", args.translated_by),
            ("reviewer_name", args.reviewer_name),
            ("reviewer_license", args.reviewer_license),
            ("review_status", args.review_status),
        ):
            if val is not None:
                meta[key] = val
        if args.no_provenance:
            meta["include_provenance_page"] = False
        if args.no_system_specs:
            meta["include_system_specs"] = False
        if args.no_model_details:
            meta["include_model_details"] = False
        res = jm.render_job(
            args.job_id,
            formats=args.formats,
            label_style=args.label_style,
            metadata=meta or None,
            target_language=args.target_language,
            bilingual_mode=args.bilingual_mode,
        )
        _print_json(res)
        return 0

    if args.command == "translate":
        sup_tr = None
        if args.translations_file:
            from pathlib import Path as _P

            sup_tr = json.loads(_P(args.translations_file).expanduser().read_text(encoding="utf-8"))
        res = jm.translate_job(
            args.job_id,
            args.target_language,
            source_language=args.source_language,
            bilingual_mode=args.bilingual_mode,
            translations=sup_tr,
            translated_by=args.translated_by,
            reviewer_name=args.reviewer_name,
            reviewer_license=args.reviewer_license,
            review_status=args.review_status,
            formats=args.formats,
            output_dir=args.output_dir,
            stem=args.stem,
        )
        _print_json(res)
        return 0 if res.get("status") == "ok" else 1

    if args.command == "clip":
        try:
            res = jm.extract_audio_clips(
                args.job_id,
                turn_id=args.turn,
                cluster_id=args.cluster,
                start_seconds=args.start,
                end_seconds=args.end,
                unsure_only=not args.all_speakers,
                pad_seconds=args.pad,
                audio_format=args.format,
            )
            _print_json(res)
            return 0
        except MissingDependenciesError as exc:
            _print_json(exc.payload)
            return 2

    if args.command == "listen":
        try:
            res = jm.listen_to_section(
                args.job_id,
                start_time=args.start,
                end_time=args.end,
                start_turn_id=args.from_turn,
                end_turn_id=args.to_turn,
                query=args.query,
                pad_seconds=args.pad,
                audio_format=args.format,
                open_player=not args.no_play,
            )
            _print_json(res)
            return 0
        except MissingDependenciesError as exc:
            _print_json(exc.payload)
            return 2

    if args.command == "fix-speaker":
        updates: dict[str, dict[str, Any]] = {}
        if args.cluster:
            updates[args.cluster] = {
                k: v
                for k, v in {
                    "name": args.name,
                    "title": args.title,
                    "role": args.role,
                    "honorific": args.honorific,
                    "court_label": args.label,
                }.items()
                if v is not None
            }
        merges = dict(item.split("=", 1) for item in args.merge if "=" in item)
        t_over = dict(item.split("=", 1) for item in args.turn if "=" in item)
        res = jm.update_speakers(
            args.job_id,
            updates or None,
            turn_overrides=t_over or None,
            merge_clusters=merges or None,
            auto_render=not args.no_render,
        )
        _print_json(res)
        return 0

    if args.command == "replace":
        res = jm.replace_transcript_terms(
            args.job_id,
            [{"find": args.find, "replace": args.replace}],
            case_sensitive=args.case_sensitive,
            whole_word=args.whole_word,
            regex=args.regex,
            dry_run=args.dry_run,
            auto_render=not args.no_render,
        )
        _print_json(res)
        return 0

    if args.command == "correct":
        res = jm.apply_corrections(
            args.job_id,
            [
                {
                    "turn_id": args.turn,
                    "new_text": args.text,
                    "find": args.find,
                    "replace": args.replace,
                    "speaker_override": args.speaker,
                    "reason": args.reason,
                }
            ],
            auto_render=not args.no_render,
        )
        _print_json(res)
        return 0

    if args.command == "hosting":
        from . import hosting as hmod
        from . import server as srv

        if args.hosting_command == "status":
            _print_json(srv.manage_hosting(action="status"))
            return 0
        if args.hosting_command == "enable-intranet":
            _print_json(srv.manage_hosting(action="enable_intranet", require_auth=not args.no_auth))
            return 0
        if args.hosting_command == "disable-intranet":
            _print_json(srv.manage_hosting(action="disable_intranet"))
            return 0
        if args.hosting_command == "rotate-token":
            _print_json(srv.manage_hosting(action="rotate_token"))
            return 0
        if args.hosting_command == "start":
            if args.foreground:
                _print_json(hmod.start_hosting_server(port=args.port, background=False))
            else:
                _print_json(hmod.start_detached_hosting_process(port=args.port))
            return 0
        if args.hosting_command == "stop":
            _print_json(hmod.stop_detached_hosting_process())
            return 0
        if args.hosting_command == "open-dashboard":
            from . import desktop_app as dapp

            _print_json(dapp.open_dashboard_window(port=args.port, detached_server=True))
            return 0
        if args.hosting_command == "install-app":
            from . import desktop_app as dapp

            cfg = hmod.load_hosting_config()
            target_port = int(cfg["port"] if args.port is None else args.port)
            _print_json(
                dapp.install_local_desktop_app(
                    port=target_port,
                    create_desktop_shortcut=not args.no_desktop_shortcut,
                )
            )
            return 0
        if args.hosting_command == "serve":
            if args.intranet:
                hmod.enable_intranet(require_auth=not args.no_auth)
            if args.mcp_http:
                hmod.serve_mcp_http(
                    srv.mcp,
                    mode="intranet" if args.intranet else None,
                    port=args.port,
                    streamable_http_path=args.path,
                    require_auth=not args.no_auth,
                )
                return 0
            hmod.start_hosting_server(port=args.port, background=False)
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
