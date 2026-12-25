"""Persistent job workspace & audit history manager for Roshi's Transcription MCP.

Stores jobs outside source repositories by default at ~/RoshiTranscripts/<job_id>/
with untouched raw/ model outputs, speaker_map.json, turns.json, job.json, and output/.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .court_formatter import TranscriptMetadata, render_all_formats, resolve_attribution_summary
from .engine import format_hms, run_transcription_pipeline
from .translator import (
    apply_translation_to_turns,
    load_translation_artifact,
    normalize_language_code,
    save_translation_artifact,
    translate_turns,
)
from .runtime import MissingDependenciesError, RuntimeEnvironment, check_readiness, find_ffmpeg_pair, inspect_runtime
from .speaker_id import (
    extract_case_metadata,
    extract_speech_context_phrases,
    format_court_label,
    identify_speakers,
    parse_roster_hints,
)


def default_jobs_root() -> Path:
    env_dir = os.environ.get("ROSHI_TRANSCRIPTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / "RoshiTranscripts").resolve()


def _parse_time_spec(val: str | float | int | None) -> float | None:
    """Parse elapsed seconds from a number or 'HH:MM:SS(.ms)' / 'MM:SS(.ms)' string."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return None
    if ":" not in s:
        return float(s)
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Unsupported timestamp format: '{val}'. Use seconds, MM:SS, or HH:MM:SS.")


def _open_in_default_player(file_path: Path) -> tuple[bool, str | None]:
    """Open an audio clip in the OS default media player so the user can listen immediately."""
    import sys

    try:
        if sys.platform == "win32":
            os.startfile(str(file_path))  # type: ignore[attr-defined]
            return True, None
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(file_path)])
            return True, None
        subprocess.Popen(["xdg-open", str(file_path)])
        return True, None
    except Exception as exc:
        return False, str(exc)
def _infer_source_kind(src: Path, metadata: dict[str, Any] | None = None) -> str:
    """Infer standalone universal input source_kind when not explicitly supplied."""
    explicit = str((metadata or {}).get("source_kind") or "").strip()
    if explicit:
        return explicit
    low = str(src).lower()
    if ".trm" in low or "ftr" in low or "_channel_" in low:
        return "ftr_export"
    if "recorder" in low or src.suffix.lower() in {".m4a", ".aac"}:
        return "google_recorder" if "recorder" in low else "universal_audio"
    if src.suffix.lower() in {".txt", ".md", ".json", ".srt", ".vtt", ".docx"}:
        return "document_transcript"
    return "universal_audio"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return slug[:64] or "recording"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class JobManager:
    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve() if root_dir else default_jobs_root()

    def _resolve_job_dir(self, job_id_or_path: str) -> Path:
        p = Path(job_id_or_path).expanduser()
        if p.exists() and (p / "job.json").exists():
            return p.resolve()
        candidate = self.root_dir / job_id_or_path
        if candidate.exists() and (candidate / "job.json").exists():
            return candidate.resolve()
        raise FileNotFoundError(
            f"Transcription job '{job_id_or_path}' not found in {self.root_dir}."
        )

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.root_dir.exists():
            return []
        jobs: list[dict[str, Any]] = []
        for entry in self.root_dir.iterdir():
            meta_file = entry / "job.json"
            if not entry.is_dir() or not meta_file.exists():
                continue
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                jobs.append({
                    "job_id": data.get("job_id", entry.name),
                    "job_dir": str(entry),
                    "created_utc": data.get("created_utc"),
                    "source_file": (data.get("probe") or {}).get("path"),
                    "duration_seconds": (data.get("probe") or {}).get("duration_seconds"),
                    "profile": data.get("profile"),
                    "turn_count": data.get("turn_count"),
                    "speaker_count": data.get("speaker_count"),
                    "rendered_files": data.get("rendered_files") or {},
                })
            except Exception:
                continue
        jobs.sort(key=lambda j: j.get("created_utc") or "", reverse=True)
        return jobs[:limit]

    def load_job(self, job_id_or_path: str) -> dict[str, Any]:
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))
        speaker_map = json.loads((jdir / "speaker_map.json").read_text(encoding="utf-8"))
        return {
            "job_dir": str(jdir),
            "job": job_meta,
            "speaker_map": speaker_map,
            "turns": turns,
        }

    def create_and_run_job(
        self,
        audio_path: str,
        *,
        output_dir: str | None = None,
        job_name: str | None = None,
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
        metadata: dict[str, Any] | None = None,
        env: RuntimeEnvironment | None = None,
    ) -> dict[str, Any]:
        src = Path(audio_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Audio/video file not found: {src}")

        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _slugify(job_name or src.stem)
        job_id = f"{stamp}_{slug}"
        jdir = Path(output_dir).expanduser().resolve() if output_dir else (self.root_dir / job_id)
        jdir.mkdir(parents=True, exist_ok=True)

        # Combine user speech_context with roster names so ASR recognizes proper nouns accurately
        roster_entries = parse_roster_hints(roster=roster, roster_text=roster_text, roster_file=roster_file)
        boost_phrases = list(speech_context or [])
        for phrase in extract_speech_context_phrases(roster_entries):
            if phrase not in boost_phrases:
                boost_phrases.append(phrase)

        pipe_res = run_transcription_pipeline(
            src,
            jdir,
            profile=profile,
            primary_asr=primary_asr,
            diar_model=diar_model,
            device=device,
            precision=precision,
            language=language,
            split_stereo_channels=split_stereo_channels,
            include_whisper=include_whisper,
            speech_context=boost_phrases or None,
            offline_diarization=offline_diarization,
            auto_pull_models=auto_pull_models,
            auto_install_runtime=auto_install_runtime,
            env=env or inspect_runtime(profile=profile),
        )

        turns = pipe_res["turns"]
        speaker_map = identify_speakers(
            turns,
            roster=roster,
            roster_text=roster_text,
            roster_file=roster_file,
            label_style=label_style,
        )

        # Auto-extract any missing court/case caption metadata from spoken audio or roster document
        auto_meta = extract_case_metadata(turns, roster_text=roster_text, roster_file=roster_file)
        auto_sources = auto_meta.pop("_auto_extracted_sources", {})
        effective_meta = dict(auto_meta)
        for k, v in (metadata or {}).items():
            if v is not None:
                effective_meta[k] = v
                auto_sources[k] = "user_supplied"
        if "source_kind" not in effective_meta or not effective_meta.get("source_kind"):
            effective_meta["source_kind"] = _infer_source_kind(src, metadata)
            auto_sources["source_kind"] = "auto_inferred"

        created_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        job_meta: dict[str, Any] = {
            "job_id": job_id,
            "job_dir": str(jdir),
            "created_utc": created_utc,
            "probe": pipe_res["probe"],
            "profile": pipe_res["profile"],
            "precision": pipe_res.get("precision", precision),
            "primary_pass": pipe_res["primary_pass"],
            "system_specs": pipe_res.get("system_specs") or {},
            "passes": pipe_res["passes"],
            "decoder_loops_suppressed": pipe_res["decoder_loops_suppressed"],
            "label_style": label_style,
            "turn_count": len(turns),
            "speaker_count": len(speaker_map),
            "uncertain_turn_count": sum(1 for t in turns if t.get("uncertain")),
            "roster_entries": [e.to_dict() for e in roster_entries],
            "metadata": effective_meta,
            "metadata_sources": auto_sources,
            "rendered_files": {},
        }

        _atomic_write_json(jdir / "turns.json", turns)
        _atomic_write_json(jdir / "speaker_map.json", speaker_map)
        _atomic_write_json(jdir / "job.json", job_meta)

        render_summary: dict[str, Any] | None = None
        if render_formats is None or len(render_formats) > 0:
            render_summary = self.render_job(
                str(jdir),
                formats=render_formats or ["pdf", "docx", "md", "txt", "timestamped_md", "srt"],
                metadata=effective_meta,
                label_style=label_style,
            )
            job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))

        return {
            "job_id": job_id,
            "job_dir": str(jdir),
            "probe": job_meta["probe"],
            "profile": job_meta["profile"],
            "primary_pass": job_meta["primary_pass"],
            "passes": [
                {
                    "pass_name": p["pass_name"],
                    "role": p["role"],
                    "channel": p["channel"],
                    "item_count": p["item_count"],
                    "elapsed_seconds": p["elapsed_seconds"],
                }
                for p in job_meta["passes"]
            ],
            "turn_count": job_meta["turn_count"],
            "uncertain_turn_count": job_meta["uncertain_turn_count"],
            "decoder_loops_suppressed": len(job_meta["decoder_loops_suppressed"]),
            "speakers": speaker_map,
            "render": render_summary,
        }

    def reidentify_speakers(
        self,
        job_id_or_path: str,
        *,
        roster: list[dict[str, Any] | str] | None = None,
        roster_text: str | None = None,
        roster_file: str | None = None,
        label_style: str = "court_standard",
        preserve_manual: bool = True,
    ) -> dict[str, Any]:
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))
        existing = json.loads((jdir / "speaker_map.json").read_text(encoding="utf-8"))

        new_map = identify_speakers(
            turns,
            roster=roster,
            roster_text=roster_text,
            roster_file=roster_file,
            label_style=label_style,
        )

        if preserve_manual:
            for cid, old_info in existing.items():
                if old_info.get("source") == "manual" and cid in new_map:
                    new_map[cid] = old_info

        job_meta["label_style"] = label_style
        job_meta["speaker_count"] = len(new_map)
        _atomic_write_json(jdir / "speaker_map.json", new_map)
        _atomic_write_json(jdir / "job.json", job_meta)
        return {"job_id": job_meta["job_id"], "speakers": new_map}

    def update_speakers(
        self,
        job_id_or_path: str,
        speaker_updates: dict[str, dict[str, Any]] | None = None,
        *,
        turn_overrides: dict[str, str] | None = None,
        time_range_overrides: list[dict[str, Any]] | None = None,
        merge_clusters: dict[str, str] | None = None,
        label_style: str | None = None,
        auto_render: bool = True,
    ) -> dict[str, Any]:
        """Update speaker names/titles/roles/labels by cluster ID, merge split clusters, and/or override turns or time ranges."""
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        speaker_map = json.loads((jdir / "speaker_map.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))

        style = label_style or job_meta.get("label_style") or "court_standard"
        speaker_updates = speaker_updates or {}

        # 1. Optional cluster merges (e.g. {"D3": "D2"} merges D3 turns into D2)
        merged_turns = 0
        if merge_clusters:
            for src_cid, dst_cid in merge_clusters.items():
                if src_cid == dst_cid:
                    continue
                for t in turns:
                    if t.get("cluster_id") == src_cid:
                        t["cluster_id"] = dst_cid
                        merged_turns += 1
                if src_cid in speaker_map and dst_cid in speaker_map:
                    src_info = speaker_map.pop(src_cid)
                    dst_info = speaker_map[dst_cid]
                    dst_info["turn_count"] = int(dst_info.get("turn_count", 0)) + int(src_info.get("turn_count", 0))
                    dst_info["word_count"] = int(dst_info.get("word_count", 0)) + int(src_info.get("word_count", 0))
                    dst_info["speaking_seconds"] = round(
                        float(dst_info.get("speaking_seconds", 0.0)) + float(src_info.get("speaking_seconds", 0.0)), 2
                    )
                    dst_info.setdefault("evidence", []).append(f"Merged cluster {src_cid} into {dst_cid}.")

        # 2. Cluster identity updates
        for cid, patch in speaker_updates.items():
            info = speaker_map.setdefault(
                cid,
                {
                    "cluster_id": cid,
                    "court_label": cid,
                    "turn_count": 0,
                    "word_count": 0,
                    "speaking_seconds": 0.0,
                    "evidence": [],
                    "sample_quotes": [],
                },
            )
            for field_name in ("name", "title", "role", "honorific", "affiliation", "court_label"):
                if field_name in patch and patch[field_name] is not None:
                    info[field_name] = patch[field_name]
            if not patch.get("court_label"):
                info["court_label"] = format_court_label(
                    cluster_id=cid,
                    name=info.get("name"),
                    title=info.get("title"),
                    role=info.get("role"),
                    honorific=info.get("honorific"),
                    affiliation=info.get("affiliation"),
                    label_style=style,
                )
            else:
                info["court_label"] = str(patch["court_label"]).strip().upper()
            info["confidence"] = "manual"
            info["source"] = "manual"
            ev_note = patch.get("note") or "Confirmed/updated by user."
            info.setdefault("evidence", []).append(ev_note)

        # 3. Specific turn overrides
        overrides_applied = 0
        if turn_overrides:
            for t in turns:
                tid = t.get("turn_id")
                if tid in turn_overrides:
                    t["speaker_override"] = str(turn_overrides[tid]).strip().upper()
                    overrides_applied += 1

        # 4. Time-range speaker overrides
        if time_range_overrides:
            for rng in time_range_overrides:
                r_start = float(rng.get("start_seconds", 0.0))
                r_end = float(rng.get("end_seconds", 0.0))
                spk_lbl = str(rng.get("speaker") or "").strip().upper()
                if not spk_lbl or r_end < r_start:
                    continue
                for t in turns:
                    t_mid = (float(t.get("start", 0.0)) + float(t.get("end", 0.0))) / 2.0
                    if r_start <= t_mid <= r_end:
                        t["speaker_override"] = spk_lbl
                        overrides_applied += 1

        job_meta["label_style"] = style
        job_meta["speaker_count"] = len(speaker_map)
        _atomic_write_json(jdir / "speaker_map.json", speaker_map)
        _atomic_write_json(jdir / "turns.json", turns)
        _atomic_write_json(jdir / "job.json", job_meta)

        rerender = None
        if auto_render and job_meta.get("rendered_files"):
            existing_fmts = list((job_meta.get("rendered_files") or {}).keys())
            rerender = self.render_job(str(jdir), formats=existing_fmts, label_style=style)

        return {
            "job_id": job_meta["job_id"],
            "updated_clusters": list(speaker_updates.keys()),
            "merged_turns": merged_turns,
            "turn_overrides_applied": overrides_applied,
            "speakers": speaker_map,
            "rerendered": rerender,
        }

    def apply_corrections(
        self,
        job_id_or_path: str,
        corrections: list[dict[str, Any]],
        *,
        auto_render: bool = True,
    ) -> dict[str, Any]:
        """Apply wording or speaker corrections to turns while keeping raw_text and audit history."""
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))
        by_id = {t["turn_id"]: t for t in turns}

        applied: list[dict[str, Any]] = []
        now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        for corr in corrections:
            tid = str(corr.get("turn_id") or "")
            if tid not in by_id:
                continue
            t = by_id[tid]
            record = {
                "timestamp_utc": now,
                "reason": corr.get("reason") or "User listening/contextual correction",
                "previous_text": t.get("text"),
                "previous_speaker_override": t.get("speaker_override"),
            }
            if "new_text" in corr and corr["new_text"] is not None:
                t["text"] = str(corr["new_text"]).strip()
            elif corr.get("find") and corr.get("replace") is not None:
                t["text"] = str(t.get("text", "")).replace(str(corr["find"]), str(corr["replace"]))
            if "speaker_override" in corr and corr["speaker_override"] is not None:
                t["speaker_override"] = str(corr["speaker_override"]).strip().upper()
            if corr.get("mark_resolved", True):
                t["uncertain"] = False
            t.setdefault("correction_history", []).append(record)
            applied.append({"turn_id": tid, "text": t["text"], "speaker_override": t.get("speaker_override")})

        _atomic_write_json(jdir / "turns.json", turns)
        job_meta["uncertain_turn_count"] = sum(1 for t in turns if t.get("uncertain"))
        _atomic_write_json(jdir / "job.json", job_meta)

        rerender = None
        if auto_render and applied and job_meta.get("rendered_files"):
            existing_fmts = list((job_meta.get("rendered_files") or {}).keys())
            rerender = self.render_job(str(jdir), formats=existing_fmts)

        return {"applied_count": len(applied), "applied": applied, "rerendered": rerender}

    def replace_transcript_terms(
        self,
        job_id_or_path: str,
        replacements: list[dict[str, str]],
        *,
        case_sensitive: bool = False,
        whole_word: bool = False,
        regex: bool = False,
        reason: str = "Global word/spelling correction",
        dry_run: bool = False,
        auto_render: bool = True,
    ) -> dict[str, Any]:
        """Find and replace misheard words or misspelled names across all turns (preserving raw_text & history)."""
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))

        flags = 0 if case_sensitive else re.IGNORECASE
        compiled: list[tuple[re.Pattern[str], str, str]] = []
        for item in replacements:
            find_s = str(item.get("find") or "")
            repl_s = str(item.get("replace") if item.get("replace") is not None else "")
            if not find_s:
                continue
            pat_str = find_s if regex else re.escape(find_s)
            if whole_word and not regex:
                pat_str = rf"\b{pat_str}\b"
            compiled.append((re.compile(pat_str, flags), find_s, repl_s))

        now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        changes: list[dict[str, Any]] = []
        total_subs = 0

        for t in turns:
            orig = str(t.get("text") or "")
            updated = orig
            turn_subs = 0
            for pat, _f, repl_s in compiled:
                updated, n = pat.subn(repl_s, updated)
                turn_subs += n
            if turn_subs > 0 and updated != orig:
                total_subs += turn_subs
                changes.append({
                    "turn_id": t["turn_id"],
                    "start": t["start"],
                    "before": orig,
                    "after": updated,
                    "substitutions": turn_subs,
                })
                if not dry_run:
                    t.setdefault("correction_history", []).append({
                        "timestamp_utc": now,
                        "reason": reason,
                        "previous_text": orig,
                    })
                    t["text"] = updated

        rerender = None
        if not dry_run and changes:
            _atomic_write_json(jdir / "turns.json", turns)
            if auto_render and job_meta.get("rendered_files"):
                existing_fmts = list((job_meta.get("rendered_files") or {}).keys())
                rerender = self.render_job(str(jdir), formats=existing_fmts)

        return {
            "dry_run": dry_run,
            "turns_modified": len(changes),
            "total_substitutions": total_subs,
            "changes": changes[:50],
            "rerendered": rerender,
        }

    def extract_audio_clips(
        self,
        job_id_or_path: str,
        *,
        turn_id: str | None = None,
        cluster_id: str | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        unsure_only: bool = False,
        pad_seconds: float = 1.0,
        audio_format: str = "mp3",
        max_clips_per_speaker: int = 2,
    ) -> dict[str, Any]:
        """Extract short playable audio clips from the job's source recording to identify speakers or verify wording."""
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))
        speaker_map = json.loads((jdir / "speaker_map.json").read_text(encoding="utf-8"))

        src_path = Path(str((job_meta.get("probe") or {}).get("path") or ""))
        if not src_path.exists():
            # Fall back to prepared WAV inside raw/ if original was moved
            fallback_wav = jdir / "raw" / "prepared_wav" / "input_mix_16k.wav"
            if fallback_wav.exists():
                src_path = fallback_wav
            else:
                raise FileNotFoundError(f"Source audio file not found: {src_path}")

        ffmpeg_bin, _, _ = find_ffmpeg_pair()
        if not ffmpeg_bin or not ffmpeg_bin.exists():
            raise MissingDependenciesError(check_readiness(inspect_runtime(), require_ffmpeg=True))

        dur_total = float((job_meta.get("probe") or {}).get("duration_seconds") or 0.0)
        fmt = "wav" if audio_format.strip().lower() == "wav" else "mp3"
        clips_dir = jdir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        targets: list[dict[str, Any]] = []

        if start_seconds is not None and end_seconds is not None:
            targets.append({
                "tag": f"range_{int(start_seconds)}s_{int(end_seconds)}s",
                "start": float(start_seconds),
                "end": float(end_seconds),
                "turn_id": None,
                "cluster_id": cluster_id,
                "text": "",
            })
        elif turn_id:
            match = next((t for t in turns if t.get("turn_id") == turn_id), None)
            if not match:
                raise ValueError(f"Turn '{turn_id}' not found in job '{job_meta['job_id']}'.")
            targets.append({
                "tag": f"{turn_id}_{match.get('cluster_id', 'UNK')}",
                "start": float(match["start"]),
                "end": float(match["end"]),
                "turn_id": turn_id,
                "cluster_id": match.get("cluster_id"),
                "text": match.get("text", ""),
            })
        else:
            # Select target clusters: explicit cluster_id, or all unsure/low-confidence/mixed clusters
            if cluster_id:
                target_clusters = [cluster_id]
            else:
                target_clusters = [
                    cid
                    for cid, info in speaker_map.items()
                    if info.get("confidence") in ("unidentified", "low")
                    or info.get("mixed_cluster_warning")
                    or not unsure_only
                ]
                if unsure_only and not target_clusters:
                    return {
                        "job_id": job_meta["job_id"],
                        "clips": [],
                        "message": "No unidentified, low-confidence, or mixed-cluster speakers found in this job.",
                    }

            for cid in target_clusters:
                c_turns = [t for t in turns if t.get("cluster_id") == cid and float(t.get("end", 0.0)) > float(t.get("start", 0.0))]
                # Prefer clean non-overlapping turns of moderate length (3–15s) for easy human voice recognition
                c_turns.sort(
                    key=lambda t: (
                        bool(t.get("overlap_detected")),
                        abs((float(t["end"]) - float(t["start"])) - 7.0),
                    )
                )
                for sample in c_turns[: max(1, max_clips_per_speaker)]:
                    targets.append({
                        "tag": f"{cid}_{sample['turn_id']}",
                        "start": float(sample["start"]),
                        "end": float(sample["end"]),
                        "turn_id": sample["turn_id"],
                        "cluster_id": cid,
                        "text": sample.get("text", ""),
                    })

        created_clips: list[dict[str, Any]] = []
        for tgt in targets:
            c_start = max(0.0, tgt["start"] - max(0.0, pad_seconds))
            c_end = tgt["end"] + max(0.0, pad_seconds)
            if dur_total > 0:
                c_end = min(dur_total, c_end)
            clip_dur = max(0.5, c_end - c_start)
            out_file = clips_dir / f"{_slugify(tgt['tag'])}.{fmt}"

            codec_args = ["-c:a", "pcm_s16le", "-ar", "16000"] if fmt == "wav" else ["-c:a", "libmp3lame", "-q:a", "2"]
            subprocess.run(
                [
                    str(ffmpeg_bin),
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{c_start:.3f}",
                    "-t",
                    f"{clip_dur:.3f}",
                    "-i",
                    str(src_path),
                    "-vn",
                    *codec_args,
                    str(out_file),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            cid = tgt.get("cluster_id")
            spk_info = speaker_map.get(cid or "") or {}
            created_clips.append({
                "clip_path": str(out_file),
                "turn_id": tgt.get("turn_id"),
                "cluster_id": cid,
                "current_label": spk_info.get("court_label") or cid,
                "confidence": spk_info.get("confidence"),
                "mixed_cluster_warning": spk_info.get("mixed_cluster_warning", False),
                "clip_start": round(c_start, 3),
                "clip_end": round(c_end, 3),
                "timestamp": f"{format_hms(c_start)}-{format_hms(c_end)}",
                "text": tgt.get("text", ""),
            })

        return {
            "job_id": job_meta["job_id"],
            "clip_count": len(created_clips),
            "clips": created_clips,
        }

    def listen_to_section(
        self,
        job_id_or_path: str,
        *,
        start_time: str | float | None = None,
        end_time: str | float | None = None,
        start_turn_id: str | None = None,
        end_turn_id: str | None = None,
        query: str | None = None,
        pad_seconds: float = 1.0,
        audio_format: str = "mp3",
        open_player: bool = True,
    ) -> dict[str, Any]:
        """Extract a playable audio clip for any transcript section (by timestamp, turn range, or search phrase)
        and optionally open it in the system audio player so the user can listen immediately.
        """
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))
        speaker_map = json.loads((jdir / "speaker_map.json").read_text(encoding="utf-8"))

        t_start = _parse_time_spec(start_time)
        t_end = _parse_time_spec(end_time)
        matched_turns: list[dict[str, Any]] = []

        if t_start is not None:
            if t_end is None:
                t_end = t_start + 20.0
            if t_end < t_start:
                raise ValueError(f"end_time ({t_end}) must be >= start_time ({t_start}).")
            matched_turns = [
                t for t in turns if float(t.get("end", 0.0)) >= t_start and float(t.get("start", 0.0)) <= t_end
            ]
        elif start_turn_id:
            idx_by_id = {t["turn_id"]: i for i, t in enumerate(turns)}
            if start_turn_id not in idx_by_id:
                raise ValueError(f"Turn '{start_turn_id}' not found.")
            i0 = idx_by_id[start_turn_id]
            if end_turn_id:
                if end_turn_id not in idx_by_id:
                    raise ValueError(f"Turn '{end_turn_id}' not found.")
                i1 = max(i0, idx_by_id[end_turn_id])
            else:
                i1 = i0
            matched_turns = turns[i0 : i1 + 1]
            t_start = float(matched_turns[0]["start"])
            t_end = float(matched_turns[-1]["end"])
        elif query:
            q_low = query.strip().lower()
            hit_idx = next((i for i, t in enumerate(turns) if q_low in str(t.get("text", "")).lower()), None)
            if hit_idx is None:
                raise ValueError(f"No transcript turn matched query '{query}'.")
            i0 = max(0, hit_idx - 1)
            i1 = min(len(turns) - 1, hit_idx + 1)
            matched_turns = turns[i0 : i1 + 1]
            t_start = float(matched_turns[0]["start"])
            t_end = float(matched_turns[-1]["end"])
        else:
            raise ValueError("Specify start_time (and optional end_time), start_turn_id (and optional end_turn_id), or query.")

        clip_res = self.extract_audio_clips(
            str(jdir),
            start_seconds=t_start,
            end_seconds=t_end,
            pad_seconds=pad_seconds,
            audio_format=audio_format,
        )
        clip = clip_res["clips"][0]
        clip_path = Path(clip["clip_path"])

        opened = False
        open_error: str | None = None
        if open_player:
            opened, open_error = _open_in_default_player(clip_path)

        section_turns = []
        for t in matched_turns:
            cid = str(t.get("cluster_id") or "")
            info = speaker_map.get(cid) or {}
            section_turns.append({
                "turn_id": t["turn_id"],
                "start": t["start"],
                "end": t["end"],
                "cluster_id": cid,
                "speaker_label": t.get("speaker_override") or info.get("court_label") or cid,
                "text": t["text"],
                "alternatives": t.get("alternatives") or [],
            })

        return {
            "job_id": job_meta["job_id"],
            "clip_path": str(clip_path),
            "timestamp": clip["timestamp"],
            "clip_start": clip["clip_start"],
            "clip_end": clip["clip_end"],
            "opened_in_player": opened,
            "open_error": open_error,
            "turns_in_section": section_turns,
        }

    def search_transcript(
        self,
        job_id_or_path: str,
        *,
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
        loaded = self.load_job(job_id_or_path)
        turns = loaded["turns"]
        speaker_map = loaded["speaker_map"]

        pattern = re.compile(query, re.IGNORECASE) if (query and regex) else None
        q_low = (query or "").lower()
        spk_low = (speaker or "").lower()

        match_indices: list[int] = []
        for idx, t in enumerate(turns):
            if start_seconds is not None and float(t.get("end", 0.0)) < start_seconds:
                continue
            if end_seconds is not None and float(t.get("start", 0.0)) > end_seconds:
                continue
            if uncertain_only and not t.get("uncertain"):
                continue

            cid = str(t.get("cluster_id") or "")
            info = speaker_map.get(cid) or {}
            label_blob = " ".join(
                str(x or "")
                for x in (
                    cid,
                    t.get("speaker_override"),
                    info.get("court_label"),
                    info.get("name"),
                    info.get("title"),
                    info.get("role"),
                )
            ).lower()
            if spk_low and spk_low not in label_blob:
                continue

            text = str(t.get("text") or "")
            if query:
                if pattern:
                    if not pattern.search(text):
                        continue
                elif q_low not in text.lower():
                    continue
            match_indices.append(idx)

        total = len(match_indices)
        page_indices = match_indices[offset : offset + limit]

        results: list[dict[str, Any]] = []
        for idx in page_indices:
            t = turns[idx]
            cid = str(t.get("cluster_id") or "")
            info = speaker_map.get(cid) or {}
            entry: dict[str, Any] = {
                "turn_id": t["turn_id"],
                "start": t["start"],
                "end": t["end"],
                "cluster_id": cid,
                "speaker_label": t.get("speaker_override") or info.get("court_label") or cid,
                "text": t["text"],
                "uncertain": t.get("uncertain", False),
                "alternatives": t.get("alternatives") or [],
            }
            if context_turns > 0:
                before = turns[max(0, idx - context_turns) : idx]
                after = turns[idx + 1 : min(len(turns), idx + 1 + context_turns)]
                entry["context_before"] = [
                    {"turn_id": b["turn_id"], "cluster_id": b["cluster_id"], "text": b["text"]}
                    for b in before
                ]
                entry["context_after"] = [
                    {"turn_id": a["turn_id"], "cluster_id": a["cluster_id"], "text": a["text"]}
                    for a in after
                ]
            results.append(entry)

        return {
            "total_matches": total,
            "returned": len(results),
            "offset": offset,
            "results": results,
        }

    def render_job(
        self,
        job_id_or_path: str,
        *,
        formats: list[str] | None = None,
        output_dir: str | None = None,
        stem: str | None = None,
        metadata: dict[str, Any] | None = None,
        label_style: str | None = None,
        target_language: str | None = None,
        bilingual_mode: str | None = None,
    ) -> dict[str, Any]:
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))
        speaker_map = json.loads((jdir / "speaker_map.json").read_text(encoding="utf-8"))

        merged_meta = dict(job_meta.get("metadata") or {})
        if metadata:
            merged_meta.update({k: v for k, v in metadata.items() if v is not None})

        effective_bilingual = str(bilingual_mode or merged_meta.get("bilingual_mode") or "source_only").strip().lower()
        effective_lang = str(target_language or merged_meta.get("target_language") or "").strip() or None
        render_turns = turns
        if effective_lang:
            tr_art = load_translation_artifact(jdir, effective_lang)
            if tr_art and tr_art.get("turn_translations"):
                if effective_bilingual == "source_only":
                    effective_bilingual = "bilingual"
                render_turns = apply_translation_to_turns(turns, tr_art, bilingual_mode=effective_bilingual)
                merged_meta.setdefault("translated_to", tr_art.get("target_language_name") or effective_lang)
                merged_meta.setdefault("translated_by", tr_art.get("translated_by"))
                merged_meta.setdefault("source_language", tr_art.get("source_language"))
                merged_meta["bilingual_mode"] = effective_bilingual

        src_stem = Path(str((job_meta.get("probe") or {}).get("path") or job_meta["job_id"])).stem
        out_dir = Path(output_dir).expanduser().resolve() if output_dir else (jdir / "output")
        default_stem = f"{src_stem}_{normalize_language_code(effective_lang)[0]}" if effective_lang else src_stem
        out_stem = _slugify(stem or default_stem)

        style = label_style or merged_meta.get("label_style") or job_meta.get("label_style") or "court_standard"
        default_lines = 28 if merged_meta.get("court_name") else 25

        tm = TranscriptMetadata(
            title=merged_meta.get("title") or (
                "TRANSCRIPT OF RECORDED PROCEEDINGS" if merged_meta.get("court_name") else f"TRANSCRIPTION OF AUDIO — {src_stem}"
            ),
            subtitle=merged_meta.get("subtitle"),
            court_name=merged_meta.get("court_name"),
            county=merged_meta.get("county"),
            department=merged_meta.get("department"),
            judge=merged_meta.get("judge"),
            case_name=merged_meta.get("case_name"),
            petitioner=merged_meta.get("petitioner"),
            petitioner_role=merged_meta.get("petitioner_role") or "Petitioner",
            respondent=merged_meta.get("respondent"),
            respondent_role=merged_meta.get("respondent_role") or "Respondent",
            case_number=merged_meta.get("case_number"),
            location=merged_meta.get("location"),
            date=merged_meta.get("date"),
            session=merged_meta.get("session"),
            prepared_by=merged_meta.get("prepared_by") or "Roshi's Transcription MCP (Local GPU)",
            source_kind=merged_meta.get("source_kind") or _infer_source_kind(
                Path(str((job_meta.get("probe") or {}).get("path") or job_meta["job_id"])),
                merged_meta,
            ),
            source_language=merged_meta.get("source_language"),
            bilingual_mode=effective_bilingual,
            transcribed_by=merged_meta.get("transcribed_by"),
            translated_to=merged_meta.get("translated_to"),
            translated_by=merged_meta.get("translated_by"),
            reviewer_name=merged_meta.get("reviewer_name"),
            reviewer_license=merged_meta.get("reviewer_license"),
            review_status=merged_meta.get("review_status") or "draft_unofficial",
            status_banner=str(merged_meta["status_banner"]) if "status_banner" in merged_meta else "AUTOMATED TRANSCRIPT",
            show_status_badge=bool(merged_meta.get("show_status_badge", True)) and bool(
                (str(merged_meta["status_banner"]) if "status_banner" in merged_meta else "AUTOMATED TRANSCRIPT").strip()
            ),
            lines_per_page=int(merged_meta.get("lines_per_page") or default_lines),
            chars_per_line=int(merged_meta.get("chars_per_line") or 56),
            speaker_indent=int(merged_meta.get("speaker_indent") or 10),
            label_style=style,
            include_timestamps=bool(merged_meta.get("include_timestamps", False)),
            include_word_index=bool(merged_meta.get("include_word_index", True)),
            include_provenance_page=bool(merged_meta.get("include_provenance_page", True)),
            include_system_specs=bool(merged_meta.get("include_system_specs", True)),
            include_model_details=bool(merged_meta.get("include_model_details", True)),
            appearances=list(merged_meta.get("appearances") or []),
        )

        render_res = render_all_formats(
            render_turns,
            speaker_map,
            job_meta,
            tm,
            out_dir,
            stem=out_stem,
            formats=formats,
        )

        job_meta["metadata"] = merged_meta
        job_meta["attribution"] = render_res.get("attribution") or resolve_attribution_summary(tm)
        job_meta["label_style"] = style
        if effective_lang:
            job_meta.setdefault("translated_rendered_files", {})[normalize_language_code(effective_lang)[0]] = render_res["files"]
        else:
            job_meta["rendered_files"] = render_res["files"]
        _atomic_write_json(jdir / "job.json", job_meta)
        return render_res

    def translate_job(
        self,
        job_id_or_path: str,
        target_language: str,
        *,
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
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Translate a saved job non-destructively (preserving `turns.json`) and render bilingual/translated documents."""
        jdir = self._resolve_job_dir(job_id_or_path)
        job_meta = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        turns = json.loads((jdir / "turns.json").read_text(encoding="utf-8"))

        tr_res = translate_turns(
            turns,
            target_language,
            source_language=source_language,
            translations=translations,
            translated_by=translated_by,
        )
        if tr_res.get("status") != "ok":
            return {"job_id": job_meta.get("job_id"), **tr_res}

        art_path = save_translation_artifact(jdir, tr_res)
        code = tr_res["target_language"]
        name = tr_res["target_language_name"]

        merged_override = dict(metadata or {})
        merged_override.update(
            {
                "translated_to": name,
                "translated_by": tr_res.get("translated_by"),
                "source_language": tr_res.get("source_language"),
                "bilingual_mode": bilingual_mode,
            }
        )
        if reviewer_name is not None:
            merged_override["reviewer_name"] = reviewer_name
        if reviewer_license is not None:
            merged_override["reviewer_license"] = reviewer_license
        if review_status is not None:
            merged_override["review_status"] = review_status
        elif not merged_override.get("reviewer_name"):
            merged_override["review_status"] = "draft_unofficial"

        render_summary = self.render_job(
            str(jdir),
            formats=formats or ["pdf", "docx", "md", "txt", "timestamped_md", "srt", "vtt"],
            output_dir=output_dir,
            stem=stem,
            metadata=merged_override,
            label_style=label_style,
            target_language=code,
            bilingual_mode=bilingual_mode,
        )

        refreshed = json.loads((jdir / "job.json").read_text(encoding="utf-8"))
        refreshed.setdefault("translations", {})[code] = {
            "target_language": code,
            "target_language_name": name,
            "rtl": tr_res["rtl"],
            "provider": tr_res["provider"],
            "model": tr_res.get("model"),
            "translated_utc": tr_res["translated_utc"],
            "artifact_path": str(art_path),
            "files": render_summary.get("files") or {},
        }
        _atomic_write_json(jdir / "job.json", refreshed)

        return {
            "status": "ok",
            "job_id": refreshed.get("job_id"),
            "target_language": code,
            "target_language_name": name,
            "rtl": tr_res["rtl"],
            "bilingual_mode": bilingual_mode,
            "provider": tr_res["provider"],
            "model": tr_res.get("model"),
            "turn_count": tr_res["turn_count"],
            "translated_count": tr_res["translated_count"],
            "artifact_path": str(art_path),
            "attribution": render_summary.get("attribution"),
            "files": render_summary.get("files"),
            "warnings": render_summary.get("warnings"),
        }
