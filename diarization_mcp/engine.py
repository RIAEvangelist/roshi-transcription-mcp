"""NeMo-Speech.cpp diarization, multi-pass ASR, alignment, and turn builder.

Implements the local GPU workflow modeled on the Monterey FTR court audio pipeline:
- Standalone speaker diarization via nvidia/Nemotron-3-Diarization (or Sortformer v2)
- Fast / Dual (Nemotron-3.5 + Parakeet TDT v3) / Court (multi-pass + stereo L/R split) ASR
- Speech-context phrase boosting from participant rosters/names
- Exact word-to-diarization temporal overlap alignment (keeping standalone D-IDs distinct
  from integrated ASR speaker labels)
- Cross-pass disagreement detection, decoder-loop filtering, and structured turn grouping
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .accounts import build_hf_subprocess_env
from .runtime import (
    MissingDependenciesError,
    RuntimeEnvironment,
    check_readiness,
    ensure_dependencies,
    inspect_runtime,
    is_model_installed,
    prepare_wav_inputs,
    probe_audio,
    required_models_for_profile,
    resolve_model_arg,
    select_best_installed_models,
)


@dataclass
class DiarizationSegment:
    start: float
    end: float
    cluster_id: str  # e.g., "D1", "D2"
    raw_speaker: int


@dataclass
class WordToken:
    word: str
    start: float
    end: float
    confidence: float = 1.0
    integrated_speaker: int | None = None
    cluster_id: str = "UNASSIGNED"
    standalone_overlaps: dict[str, float] = field(default_factory=dict)


@dataclass
class PassRecord:
    pass_name: str
    role: str  # "diarization" or "asr"
    engine: str  # "nemo-speech" or "whisper"
    model: str
    channel: str  # "mix", "left", "right"
    input_wav: str
    output_json: str
    exit_code: int
    elapsed_seconds: float
    item_count: int
    command: list[str]


@dataclass
class TranscriptTurn:
    turn_id: str
    start: float
    end: float
    cluster_id: str
    text: str
    raw_text: str
    word_count: int
    candidate_clusters: dict[str, float] = field(default_factory=dict)
    overlap_detected: bool = False
    uncertain: bool = False
    uncertainty_notes: list[str] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    speaker_override: str | None = None
    correction_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS.mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def format_hms(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    total_s = max(0, int(seconds))
    hours, rem = divmod(total_s, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def pull_nemo_model(
    model_name: str,
    env: RuntimeEnvironment | None = None,
    *,
    account: str | None = None,
) -> dict[str, Any]:
    env = env or inspect_runtime()
    if not env.nemo_speech_bin:
        raise MissingDependenciesError(check_readiness(env, require_ffmpeg=False))
    t0 = time.monotonic()
    proc = subprocess.run(
        [env.nemo_speech_bin, "pull", model_name],
        capture_output=True,
        text=True,
        timeout=1800,
        env=build_hf_subprocess_env(account=account),
    )
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "model": model_name,
        "exit_code": proc.returncode,
        "elapsed_seconds": elapsed,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "ok": proc.returncode == 0,
    }


def run_standalone_diarization(
    wav_path: Path,
    output_json: Path,
    *,
    env: RuntimeEnvironment | None = None,
    diar_model: str = "nvidia/Nemotron-3-Diarization",
    device: str = "auto",
    precision: str = "auto",
    offline: bool = False,
    preset: str | None = None,
    onset: float | None = None,
    offset: float | None = None,
    min_duration_on: float | None = None,
    min_duration_off: float | None = None,
    account: str | None = None,
) -> tuple[list[DiarizationSegment], PassRecord]:
    env = env or inspect_runtime()
    if not env.nemo_speech_bin:
        raise MissingDependenciesError(check_readiness(env, diar_model=diar_model, require_ffmpeg=False))

    resolved_model = resolve_model_arg(diar_model, "diarization", env, precision=precision)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        env.nemo_speech_bin,
        "diarize",
        str(wav_path),
        "--model",
        resolved_model,
        "--device",
        device,
        "--format",
        "json",
        "--force",
        "--output",
        str(output_json),
    ]
    if offline:
        cmd.append("--offline")
    if preset:
        cmd.extend(["--preset", preset])
    if onset is not None:
        cmd.extend(["--onset", str(onset)])
    if offset is not None:
        cmd.extend(["--offset", str(offset)])
    if min_duration_on is not None:
        cmd.extend(["--min-duration-on", str(min_duration_on)])
    if min_duration_off is not None:
        cmd.extend(["--min-duration-off", str(min_duration_off)])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=3600,
        env=build_hf_subprocess_env(account=account),
    )
    elapsed = round(time.monotonic() - t0, 3)

    (output_json.with_suffix(".stderr.log")).write_text(proc.stderr or "", encoding="utf-8")
    if proc.returncode != 0 or not output_json.exists():
        raise RuntimeError(
            f"nemo-speech diarize failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[:800]}"
        )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    segments: list[DiarizationSegment] = []
    for raw in payload.get("segments") or []:
        spk = int(raw.get("speaker", 0))
        segments.append(
            DiarizationSegment(
                start=float(raw["start"]),
                end=float(raw["end"]),
                cluster_id=f"D{spk}",
                raw_speaker=spk,
            )
        )
    segments.sort(key=lambda s: (s.start, s.end, s.raw_speaker))

    record = PassRecord(
        pass_name="diarization_standalone",
        role="diarization",
        engine="nemo-speech",
        model=resolved_model,
        channel="mix",
        input_wav=str(wav_path),
        output_json=str(output_json),
        exit_code=proc.returncode,
        elapsed_seconds=elapsed,
        item_count=len(segments),
        command=cmd,
    )
    return segments, record


def run_nemo_asr(
    wav_path: Path,
    output_json: Path,
    *,
    pass_name: str,
    channel: str = "mix",
    env: RuntimeEnvironment | None = None,
    asr_model: str = "nvidia/nemotron-3.5-asr-streaming-0.6b",
    device: str = "auto",
    precision: str = "auto",
    language: str | None = None,
    verbatim: bool = True,
    integrated_diarize: bool = False,
    speech_context: list[str] | None = None,
    speech_context_boost: float | None = None,
    account: str | None = None,
) -> tuple[dict[str, Any], PassRecord]:
    env = env or inspect_runtime()
    if not env.nemo_speech_bin:
        raise MissingDependenciesError(check_readiness(env, require_ffmpeg=False))

    resolved_model = resolve_model_arg(asr_model, "asr", env, precision=precision)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        env.nemo_speech_bin,
        "transcribe",
        str(wav_path),
        "--model",
        resolved_model,
        "--device",
        device,
        "--format",
        "json",
        "--force",
        "--output",
        str(output_json),
    ]
    if language:
        cmd.extend(["--language", language])
    if verbatim:
        cmd.append("--verbatim")
    if integrated_diarize:
        cmd.append("--diarize")
    if speech_context:
        for phrase in speech_context[:64]:
            cleaned = phrase.strip()
            if cleaned:
                cmd.extend(["--speech-context", cleaned])
        if speech_context_boost is not None:
            cmd.extend(["--speech-context-boost", str(speech_context_boost)])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=7200,
        env=build_hf_subprocess_env(account=account),
    )
    elapsed = round(time.monotonic() - t0, 3)

    (output_json.with_suffix(".stderr.log")).write_text(proc.stderr or "", encoding="utf-8")
    if proc.returncode != 0 or not output_json.exists():
        raise RuntimeError(
            f"nemo-speech transcribe ({pass_name}) failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:800]}"
        )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    words = payload.get("words") or []

    record = PassRecord(
        pass_name=pass_name,
        role="asr",
        engine="nemo-speech",
        model=resolved_model,
        channel=channel,
        input_wav=str(wav_path),
        output_json=str(output_json),
        exit_code=proc.returncode,
        elapsed_seconds=elapsed,
        item_count=len(words),
        command=cmd,
    )
    return payload, record


def run_whisper_asr(
    wav_path: Path,
    output_json: Path,
    *,
    pass_name: str,
    channel: str = "mix",
    env: RuntimeEnvironment | None = None,
    whisper_model: str | None = None,
    language: str | None = "en",
    initial_prompt: str | None = None,
    precision: str = "auto",
    account: str | None = None,
) -> tuple[dict[str, Any], PassRecord] | None:
    """Run local OpenAI Whisper pass (FP16 or FP32 on CUDA when available) with beam=5 & optional initial_prompt."""
    env = env or inspect_runtime()
    if not env.whisper_python:
        return None

    model_arg = whisper_model
    if not model_arg or model_arg.lower() in ("whisper", "whisper-large-v3", "large-v3"):
        for candidate in env.whisper_models:
            name = Path(candidate).name.lower()
            if env.whisper_device == "cuda" and name == "large-v3.pt":
                model_arg = candidate
                break
        if not model_arg or model_arg.lower() in ("whisper", "whisper-large-v3"):
            model_arg = env.whisper_models[0] if env.whisper_models else "large-v3"

    pref = (precision or "auto").strip().lower()
    if pref == "auto":
        pref = (env.recommended_precision or {}).get("whisper", "fp16")
    force_fp32 = pref in ("f32", "fp32", "float32")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    helper_code = (
        "import glob, json, os, sys, wave, numpy as np\n"
        "wav_path, model_arg, out_path, lang, prompt, fp32_flag = sys.argv[1:7]\n"
        "def _load_wav_f32(path):\n"
        "    with wave.open(path, 'rb') as wf:\n"
        "        ch, sw, sr, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()\n"
        "        raw = wf.readframes(n)\n"
        "    if sw == 2:\n"
        "        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0\n"
        "    elif sw == 4:\n"
        "        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0\n"
        "    else:\n"
        "        import whisper as _w; return _w.load_audio(path)\n"
        "    if ch > 1: arr = arr.reshape(-1, ch).mean(axis=1)\n"
        "    if sr != 16000:\n"
        "        import whisper as _w; return _w.load_audio(path)\n"
        "    return np.ascontiguousarray(arr, dtype=np.float32)\n"
        "def _add_cuda12_dlls():\n"
        "    if os.name != 'nt': return\n"
        "    home = os.path.expanduser('~')\n"
        "    cand_dirs = []\n"
        "    for pat in (\n"
        "        os.path.join(sys.prefix, 'Lib', 'site-packages', 'nvidia', '*', 'bin'),\n"
        "        os.path.join(sys.prefix, 'Lib', 'site-packages', 'torch', 'lib'),\n"
        "        os.path.join(home, '.cache', '*', 'venv*', 'Lib', 'site-packages', 'torch', 'lib'),\n"
        "        os.path.join(home, '.cache', '*', 'venv*', 'Lib', 'site-packages', 'nvidia', '*', 'bin'),\n"
        "    ):\n"
        "        for d in glob.glob(pat):\n"
        "            if os.path.isfile(os.path.join(d, 'cublas64_12.dll')) or os.path.isfile(os.path.join(d, 'cudnn_ops64_9.dll')):\n"
        "                cand_dirs.append(d)\n"
        "    for d in dict.fromkeys(cand_dirs):\n"
        "        os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')\n"
        "        if hasattr(os, 'add_dll_directory'):\n"
        "            try: os.add_dll_directory(d)\n"
        "            except Exception: pass\n"
        "payload = None\n"
        "try:\n"
        "    _add_cuda12_dlls()\n"
        "    import ctranslate2\n"
        "    from faster_whisper import WhisperModel\n"
        "    fw_dev = 'cuda' if ctranslate2.get_cuda_device_count() > 0 else 'cpu'\n"
        "    fw_type = ('float32' if fp32_flag == '1' else 'float16') if fw_dev == 'cuda' else 'float32'\n"
        "    fw_name = 'large-v3-turbo' if 'turbo' in model_arg.lower() else 'large-v3'\n"
        "    fw_model = WhisperModel(fw_name, device=fw_dev, compute_type=fw_type)\n"
        "    audio = _load_wav_f32(wav_path)\n"
        "    kw = {'beam_size': 5, 'word_timestamps': True, 'condition_on_previous_text': False, 'vad_filter': False}\n"
        "    if lang and lang != 'auto': kw['language'] = lang\n"
        "    if prompt: kw['initial_prompt'] = prompt\n"
        "    seg_iter, info = fw_model.transcribe(audio, **kw)\n"
        "    segments_out, words, text_parts = [], [], []\n"
        "    for idx, seg in enumerate(seg_iter):\n"
        "        stxt = (seg.text or '').strip()\n"
        "        if stxt: text_parts.append(stxt)\n"
        "        seg_words = []\n"
        "        for w in (seg.words or []):\n"
        "            tok = (w.word or '').strip()\n"
        "            if tok:\n"
        "                wobj = {'word': tok, 'start': float(w.start), 'end': float(w.end), 'confidence': float(w.probability)}\n"
        "                words.append(wobj); seg_words.append(wobj)\n"
        "        segments_out.append({'id': idx, 'start': float(seg.start), 'end': float(seg.end), 'text': stxt, 'words': seg_words})\n"
        "    payload = {'file': wav_path, 'engine': 'faster-whisper', 'precision': fw_type, 'text': ' '.join(text_parts).strip(), 'language': getattr(info, 'language', lang), 'segments': segments_out, 'words': words}\n"
        "except Exception as fw_exc:\n"
        "    sys.stderr.write(f'[faster-whisper fallback -> openai-whisper]: {fw_exc}\\n')\n"
        "if payload is None:\n"
        "    import torch, whisper\n"
        "    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "    use_fp16 = (dev == 'cuda') and (fp32_flag != '1')\n"
        "    m = whisper.load_model(model_arg, device=dev)\n"
        "    opts = {'word_timestamps': True, 'condition_on_previous_text': False, 'beam_size': 5, 'fp16': use_fp16}\n"
        "    if lang and lang != 'auto': opts['language'] = lang\n"
        "    if prompt: opts['initial_prompt'] = prompt\n"
        "    res = m.transcribe(wav_path, **opts)\n"
        "    words = []\n"
        "    for seg in res.get('segments', []):\n"
        "        for w in seg.get('words', []) or []:\n"
        "            tok = w.get('word', '').strip()\n"
        "            if tok:\n"
        "                words.append({'word': tok, 'start': float(w.get('start', seg['start'])), 'end': float(w.get('end', seg['end'])), 'confidence': float(w.get('probability', 1.0))})\n"
        "    payload = {'file': wav_path, 'engine': 'openai-whisper', 'precision': 'fp16' if use_fp16 else 'fp32', 'text': res.get('text', '').strip(), 'language': res.get('language'), 'segments': res.get('segments', []), 'words': words}\n"
        "with open(out_path, 'w', encoding='utf-8') as f: json.dump(payload, f, indent=2)\n"
    )

    cmd = [
        env.whisper_python,
        "-c",
        helper_code,
        str(wav_path),
        str(model_arg),
        str(output_json),
        language or "en",
        initial_prompt or "",
        "1" if force_fp32 else "0",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=7200,
        env=build_hf_subprocess_env(account=account),
    )
    elapsed = round(time.monotonic() - t0, 3)
    (output_json.with_suffix(".stderr.log")).write_text(proc.stderr or "", encoding="utf-8")
    if proc.returncode != 0 or not output_json.exists():
        return None

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    record = PassRecord(
        pass_name=pass_name,
        role="asr",
        engine="whisper",
        model=str(model_arg),
        channel=channel,
        input_wav=str(wav_path),
        output_json=str(output_json),
        exit_code=proc.returncode,
        elapsed_seconds=elapsed,
        item_count=len(payload.get("words") or payload.get("segments") or []),
        command=[env.whisper_python, "-c", "<whisper_runner>", str(wav_path), str(model_arg), str(output_json)],
    )
    return payload, record


def _normalize_word_for_loop(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def filter_decoder_loops(words: list[WordToken]) -> tuple[list[WordToken], list[dict[str, Any]]]:
    """Detect and suppress obvious ASR decoder repetition loops (e.g. 4+ rapid identical repeats).

    Preserves full record of suppressed repetitions for transparency/audit.
    """
    if len(words) < 4:
        return words, []

    kept: list[WordToken] = []
    removed_notes: list[dict[str, Any]] = []
    i = 0
    n = len(words)
    while i < n:
        # Check single-word or 2-word phrase repeats (e.g., "Thank you" x4 at audio tail)
        loop_found = False
        for phrase_len in (1, 2):
            if i + phrase_len * 4 > n:
                continue
            base = [_normalize_word_for_loop(words[i + k].word) for k in range(phrase_len)]
            if not any(base):
                continue
            reps = 1
            while i + (reps + 1) * phrase_len <= n:
                nxt = [
                    _normalize_word_for_loop(words[i + reps * phrase_len + k].word)
                    for k in range(phrase_len)
                ]
                prev_end = words[i + reps * phrase_len - 1].end
                nxt_start = words[i + reps * phrase_len].start
                if nxt == base and (nxt_start - prev_end) <= 0.65:
                    reps += 1
                else:
                    break
            if reps >= 4:
                # Keep the first occurrence, suppress subsequent decoder loop repetitions
                kept.extend(words[i : i + phrase_len])
                suppressed_slice = words[i + phrase_len : i + reps * phrase_len]
                removed_notes.append({
                    "type": "decoder_loop_suppressed",
                    "phrase": " ".join(w.word for w in words[i : i + phrase_len]),
                    "repeat_count": reps,
                    "suppressed_start": suppressed_slice[0].start,
                    "suppressed_end": suppressed_slice[-1].end,
                })
                i += reps * phrase_len
                loop_found = True
                break
        if not loop_found:
            kept.append(words[i])
            i += 1
    return kept, removed_notes


def align_words_to_diarization(
    asr_payload: dict[str, Any],
    diar_segments: list[DiarizationSegment],
    *,
    nearest_tolerance_seconds: float = 0.35,
) -> list[WordToken]:
    """Align ASR words to standalone diarization intervals via exact temporal overlap.

    Keeps standalone diarization speaker IDs (`D1`, `D2`, ...) strictly separate from any
    integrated ASR speaker field. If a word has zero direct overlap, checks within
    `nearest_tolerance_seconds`; otherwise marks `UNASSIGNED`.
    """
    raw_words = asr_payload.get("words") or []
    tokens: list[WordToken] = []

    seg_idx = 0
    num_segs = len(diar_segments)

    for rw in raw_words:
        text = str(rw.get("word", "")).strip()
        if not text:
            continue
        w_start = float(rw.get("start", 0.0))
        w_end = float(rw.get("end", w_start))
        if w_end < w_start:
            w_end = w_start
        w_mid = (w_start + w_end) / 2.0

        while seg_idx < num_segs and diar_segments[seg_idx].end < w_start - nearest_tolerance_seconds:
            seg_idx += 1

        overlaps: dict[str, float] = {}
        nearest_cluster: str | None = None
        nearest_dist = nearest_tolerance_seconds + 1.0

        j = seg_idx
        while j < num_segs and diar_segments[j].start <= w_end + nearest_tolerance_seconds:
            seg = diar_segments[j]
            ov = min(w_end, seg.end) - max(w_start, seg.start)
            if ov > 0:
                overlaps[seg.cluster_id] = round(overlaps.get(seg.cluster_id, 0.0) + ov, 4)
            elif w_start == w_end and seg.start <= w_start <= seg.end:
                overlaps[seg.cluster_id] = round(overlaps.get(seg.cluster_id, 0.0) + 0.01, 4)
            else:
                if w_mid < seg.start:
                    dist = seg.start - w_mid
                elif w_mid > seg.end:
                    dist = w_mid - seg.end
                else:
                    dist = 0.0
                if dist < nearest_dist and dist <= nearest_tolerance_seconds:
                    nearest_dist = dist
                    nearest_cluster = seg.cluster_id
            j += 1

        if overlaps:
            chosen = max(overlaps.items(), key=lambda kv: (kv[1], kv[0]))[0]
        elif nearest_cluster:
            chosen = nearest_cluster
        else:
            chosen = "UNASSIGNED"

        int_spk = rw.get("speaker")
        tokens.append(
            WordToken(
                word=text,
                start=round(w_start, 3),
                end=round(w_end, 3),
                confidence=float(rw.get("confidence", 1.0)),
                integrated_speaker=int(int_spk) if int_spk is not None else None,
                cluster_id=chosen,
                standalone_overlaps=overlaps,
            )
        )

    # Smooth isolated single-word speaker flickers surrounded by the same speaker on both sides
    for idx in range(1, len(tokens) - 1):
        prev_c = tokens[idx - 1].cluster_id
        curr_c = tokens[idx].cluster_id
        next_c = tokens[idx + 1].cluster_id
        if (
            prev_c == next_c
            and prev_c != "UNASSIGNED"
            and curr_c != prev_c
            and (tokens[idx].start - tokens[idx - 1].end) <= 0.35
            and (tokens[idx + 1].start - tokens[idx].end) <= 0.35
            and (prev_c in tokens[idx].standalone_overlaps or curr_c == "UNASSIGNED")
        ):
            tokens[idx].cluster_id = prev_c

    return tokens


def _join_tokens(words: list[WordToken]) -> str:
    text = " ".join(w.word for w in words)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_window_text(asr_payload: dict[str, Any], start: float, end: float, pad: float = 0.4) -> str:
    words = asr_payload.get("words") or []
    if words:
        selected = [
            str(w.get("word", "")).strip()
            for w in words
            if float(w.get("end", 0.0)) >= start - pad and float(w.get("start", 0.0)) <= end + pad
        ]
        txt = " ".join(w for w in selected if w)
        return re.sub(r"\s+([,.;:?!])", r"\1", txt).strip()

    segs = asr_payload.get("segments") or []
    selected_segs = [
        str(s.get("text", "")).strip()
        for s in segs
        if float(s.get("end", 0.0)) >= start - pad and float(s.get("start", 0.0)) <= end + pad
    ]
    return " ".join(s for s in selected_segs if s).strip()


def _text_similarity(a: str, b: str) -> float:
    na = re.sub(r"[^a-z0-9\s]+", "", a.lower()).strip()
    nb = re.sub(r"[^a-z0-9\s]+", "", b.lower()).strip()
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def build_turns(
    tokens: list[WordToken],
    *,
    secondary_passes: dict[str, dict[str, Any]] | None = None,
    turn_pause_seconds: float = 1.6,
    disagreement_threshold: float = 0.72,
) -> list[TranscriptTurn]:
    """Group aligned words into speaker turns and cross-check against secondary ASR passes."""
    if not tokens:
        return []

    groups: list[list[WordToken]] = []
    current: list[WordToken] = [tokens[0]]

    for tok in tokens[1:]:
        prev = current[-1]
        gap = tok.start - prev.end
        same_speaker = tok.cluster_id == prev.cluster_id
        # Split on speaker change or long pause after sentence-ending punctuation (or very long pause)
        sentence_end = bool(re.search(r"[.?!][\"']?$", prev.word))
        should_split = (
            not same_speaker
            or gap >= max(turn_pause_seconds * 1.75, 2.8)
            or (sentence_end and gap >= turn_pause_seconds)
        )
        if should_split:
            groups.append(current)
            current = [tok]
        else:
            current.append(tok)
    if current:
        groups.append(current)

    turns: list[TranscriptTurn] = []
    secondary_passes = secondary_passes or {}

    for idx, grp in enumerate(groups, start=1):
        start = grp[0].start
        end = grp[-1].end
        cluster_id = grp[0].cluster_id
        text = _join_tokens(grp)

        cand_totals: dict[str, float] = {}
        overlap_words = 0
        for w in grp:
            if len(w.standalone_overlaps) >= 2:
                overlap_words += 1
            for cid, ov in w.standalone_overlaps.items():
                cand_totals[cid] = round(cand_totals.get(cid, 0.0) + ov, 3)

        overlap_detected = overlap_words >= max(2, int(len(grp) * 0.25)) and len(cand_totals) >= 2

        alternatives: list[dict[str, Any]] = []
        uncertain = False
        notes: list[str] = []

        if overlap_detected:
            notes.append("Substantial diarization speaker overlap detected in this interval.")

        for pass_name, payload in secondary_passes.items():
            alt_text = _extract_window_text(payload, start, end)
            if not alt_text:
                continue
            sim = _text_similarity(text, alt_text)
            if sim < disagreement_threshold and len(text.split()) >= 3:
                alternatives.append({
                    "pass_name": pass_name,
                    "similarity": round(sim, 3),
                    "text": alt_text,
                })
                uncertain = True

        if alternatives:
            notes.append(
                f"Secondary ASR pass(es) disagreed below {disagreement_threshold:.2f} similarity; "
                "review raw alternatives."
            )

        turns.append(
            TranscriptTurn(
                turn_id=f"T{idx:04d}",
                start=round(start, 3),
                end=round(end, 3),
                cluster_id=cluster_id,
                text=text,
                raw_text=text,
                word_count=len(grp),
                candidate_clusters=cand_totals,
                overlap_detected=overlap_detected,
                uncertain=uncertain,
                uncertainty_notes=notes,
                alternatives=alternatives,
            )
        )

    return turns


def run_transcription_pipeline(
    source_path: Path,
    job_dir: Path,
    *,
    profile: str = "dual",
    primary_asr: str | None = None,
    diar_model: str = "nvidia/Nemotron-3-Diarization",
    device: str = "auto",
    precision: str = "auto",
    language: str | None = None,
    split_stereo_channels: bool | None = None,
    include_whisper: bool = False,
    speech_context: list[str] | None = None,
    offline_diarization: bool = False,
    auto_pull_models: bool = True,
    auto_install_runtime: bool = False,
    env: RuntimeEnvironment | None = None,
    account: str | None = None,
) -> dict[str, Any]:
    """Execute the full local diarization + ASR pipeline into `job_dir/raw/`.

    Dependency behavior:
    - If `nemo-speech` or `ffmpeg` is missing:
      - When `auto_install_runtime=True`, installs them automatically via `ensure_dependencies()`.
      - Otherwise raises `MissingDependenciesError` with a structured payload alerting the calling
        model exactly what is missing and which tool call or manual command fixes it.
    - If indexed NeMoSpeech models required by `profile` are missing:
      - When `auto_pull_models=True` (default), pulls them automatically via `nemo-speech pull`.
      - If pulling fails (e.g., offline) or `auto_pull_models=False`, raises `MissingDependenciesError`.
    """
    profile_key = profile.strip().lower()
    if profile_key not in ("fast", "dual", "court"):
        raise ValueError(f"Unsupported profile '{profile}'. Use 'fast', 'dual', or 'court'.")

    env = env or inspect_runtime(profile=profile_key)
    src = Path(source_path).expanduser().resolve()
    need_ffmpeg = src.suffix.lower() != ".wav" or profile_key == "court" or bool(split_stereo_channels)

    # Check runtime tools (nemo-speech + ffmpeg)
    if not env.nemo_speech_bin or (need_ffmpeg and not env.ffmpeg_bin):
        if auto_install_runtime:
            setup_res = ensure_dependencies(
                profile=profile_key,
                install_nemo_speech=(not env.nemo_speech_bin),
                install_ffmpeg=(need_ffmpeg and not env.ffmpeg_bin),
                pull_models=[] if not auto_pull_models else None,
                diar_model=diar_model,
                account=account,
            )
            env = inspect_runtime(profile=profile_key)
            if not env.nemo_speech_bin or (need_ffmpeg and not env.ffmpeg_bin):
                raise MissingDependenciesError(setup_res)
        else:
            readiness = check_readiness(
                env,
                profile=profile_key,
                diar_model=diar_model,
                require_ffmpeg=need_ffmpeg,
            )
            raise MissingDependenciesError(readiness)

    # Check / auto-pull required models for the selected profile
    req_models = required_models_for_profile(profile_key, diar_model=diar_model)
    if primary_asr and not is_model_installed(primary_asr, "asr", env):
        req_models.append((primary_asr, "asr"))

    missing_models = [(m, r) for (m, r) in req_models if not is_model_installed(m, r, env)]
    if missing_models:
        if auto_pull_models:
            for model_id, _role in missing_models:
                res = pull_nemo_model(model_id, env=env, account=account)
                if not res.get("ok"):
                    readiness = check_readiness(env, profile=profile_key, diar_model=diar_model, require_ffmpeg=need_ffmpeg)
                    readiness["pull_error"] = res.get("stderr") or res.get("stdout")
                    raise MissingDependenciesError(readiness)
            env = inspect_runtime(profile=profile_key)
        else:
            readiness = check_readiness(env, profile=profile_key, diar_model=diar_model, require_ffmpeg=need_ffmpeg)
            raise MissingDependenciesError(readiness)

    raw_dir = job_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    probe = probe_audio(src)

    do_split = split_stereo_channels if split_stereo_channels is not None else (profile_key == "court")
    # Apply gentle dynamic loudness normalization in dual/court profiles so quiet bench/remote voices aren't drowned out
    wav_inputs = prepare_wav_inputs(
        src,
        raw_dir / "prepared_wav",
        split_stereo_channels=do_split,
        normalize_audio=(profile_key in ("dual", "court")),
    )
    mix_wav = wav_inputs["mix"]

    passes: list[PassRecord] = []

    # 1. Standalone Diarization (Nemotron-3-Diarization by default)
    diar_json = raw_dir / "diarization_standalone.json"
    diar_segments, diar_pass = run_standalone_diarization(
        mix_wav,
        diar_json,
        env=env,
        diar_model=diar_model,
        device=device,
        precision=precision,
        offline=offline_diarization,
        account=account,
    )
    passes.append(diar_pass)

    # Determine installed ASR models and auto-select the largest installed model that fits hardware
    installed_aliases = {m.alias.lower(): m for m in env.models if m.role == "asr" and m.installed}
    has_parakeet = "parakeet-tdt" in installed_aliases
    has_parakeet_ctc = "parakeet-ctc" in installed_aliases
    has_nemotron = "nemotron-3.5" in installed_aliases
    hw_selection = select_best_installed_models(env, profile=profile_key, precision=precision)
    auto_primary = hw_selection.get("default_primary_asr")
    whisper_prompt = (
        "Courtroom hearing transcript. Participants and terms: " + ", ".join(speech_context[:30]) + "."
        if speech_context
        else None
    )

    asr_outputs: dict[str, dict[str, Any]] = {}
    chosen_primary = primary_asr or auto_primary
    use_whisper_primary = bool(chosen_primary and chosen_primary.lower().startswith("whisper"))

    if use_whisper_primary and env.whisper_python:
        wh_primary = run_whisper_asr(
            mix_wav,
            raw_dir / "whisper_large_v3_mix.json",
            pass_name="whisper_large_v3_mix",
            channel="mix",
            env=env,
            whisper_model=chosen_primary if (primary_asr and primary_asr.lower().startswith("whisper")) else "large-v3",
            language=language or "en",
            initial_prompt=whisper_prompt,
            precision=precision,
            account=account,
        )
        if wh_primary:
            primary_payload, primary_pass = wh_primary
            primary_name = "whisper_large_v3_mix"
            primary_model = "whisper-large-v3"
            passes.append(primary_pass)
            asr_outputs[primary_name] = primary_payload
        else:
            use_whisper_primary = False

    if not use_whisper_primary:
        if primary_asr:
            primary_model = primary_asr
            primary_name = "primary_asr_mix"
        elif has_parakeet_ctc:
            primary_model = "parakeet-ctc"
            primary_name = "parakeet_ctc_mix"
        elif profile_key in ("dual", "court") and has_parakeet:
            primary_model = "parakeet-tdt"
            primary_name = "parakeet_tdt_mix"
        else:
            primary_model = "nemotron-3.5"
            primary_name = "nemotron_3_5_mix"

        # 2. Primary ASR pass on mix
        primary_payload, primary_pass = run_nemo_asr(
            mix_wav,
            raw_dir / f"{primary_name}.json",
            pass_name=primary_name,
            channel="mix",
            env=env,
            asr_model=primary_model,
            device=device,
            precision=precision,
            language=language,
            verbatim=True,
            integrated_diarize=False,
            speech_context=speech_context,
            account=account,
        )
        passes.append(primary_pass)
        asr_outputs[primary_name] = primary_payload

    # 3. Secondary ASR pass(es) for dual & court profiles
    if profile_key in ("dual", "court"):
        if primary_model != "parakeet-tdt" and has_parakeet:
            sec_payload, sec_pass = run_nemo_asr(
                mix_wav,
                raw_dir / "parakeet_tdt_mix.json",
                pass_name="parakeet_tdt_mix",
                channel="mix",
                env=env,
                asr_model="parakeet-tdt",
                device=device,
                precision=precision,
                language=language,
                verbatim=True,
                speech_context=speech_context,
                account=account,
            )
            passes.append(sec_pass)
            asr_outputs["parakeet_tdt_mix"] = sec_payload
        if primary_model != "nemotron-3.5" and has_nemotron and (profile_key == "court" or len(asr_outputs) < 2):
            sec_payload, sec_pass = run_nemo_asr(
                mix_wav,
                raw_dir / "nemotron_3_5_mix.json",
                pass_name="nemotron_3_5_mix",
                channel="mix",
                env=env,
                asr_model="nemotron-3.5",
                device=device,
                precision=precision,
                language=language,
                verbatim=True,
                speech_context=speech_context,
                account=account,
            )
            passes.append(sec_pass)
            asr_outputs["nemotron_3_5_mix"] = sec_payload

    # 4. Stereo channel passes in court profile (if stereo audio)
    if profile_key == "court":
        for ch_name in ("left", "right"):
            ch_wav = wav_inputs.get(ch_name)
            if not ch_wav:
                continue
            for tag, mdl in [("parakeet_tdt", "parakeet-tdt"), ("nemotron_3_5", "nemotron-3.5")]:
                if (mdl == "parakeet-tdt" and not has_parakeet) or (mdl == "nemotron-3.5" and not has_nemotron):
                    continue
                pname = f"{tag}_{ch_name}"
                ch_payload, ch_pass = run_nemo_asr(
                    ch_wav,
                    raw_dir / f"{pname}.json",
                    pass_name=pname,
                    channel=ch_name,
                    env=env,
                    asr_model=mdl,
                    device=device,
                    precision=precision,
                    language=language,
                    verbatim=True,
                    speech_context=speech_context,
                    account=account,
                )
                passes.append(ch_pass)
                asr_outputs[pname] = ch_payload

    # 5. Optional Whisper cross-check pass (if not already run as primary)
    if include_whisper and env.whisper_python and "whisper_large_v3_mix" not in asr_outputs:
        wh_res = run_whisper_asr(
            mix_wav,
            raw_dir / "whisper_mix.json",
            pass_name="whisper_mix",
            channel="mix",
            env=env,
            language=language or "en",
            initial_prompt=whisper_prompt,
            precision=precision,
            account=account,
        )
        if wh_res:
            wh_payload, wh_pass = wh_res
            passes.append(wh_pass)
            asr_outputs["whisper_mix"] = wh_payload

    # 6. Align primary ASR words to standalone Nemotron-3-Diarization segments
    aligned_tokens = align_words_to_diarization(primary_payload, diar_segments)
    cleaned_tokens, loop_notes = filter_decoder_loops(aligned_tokens)

    # Save full word-level alignment artifact
    alignment_path = raw_dir / "aligned_words.json"
    alignment_path.write_text(
        json.dumps(
            {
                "primary_pass": primary_name,
                "diarization_pass": diar_pass.pass_name,
                "decoder_loops_suppressed": loop_notes,
                "words": [asdict(w) for w in cleaned_tokens],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    secondary_only = {k: v for k, v in asr_outputs.items() if k != primary_name}
    turns = build_turns(cleaned_tokens, secondary_passes=secondary_only)

    return {
        "probe": asdict(probe),
        "profile": profile_key,
        "precision": precision,
        "primary_pass": primary_name,
        "system_specs": {
            "gpu_name": env.gpu_name,
            "gpu_vram_mib": env.gpu_vram_mib,
            "cpu_name": env.cpu_name,
            "os_platform": env.os_platform,
            "nemo_speech_version": env.nemo_speech_version,
            "whisper_device": env.whisper_device,
            "recommended_precision": env.recommended_precision,
            "selected_precision": precision,
        },
        "passes": [asdict(p) for p in passes],
        "diarization_segments": [asdict(s) for s in diar_segments],
        "decoder_loops_suppressed": loop_notes,
        "turns": [t.to_dict() for t in turns],
    }
