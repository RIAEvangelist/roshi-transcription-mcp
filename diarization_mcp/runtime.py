"""Runtime discovery, dependency provisioning, and audio preparation for Roshi's Diarization MCP.

Discovers local NVIDIA NeMo-Speech.cpp (nemo-speech.exe), cached GGUF models
(Nemotron-3-Diarization, Nemotron-3.5-ASR, Parakeet TDT v3, Sortformer v2),
FFmpeg/FFprobe (with automatic imageio-ffmpeg fallback), optional OpenAI Whisper
CUDA/CPU runtimes, and GPU hardware.

Also provides:
- Structured missing-dependency diagnostics (`check_readiness`, `MissingDependenciesError`)
  that clearly alert the calling AI model what is missing and how to auto-install it.
- Automated dependency installer (`ensure_dependencies`) using NVIDIA's official
  NeMo-Speech.cpp installer (Windows PowerShell / Linux & macOS shell), FFmpeg
  package-manager or bundled `imageio-ffmpeg` fallback, and `nemo-speech pull`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .accounts import build_hf_subprocess_env, resolve_hf_token_details


NEMO_WIN_INSTALL_URL = "https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.ps1"
NEMO_UNIX_INSTALL_URL = "https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.sh"


class MissingDependenciesError(RuntimeError):
    """Structured error carrying machine-readable missing dependency details for MCP clients."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        missing_names = ", ".join(item.get("name", "unknown") for item in payload.get("missing", []))
        guidance = payload.get("agent_guidance", "")
        super().__init__(f"Missing required dependencies: {missing_names}. {guidance}".strip())


@dataclass
class ModelRecord:
    alias: str
    repo: str
    role: str
    filename: str
    local_path: str | None = None
    installed: bool = False
    size_bytes: int | None = None
    source: str = "nemo-speech-cache"


@dataclass
class AudioProbe:
    path: str
    sha256: str
    size_bytes: int
    duration_seconds: float
    sample_rate: int | None
    channels: int | None
    codec_name: str | None
    format_name: str | None
    has_video: bool = False


@dataclass
class RuntimeEnvironment:
    nemo_speech_bin: str | None
    nemo_speech_version: str | None
    nemo_models_dir: str | None
    ffmpeg_bin: str | None
    ffmpeg_source: str | None
    ffprobe_bin: str | None
    whisper_python: str | None
    whisper_device: str | None
    whisper_models: list[str] = field(default_factory=list)
    gpu_name: str | None = None
    gpu_vram_mib: int | None = None
    cpu_name: str | None = None
    os_platform: str | None = None
    bf16_supported: bool = False
    recommended_precision: dict[str, Any] = field(default_factory=dict)
    hardware_model_recommendations: dict[str, Any] = field(default_factory=dict)
    devices: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    models: list[ModelRecord] = field(default_factory=list)
    pdf_renderer_available: bool = False
    docx_renderer_available: bool = False
    hf_token_configured: bool = False
    hf_account_source: str | None = None
    ready: bool = False
    missing_dependencies: list[dict[str, Any]] = field(default_factory=list)
    agent_guidance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _first_existing(candidates: list[Path | str | None]) -> Path | None:
    for item in candidates:
        if not item:
            continue
        p = Path(item)
        if p.exists():
            return p
    return None


def find_nemo_speech_bin() -> Path | None:
    env_bin = os.environ.get("ROSHI_NEMO_SPEECH_BIN") or os.environ.get("NEMO_SPEECH_BIN")
    which_bin = shutil.which("nemo-speech") or shutil.which("nemo-speech.exe")
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    candidates: list[Path | str | None] = [
        env_bin,
        which_bin,
        local_app / "Programs" / "NeMoSpeech" / "bin" / "nemo-speech.exe",
        local_app / "Programs" / "NeMoSpeech" / "bin" / "nemo-speech",
        Path("/usr/local/bin/nemo-speech"),
        Path.home() / ".local" / "bin" / "nemo-speech",
    ]
    return _first_existing(candidates)


def find_nemo_models_dir() -> Path | None:
    env_dir = os.environ.get("ROSHI_NEMO_MODELS_DIR") or os.environ.get("NEMO_SPEECH_MODELS_DIR")
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    candidates: list[Path | str | None] = [
        env_dir,
        local_app / "NeMoSpeech" / "models",
        Path.home() / ".cache" / "nemo-speech" / "models",
    ]
    return _first_existing(candidates)


def _find_bundled_imageio_ffmpeg() -> Path | None:
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return Path(exe)
    except Exception:
        pass
    return None


def find_ffmpeg_pair() -> tuple[Path | None, Path | None, str | None]:
    """Locate ffmpeg and ffprobe, falling back to bundled imageio-ffmpeg if system ffmpeg is absent."""
    ffmpeg_env = os.environ.get("ROSHI_FFMPEG_BIN")
    ffprobe_env = os.environ.get("ROSHI_FFPROBE_BIN")
    system_ffmpeg = _first_existing([
        ffmpeg_env,
        shutil.which("ffmpeg"),
        Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ])
    ffmpeg_source: str | None = "system" if system_ffmpeg else None
    ffmpeg = system_ffmpeg

    if not ffmpeg:
        bundled = _find_bundled_imageio_ffmpeg()
        if bundled:
            ffmpeg = bundled
            ffmpeg_source = "imageio-ffmpeg"

    ffprobe = _first_existing([
        ffprobe_env,
        shutil.which("ffprobe"),
        system_ffmpeg.parent / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe") if system_ffmpeg else None,
        Path(r"C:\ProgramData\chocolatey\bin\ffprobe.exe"),
        Path(r"C:\ffmpeg\bin\ffprobe.exe"),
    ])
    return ffmpeg, ffprobe, ffmpeg_source


def _load_model_index(nemo_bin: Path | None) -> dict[str, Any]:
    if not nemo_bin:
        return {}
    index_path = nemo_bin.parent.parent / "share" / "nemo-speech" / "model-index.json"
    if index_path.exists():
        try:
            return json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _extra_gguf_search_roots() -> list[Path]:
    roots: list[Path] = []
    env_extra = os.environ.get("ROSHI_EXTRA_MODEL_DIRS", "")
    for part in env_extra.split(os.pathsep):
        if part.strip():
            p = Path(part.strip())
            if p.exists():
                roots.append(p)
    for candidate in [
        Path.home() / "models",
        Path.home() / ".cache" / "roshi-diarization-mcp" / "models",
    ]:
        if candidate.exists():
            roots.append(candidate)
    return roots


def discover_models(nemo_bin: Path | None, models_dir: Path | None) -> list[ModelRecord]:
    index = _load_model_index(nemo_bin)
    records: list[ModelRecord] = []
    extra_roots = _extra_gguf_search_roots()

    for entry in index.get("models", []):
        repo = entry.get("repo", "")
        aliases = entry.get("aliases") or []
        alias = aliases[0] if aliases else repo
        revision = entry.get("revision", "")
        for artifact in entry.get("artifacts", []):
            role = artifact.get("role", "")
            if role not in ("asr", "diarization"):
                continue
            filename = artifact.get("filename", "")
            found_path: Path | None = None
            source = "nemo-speech-cache"

            # Check higher-precision local GGUFs (F32 > BF16 > F16) first so doctor/status
            # accurately reflects the full-precision weights used at runtime.
            if filename:
                stem_base = re.sub(
                    r"\.(?:f32|fp32|bf16|f16|fp16|q8_0|q6_k|q5_k|q4_k|nvfp4|mxfp4)\.gguf$",
                    "",
                    filename,
                    flags=re.IGNORECASE,
                ).lower()
                for suffix in (".f32.gguf", ".bf16.gguf", ".f16.gguf"):
                    for root in extra_roots:
                        matches = [p for p in root.glob("*.gguf") if p.name.lower() == f"{stem_base}{suffix}"]
                        if matches:
                            found_path = matches[0]
                            source = "local-gguf"
                            break
                    if found_path:
                        break

            if not found_path and models_dir and repo:
                parts = repo.split("/")
                rev_path = models_dir.joinpath(*parts, revision, filename) if revision else None
                if rev_path and rev_path.exists():
                    found_path = rev_path
                else:
                    repo_dir = models_dir.joinpath(*parts)
                    if repo_dir.exists():
                        matches = list(repo_dir.rglob(filename))
                        if matches:
                            found_path = matches[0]

            if not found_path and filename:
                for root in extra_roots:
                    direct = root / filename
                    if direct.exists():
                        found_path = direct
                        source = "local-gguf"
                        break
                    matches = [p for p in root.glob("*.gguf") if p.name.lower() == f"{stem_base}.q8_0.gguf"]
                    if matches:
                        found_path = matches[0]
                        source = "local-gguf"
                        break

            records.append(
                ModelRecord(
                    alias=alias,
                    repo=repo,
                    role=role,
                    filename=filename,
                    local_path=str(found_path) if found_path else None,
                    installed=found_path is not None,
                    size_bytes=found_path.stat().st_size if found_path and found_path.exists() else artifact.get("size"),
                    source=source if found_path else "remote-indexed",
                )
            )

    return records


def _extract_gguf_quant(filename: str) -> str:
    low = filename.lower()
    for tag in ("f32", "fp32", "bf16", "f16", "fp16", "q8_0", "q6_k", "q5_k", "q4_k", "nvfp4", "mxfp4"):
        if f".{tag}." in low or f"-{tag}." in low or f"_{tag}." in low:
            return {"fp32": "f32", "fp16": "f16"}.get(tag, tag)
    return "q8_0"


def recommend_precision(
    *,
    gpu_name: str | None = None,
    gpu_vram_mib: int | None = None,
    bf16_supported: bool = False,
    os_platform: str | None = None,
) -> dict[str, Any]:
    """Determine the optimal quantization/precision for the current system hardware.

    - High-VRAM modern NVIDIA GPU (>= 16 GiB, BF16 capable): ASR -> bf16 (fallback q8_0),
      Diarization -> f32 (NVIDIA's converter default for 10ms Sortformer/Nemotron diarization),
      Whisper -> fp16 (or fp32 override for max precision with ~6 GiB VRAM).
    - Mid-VRAM GPU (8–15 GiB): ASR -> bf16/fp16 (fallback q8_0), Diarization -> f32/q8_0, Whisper -> fp16.
    - Apple Silicon (macOS arm64): ASR -> fp16 (fallback q8_0), Diarization -> f32/q8_0, Whisper -> fp32/fp16.
    - Low-VRAM GPU (< 8 GiB) or CPU-only: ASR -> q8_0, Diarization -> q8_0, Whisper -> fp32 (CPU requires fp32).
    """
    vram_gib = (gpu_vram_mib or 0) / 1024.0
    plat = (os_platform or sys.platform).lower()
    is_mac_arm = plat.startswith("darwin") and platform.machine().lower() in ("arm64", "aarch64")
    has_nvidia = bool(gpu_name and "nvidia" in gpu_name.lower())

    if has_nvidia and vram_gib >= 16.0:
        tier = "high_vram_nvidia"
        asr_pref = "bf16" if bf16_supported else "f16"
        diar_pref = "f32"
        whisper_pref = "fp16"
        rationale = (
            f"Detected {gpu_name} ({vram_gib:.1f} GiB VRAM). Full-precision BF16 ASR and F32 diarization "
            "fit easily in VRAM with zero quantization loss; prebuilt Q8_0 GGUFs remain a near-lossless fallback "
            "if BF16/F32 GGUFs have not been converted locally. Whisper supports both fp16 (fast) and fp32 (max precision)."
        )
    elif has_nvidia and vram_gib >= 8.0:
        tier = "mid_vram_nvidia"
        asr_pref = "bf16" if bf16_supported else "f16"
        diar_pref = "f32"
        whisper_pref = "fp16"
        rationale = f"Detected {gpu_name} ({vram_gib:.1f} GiB VRAM). Recommending {asr_pref.upper()} ASR (Q8_0 fallback), F32 diarization, and Whisper FP16."
    elif is_mac_arm:
        tier = "apple_silicon"
        asr_pref = "f16"
        diar_pref = "f32"
        whisper_pref = "fp32"
        rationale = "Detected Apple Silicon. Recommending F16 ASR (Q8_0 fallback) and F32 diarization on Metal."
    else:
        tier = "low_vram_or_cpu"
        asr_pref = "q8_0"
        diar_pref = "q8_0"
        whisper_pref = "fp32"
        rationale = "Low VRAM or CPU-only system detected. Recommending compact Q8_0 GGUFs for NeMoSpeech and FP32 for CPU Whisper."

    return {
        "tier": tier,
        "asr_gguf": asr_pref,
        "diarization_gguf": diar_pref,
        "whisper": whisper_pref,
        "available_overrides": ["auto", "f32", "bf16", "f16", "q8_0", "q6_k", "q5_k", "q4_k"],
        "rationale": rationale,
    }


def resolve_model_arg(
    model_name_or_path: str,
    role: str,
    env: RuntimeEnvironment,
    *,
    precision: str = "auto",
) -> str:
    """Resolve an alias, repo ID, or local path into the best matching GGUF for the requested precision."""
    p = Path(model_name_or_path)
    if p.exists():
        return str(p)

    pref = (precision or "auto").strip().lower()
    pref = {"fp32": "f32", "float32": "f32", "fp16": "f16", "float16": "f16", "q8": "q8_0"}.get(pref, pref)
    if pref == "auto":
        rec_p = env.recommended_precision or {}
        pref = rec_p.get("diarization_gguf" if role == "diarization" else "asr_gguf") or "q8_0"

    needle = model_name_or_path.strip().lower()
    matched_rec: ModelRecord | None = None
    for rec in env.models:
        if rec.role != role:
            continue
        if needle in (rec.alias.lower(), rec.repo.lower(), rec.filename.lower()):
            matched_rec = rec
            break

    # Scan local model directories for an alternate-precision GGUF matching the same model stem
    if matched_rec:
        stem_base = re.sub(r"\.(?:f32|fp32|bf16|f16|fp16|q8_0|q6_k|q5_k|q4_k|nvfp4|mxfp4)\.gguf$", "", matched_rec.filename, flags=re.IGNORECASE).lower()
        search_dirs = list(_extra_gguf_search_roots())
        if env.nemo_models_dir:
            repo_dir = Path(env.nemo_models_dir).joinpath(*matched_rec.repo.split("/"))
            if repo_dir.exists():
                search_dirs.insert(0, repo_dir)
        candidates: list[Path] = []
        for sdir in search_dirs:
            if sdir.exists():
                for gguf in sdir.rglob("*.gguf"):
                    if stem_base in gguf.name.lower():
                        candidates.append(gguf)

        # Prefer exact requested precision, then highest available quality order
        order = [pref, "f32", "bf16", "f16", "q8_0", "q6_k", "q5_k", "q4_k"]
        for wanted in order:
            for c in candidates:
                if _extract_gguf_quant(c.name) == wanted:
                    return str(c)

        if matched_rec.local_path and Path(matched_rec.local_path).exists():
            return matched_rec.local_path
        return matched_rec.repo

    return model_name_or_path


def is_model_installed(model_name_or_path: str, role: str, env: RuntimeEnvironment) -> bool:
    p = Path(model_name_or_path)
    if p.exists():
        return True
    needle = model_name_or_path.strip().lower()
    for rec in env.models:
        if rec.role != role:
            continue
        if needle in (rec.alias.lower(), rec.repo.lower(), rec.filename.lower()):
            return bool(rec.installed)
    return False


def _discover_whisper() -> tuple[str | None, str | None, list[str]]:
    """Locate local Whisper / faster-whisper Python executable (strongly preferring CUDA)."""
    whisper_models: list[str] = []
    for search_dir in [
        Path.home() / ".cache" / "whisper",
    ]:
        if search_dir.exists():
            for pt in sorted(search_dir.glob("*.pt")):
                whisper_models.append(str(pt))

    hf_fw_v3 = Path.home() / ".cache" / "huggingface" / "hub" / "models--Systran--faster-whisper-large-v3"
    if hf_fw_v3.exists():
        whisper_models.append(str(hf_fw_v3))

    env_py = os.environ.get("ROSHI_WHISPER_PYTHON")
    candidates: list[tuple[Path, str]] = []
    if env_py:
        candidates.append((Path(env_py), "auto"))
    # Prefer the transcription MCP's own Python executable first (e.g. faster-whisper + ctranslate2 CUDA)
    candidates.append((Path(sys.executable), "auto"))
    if os.name == "nt":
        candidates.append((Path.home() / ".cache" / "roshi-transcription-mcp" / "venv" / "Scripts" / "python.exe", "auto"))
        candidates.append((Path.home() / "Miniconda3" / "python.exe", "cpu"))
    else:
        candidates.append((Path.home() / ".cache" / "roshi-transcription-mcp" / "venv" / "bin" / "python", "auto"))

    probe_code = (
        "dev = None\n"
        "try:\n"
        "    import ctranslate2, faster_whisper\n"
        "    dev = 'cuda' if ctranslate2.get_cuda_device_count() > 0 else 'cpu'\n"
        "except Exception:\n"
        "    pass\n"
        "if dev != 'cuda':\n"
        "    try:\n"
        "        import whisper, torch\n"
        "        dev = 'cuda' if torch.cuda.is_available() else (dev or 'cpu')\n"
        "    except Exception:\n"
        "        pass\n"
        "if not dev: raise SystemExit(1)\n"
        "print(dev)\n"
    )

    seen: set[str] = set()
    cpu_fallback: tuple[str, str] | None = None
    for py, hint_dev in candidates:
        if not py.exists():
            continue
        key = str(py.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            proc = subprocess.run(
                [str(py), "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0:
                dev = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else hint_dev
                if dev == "cuda":
                    return str(py), "cuda", whisper_models
                if cpu_fallback is None:
                    cpu_fallback = (str(py), dev)
        except Exception:
            continue

    if cpu_fallback is not None:
        return cpu_fallback[0], cpu_fallback[1], whisper_models
    return None, None, whisper_models


def required_models_for_profile(profile: str = "dual", diar_model: str = "nvidia/Nemotron-3-Diarization") -> list[tuple[str, str]]:
    """Return list of (alias_or_repo, role) models needed for a given transcription profile."""
    prof = (profile or "dual").strip().lower()
    req: list[tuple[str, str]] = [(diar_model, "diarization")]
    if prof == "fast":
        req.append(("nemotron-3.5", "asr"))
    else:
        req.append(("parakeet-tdt", "asr"))
        req.append(("nemotron-3.5", "asr"))
    return req


def select_best_installed_models(
    env: RuntimeEnvironment,
    *,
    profile: str = "dual",
    precision: str = "auto",
) -> dict[str, Any]:
    """Choose the largest / highest-precision installed models that fit this machine's hardware."""
    vram_gib = (env.gpu_vram_mib or 0) / 1024.0
    has_cuda_whisper_v3 = bool(
        env.whisper_python
        and env.whisper_device == "cuda"
        and any(
            Path(m).name.lower() == "large-v3.pt" or "faster-whisper-large-v3" in str(m).lower()
            for m in env.whisper_models
        )
        and vram_gib >= 6.0
    )
    installed_asr = {m.alias.lower(): m for m in env.models if m.role == "asr" and m.installed}
    installed_diar = {m.alias.lower(): m for m in env.models if m.role == "diarization" and m.installed}

    # ASR preference order: largest & highest-accuracy installed first (when hardware supports it)
    primary_asr: str | None = None
    primary_reason = ""
    if profile != "fast" and has_cuda_whisper_v3:
        primary_asr = "whisper-large-v3"
        primary_reason = f"Largest installed ASR (1.55B native PyTorch CUDA on {env.gpu_name or 'GPU'})."
    elif "parakeet-ctc" in installed_asr:
        primary_asr = "parakeet-ctc"
        primary_reason = "Largest installed NeMoSpeech ASR (1.1B)."
    elif "parakeet-tdt" in installed_asr:
        primary_asr = "parakeet-tdt"
        primary_reason = "Installed offline Parakeet TDT v3 (0.6B)."
    elif "nemotron-3.5" in installed_asr:
        primary_asr = "nemotron-3.5"
        primary_reason = "Installed Nemotron-3.5 ASR (0.6B)."
    elif "nemotron-en" in installed_asr:
        primary_asr = "nemotron-en"
        primary_reason = "Installed Nemotron-EN ASR (0.6B)."

    secondary_asrs: list[str] = []
    for candidate in ("parakeet-ctc", "parakeet-tdt", "nemotron-3.5"):
        if candidate in installed_asr and candidate != primary_asr:
            secondary_asrs.append(candidate)

    diar_choice = (
        "nemotron-3-diarization"
        if "nemotron-3-diarization" in installed_diar
        else ("sortformer" if "sortformer" in installed_diar else "nvidia/Nemotron-3-Diarization")
    )

    rec_prec = env.recommended_precision or recommend_precision(
        gpu_name=env.gpu_name,
        gpu_vram_mib=env.gpu_vram_mib,
        bf16_supported=env.bf16_supported,
    )
    selected_prec = precision if (precision and precision != "auto") else rec_prec.get("asr_gguf", "q8_0")

    # Build hardware-tailored upgrade / install suggestions for the AI to present to the user
    suggestions: list[dict[str, Any]] = []
    if vram_gib >= 12.0:
        if "parakeet-ctc" not in installed_asr and env.nemo_speech_bin:
            suggestions.append({
                "model": "parakeet-ctc",
                "size": "1.1B (~1.18 GB)",
                "why": "Your GPU has ample VRAM for NVIDIA's larger 1.1B Parakeet CTC model alongside 0.6B models.",
                "install_via": "pull_model('parakeet-ctc') or setup_dependencies(pull_models=['parakeet-ctc'])",
            })
        if not has_cuda_whisper_v3:
            suggestions.append({
                "model": "whisper-large-v3",
                "size": "1.55B (~3.1 GB FP16 / ~6.2 GB FP32)",
                "why": "Full-precision 1.55B OpenAI Whisper large-v3 on CUDA excels on reverberant/quiet courtroom audio.",
                "install_via": "Install PyTorch CUDA + openai-whisper and set ROSHI_WHISPER_PYTHON.",
            })
        # Check if installed GGUFs are only Q8 while hardware supports BF16/F32
        diar_resolved = resolve_model_arg(diar_choice, "diarization", env, precision="auto") if env.nemo_speech_bin else ""
        if diar_resolved and _extract_gguf_quant(Path(diar_resolved).name) == "q8_0":
            suggestions.append({
                "model": "Nemotron-3-Diarization (f32)",
                "size": "~400 MB F32 GGUF",
                "why": "Currently using prebuilt Q8_0 GGUF; NVIDIA's converter default for diarization is full F32, which fits trivially in your VRAM.",
                "install_via": "Convert via NeMo-Speech.cpp convert_model.py nvidia/Nemotron-3-Diarization --outtype f32 and place in ~/models or NeMoSpeech cache (auto-detected).",
            })
    elif vram_gib < 8.0:
        suggestions.append({
            "model": "parakeet-tdt + nemotron-3-diarization (q8_0)",
            "size": "~820 MB combined",
            "why": "Compact Q8_0 GGUFs are recommended for < 8 GiB VRAM or CPU-only systems.",
            "install_via": "setup_dependencies(profile='dual')",
        })

    return {
        "hardware_tier": rec_prec.get("tier"),
        "default_primary_asr": primary_asr,
        "default_primary_reason": primary_reason,
        "default_secondary_asrs": secondary_asrs,
        "default_diarization": diar_choice,
        "recommended_precision": rec_prec,
        "effective_precision": selected_prec,
        "suggested_models_for_hardware": suggestions,
        "override_instructions": (
            "Users or agents can override at install time via setup_dependencies(pull_models=[...], profile=...) "
            "or at transcription time via transcribe_and_diarize(primary_asr=..., diar_model=..., precision='auto|f32|bf16|f16|q8_0|q6_k|q4_k')."
        ),
    }


def check_readiness(
    env: RuntimeEnvironment,
    *,
    profile: str = "dual",
    diar_model: str = "nvidia/Nemotron-3-Diarization",
    require_ffmpeg: bool = True,
    require_renderers: bool = False,
) -> dict[str, Any]:
    """Evaluate readiness and build a clear, structured alert payload for calling AI models."""
    missing: list[dict[str, Any]] = []
    manual_commands: list[str] = []

    if not env.nemo_speech_bin:
        win_cmd = f"irm {NEMO_WIN_INSTALL_URL} | iex"
        unix_cmd = f"curl -fsSL {NEMO_UNIX_INSTALL_URL} | sh"
        cmd = win_cmd if sys.platform == "win32" else unix_cmd
        missing.append({
            "kind": "runtime",
            "name": "nemo-speech",
            "reason": "NVIDIA NeMo-Speech.cpp CLI (nemo-speech) is not installed or not found.",
            "can_auto_install": True,
            "manual_command": cmd,
        })
        manual_commands.append(cmd)

    if require_ffmpeg and not env.ffmpeg_bin:
        ff_cmd = (
            "winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements"
            if sys.platform == "win32"
            else ("brew install ffmpeg" if sys.platform == "darwin" else "sudo apt-get install -y ffmpeg")
        )
        missing.append({
            "kind": "tool",
            "name": "ffmpeg",
            "reason": "FFmpeg is not installed (neither on PATH nor bundled via imageio-ffmpeg). Required for non-WAV audio/video conversion and stereo channel splitting.",
            "can_auto_install": True,
            "manual_command": ff_cmd,
        })
        manual_commands.append(ff_cmd)

    if require_renderers:
        if not env.pdf_renderer_available:
            missing.append({
                "kind": "python_package",
                "name": "reportlab",
                "reason": "ReportLab is required to render court-reporter PDF documents.",
                "can_auto_install": True,
                "manual_command": "pip install reportlab",
            })
        if not env.docx_renderer_available:
            missing.append({
                "kind": "python_package",
                "name": "python-docx",
                "reason": "python-docx is required to render court-reporter DOCX documents.",
                "can_auto_install": True,
                "manual_command": "pip install python-docx",
            })

    # Check required models (only inspectable when nemo-speech is installed, otherwise mark models pending)
    if env.nemo_speech_bin:
        for model_id, role in required_models_for_profile(profile, diar_model=diar_model):
            if not is_model_installed(model_id, role, env):
                pull_cmd = f"nemo-speech pull {model_id}"
                missing.append({
                    "kind": "model",
                    "name": model_id,
                    "role": role,
                    "reason": f"Model '{model_id}' ({role}) is not downloaded in the local NeMoSpeech cache yet.",
                    "can_auto_install": True,
                    "manual_command": pull_cmd,
                })
                manual_commands.append(pull_cmd)

    hw_recs = select_best_installed_models(env, profile=profile)
    ready = len(missing) == 0
    if ready:
        guidance = (
            f"All required runtimes, tools, and models are installed and ready. "
            f"Default selection for this hardware ({hw_recs['hardware_tier']}): "
            f"primary_asr={hw_recs['default_primary_asr']}, diarization={hw_recs['default_diarization']}, "
            f"recommended_precision={hw_recs['recommended_precision'].get('asr_gguf')}/{hw_recs['recommended_precision'].get('diarization_gguf')}. "
            "Users can override primary_asr, diar_model, or precision at any time."
        )
    else:
        missing_names = [m["name"] for m in missing]
        guidance = (
            f"Missing dependencies detected ({', '.join(missing_names)}). "
            f"Hardware tier: {hw_recs['hardware_tier']} (recommended precision: ASR={hw_recs['recommended_precision'].get('asr_gguf')}, "
            f"diarization={hw_recs['recommended_precision'].get('diarization_gguf')}, whisper={hw_recs['recommended_precision'].get('whisper')}). "
            "Alert the user with the missing components and hardware recommendations, and either call "
            f"`setup_dependencies(install_nemo_speech=True, install_ffmpeg=True, profile='{profile}')` "
            "(or pass custom `pull_models=[...]` to override), or share the manual install commands."
        )

    return {
        "status": "ready" if ready else "missing_dependencies",
        "ready": ready,
        "profile": profile,
        "missing": missing,
        "can_auto_install_all": all(m.get("can_auto_install") for m in missing),
        "hardware_model_recommendations": hw_recs,
        "recommended_tool_call": (
            None
            if ready
            else {
                "tool": "setup_dependencies",
                "arguments": {
                    "install_nemo_speech": any(m["name"] == "nemo-speech" for m in missing),
                    "install_ffmpeg": any(m["name"] == "ffmpeg" for m in missing),
                    "profile": profile,
                },
            }
        ),
        "manual_commands": manual_commands,
        "agent_guidance": guidance,
    }


def inspect_runtime(profile: str = "dual") -> RuntimeEnvironment:
    nemo_bin = find_nemo_speech_bin()
    models_dir = find_nemo_models_dir()
    ffmpeg_bin, ffprobe_bin, ffmpeg_source = find_ffmpeg_pair()

    version: str | None = None
    features: list[str] = []
    devices: list[str] = []
    gpu_name: str | None = None
    gpu_vram_mib: int | None = None

    if nemo_bin:
        try:
            proc = subprocess.run(
                [str(nemo_bin), "doctor"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            for line in proc.stdout.splitlines():
                s = line.strip()
                if s.startswith("NeMo-Speech"):
                    version = s
                elif s.startswith("Features:"):
                    features = s.split(":", 1)[1].strip().split()
                elif s.startswith("["):
                    devices.append(s)
        except Exception:
            pass

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if parts:
                    gpu_name = parts[0]
                if len(parts) > 1 and parts[1].isdigit():
                    gpu_vram_mib = int(parts[1])
        except Exception:
            pass

    models = discover_models(nemo_bin, models_dir)
    whisper_py, whisper_dev, whisper_models = _discover_whisper()

    cpu_name = platform.processor() or None
    for dline in devices:
        if "cpu" in dline.lower():
            m_cpu = re.search(r"cpu\s+(.+)$", dline, flags=re.IGNORECASE)
            if m_cpu:
                cpu_name = m_cpu.group(1).strip()
                break

    bf16_ok = bool(gpu_name and any(k in gpu_name.lower() for k in ("rtx 30", "rtx 40", "rtx 50", "a100", "h100", "l40", "b100", "b200")))
    os_plat = f"{platform.system()} {platform.release()} ({platform.machine()})"
    rec_prec = recommend_precision(
        gpu_name=gpu_name,
        gpu_vram_mib=gpu_vram_mib,
        bf16_supported=bf16_ok,
        os_platform=sys.platform,
    )

    pdf_ok = False
    try:
        import reportlab  # noqa: F401
        pdf_ok = True
    except Exception:
        pass

    docx_ok = False
    try:
        import docx  # noqa: F401
        docx_ok = True
    except Exception:
        pass

    hf_token, hf_source, _hf_alias = resolve_hf_token_details()

    env = RuntimeEnvironment(
        nemo_speech_bin=str(nemo_bin) if nemo_bin else None,
        nemo_speech_version=version,
        nemo_models_dir=str(models_dir) if models_dir else None,
        ffmpeg_bin=str(ffmpeg_bin) if ffmpeg_bin else None,
        ffmpeg_source=ffmpeg_source,
        ffprobe_bin=str(ffprobe_bin) if ffprobe_bin else None,
        whisper_python=whisper_py,
        whisper_device=whisper_dev,
        whisper_models=whisper_models,
        gpu_name=gpu_name,
        gpu_vram_mib=gpu_vram_mib,
        cpu_name=cpu_name,
        os_platform=os_plat,
        bf16_supported=bf16_ok,
        recommended_precision=rec_prec,
        devices=devices,
        features=features,
        models=models,
        pdf_renderer_available=pdf_ok,
        docx_renderer_available=docx_ok,
        hf_token_configured=bool(hf_token),
        hf_account_source=hf_source,
    )
    readiness = check_readiness(env, profile=profile, require_ffmpeg=True, require_renderers=True)
    env.ready = readiness["ready"]
    env.missing_dependencies = readiness["missing"]
    env.hardware_model_recommendations = readiness["hardware_model_recommendations"]
    env.agent_guidance = readiness["agent_guidance"]
    return env


def install_nemo_speech_runtime() -> dict[str, Any]:
    """Install NVIDIA NeMo-Speech.cpp via its official no-admin installer script."""
    t0 = time.monotonic()
    if sys.platform == "win32":
        ps = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        cmd = [
            ps,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            f"irm '{NEMO_WIN_INSTALL_URL}' | iex",
        ]
    else:
        cmd = ["sh", "-c", f"curl -fsSL '{NEMO_UNIX_INSTALL_URL}' | sh"]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    elapsed = round(time.monotonic() - t0, 2)
    found = find_nemo_speech_bin()
    return {
        "component": "nemo-speech",
        "ok": proc.returncode == 0 and found is not None,
        "exit_code": proc.returncode,
        "elapsed_seconds": elapsed,
        "installed_path": str(found) if found else None,
        "stdout": (proc.stdout or "")[-1500:],
        "stderr": (proc.stderr or "")[-1500:],
    }


def install_ffmpeg_fallback() -> dict[str, Any]:
    """Ensure FFmpeg is available — tries bundled `imageio-ffmpeg` wheel (zero admin) first, then winget/brew."""
    existing, _, src = find_ffmpeg_pair()
    if existing:
        return {"component": "ffmpeg", "ok": True, "already_installed": True, "source": src, "path": str(existing)}

    t0 = time.monotonic()
    # 1. Zero-admin bundled static ffmpeg via pip imageio-ffmpeg in current Python interpreter
    pip_proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "imageio-ffmpeg>=0.5.1"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    found, _, src = find_ffmpeg_pair()
    if found:
        return {
            "component": "ffmpeg",
            "ok": True,
            "source": src,
            "path": str(found),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }

    # 2. Fallback to system package manager if available
    pkg_cmd: list[str] | None = None
    if sys.platform == "win32" and shutil.which("winget"):
        pkg_cmd = [
            "winget",
            "install",
            "-e",
            "--id",
            "Gyan.FFmpeg",
            "--accept-package-agreements",
            "--accept-source-agreements",
        ]
    elif sys.platform == "darwin" and shutil.which("brew"):
        pkg_cmd = ["brew", "install", "ffmpeg"]

    if pkg_cmd:
        proc = subprocess.run(pkg_cmd, capture_output=True, text=True, timeout=600)
        found, _, src = find_ffmpeg_pair()
        return {
            "component": "ffmpeg",
            "ok": proc.returncode == 0 and found is not None,
            "source": src,
            "path": str(found) if found else None,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "stderr": (proc.stderr or "")[-1000:],
        }

    return {
        "component": "ffmpeg",
        "ok": False,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "stderr": (pip_proc.stderr or "Could not install imageio-ffmpeg or find system package manager.")[-1000:],
    }


def ensure_dependencies(
    *,
    profile: str = "dual",
    install_nemo_speech: bool = True,
    install_ffmpeg: bool = True,
    pull_models: list[str] | None = None,
    diar_model: str = "nvidia/Nemotron-3-Diarization",
    account: str | None = None,
) -> dict[str, Any]:
    """Check and automatically install missing runtimes, FFmpeg, and NeMoSpeech models."""
    actions: list[dict[str, Any]] = []
    env = inspect_runtime(profile=profile)

    if install_nemo_speech and not env.nemo_speech_bin:
        actions.append(install_nemo_speech_runtime())
        env = inspect_runtime(profile=profile)

    if install_ffmpeg and not env.ffmpeg_bin:
        actions.append(install_ffmpeg_fallback())
        env = inspect_runtime(profile=profile)

    # Determine which models to pull
    models_to_pull: list[tuple[str, str]] = []
    if pull_models is not None:
        for m in pull_models:
            role = "diarization" if any(k in m.lower() for k in ("diar", "sortformer")) else "asr"
            models_to_pull.append((m, role))
    else:
        models_to_pull = required_models_for_profile(profile, diar_model=diar_model)

    if env.nemo_speech_bin:
        for model_id, role in models_to_pull:
            if is_model_installed(model_id, role, env):
                actions.append({
                    "component": f"model:{model_id}",
                    "ok": True,
                    "already_installed": True,
                })
                continue
            t0 = time.monotonic()
            proc = subprocess.run(
                [env.nemo_speech_bin, "pull", model_id],
                capture_output=True,
                text=True,
                timeout=1800,
                env=build_hf_subprocess_env(account=account),
            )
            actions.append({
                "component": f"model:{model_id}",
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "elapsed_seconds": round(time.monotonic() - t0, 2),
                "stdout": (proc.stdout or "")[-800:],
                "stderr": (proc.stderr or "")[-800:],
            })
        env = inspect_runtime(profile=profile)

    readiness = check_readiness(env, profile=profile, diar_model=diar_model, require_ffmpeg=True, require_renderers=True)
    return {
        "status": readiness["status"],
        "ready": readiness["ready"],
        "actions": actions,
        "missing": readiness["missing"],
        "hardware_model_recommendations": readiness["hardware_model_recommendations"],
        "manual_commands": readiness["manual_commands"],
        "agent_guidance": readiness["agent_guidance"],
        "runtime": env.to_dict(),
    }


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_audio(audio_path: Path, ffprobe_bin: Path | None = None) -> AudioProbe:
    path = Path(audio_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio/video file not found: {path}")

    ffmpeg_bin, discovered_ffprobe, _ = find_ffmpeg_pair()
    ffprobe_bin = ffprobe_bin or discovered_ffprobe

    duration = 0.0
    sample_rate: int | None = None
    channels: int | None = None
    codec_name: str | None = None
    format_name: str | None = None
    has_video = False

    if ffprobe_bin and ffprobe_bin.exists():
        proc = subprocess.run(
            [
                str(ffprobe_bin),
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        info = json.loads(proc.stdout)
        fmt = info.get("format") or {}
        format_name = fmt.get("format_name")
        if fmt.get("duration") is not None:
            try:
                duration = float(fmt["duration"])
            except ValueError:
                pass
        for stream in info.get("streams") or []:
            ctype = stream.get("codec_type")
            if ctype == "video":
                has_video = True
            elif ctype == "audio" and codec_name is None:
                codec_name = stream.get("codec_name")
                if stream.get("sample_rate"):
                    sample_rate = int(stream["sample_rate"])
                if stream.get("channels"):
                    channels = int(stream["channels"])
                if duration == 0.0 and stream.get("duration"):
                    try:
                        duration = float(stream["duration"])
                    except ValueError:
                        pass
    elif path.suffix.lower() == ".wav":
        # Pure Python stdlib fallback for WAV files when ffprobe isn't installed
        try:
            with wave.open(str(path), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                frames = wf.getnframes()
                duration = frames / float(sample_rate) if sample_rate else 0.0
                codec_name = f"pcm_s{wf.getsampwidth() * 8}le"
                format_name = "wav"
        except Exception:
            pass
    elif ffmpeg_bin and ffmpeg_bin.exists():
        # Fallback to parsing `ffmpeg -i` stderr metadata when bundled imageio-ffmpeg is used without ffprobe
        proc = subprocess.run(
            [str(ffmpeg_bin), "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        stderr = proc.stderr or ""
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if m_dur:
            duration = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        m_aud = re.search(r"Audio:\s*([a-zA-Z0-9_]+).*?(\d+)\s*Hz,\s*(mono|stereo|\d+\s*channels)", stderr)
        if m_aud:
            codec_name = m_aud.group(1)
            sample_rate = int(m_aud.group(2))
            ch_txt = m_aud.group(3).lower()
            channels = 1 if "mono" in ch_txt else (2 if "stereo" in ch_txt else None)
        has_video = "Video:" in stderr
        format_name = path.suffix.lstrip(".").lower()

    return AudioProbe(
        path=str(path),
        sha256=compute_sha256(path),
        size_bytes=path.stat().st_size,
        duration_seconds=round(duration, 3),
        sample_rate=sample_rate,
        channels=channels,
        codec_name=codec_name,
        format_name=format_name,
        has_video=has_video,
    )


def prepare_wav_inputs(
    source_path: Path,
    work_dir: Path,
    *,
    split_stereo_channels: bool = False,
    normalize_audio: bool = False,
    ffmpeg_bin: Path | None = None,
) -> dict[str, Path]:
    """Convert any audio/video input to 16 kHz PCM16 WAV for NeMo-Speech.cpp."""
    src = Path(source_path).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if not ffmpeg_bin:
        ffmpeg_bin, _, _ = find_ffmpeg_pair()
    if not ffmpeg_bin or not ffmpeg_bin.exists():
        if src.suffix.lower() == ".wav" and not split_stereo_channels and not normalize_audio:
            return {"mix": src}
        env = inspect_runtime()
        readiness = check_readiness(env, require_ffmpeg=True)
        raise MissingDependenciesError(readiness)

    outputs: dict[str, Path] = {}
    mix_wav = work_dir / "input_mix_16k.wav"
    af_args = ["-af", "dynaudnorm=f=500:g=31:p=0.95:m=10"] if normalize_audio else []
    subprocess.run(
        [
            str(ffmpeg_bin),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vn",
            *af_args,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(mix_wav),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    outputs["mix"] = mix_wav

    if split_stereo_channels:
        probe = probe_audio(src)
        if (probe.channels or 1) >= 2:
            for side, pan in (("left", "mono|c0=FL"), ("right", "mono|c0=FR")):
                ch_wav = work_dir / f"input_{side}_normalized_16k.wav"
                subprocess.run(
                    [
                        str(ffmpeg_bin),
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(src),
                        "-vn",
                        "-af",
                        f"pan={pan},dynaudnorm=f=500:g=31:p=0.95:m=10",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(ch_wav),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                outputs[side] = ch_wav

    return outputs
