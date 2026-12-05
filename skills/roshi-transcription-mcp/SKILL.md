---
name: roshi-transcription-mcp
description: Local GPU NVIDIA Nemotron-3-Diarization and multi-pass transcription (Nemotron-3.5 ASR, Parakeet TDT v3, optional Whisper) that identifies speakers by name, title, or both and generates court-reporter formatted transcript documents (PDF, DOCX, line-numbered Markdown/TXT, timestamped review Markdown, SRT/VTT). Use when the user asks to diarize audio/video, transcribe a hearing/call/meeting, identify speakers, or produce a court-reporter style transcript.
---

# Roshi's Transcription MCP

Connects Antigravity (and any MCP client such as Codex or Claude Desktop) to your local GPU **NeMo-Speech.cpp** runtime (**NVIDIA Nemotron-3-Diarization**, **Nemotron-3.5 ASR**, **Parakeet TDT v3**, and optional **OpenAI Whisper**), with multi-signal speaker name/title identification and authentic California court-reporter transcript generation.

## 1. Preflight, Missing-Dependency Alerts & Auto-Setup

- Call `diarization_doctor(profile="dual")` to inspect GPU readiness, `nemo-speech`, FFmpeg, and cached models (`ready`, `missing_dependencies`, `agent_guidance`).
- **Missing dependencies**:
  - `bootstrap_mcp.py` automatically installs Python packages (`mcp`, `reportlab`, `python-docx`, and bundled `imageio-ffmpeg` fallback so FFmpeg works without admin rights).
  - `transcribe_and_diarize` and `diarize_audio` automatically pull missing indexed NeMoSpeech models when `auto_pull_models=True` (default).
  - If `nemo-speech` (or FFmpeg / a model pull) is missing or fails, the tool returns a structured `status="missing_dependencies"` payload listing every missing item, exact `manual_commands`, and a `recommended_tool_call` (`setup_dependencies`).
  - When you see `status="missing_dependencies"`, **alert the user** and either call `setup_dependencies(profile=..., install_nemo_speech=True, install_ffmpeg=True)` to install everything automatically or share the manual install commands.
- You can also pull any individual model anytime with `pull_model("parakeet-tdt")` or `pull_model("sortformer")` (optionally passing `account="work"` or a label for gated Hugging Face models).

## 1b. Hugging Face Multi-Account Credentials (Gated Models & `auth.json`)

- **Antigravity `auth.json`**: The plugin declares an optional `huggingface` API-key provider delivering `HF_TOKEN` into the environment.
- **MCP tools**:
  - Call `list_accounts()` to inspect stored Hugging Face accounts (aliases, usernames, labels, masked previews like `hf_...abcd`) and active credential resolution (`hf_token_configured`, `active_source`).
  - Call `manage_accounts(action="add|default|label|unlabel|remove|list", ...)` to manage named accounts in `~/.roshi-transcription-mcp/accounts.json` (`0600` on POSIX, never returning raw tokens).
- **Resolution order**: `account` param / `ROSHI_ACCOUNT` / `AGY_ACCOUNT` (matching alias, username, or label) → active env (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_TOKEN`) → default local stored account → sibling `~/.roshi-model-manager-mcp/accounts.json` default HF account → safe `~/.env` fallback.
- **CLI**: `roshi-transcription-cli accounts list|add|default|label|unlabel|remove` (with hidden `getpass` entry, `--token-env`, or `--token-stdin`).
- **Safety**: Never display, log, or echo raw `HF_TOKEN` values; `diarization_doctor()` surfaces only boolean `hf_token_configured`.

## 2. Transcribe, Diarize & Identify Speakers (End-to-End)

- Call `transcribe_and_diarize(audio_path=..., profile=..., roster=..., roster_file=..., label_style=..., metadata=...)`.
- **Profiles**:
  - `fast`: Standalone Nemotron-3-Diarization + single GPU ASR pass (fastest).
  - `dual` *(default)*: Standalone Nemotron-3-Diarization + **Parakeet TDT v3** + **Nemotron-3.5 ASR** cross-check on GPU. Flags material disagreements between models for review.
  - `court`: Full FTR-style multi-pass — runs original mix plus normalized LEFT/RIGHT stereo channels (`dynaudnorm`) across Nemotron-3.5 + Parakeet TDT v3 (plus optional `include_whisper=True`), preserving all raw outputs untouched under `<job_dir>/raw/`.
- **Supplying Context for Better Names & Accuracy**:
  - Pass `roster` (e.g., `["Judge Stephen A. Sillman", "Brandon Miller (Respondent)", "Claire Borges (DCSS)"]`) or `roster_file` (path to a minute order / appearances document). Names from the roster are ALSO passed as `--speech-context` boost phrases to NeMo-Speech so proper nouns are recognized accurately.
  - Choose `label_style`:
    - `court_standard` *(default)*: Classic California court reporter style (`THE COURT:`, `THE CLERK:`, `THE REPORTER:`, `MR. MILLER:`, `MS. BORGES:`, `DR. SMITH:`, `SPEAKER 1:`), with full Name + Title on the Appearances & Speaker Key pages.
    - `title_and_name`: Includes BOTH title/role and name inline (`THE COURT (JUDGE SILLMAN):`, `MS. BORGES (DCSS):`, `MR. MILLER (RESPONDENT):`).
    - `name_only` / `title_only`: Name-only or role/title-only inline headings.

## 3. Clip Unsure Speakers, Correct Speakers & Fix Misheard Words

- Always inspect the returned `speakers` map after `transcribe_and_diarize` (or via `get_job(job_id)`):
  - Check `confidence`, `evidence`, `sample_quotes`, and any `mixed_cluster_warning` (e.g., when a single diarization cluster includes both presiding judge remarks and a `"Your Honor"` reply).
  - **Listen to unsure speakers or any section**:
    - Call `extract_audio_clip(job_id, unsure_only=True)` (or pass `cluster_id="D4"` / `turn_id="T0007"`) to cut short playable `.mp3`/`.wav` clips for unsure speakers.
    - Call `listen_to_section(job_id, start_time="01:10", end_time="01:35", open_player=True)` (or `start_turn_id`/`end_turn_id` or `query="child support"`) to cut and immediately play any section of the original recording in the system audio player alongside its transcript text and model alternatives.
  - **Correct speakers**: Call `update_speakers(job_id, speaker_updates=..., merge_clusters={"D3": "D2"}, turn_overrides={"T0007": "THE COURT"}, time_range_overrides=[...], auto_render=True)` to rename speakers, merge split clusters, or fix individual turns/time ranges — automatically re-rendering the court PDF/DOCX/MD/TXT.
  - **Correct misheard words or misspelled names**:
    - Use `search_transcript(job_id, uncertain_only=True)` to inspect turns where secondary ASR models disagreed.
    - Use `replace_transcript_terms(job_id, replacements=[{"find": "Ms. Barry", "replace": "Ms. Mayberry"}], auto_render=True)` to fix recurring misspellings or misheard phrases across the entire transcript (supports `dry_run=True`, `whole_word`, `regex`).
    - Use `apply_corrections(job_id, corrections=[...], auto_render=True)` for targeted turn-by-turn edits while preserving `raw_text` and full correction history.

## 4. Render Court-Reporter Transcript Documents

- Call `render_court_transcript(job_id, formats=["pdf", "docx", "md", "txt", "timestamped_md", "srt"], show_status_badge=..., metadata=...)` anytime after speaker updates or wording corrections — re-renders instantly without re-running ASR!
- **Court-Reporter Layout Features**:
  - Page 1: Caption / Title & Appearances cover page (California Superior Court caption box when `court_name`/`petitioner`/`respondent`/`case_number` are given, or Cypress Court Reporting audio transcription cover for general recordings) with an optional cover badge (`show_status_badge=True` by default reading `AUTOMATED TRANSCRIPT`; pass `show_status_badge=False` to omit it).
  - Page 2: Index & Speaker Identification Key (mapping every inline label to Name, Title/Role, Diarization Cluster IDs, and Confidence).
  - Page 3+: 28 lines/page (court proceedings default) or 25 lines/page (audio/deposition default) in 12pt Courier monospace inside a bordered frame with left-gutter line numbers, 10-space indented speaker turns (`THE COURT:`, `MR. MILLER:`), flush-left continuation lines, and optional inline timestamps.
  - Word Index (Concordance): 2-column alphabetical `page:line` index matching the exact PDF/DOCX/TXT/MD pagination.
  - Source, Method & Attribution Record: SHA-256 hash, duration, passes executed, mixed-cluster disclosures, and honest non-certification notice.

## 5. Local-Only / Intranet (LAN) Hosting & Sanctuary Status Dashboard

- **Default**: Runs over `stdio` in strict `local_only` mode.
- **MCP tool**: `manage_hosting(action="status"|"enable_intranet"|"disable_intranet"|"start"|"stop"|"rotate_token", require_auth=True)` controls the built-in Sanctuary Status & Hosting Dashboard (`https://roshi.transcription.local/`) and syncs exposure with `roshi-server-manager-mcp` (`https://roshi.servers.local/`).
- **CLI**: `roshi-transcription-cli hosting status|start|stop|enable-intranet|disable-intranet|rotate-token|serve [--mcp-http --intranet]`.
- **Security**: Bearer auth (`rsh_...`, stored in `~/.roshi-transcription-mcp/hosting.json`) is enforced on all non-loopback requests in `intranet` mode; only masked previews (`rsh_...abcd`) are returned by status/tool outputs, and token reveal is strictly loopback-only.

<!-- ROSHI-ECOSYSTEM-INTEGRATION -->
<!-- ROSHI-AGENT-BOARD-HERMES-V2 -->
## Roshi / TWiN Ecosystem & Hostname (`https://roshi.transcription.local`)

- Canonical local URL: `https://roshi.transcription.local` (prefers `roshi-server-manager-mcp` at `https://roshi.servers.local` when installed; degrades cleanly standalone if declined).
- Inter-agent / inter-project / cross-machine communication: prefers `roshi-agent-board-mcp` (`https://roshi.board.local`, plus Git-backed sync boards).
- **Local AI Models (`roshi-model-manager-mcp`):** Prefers `https://roshi.models.local` for shared GPU VRAM leases and local model reuse when installed; runs standalone if declined.
- First-class support across **Hermes**, **OpenClaw**, **goose**, **Cline**, **Continue**, **VS Code / GitHub Copilot**, **Antigravity**, **Codex**, and **Claude Code**.
- Preferred sibling Roshi MCPs: `roshi-server-manager-mcp`, `roshi-model-manager-mcp`, `roshi-speech-mcp`, `roshi-recorder-mcp`.
