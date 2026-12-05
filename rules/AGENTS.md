# Roshi's Transcription MCP Rules

- Never label an automated diarization/ASR transcript as an official or certified CSR court reporter transcript, and never fabricate a CSR license number, court seal, or certification signature. Always preserve the honest uncertified status banner and source/method provenance page.
- Never conflate standalone diarization cluster IDs (`D1`, `D2`, ...) with integrated ASR speaker IDs or claim biometric speaker verification. Always disclose whether a speaker name/title came from spoken self-introduction, direct-address pairing, role heuristics, a supplied roster, or manual user confirmation.
- When `mixed_cluster_warning` is true for any speaker cluster, flag the conflicting turns to the user and use `turn_overrides` rather than blindly attributing conflicting turns to a single person.
- Keep raw model outputs under `<job_dir>/raw/` untouched for full auditability, and store transcription jobs outside source repositories by default (`~/RoshiTranscripts/`).
- If any diarization MCP tool returns `status: "missing_dependencies"`, do not silently fail or fabricate transcript output — alert the user clearly with the missing components and offer to run `setup_dependencies(...)` (or provide the returned manual install commands).
- Never display, log, commit, or write raw `HF_TOKEN` values into chat replies, artifacts, or repository files; keep multi-account credentials outside source repositories in `~/.roshi-transcription-mcp/accounts.json` and expose only masked previews and `hf_token_configured` booleans.
