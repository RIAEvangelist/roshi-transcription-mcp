"""Roshi's Transcription MCP — Local GPU Nemotron Diarization, Multi-Pass ASR, Attribution & Transcripts."""

__version__ = "0.3.2"

SERVICE_ID = "roshi-transcription-mcp"
SERVICE_NAME = "Roshi's Transcription MCP"
SKU_ID = "standalone-roshi-transcription-mcp"
OPTIONAL_BUNDLE_SKU_ID = "bundle-csr-ftr-transcription"
LICENSE_SPDX = "MIT"
SUPPORTED_SOURCE_KINDS = (
    "universal_audio",
    "google_recorder",
    "ftr_export",
    "document_transcript",
)
