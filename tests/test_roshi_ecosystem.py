"""Unit tests for canonical Roshi ecosystem URLs, proxy bypass, CA loading, and loopback fallback."""

from __future__ import annotations

import importlib
import io
import json
import os
import ssl
import tempfile
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

from diarization_mcp import roshi_ecosystem


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestRoshiEcosystem(unittest.TestCase):
    def test_default_urls_are_canonical_https_local(self) -> None:
        env_keys = (
            "ROSHI_SERVER_MANAGER_URL",
            "ROSHI_MODEL_MANAGER_URL",
            "ROSHI_SPEECH_DAEMON_URL",
            "ROSHI_AGENT_BOARD_URL",
        )
        cleaned = {k: v for k, v in os.environ.items() if k not in env_keys}
        with patch.dict(os.environ, cleaned, clear=True):
            reloaded = importlib.reload(roshi_ecosystem)
            self.assertEqual(reloaded.SERVER_MANAGER_URL, "https://roshi.servers.local")
            self.assertEqual(reloaded.MODEL_MANAGER_URL, "https://roshi.models.local")
            self.assertEqual(reloaded.SPEECH_DAEMON_URL, "https://roshi.speech.local")
            self.assertEqual(reloaded.AGENT_BOARD_URL, "https://roshi.board.local")

    def test_opener_bypasses_proxies_and_loads_local_ca(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ca_file = Path(tmp) / ".roshi-server-manager-mcp" / "certs" / "roshi-local-ca.crt"
            ca_file.parent.mkdir(parents=True, exist_ok=True)
            ca_file.write_text("dummy-cert", encoding="utf-8")

            fake_ctx = MagicMock(spec=ssl.SSLContext)
            with (
                patch.dict(
                    os.environ,
                    {"HTTP_PROXY": "http://proxy.invalid:3128", "HTTPS_PROXY": "http://proxy.invalid:3128"},
                ),
                patch.object(Path, "home", return_value=Path(tmp)),
                patch.object(ssl, "create_default_context", return_value=fake_ctx),
            ):
                roshi_ecosystem._OPENER_CACHE = None
                opener = roshi_ecosystem._get_local_opener()

            fake_ctx.load_verify_locations.assert_called_once_with(cafile=str(ca_file))
            proxy_handlers = [h for h in opener.handlers if isinstance(h, urllib.request.ProxyHandler)]
            self.assertTrue(all(not h.proxies for h in proxy_handlers))
            https_handlers = [h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler)]
            self.assertEqual(len(https_handlers), 1)
            self.assertIs(https_handlers[0]._context, fake_ctx)

    def test_http_json_prefers_https_without_fallback_on_success(self) -> None:
        seen_urls: list[str] = []

        class _FakeOpener:
            def open(self, req: urllib.request.Request, timeout: float = 0.6) -> _FakeResponse:
                seen_urls.append(req.full_url)
                return _FakeResponse({"status": "ok"})

        with patch.object(roshi_ecosystem, "_get_local_opener", return_value=_FakeOpener()):
            res = roshi_ecosystem._http_json("GET", "https://roshi.servers.local/api/v1/health")

        self.assertEqual(res, {"status": "ok"})
        self.assertEqual(seen_urls, ["https://roshi.servers.local/api/v1/health"])

    def test_http_json_falls_back_silently_to_loopback_on_https_transport_error(self) -> None:
        seen_urls: list[str] = []

        class _FakeOpener:
            def open(self, req: urllib.request.Request, timeout: float = 0.6) -> _FakeResponse:
                seen_urls.append(req.full_url)
                if req.full_url.startswith("https://"):
                    raise urllib.error.URLError("TLS proxy not configured")
                return _FakeResponse({"status": "ok"})

        with patch.object(roshi_ecosystem, "_get_local_opener", return_value=_FakeOpener()):
            res = roshi_ecosystem._http_json("GET", "https://roshi.servers.local/api/v1/health")

        self.assertEqual(res, {"status": "ok"})
        self.assertEqual(len(seen_urls), 2)
        self.assertEqual(seen_urls[0], "https://roshi.servers.local/api/v1/health")
        fb = urllib.parse.urlparse(seen_urls[1])
        self.assertEqual(fb.scheme, "http")
        self.assertEqual(fb.hostname, "127.0.0.1")
        self.assertEqual(fb.port, 8790)
        self.assertEqual(fb.path, "/api/v1/health")

    def test_http_json_does_not_fallback_on_http_error(self) -> None:
        seen_urls: list[str] = []

        class _FakeOpener:
            def open(self, req: urllib.request.Request, timeout: float = 0.6) -> _FakeResponse:
                seen_urls.append(req.full_url)
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")
                )

        with patch.object(roshi_ecosystem, "_get_local_opener", return_value=_FakeOpener()):
            res = roshi_ecosystem._http_json("GET", "https://roshi.board.local/api/health")

        self.assertIsNone(res)
        self.assertEqual(seen_urls, ["https://roshi.board.local/api/health"])

    def test_standalone_sku_decoupled_doctor_and_commercial_license(self) -> None:
        from diarization_mcp import LICENSE_SPDX, OPTIONAL_BUNDLE_SKU_ID, SKU_ID
        from diarization_mcp.server import diarization_doctor

        self.assertEqual(SKU_ID, "standalone-roshi-transcription-mcp")
        self.assertEqual(OPTIONAL_BUNDLE_SKU_ID, "bundle-csr-ftr-transcription")
        self.assertEqual(LICENSE_SPDX, "MIT")
        doc = diarization_doctor()
        self.assertEqual(doc["sku"], "standalone-roshi-transcription-mcp")
        self.assertEqual(doc["optional_bundle_sku"], "bundle-csr-ftr-transcription")
        self.assertTrue(doc["standalone_mode"])
        self.assertFalse(doc["requires_ftr_mcp"])
        repo = Path(__file__).resolve().parent.parent
        comm = (repo / "COMMERCIAL-LICENSE.md").read_text(encoding="utf-8")
        self.assertIn("standalone-roshi-transcription-mcp", comm)
        self.assertIn("bundle-csr-ftr-transcription", comm)


if __name__ == "__main__":
    unittest.main()
