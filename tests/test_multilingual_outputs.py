"""Tests for multilingual transcript translation & bilingual Unicode document outputs."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from diarization_mcp.cli import main as cli_main
from diarization_mcp.court_formatter import _resolve_pdf_fonts
from diarization_mcp.jobs import JobManager
from diarization_mcp.translator import SUPPORTED_TRANSLATION_LANGUAGES, normalize_language_code


def _seed_job(root: Path, job_id: str = "20261225_bilingual_test") -> Path:
    jdir = root / job_id
    jdir.mkdir(parents=True)
    turns = [
        {
            "turn_id": "T0001",
            "start": 0.5,
            "end": 4.2,
            "cluster_id": "D1",
            "text": "Good morning, Your Honor. Ready for the custody hearing.",
            "raw_text": "Good morning, Your Honor. Ready for the custody hearing.",
            "word_count": 9,
        },
        {
            "turn_id": "T0002",
            "start": 4.5,
            "end": 8.8,
            "cluster_id": "D2",
            "text": "Thank you. Please state your name for the record.",
            "raw_text": "Thank you. Please state your name for the record.",
            "word_count": 9,
        },
    ]
    smap = {
        "D1": {"cluster_id": "D1", "court_label": "MR. MILLER", "name": "Brandon Miller", "confidence": "high"},
        "D2": {"cluster_id": "D2", "court_label": "THE COURT", "name": "Heidi Whilden", "confidence": "high"},
    }
    jmeta = {
        "job_id": job_id,
        "profile": "dual",
        "primary_pass": "parakeet_tdt_mix",
        "probe": {"path": "C:/test/hearing.wav", "sha256": "abc", "duration_seconds": 9.0, "sample_rate": 16000, "channels": 1},
        "passes": [],
        "metadata": {"court_name": "SUPERIOR COURT OF CALIFORNIA", "case_number": "26FL0001"},
    }
    (jdir / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
    (jdir / "speaker_map.json").write_text(json.dumps(smap), encoding="utf-8")
    (jdir / "job.json").write_text(json.dumps(jmeta), encoding="utf-8")
    return jdir


class TestMultilingualOutputs(unittest.TestCase):
    def test_language_normalization_and_unicode_pdf_fonts(self) -> None:
        self.assertEqual(normalize_language_code("es-MX"), ("es", "Spanish", False))
        self.assertEqual(normalize_language_code("Arabic"), ("ar", "Arabic", True))
        self.assertEqual(normalize_language_code("fil"), ("tl", "Tagalog", False))
        self.assertGreaterEqual(len(SUPPORTED_TRANSLATION_LANGUAGES), 12)
        fonts = _resolve_pdf_fonts()
        self.assertTrue(fonts["mono"])
        self.assertTrue(fonts["sans"])

    def test_fail_closed_when_no_local_llm_and_no_supplied_translations(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "jobs"
            _seed_job(root)
            jm = JobManager(root_dir=root)
            with patch("diarization_mcp.translator.discover_running_local_llm", return_value=None):
                res = jm.translate_job("20261225_bilingual_test", "es")
            self.assertEqual(res["status"], "model_unavailable")
            self.assertIn("roshi.models.local", res["error"])
            self.assertFalse((root / "20261225_bilingual_test" / "translations" / "es.json").exists())

    def test_bilingual_and_translated_only_rendering_preserves_turns_and_fail_closed_banner(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "jobs"
            jdir = _seed_job(root)
            before_turns = (jdir / "turns.json").read_text(encoding="utf-8")
            jm = JobManager(root_dir=root)

            res = jm.translate_job(
                "20261225_bilingual_test",
                "Spanish",
                bilingual_mode="bilingual",
                translations={
                    "T0001": "Buenos días, Su Señoría. Listo para la audiencia de custodia.",
                    "T0002": "Gracias. Por favor diga su nombre para el acta.",
                },
                review_status="translator_reviewed_official",
                reviewer_name=None,
                formats=["pdf", "docx", "txt", "md", "timestamped_md", "srt", "vtt"],
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["warnings"], [])
            self.assertEqual((jdir / "turns.json").read_text(encoding="utf-8"), before_turns)
            self.assertEqual(res["attribution"]["effective_review_status"], "draft_unofficial")
            self.assertEqual(res["attribution"]["effective_status_banner"], "UNOFFICIAL TRANSLATION DRAFT")

            txt_content = Path(res["files"]["txt"]).read_text(encoding="utf-8")
            md_content = Path(res["files"]["timestamped_md"]).read_text(encoding="utf-8")
            srt_content = Path(res["files"]["srt"]).read_text(encoding="utf-8")
            vtt_content = Path(res["files"]["vtt"]).read_text(encoding="utf-8")
            self.assertIn("[ES]", txt_content)
            self.assertIn("Buenos días, Su Señoría", txt_content)
            self.assertIn("custodia.", txt_content)
            self.assertIn("Good morning, Your Honor", txt_content)
            self.assertIn("**[ES]**", md_content)
            self.assertIn("[ES] Gracias.", srt_content)
            self.assertIn("[ES] Buenos días", vtt_content)
            self.assertTrue(Path(res["files"]["pdf"]).is_file())
            self.assertTrue(Path(res["files"]["docx"]).is_file())

            # Translated-only re-render with named human translator reviewer unlocks reviewed status
            tr_file = Path(tmp) / "tr_fr.json"
            tr_file.write_text(
                json.dumps(
                    {
                        "T0001": "Bonjour, Votre Honneur. Prêt pour l'audience.",
                        "T0002": "Merci. Veuillez indiquer votre nom pour le procès-verbal.",
                    }
                ),
                encoding="utf-8",
            )
            rc = cli_main(
                [
                    "translate",
                    str(jdir),
                    "--to",
                    "fr",
                    "--bilingual-mode",
                    "translated_only",
                    "--translations-file",
                    str(tr_file),
                    "--reviewer-name",
                    "Claire Moreau",
                    "--review-status",
                    "translator_reviewed_official",
                    "--formats",
                    "txt",
                    "md",
                ]
            )
            self.assertEqual(rc, 0)
            fr_txt = (jdir / "output" / "hearing_fr_COURT.txt").read_text(encoding="utf-8")
            self.assertIn("Claire Moreau", fr_txt)
            self.assertIn("Bonjour, Votre Honneur", fr_txt)
            self.assertNotIn("Ready for the custody hearing", fr_txt)

    def test_mocked_local_llm_translation_flow(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "jobs"
            jdir = _seed_job(root)
            jm = JobManager(root_dir=root)
            fake_llm = {"endpoint": "http://127.0.0.1:8080", "model": "qwen3.8", "display_name": "Qwen 3.8"}
            fake_resp = {
                "T0001": "Guten Morgen, Euer Ehren. Bereit für die Sorgerechtsverhandlung.",
                "T0002": "Danke. Bitte nennen Sie Ihren Namen für das Protokoll.",
            }
            with (
                patch("diarization_mcp.translator.discover_running_local_llm", return_value=fake_llm),
                patch("diarization_mcp.translator._call_local_llm_translate_batch", return_value=fake_resp),
            ):
                res = jm.translate_job(str(jdir), "de", formats=["txt", "pdf"])
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["provider"], "local_llm")
            self.assertEqual(res["model"], "Qwen 3.8")
            self.assertEqual(res["translated_count"], 2)
            self.assertTrue(Path(res["files"]["pdf"]).is_file())
            self.assertIn("Sorgerechtsverhandlung", Path(res["files"]["txt"]).read_text(encoding="utf-8"))
