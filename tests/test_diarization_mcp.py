"""Comprehensive unit & integration tests for Roshi's Diarization MCP."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from diarization_mcp.court_formatter import (
    TranscriptMetadata,
    paginate_court_transcript,
    render_all_formats,
)
from diarization_mcp.engine import (
    DiarizationSegment,
    WordToken,
    align_words_to_diarization,
    build_turns,
    filter_decoder_loops,
)
from diarization_mcp.jobs import JobManager
from diarization_mcp.speaker_id import (
    extract_speech_context_phrases,
    format_court_label,
    identify_speakers,
    parse_roster_hints,
)


class TestAlignmentAndLoops(unittest.TestCase):
    def test_align_words_and_keep_standalone_clusters_separate(self) -> None:
        diar = [
            DiarizationSegment(start=0.0, end=2.0, cluster_id="D1", raw_speaker=1),
            DiarizationSegment(start=2.1, end=4.0, cluster_id="D2", raw_speaker=2),
        ]
        asr = {
            "words": [
                {"word": "Good", "start": 0.1, "end": 0.4, "speaker": 5},
                {"word": "morning.", "start": 0.5, "end": 0.9, "speaker": 5},
                {"word": "Hello.", "start": 2.2, "end": 2.8, "speaker": 5},
            ]
        }
        tokens = align_words_to_diarization(asr, diar)
        self.assertEqual([t.cluster_id for t in tokens], ["D1", "D1", "D2"])
        self.assertEqual([t.integrated_speaker for t in tokens], [5, 5, 5])

    def test_decoder_loop_suppression(self) -> None:
        words = [
            WordToken("Court", 1.0, 1.3, cluster_id="D1"),
            WordToken("recess.", 1.4, 1.8, cluster_id="D1"),
            WordToken("Thank", 2.0, 2.1, cluster_id="D2"),
            WordToken("you.", 2.1, 2.2, cluster_id="D2"),
            WordToken("Thank", 2.2, 2.3, cluster_id="D2"),
            WordToken("you.", 2.3, 2.4, cluster_id="D2"),
            WordToken("Thank", 2.4, 2.5, cluster_id="D2"),
            WordToken("you.", 2.5, 2.6, cluster_id="D2"),
            WordToken("Thank", 2.6, 2.7, cluster_id="D2"),
            WordToken("you.", 2.7, 2.8, cluster_id="D2"),
        ]
        cleaned, notes = filter_decoder_loops(words)
        self.assertEqual([w.word for w in cleaned], ["Court", "recess.", "Thank", "you."])
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["repeat_count"], 4)

    def test_secondary_pass_disagreement_flagged(self) -> None:
        tokens = [
            WordToken("There's", 10.0, 10.3, cluster_id="D2"),
            WordToken("about", 10.3, 10.6, cluster_id="D2"),
            WordToken("four", 10.6, 10.9, cluster_id="D2"),
            WordToken("minutes", 10.9, 11.3, cluster_id="D2"),
            WordToken("arrears.", 11.3, 11.8, cluster_id="D2"),
        ]
        sec = {
            "nemotron_3_5_mix": {
                "words": [
                    {"word": "There's", "start": 10.0, "end": 10.3},
                    {"word": "about", "start": 10.3, "end": 10.6},
                    {"word": "a", "start": 10.6, "end": 10.7},
                    {"word": "performance", "start": 10.7, "end": 11.2},
                    {"word": "here.", "start": 11.3, "end": 11.8},
                ]
            }
        }
        turns = build_turns(tokens, secondary_passes=sec, disagreement_threshold=0.80)
        self.assertEqual(len(turns), 1)
        self.assertTrue(turns[0].uncertain)
        self.assertEqual(len(turns[0].alternatives), 1)


class TestSpeakerIdentification(unittest.TestCase):
    def test_court_hearing_speaker_name_and_title_identification(self) -> None:
        turns = [
            {
                "turn_id": "T0001",
                "start": 1.0,
                "end": 5.0,
                "cluster_id": "D1",
                "text": "Please raise your right hand. Do you solemnly swear that the testimony you shall give in this matter shall be the truth, the whole truth, and nothing but the truth?",
                "word_count": 29,
            },
            {
                "turn_id": "T0002",
                "start": 8.0,
                "end": 16.0,
                "cluster_id": "D2",
                "text": "Thank you. Please be seated. I am a retired Superior Court judge assigned to Department 21. Ms. Borges, any objection to sitting as a temporary judge?",
                "word_count": 26,
            },
            {
                "turn_id": "T0003",
                "start": 16.5,
                "end": 17.2,
                "cluster_id": "D3",
                "text": "No, Your Honor.",
                "word_count": 3,
            },
            {
                "turn_id": "T0004",
                "start": 18.0,
                "end": 20.5,
                "cluster_id": "D2",
                "text": "Mr. Miller, if you'd like to make your appearance.",
                "word_count": 9,
            },
            {
                "turn_id": "T0005",
                "start": 21.0,
                "end": 26.0,
                "cluster_id": "D4",
                "text": "Good morning, Your Honor. My name is Brandon Miller, I am representing myself in pro per today.",
                "word_count": 17,
            },
        ]
        roster = [
            "Judge Stephen A. Sillman (Department 21)",
            "Claire Borges (DCSS)",
            "Brandon Charles Miller (Respondent)",
        ]
        identities = identify_speakers(turns, roster=roster, label_style="court_standard")
        self.assertEqual(identities["D1"]["court_label"], "THE CLERK")
        self.assertEqual(identities["D2"]["court_label"], "THE COURT")
        self.assertEqual(identities["D2"]["name"], "Stephen A. Sillman")
        self.assertEqual(identities["D3"]["court_label"], "MS. BORGES")
        self.assertEqual(identities["D3"]["name"], "Claire Borges")
        self.assertEqual(identities["D4"]["court_label"], "MR. MILLER")
        self.assertEqual(identities["D4"]["name"], "Brandon Charles Miller")

        # Also check title_and_name style
        both_style = identify_speakers(turns, roster=roster, label_style="title_and_name")
        self.assertEqual(both_style["D2"]["court_label"], "THE COURT (JUDGE SILLMAN)")
        self.assertIn("BORGES", both_style["D3"]["court_label"])
        self.assertIn("DCSS", both_style["D3"]["court_label"])

    def test_mixed_cluster_warning_detected(self) -> None:
        turns = [
            {
                "turn_id": "T0001",
                "start": 1.0,
                "end": 10.0,
                "cluster_id": "D4",
                "text": "I am a retired Superior Court judge. The matter before me is 26CV001234. Court is in recess.",
                "word_count": 17,
            },
            {
                "turn_id": "T0002",
                "start": 11.0,
                "end": 12.0,
                "cluster_id": "D4",
                "text": "Thank you, Your Honor.",
                "word_count": 4,
            },
        ]
        identities = identify_speakers(turns)
        self.assertTrue(identities["D4"]["mixed_cluster_warning"])
        self.assertIn("T0002", identities["D4"]["conflicting_turn_ids"])

    def test_phone_call_self_intro_and_greeting(self) -> None:
        turns = [
            {
                "turn_id": "T0001",
                "start": 0.5,
                "end": 3.0,
                "cluster_id": "D1",
                "text": "Hello, Teruko. This is George Davis calling.",
                "word_count": 7,
            },
            {
                "turn_id": "T0002",
                "start": 3.5,
                "end": 4.2,
                "cluster_id": "D2",
                "text": "Hi.",
                "word_count": 1,
            },
        ]
        identities = identify_speakers(turns)
        self.assertEqual(identities["D1"]["name"], "George Davis")
        self.assertEqual(identities["D2"]["name"], "Teruko")

    def test_roster_parsing_and_speech_context(self) -> None:
        entries = parse_roster_hints(
            roster_text="HON. HEIDI K. WHILDEN, JUDGE\nFor the Petitioner: Eric Riviera-Jurado\n"
        )
        phrases = extract_speech_context_phrases(entries)
        self.assertTrue(any("Whilden" in p for p in phrases))
        self.assertTrue(any("Riviera-Jurado" in p for p in phrases))

    def test_format_court_label_modes(self) -> None:
        self.assertEqual(
            format_court_label(cluster_id="D1", name="Stephen Sillman", title="Judge", role="THE COURT", label_style="title_and_name"),
            "THE COURT (JUDGE SILLMAN)",
        )
        self.assertEqual(
            format_court_label(cluster_id="D2", name="Brandon Miller", role="Respondent", honorific="MR.", label_style="name_only"),
            "BRANDON MILLER",
        )
        self.assertEqual(
            format_court_label(cluster_id="D2", name="Brandon Miller", role="Respondent", honorific="MR.", label_style="title_only"),
            "RESPONDENT",
        )


class TestCourtFormatterAndJobs(unittest.TestCase):
    def test_render_court_pdf_docx_md_txt_srt_and_word_index(self) -> None:
        turns = [
            {
                "turn_id": "T0001",
                "start": 0.5,
                "end": 4.5,
                "cluster_id": "D1",
                "text": "Counsel, if you'd like to make your appearance regarding visitation and travel fees.",
                "raw_text": "Counsel, if you'd like to make your appearance regarding visitation and travel fees.",
                "word_count": 13,
            },
            {
                "turn_id": "T0002",
                "start": 5.0,
                "end": 9.0,
                "cluster_id": "D2",
                "text": "Good morning, Your Honor. Brandon Miller representing myself in pro per today.",
                "raw_text": "Good morning, Your Honor. Brandon Miller representing myself in pro per today.",
                "word_count": 12,
            },
        ]
        speaker_map = {
            "D1": {"cluster_id": "D1", "court_label": "THE COURT", "name": "Heidi K. Whilden", "title": "Judge", "confidence": "high"},
            "D2": {"cluster_id": "D2", "court_label": "MR. MILLER", "name": "Brandon Miller", "title": "Respondent", "confidence": "high"},
        }
        job_meta = {
            "job_id": "test_job",
            "profile": "dual",
            "primary_pass": "parakeet_tdt_mix",
            "probe": {"path": "C:/test/hearing.wav", "sha256": "abc123", "duration_seconds": 10.0, "sample_rate": 16000, "channels": 1},
            "passes": [{"pass_name": "diarization_standalone", "model": "Nemotron-3-Diarization", "channel": "mix", "item_count": 2, "elapsed_seconds": 0.4}],
        }
        meta = TranscriptMetadata(
            title="TRANSCRIPT OF RECORDED PROCEEDINGS",
            court_name="SUPERIOR COURT OF THE STATE OF CALIFORNIA",
            county="IN AND FOR THE COUNTY OF MONTEREY",
            department="DEPARTMENT 17",
            judge="HON. HEIDI K. WHILDEN, JUDGE",
            case_name="TERUKO MILLER vs. BRANDON MILLER",
            petitioner="TERUKO MILLER",
            respondent="BRANDON MILLER",
            case_number="26CV001234",
            location="MONTEREY, CALIFORNIA",
            date="JANUARY 26, 2026",
            session="MORNING SESSION",
            lines_per_page=28,
        )

        pages, word_index = paginate_court_transcript(turns, speaker_map, job_meta, meta)
        self.assertGreaterEqual(len(pages), 5)  # Cover + Index + Body + Word Index + Provenance
        self.assertEqual(pages[0].kind, "cover")
        self.assertEqual(pages[1].kind, "index")
        self.assertEqual(pages[2].kind, "body")
        self.assertIn("visitation", word_index)
        self.assertTrue(word_index["visitation"][0].startswith("3:"))

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            res = render_all_formats(
                turns,
                speaker_map,
                job_meta,
                meta,
                out,
                stem="hearing_test",
                formats=["pdf", "docx", "md", "txt", "timestamped_md", "srt", "vtt"],
            )
            self.assertEqual(res["warnings"], [])
            for key in ("pdf", "docx", "md", "txt", "timestamped_md", "srt", "vtt"):
                self.assertIn(key, res["files"])
                self.assertTrue(Path(res["files"][key]).exists())
                self.assertGreater(Path(res["files"][key]).stat().st_size, 100)

    def test_wrap_speaker_turn_prevents_single_letter_orphan_and_right_box_overflow(self) -> None:
        from reportlab.pdfbase.pdfmetrics import stringWidth
        from diarization_mcp.court_formatter import _wrap_speaker_turn

        width = 56
        indent = 10
        long_labels = [
            ("A" * 44, "Hello Your Honor, thank you.", None),
            ("A" * 45, "Hello Your Honor, thank you.", None),
            ("A" * 46, "I object to that question, Your Honor.", None),
            ("UNIDENTIFIED MALE COUNSEL (DEPT 21 REPRESENTATIVE)", "Hello Your Honor, thank you.", None),
            ("COUNSEL FOR RESPONDENT IN PRO PER (BRANDON CHARLES MILLER)", "Hello Your Honor, thank you.", "[00:12:34]"),
            ("ATTORNEY GENERAL REPRESENTATIVE (SAN FRANCISCO OFFICE)", "I appreciate your time today, Your Honor.", None),
            ("JUDGE STEPHEN A. SILLMAN (DEPT 21 TEMP)", "Yes, proceed carefully with your examination.", None),
        ]
        for label, text, ts in long_labels:
            lines = _wrap_speaker_turn(label, text, width=width, indent=indent, timestamp_prefix=ts)
            self.assertGreaterEqual(len(lines), 1)
            self.assertTrue(all(len(line) <= width for line in lines), f"Line overflow for {label}: {lines}")
            # First word of text must never be broken into a single-letter orphan on line 1
            first_word = text.split(" ", 1)[0]
            if ":" in lines[0] and lines[0].rstrip().endswith(":") is False:
                after_colon = lines[0].split(":", 1)[1].strip()
                if ts and after_colon.startswith(ts):
                    after_colon = after_colon[len(ts) :].strip()
                if after_colon:
                    self.assertGreater(len(after_colon), 2, f"Orphan fragment on line 1: {lines}")
                    self.assertTrue(after_colon.startswith(first_word), f"Split first word on line 1: {lines}")

        turns = [
            {
                "turn_id": "T0001",
                "start": 0.0,
                "end": 4.0,
                "cluster_id": "D1",
                "text": "Hello Your Honor, thank you for hearing testimony about scheduling.",
            },
            {
                "turn_id": "T0002",
                "start": 4.5,
                "end": 8.0,
                "cluster_id": "D2",
                "text": "I appreciate your brief appearance in Department Seventeen today.",
            },
        ]
        speaker_map = {
            "D1": {
                "cluster_id": "D1",
                "court_label": "UNIDENTIFIED MALE COUNSEL (DEPT 21 REPRESENTATIVE)",
                "name": "Jordan Example",
                "title": "Counsel",
                "confidence": "medium",
            },
            "D2": {
                "cluster_id": "D2",
                "court_label": "ATTORNEY GENERAL REPRESENTATIVE (SAN FRANCISCO OFFICE)",
                "name": "Casey Example",
                "title": "Counsel",
                "confidence": "high",
            },
        }
        job_meta = {
            "job_id": "wrap_overflow_test",
            "profile": "dual",
            "primary_pass": "parakeet_tdt_mix",
            "probe": {"path": "C:/test/wrap.wav", "sha256": "deadbeef", "duration_seconds": 8.0, "sample_rate": 16000, "channels": 1},
            "passes": [],
        }
        meta = TranscriptMetadata(title="WRAP & BOX OVERFLOW REGRESSION", lines_per_page=28, chars_per_line=56, speaker_indent=10)
        pages, word_index = paginate_court_transcript(turns, speaker_map, job_meta, meta)

        # Standalone wrapped speaker headers must stay <= width, fit inside PDF frame width, and never leak into word index
        max_pdf_text_width_pt = 576.0 - 14.0 - 104.0  # box_right - right_pad - text_x
        body_pages = [pg for pg in pages if pg.kind == "body"]
        self.assertTrue(body_pages)
        for pg in body_pages:
            for line in pg.lines:
                self.assertLessEqual(len(line), meta.chars_per_line, f"Body line overflow: {line!r}")
                self.assertLessEqual(stringWidth(line, "Courier", 11.5), max_pdf_text_width_pt)
        for header_word in ("unidentified", "representative", "francisco", "office"):
            self.assertNotIn(header_word, word_index)
        self.assertIn("testimony", word_index)

        with tempfile.TemporaryDirectory() as td:
            res = render_all_formats(
                turns,
                speaker_map,
                job_meta,
                meta,
                Path(td),
                stem="wrap_test",
                formats=["pdf", "docx", "txt", "md"],
            )
            self.assertEqual(res["warnings"], [])
            for key in ("pdf", "docx", "txt", "md"):
                self.assertTrue(Path(res["files"][key]).exists())

    def test_job_manager_update_corrections_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = root / "20261204_sample"
            jdir.mkdir()
            turns = [
                {
                    "turn_id": "T0001",
                    "start": 0.0,
                    "end": 3.0,
                    "cluster_id": "D1",
                    "text": "There is about four minutes.",
                    "raw_text": "There is about four minutes.",
                    "word_count": 5,
                    "uncertain": True,
                    "alternatives": [],
                }
            ]
            smap = {"D1": {"cluster_id": "D1", "court_label": "SPEAKER 1", "confidence": "unidentified", "source": "auto"}}
            jmeta = {
                "job_id": "20261204_sample",
                "job_dir": str(jdir),
                "created_utc": "2026-12-04T00:00:00Z",
                "probe": {"path": "sample.wav", "duration_seconds": 3.0},
                "profile": "dual",
                "primary_pass": "parakeet_tdt_mix",
                "passes": [],
                "label_style": "court_standard",
                "turn_count": 1,
                "speaker_count": 1,
                "metadata": {},
            }
            (jdir / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
            (jdir / "speaker_map.json").write_text(json.dumps(smap), encoding="utf-8")
            (jdir / "job.json").write_text(json.dumps(jmeta), encoding="utf-8")

            jm = JobManager(root_dir=root)
            self.assertEqual(len(jm.list_jobs()), 1)

            jm.update_speakers("20261204_sample", {"D1": {"name": "Brandon Miller", "honorific": "MR.", "role": "Respondent"}})
            jm.apply_corrections(
                "20261204_sample",
                [{"turn_id": "T0001", "find": "four minutes", "replace": "four months", "reason": "Contextual confirmation"}],
            )
            loaded = jm.load_job("20261204_sample")
            self.assertEqual(loaded["speaker_map"]["D1"]["court_label"], "MR. MILLER")
            self.assertEqual(loaded["turns"][0]["text"], "There is about four months.")
            self.assertEqual(loaded["turns"][0]["raw_text"], "There is about four minutes.")
            self.assertFalse(loaded["turns"][0]["uncertain"])

            hits = jm.search_transcript("20261204_sample", query="four months", speaker="miller")
            self.assertEqual(hits["total_matches"], 1)


class TestDependencyAlertsAndProvisioning(unittest.TestCase):
    def test_missing_runtime_returns_structured_alert_for_model(self) -> None:
        from diarization_mcp.runtime import RuntimeEnvironment, check_readiness

        empty_env = RuntimeEnvironment(
            nemo_speech_bin=None,
            nemo_speech_version=None,
            nemo_models_dir=None,
            ffmpeg_bin=None,
            ffmpeg_source=None,
            ffprobe_bin=None,
            whisper_python=None,
            whisper_device=None,
        )
        res = check_readiness(empty_env, profile="dual", require_ffmpeg=True, require_renderers=True)
        self.assertEqual(res["status"], "missing_dependencies")
        self.assertFalse(res["ready"])
        missing_names = {m["name"] for m in res["missing"]}
        self.assertIn("nemo-speech", missing_names)
        self.assertIn("ffmpeg", missing_names)
        self.assertEqual(res["recommended_tool_call"]["tool"], "setup_dependencies")
        self.assertTrue(res["recommended_tool_call"]["arguments"]["install_nemo_speech"])
        self.assertTrue(len(res["manual_commands"]) >= 2)
        self.assertIn("setup_dependencies", res["agent_guidance"])
        self.assertIn("hardware_model_recommendations", res)
        self.assertIn("override_instructions", res["hardware_model_recommendations"])

    def test_missing_model_alerts_when_auto_pull_disabled(self) -> None:
        from diarization_mcp.runtime import ModelRecord, RuntimeEnvironment, check_readiness

        partial_env = RuntimeEnvironment(
            nemo_speech_bin="C:/fake/nemo-speech.exe",
            nemo_speech_version="0.2.0",
            nemo_models_dir="C:/fake/models",
            ffmpeg_bin="C:/fake/ffmpeg.exe",
            ffmpeg_source="system",
            ffprobe_bin="C:/fake/ffprobe.exe",
            whisper_python=None,
            whisper_device=None,
            models=[
                ModelRecord("nemotron-3-diarization", "nvidia/Nemotron-3-Diarization", "diarization", "d.gguf", "C:/d.gguf", True),
                ModelRecord("nemotron-3.5", "nvidia/nemotron-3.5-asr-streaming-0.6b", "asr", "a.gguf", "C:/a.gguf", True),
                ModelRecord("parakeet-tdt", "nvidia/parakeet-tdt-0.6b-v3", "asr", "p.gguf", None, False),
            ],
            pdf_renderer_available=True,
            docx_renderer_available=True,
        )
        fast_res = check_readiness(partial_env, profile="fast")
        self.assertTrue(fast_res["ready"])

        dual_res = check_readiness(partial_env, profile="dual")
        self.assertFalse(dual_res["ready"])
        self.assertEqual([m["name"] for m in dual_res["missing"]], ["parakeet-tdt"])


class TestCorrectionsClipsAndMetadata(unittest.TestCase):
    def test_auto_extract_case_metadata(self) -> None:
        from diarization_mcp.speaker_id import extract_case_metadata

        turns = [
            {
                "turn_id": "T0001",
                "text": "Good morning. This is the marriage of Miller. The matter before me is 24 FL 1068 in Department 21, Superior Court of the State of California, County of Monterey.",
            }
        ]
        meta = extract_case_metadata(turns)
        self.assertEqual(meta["case_number"], "24FL1068")
        self.assertEqual(meta["department"], "DEPARTMENT 21")
        self.assertIn("MONTEREY", meta["county"])
        self.assertIn("MARRIAGE OF MILLER", meta["case_name"])

    def test_global_replace_cluster_merge_and_clip_extraction(self) -> None:
        import struct
        import wave

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create a 4-second silent 16kHz mono WAV so ffmpeg clip extraction runs for real
            wav_path = root / "sample.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(struct.pack("<" + "h" * 64000, *([0] * 64000)))

            jdir = root / "20261204_clip_test"
            jdir.mkdir()
            turns = [
                {
                    "turn_id": "T0001",
                    "start": 0.2,
                    "end": 1.8,
                    "cluster_id": "D1",
                    "text": "Ms. Barry, any objection to dissertation?",
                    "raw_text": "Ms. Barry, any objection to dissertation?",
                    "word_count": 6,
                },
                {
                    "turn_id": "T0002",
                    "start": 2.0,
                    "end": 3.5,
                    "cluster_id": "D3",
                    "text": "No, Your Honor.",
                    "raw_text": "No, Your Honor.",
                    "word_count": 3,
                },
            ]
            smap = {
                "D1": {"cluster_id": "D1", "court_label": "THE COURT", "confidence": "high", "turn_count": 1, "word_count": 6, "speaking_seconds": 1.6},
                "D2": {"cluster_id": "D2", "court_label": "MS. MAYBERRY", "confidence": "medium", "turn_count": 0, "word_count": 0, "speaking_seconds": 0.0},
                "D3": {"cluster_id": "D3", "court_label": "SPEAKER 3", "confidence": "unidentified", "turn_count": 1, "word_count": 3, "speaking_seconds": 1.5},
            }
            jmeta = {
                "job_id": "20261204_clip_test",
                "job_dir": str(jdir),
                "created_utc": "2026-12-04T00:00:00Z",
                "probe": {"path": str(wav_path), "duration_seconds": 4.0},
                "profile": "dual",
                "primary_pass": "parakeet_tdt_mix",
                "passes": [],
                "label_style": "court_standard",
                "turn_count": 2,
                "speaker_count": 3,
                "metadata": {},
                "rendered_files": {},
            }
            (jdir / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
            (jdir / "speaker_map.json").write_text(json.dumps(smap), encoding="utf-8")
            (jdir / "job.json").write_text(json.dumps(jmeta), encoding="utf-8")

            jm = JobManager(root_dir=root)

            # 1. Extract clip for unsure speaker (should auto-select D3!)
            clip_res = jm.extract_audio_clips("20261204_clip_test", unsure_only=True, audio_format="wav")
            self.assertEqual(clip_res["clip_count"], 1)
            self.assertEqual(clip_res["clips"][0]["cluster_id"], "D3")
            self.assertTrue(Path(clip_res["clips"][0]["clip_path"]).exists())

            # 2. Merge D3 -> D2 and override T0002
            upd = jm.update_speakers(
                "20261204_clip_test",
                merge_clusters={"D3": "D2"},
                time_range_overrides=[{"start_seconds": 2.0, "end_seconds": 3.5, "speaker": "MS. MAYBERRY"}],
                auto_render=False,
            )
            self.assertEqual(upd["merged_turns"], 1)
            self.assertNotIn("D3", upd["speakers"])

            # 3. Global find/replace dry_run + real apply
            dry = jm.replace_transcript_terms(
                "20261204_clip_test",
                [{"find": "Ms. Barry", "replace": "Ms. Mayberry"}, {"find": "dissertation", "replace": "visitation"}],
                dry_run=True,
                auto_render=False,
            )
            self.assertEqual(dry["total_substitutions"], 2)
            real = jm.replace_transcript_terms(
                "20261204_clip_test",
                [{"find": "Ms. Barry", "replace": "Ms. Mayberry"}, {"find": "dissertation", "replace": "visitation"}],
                dry_run=False,
                auto_render=False,
            )
            self.assertEqual(real["turns_modified"], 1)
            loaded = jm.load_job("20261204_clip_test")
            self.assertEqual(loaded["turns"][0]["text"], "Ms. Mayberry, any objection to visitation?")
            self.assertEqual(loaded["turns"][0]["raw_text"], "Ms. Barry, any objection to dissertation?")

            # 4. Listen to a section by timestamp and by phrase query (open_player=False for headless test)
            sec_res = jm.listen_to_section(
                "20261204_clip_test",
                start_time="00:00:00.2",
                end_time="00:00:02.5",
                audio_format="wav",
                open_player=False,
            )
            self.assertTrue(Path(sec_res["clip_path"]).exists())
            self.assertEqual(len(sec_res["turns_in_section"]), 2)
            q_res = jm.listen_to_section(
                "20261204_clip_test",
                query="visitation",
                audio_format="wav",
                open_player=False,
            )
            self.assertTrue(Path(q_res["clip_path"]).exists())

    def test_precision_recommendation_and_provenance_toggles(self) -> None:
        from diarization_mcp.runtime import recommend_precision

        hi = recommend_precision(gpu_name="NVIDIA GeForce RTX 5090 Laptop GPU", gpu_vram_mib=24463, bf16_supported=True, os_platform="win32")
        self.assertEqual(hi["tier"], "high_vram_nvidia")
        self.assertEqual(hi["asr_gguf"], "bf16")
        self.assertEqual(hi["diarization_gguf"], "f32")

        low = recommend_precision(gpu_name=None, gpu_vram_mib=None, bf16_supported=False, os_platform="linux")
        self.assertEqual(low["tier"], "low_vram_or_cpu")
        self.assertEqual(low["asr_gguf"], "q8_0")
        self.assertEqual(low["whisper"], "fp32")

        # Verify provenance page toggles (CSR mode: hide system specs & model details or hide entire provenance page)
        turns = [{"turn_id": "T0001", "start": 0.0, "end": 2.0, "cluster_id": "D1", "text": "Good morning.", "word_count": 2}]
        smap = {"D1": {"cluster_id": "D1", "court_label": "THE COURT", "confidence": "high"}}
        jmeta = {
            "job_id": "csr_test",
            "profile": "court",
            "primary_pass": "whisper_large_v3_mix",
            "probe": {"path": "hearing.wav", "duration_seconds": 2.0},
            "system_specs": {"gpu_name": "NVIDIA RTX 5090", "gpu_vram_mib": 24463, "cpu_name": "Core Ultra 9"},
            "passes": [{"pass_name": "whisper_large_v3_mix", "model": "large-v3.pt", "channel": "mix", "item_count": 2, "elapsed_seconds": 0.5}],
        }
        meta_minimal = TranscriptMetadata(
            include_provenance_page=True,
            include_system_specs=False,
            include_model_details=False,
            show_status_badge=False,
            prepared_by="Jane Doe, CSR No. 12345",
        )
        pages_min, _ = paginate_court_transcript(turns, smap, jmeta, meta_minimal)
        prov_text = "\n".join(pages_min[-1].lines)
        self.assertNotIn("RTX 5090", prov_text)
        self.assertNotIn("large-v3.pt", prov_text)
        self.assertIn("Jane Doe, CSR No. 12345", prov_text)

        meta_no_prov = TranscriptMetadata(include_provenance_page=False)
        pages_no_prov, _ = paginate_court_transcript(turns, smap, jmeta, meta_no_prov)
        self.assertFalse(any(p.kind == "provenance" for p in pages_no_prov))

    def test_universal_attribution_and_translator_review_fail_closed(self) -> None:
        from diarization_mcp.cli import main as cli_main
        from diarization_mcp.court_formatter import resolve_attribution_summary

        # Fail closed when official/translator review is requested without a named human reviewer
        unverified = TranscriptMetadata(
            source_kind="google_recorder",
            prepared_by="Acoustic Desk Studio",
            transcribed_by="Studio Operator A",
            translated_to="Spanish",
            translated_by="Studio Desk",
            review_status="translator_reviewed_official",
            reviewer_name=None,
        )
        res_unverified = resolve_attribution_summary(unverified)
        self.assertEqual(res_unverified["effective_review_status"], "draft_unofficial")
        self.assertEqual(res_unverified["effective_status_banner"], "UNOFFICIAL TRANSLATION DRAFT")
        self.assertIsNotNone(res_unverified["fail_closed_reason"])

        # Explicit human reviewer unlocks translator-reviewed attribution cleanly
        verified = TranscriptMetadata(
            source_kind="google_recorder",
            prepared_by="Acoustic Desk Studio",
            transcribed_by="Jane Doe, CSR No. 12345",
            translated_to="Spanish",
            translated_by="Certified Court Language Services",
            reviewer_name="Maria Elena Perez",
            reviewer_license="CA Court Interpreter #300412",
            review_status="translator_reviewed_official",
        )
        res_verified = resolve_attribution_summary(verified)
        self.assertEqual(res_verified["effective_review_status"], "translator_reviewed_official")
        self.assertIn("Maria Elena Perez", res_verified["review_label"])
        self.assertIn("Spanish", res_verified["review_label"])
        self.assertIsNone(res_verified["fail_closed_reason"])

        # End-to-end render_job + CLI render roundtrip with universal input & attribution
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jobs"
            jdir = root / "20261225_recorder_test"
            jdir.mkdir(parents=True)
            turns = [{"turn_id": "T0001", "start": 0.0, "end": 1.8, "cluster_id": "D1", "text": "Good morning.", "word_count": 2}]
            smap = {"D1": {"cluster_id": "D1", "court_label": "SPEAKER 1", "confidence": "high"}}
            jmeta = {
                "job_id": "20261225_recorder_test",
                "profile": "dual",
                "primary_pass": "parakeet_tdt",
                "probe": {"path": str(Path(tmp) / "Recorder_20261225.m4a"), "duration_seconds": 1.8},
                "system_specs": {},
                "passes": [],
                "metadata": {},
            }
            (jdir / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
            (jdir / "speaker_map.json").write_text(json.dumps(smap), encoding="utf-8")
            (jdir / "job.json").write_text(json.dumps(jmeta), encoding="utf-8")

            jm = JobManager(root_dir=root)
            rendered = jm.render_job(
                "20261225_recorder_test",
                formats=["pdf", "docx", "md", "txt", "timestamped_md"],
                metadata={
                    "transcribed_by": "Studio CSR Desk",
                    "translated_to": "Spanish",
                    "translated_by": "Bilingual Review Unit",
                    "reviewer_name": "Carlos Ruiz",
                    "reviewer_license": "FED-INTERP-881",
                    "review_status": "translator_reviewed_official",
                },
            )
            self.assertEqual(rendered["attribution"]["source_kind"], "google_recorder")
            self.assertEqual(rendered["attribution"]["effective_review_status"], "translator_reviewed_official")
            md_txt = Path(rendered["files"]["md"]).read_text(encoding="utf-8")
            self.assertIn("Studio CSR Desk", md_txt)
            self.assertIn("Carlos Ruiz", md_txt)
            self.assertIn("google_recorder", md_txt)

            # CLI fail-closed test on a fresh unreviewed job without reviewer_name
            jdir2 = root / "20261225_unreviewed_test"
            jdir2.mkdir(parents=True)
            (jdir2 / "turns.json").write_text(json.dumps(turns), encoding="utf-8")
            (jdir2 / "speaker_map.json").write_text(json.dumps(smap), encoding="utf-8")
            (jdir2 / "job.json").write_text(json.dumps({**jmeta, "job_id": "20261225_unreviewed_test"}), encoding="utf-8")
            rc = cli_main(
                [
                    "render",
                    str(jdir2),
                    "--formats",
                    "md",
                    "--source-kind",
                    "universal_audio",
                    "--review-status",
                    "csr_reviewed",
                ]
            )
            self.assertEqual(rc, 0)
            after_cli_meta = json.loads((jdir2 / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(after_cli_meta["attribution"]["effective_review_status"], "draft_unofficial")
            self.assertIsNotNone(after_cli_meta["attribution"]["fail_closed_reason"])
            self.assertTrue(Path(rendered["files"]["pdf"]).exists())
            self.assertTrue(Path(rendered["files"]["docx"]).exists())


if __name__ == "__main__":
    unittest.main()
