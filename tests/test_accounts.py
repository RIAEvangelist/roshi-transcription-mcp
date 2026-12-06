"""Comprehensive tests for Hugging Face multi-account credential management, env injection, and auth.json."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import diarization_mcp
from diarization_mcp import cli, engine, runtime, server
from diarization_mcp.accounts import (
    AccountNotFoundError,
    AccountStore,
    mask_secret,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

CLEAN_HF_ENV_KEYS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "ROSHI_ACCOUNT",
    "AGY_ACCOUNT",
    "ROSHI_TRANSCRIPTION_STATE_DIR",
    "ROSHI_MODEL_STATE_DIR",
    "TEST_HF_INPUT_TOKEN",
)


def _clean_env_patch(extra: dict[str, str] | None = None) -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if k not in CLEAN_HF_ENV_KEYS}
    if extra:
        base.update(extra)
    return base


class TestAccountStoreAndResolution(unittest.TestCase):
    def test_mask_secret_never_exposes_raw_value(self) -> None:
        raw = "hf_SuperSecretTokenValue1234abcd"
        masked = mask_secret(raw)
        self.assertEqual(masked, "hf_...abcd")
        self.assertNotIn("SuperSecret", masked)
        self.assertEqual(mask_secret(""), "")
        self.assertEqual(mask_secret(None), "")
        self.assertEqual(mask_secret("abcd"), "****")
        self.assertEqual(mask_secret("hf_12345"), "hf...45")

    def test_account_crud_labels_default_and_strict_masking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            mm_dir = root / "mm_state"
            dotenv_file = root / ".env"

            store = AccountStore(
                state_dir=state_dir,
                model_manager_state_dir=mm_dir,
                dotenv_path=dotenv_file,
            )

            tok_personal = "hf_PersonalSecretToken_9999aaaa"
            tok_work = "hf_WorkSecretToken_8888bbbb"

            # First account automatically becomes default
            a1 = store.upsert_account(
                "personal",
                tok_personal,
                username="roshi_home",
                labels=["personal", "court"],
            )
            self.assertEqual(a1["alias"], "personal")
            self.assertEqual(a1["provider"], "huggingface")
            self.assertEqual(a1["username"], "roshi_home")
            self.assertEqual(a1["labels"], ["personal", "court"])
            self.assertTrue(a1["is_default"])
            self.assertTrue(a1["token_configured"])
            self.assertEqual(a1["token_preview"], "hf_...aaaa")
            self.assertNotIn(tok_personal, json.dumps(a1))

            # POSIX 0600 permissions check
            if os.name != "nt":
                mode = stat.S_IMODE(store.accounts_path.stat().st_mode)
                self.assertEqual(mode, 0o600)

            # Second account (non-default initially)
            a2 = store.upsert_account(
                "work",
                tok_work,
                username="roshi_work",
                labels=["enterprise"],
                make_default=False,
            )
            self.assertFalse(a2["is_default"])
            self.assertEqual(a2["token_preview"], "hf_...bbbb")

            # Add & remove labels (with case-insensitive dedup)
            a2_lbl = store.add_label("work", "court-team")
            self.assertIn("court-team", a2_lbl["labels"])
            a2_dup = store.add_label("work", "COURT-TEAM")
            self.assertEqual(len([x for x in a2_dup["labels"] if x.lower() == "court-team"]), 1)

            # Lookup by label when setting default
            switched = store.set_default_account("court-team")
            self.assertEqual(switched["alias"], "work")
            self.assertTrue(switched["is_default"])

            # Remove label
            a2_unlbl = store.remove_label("work", "court-team")
            self.assertNotIn("court-team", a2_unlbl["labels"])

            # Update existing account without overwriting token
            a2_upd = store.upsert_account("work", username="roshi_corp", labels=["legal"])
            self.assertEqual(a2_upd["username"], "roshi_corp")
            self.assertIn("legal", a2_upd["labels"])
            self.assertEqual(a2_upd["token_preview"], "hf_...bbbb")

            # list_accounts & get_status NEVER contain any raw token
            listed = store.list_accounts()
            self.assertEqual(len(listed), 2)
            status = store.get_status()
            serialized_all = json.dumps({"listed": listed, "status": status})
            self.assertNotIn(tok_personal, serialized_all)
            self.assertNotIn(tok_work, serialized_all)
            self.assertEqual(status["default_account"], "work")
            self.assertTrue(status["hf_token_configured"])

            # Removing default promotes remaining account
            rm_res = store.remove_account("work")
            self.assertTrue(rm_res["removed"])
            self.assertEqual(rm_res["default_account"], "personal")
            self.assertEqual(rm_res["remaining_count"], 1)

            with self.assertRaises(AccountNotFoundError):
                store.remove_account("nonexistent")

    def test_five_tier_resolution_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            mm_dir = root / "mm_state"
            dotenv_file = root / ".env"

            tok_dotenv = "hf_DotEnvFallbackToken_0001dddd"
            tok_mm = "hf_ModelManagerSharedToken_0002mmmm"
            tok_default = "hf_LocalDefaultToken_0003llll"
            tok_work = "hf_LocalWorkToken_0004wwww"
            tok_env = "hf_ActiveEnvToken_0005eeee"

            dotenv_file.write_text(
                '# comment\n'
                'UNRELATED="abc"\n'
                f'export HF_TOKEN="{tok_dotenv}"\n',
                encoding="utf-8",
            )

            store = AccountStore(
                state_dir=state_dir,
                model_manager_state_dir=mm_dir,
                dotenv_path=dotenv_file,
            )

            # Tier 5: ~/.env fallback when nothing else exists
            with (
                mock.patch.dict(os.environ, _clean_env_patch(), clear=True),
                mock.patch.object(Path, "home", return_value=root),
            ):
                tok, src, alias = store.resolve_hf_token_details()
                self.assertEqual(tok, tok_dotenv)
                self.assertEqual(src, "dotenv:HF_TOKEN")
                self.assertIsNone(alias)

            # Tier 4: ~/.roshi-model-manager-mcp/accounts.json overrides ~/.env
            mm_dir.mkdir(parents=True, exist_ok=True)
            (mm_dir / "accounts.json").write_text(
                json.dumps({
                    "version": 1,
                    "default_account": "mm_primary",
                    "accounts": [
                        {
                            "alias": "mm_primary",
                            "provider": "huggingface",
                            "username": "mm_user",
                            "labels": ["shared"],
                            "token": tok_mm,
                            "is_default": True,
                        }
                    ],
                }),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, _clean_env_patch(), clear=True):
                tok, src, alias = store.resolve_hf_token_details()
                self.assertEqual(tok, tok_mm)
                self.assertEqual(src, "model_manager:mm_primary")
                self.assertEqual(alias, "mm_primary")

            # Tier 3: default stored account overrides sibling Model Manager
            store.upsert_account("personal", tok_default, username="p_user", labels=["home"], make_default=True)
            store.upsert_account("work", tok_work, username="w_user", labels=["office"], make_default=False)
            with mock.patch.dict(os.environ, _clean_env_patch(), clear=True):
                tok, src, alias = store.resolve_hf_token_details()
                self.assertEqual(tok, tok_default)
                self.assertEqual(src, "store:personal")
                self.assertEqual(alias, "personal")

            # Tier 2: active os.environ (e.g. Antigravity auth.json) overrides default stored account
            with mock.patch.dict(os.environ, _clean_env_patch({"HF_TOKEN": tok_env}), clear=True):
                tok, src, alias = store.resolve_hf_token_details()
                self.assertEqual(tok, tok_env)
                self.assertEqual(src, "env:HF_TOKEN")
                self.assertIsNone(alias)

            # Tier 1a: explicit account (by alias, username, or label) overrides active os.environ
            with mock.patch.dict(os.environ, _clean_env_patch({"HF_TOKEN": tok_env}), clear=True):
                self.assertEqual(store.resolve_hf_token(account="work"), tok_work)
                self.assertEqual(store.resolve_hf_token(account="w_user"), tok_work)
                self.assertEqual(store.resolve_hf_token(account="office"), tok_work)

            # Tier 1b: AGY_ACCOUNT and ROSHI_ACCOUNT env vars override active HF_TOKEN
            with mock.patch.dict(
                os.environ,
                _clean_env_patch({"HF_TOKEN": tok_env, "AGY_ACCOUNT": "office"}),
                clear=True,
            ):
                self.assertEqual(store.resolve_hf_token(), tok_work)

            with mock.patch.dict(
                os.environ,
                _clean_env_patch({"HF_TOKEN": tok_env, "AGY_ACCOUNT": "home", "ROSHI_ACCOUNT": "work"}),
                clear=True,
            ):
                self.assertEqual(store.resolve_hf_token(), tok_work)

    def test_model_manager_dict_schema_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            mm_dir = root / "mm_state"
            mm_dir.mkdir(parents=True, exist_ok=True)
            tok_mm = "hf_DictSchemaToken_7777zzzz"
            (mm_dir / "accounts.json").write_text(
                json.dumps({
                    "defaults": {"huggingface": "lab"},
                    "accounts": {
                        "lab": {
                            "provider": "huggingface",
                            "api_key": tok_mm,
                            "username": "lab_acct",
                        }
                    },
                }),
                encoding="utf-8",
            )
            store = AccountStore(
                state_dir=state_dir,
                model_manager_state_dir=mm_dir,
                dotenv_path=root / "missing.env",
            )
            with mock.patch.dict(os.environ, _clean_env_patch(), clear=True):
                self.assertEqual(store.resolve_hf_token(), tok_mm)


class TestEnvInjectionDoctorToolsAndCLI(unittest.TestCase):
    def test_pull_nemo_model_and_setup_inject_resolved_hf_token(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            tok = "hf_PullSubprocessToken_4321wxyz"

            with mock.patch.dict(
                os.environ,
                _clean_env_patch({
                    "ROSHI_TRANSCRIPTION_STATE_DIR": str(state_dir),
                    "ROSHI_MODEL_STATE_DIR": str(root / "no_mm"),
                }),
                clear=True,
            ):
                AccountStore(state_dir=state_dir).upsert_account("court", tok, labels=["gated"], make_default=True)

                fake_env = runtime.RuntimeEnvironment(
                    nemo_speech_bin="C:/fake/nemo-speech.exe",
                    nemo_speech_version="0.2.0",
                    nemo_models_dir=str(root / "models"),
                    ffmpeg_bin="C:/fake/ffmpeg.exe",
                    ffmpeg_source="system",
                    ffprobe_bin="C:/fake/ffprobe.exe",
                    whisper_python=None,
                    whisper_device=None,
                )

                captured_envs: list[dict[str, str]] = []

                def _fake_run(cmd, **kwargs):
                    captured_envs.append(dict(kwargs.get("env") or {}))
                    return subprocess.CompletedProcess(cmd, 0, stdout="pulled ok", stderr="")

                with mock.patch("diarization_mcp.engine.subprocess.run", side_effect=_fake_run):
                    res = engine.pull_nemo_model("nvidia/Nemotron-3-Diarization", env=fake_env, account="gated")
                    self.assertTrue(res["ok"])
                    self.assertEqual(len(captured_envs), 1)
                    self.assertEqual(captured_envs[0].get("HF_TOKEN"), tok)
                    self.assertEqual(captured_envs[0].get("HUGGING_FACE_HUB_TOKEN"), tok)

                # Also verify ensure_dependencies injects HF_TOKEN when pulling models
                captured_setup_envs: list[dict[str, str]] = []

                def _fake_runtime_run(cmd, **kwargs):
                    captured_setup_envs.append(dict(kwargs.get("env") or {}))
                    return subprocess.CompletedProcess(cmd, 0, stdout="pulled ok", stderr="")

                with (
                    mock.patch("diarization_mcp.runtime.inspect_runtime", return_value=fake_env),
                    mock.patch("diarization_mcp.runtime.subprocess.run", side_effect=_fake_runtime_run),
                ):
                    setup_res = runtime.ensure_dependencies(
                        profile="fast",
                        install_nemo_speech=False,
                        install_ffmpeg=False,
                        pull_models=["nvidia/Nemotron-3-Diarization"],
                        account="court",
                    )
                    self.assertEqual(len(captured_setup_envs), 1)
                    self.assertEqual(captured_setup_envs[0].get("HF_TOKEN"), tok)
                    self.assertNotIn(tok, json.dumps(setup_res))

    def test_diarization_doctor_surfaces_boolean_never_raw_token(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            tok = "hf_DoctorSecretShouldNeverAppear_9876qwer"

            with mock.patch.dict(
                os.environ,
                _clean_env_patch({
                    "ROSHI_TRANSCRIPTION_STATE_DIR": str(state_dir),
                    "ROSHI_MODEL_STATE_DIR": str(root / "no_mm"),
                }),
                clear=True,
            ):
                # Without any token (and mocking Path.home so host ~/.env isn't read)
                with mock.patch("diarization_mcp.accounts.Path.home", return_value=root):
                    doc_empty = server.diarization_doctor()
                    self.assertIs(doc_empty["hf_token_configured"], False)

                # With token via env
                with mock.patch.dict(os.environ, {"HF_TOKEN": tok}):
                    doc_set = server.diarization_doctor()
                    self.assertIs(doc_set["hf_token_configured"], True)
                    self.assertNotIn(tok, json.dumps(doc_set))

    def test_mcp_server_list_and_manage_accounts_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            tok1 = "hf_ServerToolTokenOne_1111aaaa"
            tok2 = "hf_ServerToolTokenTwo_2222bbbb"

            with mock.patch.dict(
                os.environ,
                _clean_env_patch({
                    "ROSHI_TRANSCRIPTION_STATE_DIR": str(state_dir),
                    "ROSHI_MODEL_STATE_DIR": str(root / "no_mm"),
                    "TEST_HF_INPUT_TOKEN": tok2,
                }),
                clear=True,
            ):
                with mock.patch("diarization_mcp.accounts.Path.home", return_value=root):
                    r_add1 = server.manage_accounts(
                        action="add",
                        alias="personal",
                        token=tok1,
                        username="roshi",
                        label="home",
                    )
                    self.assertEqual(r_add1["status"], "ok")
                    self.assertNotIn(tok1, json.dumps(r_add1))

                    r_add2 = server.manage_accounts(
                        action="add",
                        alias="work",
                        token_env="TEST_HF_INPUT_TOKEN",
                        username="roshi_work",
                        label="team",
                        make_default=True,
                    )
                    self.assertEqual(r_add2["status"], "ok")
                    self.assertEqual(r_add2["default_account"], "work")
                    self.assertNotIn(tok2, json.dumps(r_add2))

                    r_lbl = server.manage_accounts(action="label", alias="work", label="court")
                    self.assertIn("court", r_lbl["account"]["labels"])

                    r_unlbl = server.manage_accounts(action="unlabel", alias="work", label="court")
                    self.assertNotIn("court", r_unlbl["account"]["labels"])

                    r_def = server.manage_accounts(action="default", alias="home")
                    self.assertEqual(r_def["default_account"], "personal")

                    r_list = server.list_accounts()
                    self.assertEqual(r_list["account_count"], 2)
                    self.assertTrue(r_list["hf_token_configured"])
                    self.assertNotIn(tok1, json.dumps(r_list))
                    self.assertNotIn(tok2, json.dumps(r_list))

                    r_rm = server.manage_accounts(action="remove", alias="work")
                    self.assertEqual(r_rm["status"], "ok")
                    self.assertEqual(r_rm["remaining_count"], 1)

    def test_cli_accounts_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "state"
            tok_env = "hf_CliEnvSecret_5555eeee"
            tok_prompt = "hf_CliPromptSecret_6666pppp"
            tok_stdin = "hf_CliStdinSecret_7777ssss"

            def _run_cli(argv: list[str]) -> tuple[int, dict]:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = cli.main(argv)
                return code, json.loads(buf.getvalue())

            with mock.patch.dict(
                os.environ,
                _clean_env_patch({
                    "ROSHI_TRANSCRIPTION_STATE_DIR": str(state_dir),
                    "ROSHI_MODEL_STATE_DIR": str(root / "no_mm"),
                    "TEST_HF_INPUT_TOKEN": tok_env,
                }),
                clear=True,
            ):
                with mock.patch("diarization_mcp.accounts.Path.home", return_value=root):
                    # 1. add via --token-env
                    code, out = _run_cli([
                        "accounts", "add", "work",
                        "--token-env", "TEST_HF_INPUT_TOKEN",
                        "--username", "work_u",
                        "--label", "team",
                        "--default",
                    ])
                    self.assertEqual(code, 0)
                    self.assertEqual(out["account"]["alias"], "work")
                    self.assertNotIn(tok_env, json.dumps(out))

                    # 2. add via interactive hidden getpass
                    with mock.patch("diarization_mcp.cli.getpass.getpass", return_value=tok_prompt):
                        code, out = _run_cli(["accounts", "add", "personal", "--username", "home_u", "--label", "home"])
                    self.assertEqual(code, 0)
                    self.assertEqual(out["account"]["token_preview"], "hf_...pppp")
                    self.assertNotIn(tok_prompt, json.dumps(out))

                    # 3. add via --token-stdin
                    with mock.patch("sys.stdin", io.StringIO(tok_stdin + "\n")):
                        code, out = _run_cli(["accounts", "add", "ci", "--token-stdin"])
                    self.assertEqual(code, 0)
                    self.assertEqual(out["account"]["token_preview"], "hf_...ssss")
                    self.assertNotIn(tok_stdin, json.dumps(out))

                    # 4. label / unlabel / default / list / remove
                    code, out = _run_cli(["accounts", "label", "personal", "court"])
                    self.assertEqual(code, 0)
                    self.assertIn("court", out["account"]["labels"])

                    code, out = _run_cli(["accounts", "default", "court"])
                    self.assertEqual(code, 0)
                    self.assertEqual(out["account"]["alias"], "personal")

                    code, out = _run_cli(["accounts", "unlabel", "personal", "court"])
                    self.assertEqual(code, 0)
                    self.assertNotIn("court", out["account"]["labels"])

                    code, out = _run_cli(["accounts", "list"])
                    self.assertEqual(code, 0)
                    self.assertEqual(out["account_count"], 3)
                    self.assertEqual(out["default_account"], "personal")
                    dumped = json.dumps(out)
                    self.assertNotIn(tok_env, dumped)
                    self.assertNotIn(tok_prompt, dumped)
                    self.assertNotIn(tok_stdin, dumped)

                    code, out = _run_cli(["accounts", "remove", "ci"])
                    self.assertEqual(code, 0)
                    self.assertEqual(out["remaining_count"], 2)


class TestAuthJsonAndVersionConsistency(unittest.TestCase):
    def test_auth_json_schema(self) -> None:
        auth_path = REPO_ROOT / "auth.json"
        self.assertTrue(auth_path.exists(), "auth.json must exist at repository root")
        data = json.loads(auth_path.read_text(encoding="utf-8"))
        self.assertIn("providers", data)
        hf = data["providers"]["huggingface"]
        self.assertEqual(hf["type"], "api_key")
        self.assertIs(hf["optional"], True)
        self.assertEqual(
            hf["domains"],
            ["huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs-us-1.huggingface.co"],
        )
        self.assertEqual(hf["delivery"], "env")
        self.assertEqual(hf["env"], {"HF_TOKEN": "{key}"})
        self.assertTrue(hf.get("setupInstructions"))
        self.assertEqual(hf["setupUrl"], "https://roshi.env.local/setup/hf")

    def test_version_consistency_across_manifests(self) -> None:
        self.assertEqual(diarization_mcp.__version__, "0.3.0")
        ver = diarization_mcp.__version__
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(f'version = "{ver}"', pyproject_txt)

        for rel in (
            "plugin.json",
            "server.json",
            ".claude-plugin/plugin.json",
            ".codex-plugin/plugin.json",
        ):
            payload = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], ver, f"Version mismatch in {rel}")

        server_data = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
        self.assertEqual(server_data["packages"][0]["version"], ver)

        mkt_data = json.loads((REPO_ROOT / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(mkt_data["metadata"]["version"], ver)
        self.assertEqual(mkt_data["plugins"][0]["version"], ver)


if __name__ == "__main__":
    unittest.main()
