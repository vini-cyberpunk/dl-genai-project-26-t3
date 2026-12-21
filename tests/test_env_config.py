"""Tests for .env parsing priority (shell env > .env > default) and setup_env.py helper."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from scripts.setup_env import setup_env
from surfaceguard.config import load_config


def test_dotenv_priority_shell_over_dotenv_over_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = ("HF_TOKEN", "MODEL_URL", "SURFACEGUARD_DATA_DIR", "SURFACEGUARD_MODEL_URL")
    for k in keys:
        monkeypatch.delenv(k, raising=False)

    # 1. Default when neither shell env nor .env is present
    missing_env = tmp_path / "missing.env"
    cfg_default = load_config(dotenv_path=missing_env)
    assert cfg_default.data.data_dir == Path("./data")
    assert cfg_default.inference.model_url == ""

    # 2. .env fills unset variables cleanly (supports comments, export, quotes)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "export HF_TOKEN='hf_dotenv_placeholder'",
                'MODEL_URL="https://example.com/from_dotenv.pt"',
                "SURFACEGUARD_DATA_DIR=./data/from_dotenv",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_dotenv = load_config(dotenv_path=env_file)
    assert cfg_dotenv.data.data_dir == Path("./data/from_dotenv")
    assert cfg_dotenv.inference.model_url == "https://example.com/from_dotenv.pt"
    assert os.getenv("HF_TOKEN") == "hf_dotenv_placeholder"

    # 3. Shell env always overrides .env (never overwritten)
    monkeypatch.setenv("SURFACEGUARD_DATA_DIR", "./data/from_shell")
    monkeypatch.setenv("MODEL_URL", "https://example.com/from_shell.pt")
    monkeypatch.setenv("HF_TOKEN", "hf_shell_placeholder")
    cfg_shell = load_config(dotenv_path=env_file)
    assert cfg_shell.data.data_dir == Path("./data/from_shell")
    assert cfg_shell.inference.model_url == "https://example.com/from_shell.pt"
    assert os.getenv("HF_TOKEN") == "hf_shell_placeholder"


def test_setup_env_creates_0600_and_never_echoes_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    example = tmp_path / ".env.example"
    env_path = tmp_path / ".env"
    example.write_text(
        "HF_TOKEN=hf_placeholder\nMODEL_URL=https://example.com/m.pt\n",
        encoding="utf-8",
    )

    secret_val = "hf_dummy_secret_value_for_unit_test"
    monkeypatch.setattr("getpass.getpass", lambda _prompt="": secret_val)
    updated = setup_env(env_path=env_path, example_path=example)
    assert updated is True
    assert env_path.exists()
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
    assert f"HF_TOKEN={secret_val}" in env_path.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert secret_val not in out

    # Empty input preserves existing HF_TOKEN
    monkeypatch.setattr("getpass.getpass", lambda _prompt="": "")
    updated_empty = setup_env(env_path=env_path, example_path=example)
    assert updated_empty is False
    assert f"HF_TOKEN={secret_val}" in env_path.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
