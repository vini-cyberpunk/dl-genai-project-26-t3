"""Interactive helper to initialize a local .env file with restrictive permissions (0600)."""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import stat
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _update_env_key(lines: list[str], key: str, value: str) -> list[str]:
    prefix = f"{key}="
    updated = False
    result: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(prefix) or stripped.startswith(f"export {prefix}"):
            result.append(f"{key}={value}")
            updated = True
        else:
            result.append(line)
    if not updated:
        result.append(f"{key}={value}")
    return result


def _write_env_secure(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    content = "\n".join(lines).rstrip("\n") + "\n"
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp_path, path)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def setup_env(env_path: Path, example_path: Path) -> bool:
    """Ensure env_path exists, optionally update HF_TOKEN via hidden prompt, and enforce 0600."""
    created = False
    if not env_path.exists():
        if not example_path.exists():
            raise FileNotFoundError(f"Template file not found: {example_path}")
        env_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(example_path, env_path)
        os.chmod(env_path, stat.S_IRUSR | stat.S_IWUSR)
        created = True

    lines = env_path.read_text(encoding="utf-8").splitlines()
    token = getpass.getpass("HF_TOKEN (hidden input, leave empty to keep existing): ").strip()
    if token:
        lines = _update_env_key(lines, "HF_TOKEN", token)
        token_updated = True
    else:
        token_updated = False

    _write_env_secure(env_path, lines)

    action = "Created" if created else "Updated"
    token_status = "HF_TOKEN updated" if token_updated else "existing HF_TOKEN retained"
    print(f"{action} {env_path} with mode 0600 ({token_status}).")
    return token_updated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create or update .env securely (chmod 0600).")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=_REPO_ROOT / ".env",
        help="Destination .env path (default: repo root .env).",
    )
    parser.add_argument(
        "--example-file",
        type=Path,
        default=_REPO_ROOT / ".env.example",
        help="Template .env.example path (default: repo root .env.example).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_env(env_path=args.env_file, example_path=args.example_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
