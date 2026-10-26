"""Sync .env with .env.example without printing secret values.

Compares KEY names only. Any key present in .env.example but missing in .env
is appended to .env with the example's default value. Keys that exist in .env
but not in the example are reported (never removed). Existing values are
never modified or displayed.

Usage:  python scripts/env_sync.py [--check]
  --check  report differences only, do not modify .env
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_RE = re.compile(r"^\s*(?:#\s*)?([A-Z][A-Z0-9_]*)=")
SET_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)=")


def parse_keys(path: Path, pattern: re.Pattern[str]) -> dict[str, str]:
    keys: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match and match.group(1) not in keys:
            keys[match.group(1)] = line.strip().lstrip("# ")
    return keys


def main() -> int:
    check_only = "--check" in sys.argv
    example_path = ROOT / ".env.example"
    env_path = ROOT / ".env"
    if not env_path.exists():
        print(".env not found — copy .env.example to .env first")
        return 1

    # Example: count commented-out defaults (e.g. "# ALLOW_REMOTE_CODE=0") too,
    # so optional keys don't get re-appended on every run.
    example_keys = parse_keys(example_path, KEY_RE)
    env_keys = parse_keys(env_path, KEY_RE)

    missing = [k for k in example_keys if k not in env_keys]
    extra = [k for k in env_keys if k not in example_keys]

    if extra:
        print("keys only in .env (left untouched):", ", ".join(extra))
    if not missing:
        print(".env is up to date with .env.example")
        return 0

    print("keys missing in .env:", ", ".join(missing))
    if check_only:
        return 2

    with env_path.open("a", encoding="utf-8") as fh:
        fh.write("\n# --- added by scripts/env_sync.py from .env.example ---\n")
        for key in missing:
            fh.write(example_keys[key] + "\n")
    print(f"appended {len(missing)} key(s) with example defaults to .env")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
