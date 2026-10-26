"""Verify external-content FTS5 posting lists against frozen SQLite source data.

For external-content FTS5, SELECT count(*) is insufficient: content reads
come from the source table, not index postings. SQLite's rank=1 integrity-check
compares postings to the source content. Run this command in an in-memory backup,
never on the user's original SQLite file.

Official documentation: https://www.sqlite.org/fts5.html#the_integrity_check_command
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file

TABLES = ("media_fts", "media_ocr_fts")


def audit(snapshot: Path) -> dict:
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    before_hash = hash_file(snapshot)
    src = sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True)
    mem = sqlite3.connect(":memory:")
    result = {}
    try:
        if src.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Source SQLite integrity failed")
        src.backup(mem, pages=1024)
        for table in TABLES:
            sqlrow = mem.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            if sqlrow is None or "using fts5" not in sqlrow[0].lower():
                raise ValueError(f"{table}: expected FTS5 virtual table")
            if "content=" not in sqlrow[0].lower():
                raise ValueError(f"{table}: external content not configured")
            try:
                mem.execute(
                    f"INSERT INTO {table}({table}, rank) VALUES('integrity-check', 1)"
                )
                mem.rollback()
                result[table] = {"consistent": True, "error": None}
            except sqlite3.DatabaseError as exc:
                mem.rollback()
                result[table] = {
                    "consistent": False, "error": f"{type(exc).__name__}: {exc}",
                }
    finally:
        mem.close()
        src.close()
    if hash_file(snapshot) != before_hash:
        raise ValueError("Read-only source changed unexpectedly")
    return {
        "study": "fts5-external-content-postings-v1",
        "snapshot_sha256": before_hash,
        "method": "memory_backup_then_fts5_integrity_check_rank_1",
        "fts": result,
        "valid": all(entry["consistent"] for entry in result.values()),
        "limitations": [
            "FTS integrity does not prove that OCR text itself is correct",
            "Lexical retrieval relevance requires separate query evaluation",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot, out = args.snapshot.resolve(), args.output.resolve()
    if out.exists() or not out.is_relative_to(snapshot.parent.parent):
        parser.error("Output must be a new report within private diagnostics")
    data = audit(snapshot)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"fts": data["fts"], "valid": data["valid"]}, ensure_ascii=False))
    return 0 if data["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
