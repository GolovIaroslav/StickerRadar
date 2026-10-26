"""Create a private blinded relevance check for an existing assistant-curated label.

The original query is preserved verbatim; no generated positive labels or
search results are supplied to reviewers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from pathlib import Path

from scripts.eval_vlm_caption_shadow import hash_file
from scripts.generate_caption_shadow import make_image


def make_packet(project: Path, corpus: Path, snapshot: Path,
                target: int, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing reviewer packet")
    if not output.is_relative_to(project / "data/diagnostics"):
        raise ValueError("Output must stay in project private diagnostics")
    originals = json.loads(corpus.read_text(encoding="utf-8"))
    row = next((case for case in originals if case["id"] == target), None)
    if row is None or not isinstance(row.get("en"), str) or not row["en"].strip():
        raise ValueError("Requested label absent in frozen source corpus")
    with sqlite3.connect(f"file:{snapshot}?mode=ro", uri=True) as con:
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Corrupted snapshot")
        result = con.execute(
            "SELECT local_path FROM media_items WHERE id=?", (target,)
        ).fetchone()
    if not result or not result[0]:
        raise ValueError("Missing frozen media")
    path = Path(result[0]).resolve()
    if not path.is_file() or not path.is_relative_to(project / "data/media"):
        raise ValueError("Private source outside original media storage")

    # Render into a new private staging directory, publish only when complete.
    import shutil
    import tempfile

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".adjudication-build-", dir=output.parent))
    os.chmod(stage, 0o700)
    try:
        images = stage / "images"
        images.mkdir(mode=0o700)
        token = random.Random(20261026 + target).getrandbits(48)
        code = f"M-001-{token:012x}"
        image = images / f"{code}.png"
        frames = make_image(path, image)
        private = {
            "study": "single-label-relevance-adjudication-v1",
            "original_corpus_sha256": hash_file(corpus),
            "snapshot_sha256": hash_file(snapshot),
            "target_id_private": target,
            "source_path_private": str(path),
            "source_sha256": hash_file(path),
            "preview_sha256": hash_file(image),
            "preview_frames": frames,
            "code": code,
            "original_en_query": row["en"],
        }
        private_file = stage / "mapping_PRIVATE.json"
        private_file.write_text(json.dumps(private, ensure_ascii=False, indent=2) + "\n")
        os.chmod(private_file, 0o600)
        for reviewer in ("A", "B"):
            form = {
                "stage": "UNREVIEWED_BLIND_GRADED_PACKET",
                "reviewer": reviewer, "grading_scale": [0, 1, 2, 3],
                "queries": [{
                    "query_code": "Q-001", "query": row["en"],
                    "items": [{
                        "media_code": code, "image": f"images/{code}.png",
                        "grade": None,
                    }],
                }],
            }
            dst = stage / f"reviewer_{reviewer}_EMPTY.json"
            dst.write_text(json.dumps(form, ensure_ascii=False, indent=2) + "\n")
            os.chmod(dst, 0o600)
        (stage / "README.md").write_text(
            "# Independent judgment of one historic EN label\n\n"
            "Only the displayed search query and image should inform the grade.\n"
            "Grade the suitability of THIS STICKER as a reply to the request:\n"
            "0 = unsuitable; 1 = weakly related; 2 = useful; 3 = very suitable.\n"
            "Do not infer that an earlier assistant's label is correct. Humor,\n"
            "sarcasm and conversational hostility can change suitability.\n"
            "Two independent reviewers should fill separate copies of the forms,\n"
            "without exchanging answers. The prompts are not independent user\n"
            "traffic and the test has only one case; no accuracy metric is implied.\n"
            "The private mapping contains the target ID; never show it to judges.\n"
            "The media is private, stays on this computer, and must not be uploaded.\n"
            "review.html is an optional local form helper; original forms are blank.\n",
            encoding="utf-8",
        )
        (stage / "review.html").write_bytes(
            Path(__file__).with_name("offline_grading.html").read_bytes()
        )
        if output.exists():
            raise FileExistsError("Review packet appeared while rendering")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        "study": "single-label-relevance-adjudication-v1",
        "status": "UNREVIEWED",
        "case_count": 1,
        "reviewers": 2,
        "directory": str(output),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "corpus", "snapshot", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--target-id", type=int, required=True)
    a = p.parse_args()
    root, corpus, snapshot, output = (
        a.root.resolve(), a.corpus.resolve(), a.snapshot.resolve(), a.output.resolve()
    )
    if Path(os.environ.get("DB_PATH", "")).resolve() != snapshot:
        p.error("DB_PATH must refer to an immutable local study snapshot")
    print(json.dumps(
        make_packet(root, corpus, snapshot, a.target_id, output),
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
