"""Run local OCR-only Qwen2-VL on EXACT frames used in caption shadow A/B.

No private media or images leave the computer; no writes to SQLite. This is
an exploratory prompt ablation against assistant-authored labels, not human
ground truth or a new independent test set.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from app.ocr import normalize_text
from scripts.eval_vlm_caption_shadow import (
    edit_distance,
    hash_file,
)

PROMPT = (
    "Read ONLY the text visibly printed in this image. "
    "Do not describe anything or translate. "
    "If no text is visible, output exactly [NO_TEXT]. "
    "Otherwise output only the exact visible characters, including spaces. "
    "Do not invent, autocomplete, or explain."
)


def parse_ocr_output(output: str) -> str:
    result = output.strip()
    # The model may alter brackets/space despite the exact sentinel instruction.
    # Treat only these THREE unambiguous forms as semantically empty.
    return "" if result.upper() in {"[NO_TEXT]", "NO_TEXT", "NO TEXT"} else result


def evaluate(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["exit_code"] == 0]
    clear = [r for r in valid if r["visibility"] == "clear"]
    blanks = [r for r in valid if r["visibility"] == "no_text"]
    total_chars = sum(len(normalize_text(r["reference"])) for r in clear)
    errors = sum(
        edit_distance(normalize_text(r["reference"]), normalize_text(r["text"]))
        for r in clear
    )
    return {
        "inferences_ok": len(valid),
        "clear_total": len(clear),
        "clear_exact": sum(
            normalize_text(r["reference"]) == normalize_text(r["text"])
            for r in clear
        ),
        "weighted_CER_clear": round(errors / total_chars, 5) if total_chars else None,
        "no_text_total": len(blanks),
        "no_text_blank": sum(not normalize_text(r["text"]) for r in blanks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous, binary, model, mmproj, output = (
        args.previous.resolve(), args.binary.resolve(), args.model.resolve(),
        args.mmproj.resolve(), args.output.resolve()
    )
    if any(not path.is_file() for path in (previous, binary, model, mmproj)):
        parser.error("All model and reference files must exist")
    if output.exists():
        parser.error("Refusing to overwrite an experiment result")
    original = json.loads(previous.read_text(encoding="utf-8"))
    if original.get("experiment") != "qwen2vl-2b-q4-caption-shadow-12-v1":
        parser.error("Expected fixed previously evaluated 12-image sample")
    images = previous.parent / (previous.stem + "-images")
    if not images.is_dir():
        parser.error("Expected the frozen original local image copies")
    env = os.environ.copy()
    if os.name == "posix":
        env["LD_LIBRARY_PATH"] = (
            str(binary.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        )
    rows: list[dict] = []
    for row in original["rows"]:
        image = images / f"{row['id']}.png"
        if not image.is_file():
            parser.error("A fixed image is missing")
        cmd = [
            str(binary), "-m", str(model), "--mmproj", str(mmproj),
            "--image", str(image), "-p", PROMPT, "-ngl", "99",
            "--mmproj-offload", "-c", "4096", "-t", "6", "-n", "130", "--temp", "0",
        ]
        start = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               env=env, timeout=90, check=False)
            result = {
                "exit_code": p.returncode,
                "seconds": round(time.monotonic() - start, 3),
                "raw_text": p.stdout[-4000:],
                "text": parse_ocr_output(p.stdout) if p.returncode == 0 else "",
                "stderr_tail": p.stderr[-500:],
            }
        except subprocess.TimeoutExpired:
            result = {
                "exit_code": None, "seconds": round(time.monotonic() - start, 3),
                "raw_text": "", "text": "", "error": "timeout 90 seconds",
            }
        rows.append({
            "id": row["id"], "visibility": row["visibility"],
            "reference": row["reference"], **result,
        })
        print("image", row["id"], "output", repr(result["text"])[:90],
              "seconds", result["seconds"], flush=True)

    report = {
        "experiment": "local-vlm-ocr-only-prompt-12-v1",
        "model_file": model.name,
        "mmproj_file": mmproj.name,
        "sample_hash": hash_file(previous),
        "model_sha256": hash_file(model), "mmproj_sha256": hash_file(mmproj),
        "prompt": PROMPT, "metrics": evaluate(rows),
        "total_seconds": round(sum(row["seconds"] for row in rows), 3),
        "rows": rows,
        "limitations": [
            "Assistant-authored non-independent reference labels.",
            "Prompt chosen after inspecting results of earlier combined-prompt run.",
            "No retraining, reindexing, or retrieval A/B; no production changes.",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print("metrics", json.dumps(report["metrics"], ensure_ascii=False),
          "file", output)
    return 0 if all(row["exit_code"] == 0 for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
