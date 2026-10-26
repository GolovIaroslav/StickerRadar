"""Local Qwen2-VL caption/OCR shadow benchmark; NEVER writes the media database.

A fixed-seed, stratified 8-clear/4-no-text assistant-annotated sample is scored
only AFTER producing predictions from original local images. This is not human
ground truth and does not establish production retrieval improvement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import subprocess
import time
from pathlib import Path

from PIL import Image

from app.ocr import normalize_text

SEED = 20261026
PROMPT = (
    "Analyze this Telegram sticker. Output concise JSON with keys visible_text, "
    "visual_scene, emotion, conversational_intent, humor_context, uncertainty. "
    "Copy visible Russian or English text exactly when readable; do not invent words. "
    "Explain the reaction conveyed by the sticker, not just generic objects."
)


def select_sample(items: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    candidates = [rng.sample([x for x in items if x["visibility"] == kind], count)
                  for kind, count in (("clear", 8), ("no_text", 4))]
    return [x for group in candidates for x in group]


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, dp[j] + 1, dp[j - 1] + (ca != cb)))
        dp = nxt
    return dp[-1]


def extract_response(stdout: str) -> dict:
    start, end = stdout.find("{"), stdout.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        payload = json.loads(stdout[start:end + 1])
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def summary(rows: list[dict]) -> dict:
    clear = [x for x in rows if x["visibility"] == "clear"]
    blanks = [x for x in rows if x["visibility"] == "no_text"]
    output: dict = {"clear": len(clear), "no_text": len(blanks)}
    for method in ("model_text", "stored_ocr"):
        distances, total = 0, 0
        exact = 0
        for x in clear:
            ref = normalize_text(x["reference"])
            prediction = normalize_text(x[method])
            distances += edit_distance(ref, prediction)
            total += len(ref)
            exact += prediction == ref
        output[method] = {
            "exact_clear": exact,
            "weighted_CER_clear": round(distances / total, 5) if total else None,
            "blank_correct": sum(not normalize_text(x[method]) for x in blanks),
        }
    return output


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_inference(binary: Path, model: Path, mmproj: Path, png: Path) -> dict:
    cmd = [
        str(binary), "-m", str(model), "--mmproj", str(mmproj),
        "--image", str(png), "-p", PROMPT, "-ngl", "99",
        "--mmproj-offload", "-c", "4096", "-t", "6",
        "-n", "170", "--temp", "0",
    ]
    env = os.environ.copy()
    if os.name == "posix":
        prior = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = str(binary.parent) + (os.pathsep + prior if prior else "")
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env=env, timeout=90, check=False)
        return {
            "seconds": round(time.monotonic() - started, 3),
            "exit_code": proc.returncode,
            "raw_prediction": proc.stdout[-10000:],
            "stderr_tail": proc.stderr[-500:],
            "parsed": extract_response(proc.stdout) if proc.returncode == 0 else {},
        }
    except subprocess.TimeoutExpired:
        return {
            "seconds": round(time.monotonic() - started, 3),
            "exit_code": None, "error": "timeout 90s", "parsed": {},
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("db-snapshot", "assistant-reference", "model", "mmproj", "binary", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    a = parser.parse_args()
    db_path, reference, model, mmproj, binary, output = [
        getattr(a, name).resolve() for name in (
            "db_snapshot", "assistant_reference", "model", "mmproj", "binary", "output"
        )
    ]
    if any(not p.is_file() for p in (db_path, reference, model, mmproj, binary)):
        parser.error("All inputs must exist before any inference")
    if output.exists():
        parser.error("Refusing to overwrite result file")
    if not os.access(binary, os.X_OK):
        parser.error("Local llama.cpp binary is not executable")
    imgdir = output.parent / (output.stem + "-images")
    if imgdir.exists():
        parser.error("Refusing to overwrite local image copies")

    reference_data = json.loads(reference.read_text(encoding="utf-8"))
    if reference_data.get("reference_origin") != "assistant-visual-not-independent-human":
        parser.error("Expected the frozen assistant-annotated visual reference only")
    cases = select_sample(reference_data["items"])

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            parser.error("SQLite snapshot integrity check failed")
        data = {
            x["id"]: conn.execute(
                "SELECT local_path, sticker_format, ocr_text FROM media_items WHERE id=?",
                (x["id"],),
            ).fetchone()
            for x in cases
        }
    if any(v is None or not v[0] or v[1] != "static"
           or not Path(v[0]).is_file() for v in data.values()):
        parser.error("Expected 12 locally accessible static stickers")
    imgdir.mkdir(mode=0o700)
    rows = []
    for x in cases:
        mid = x["id"]
        with Image.open(data[mid][0]) as image:
            png = imgdir / f"{mid}.png"
            image.convert("RGB").save(png)
        result = run_inference(binary, model, mmproj, png)
        rows.append({
            "id": mid, "visibility": x["visibility"],
            "reference": x["label"], "stored_ocr": data[mid][2] or "",
            "model_text": str(result["parsed"].get("visible_text", "")),
            "intent": result["parsed"].get("conversational_intent", ""),
            "scene": result["parsed"].get("visual_scene", ""),
            "humor_context": result["parsed"].get("humor_context", ""),
            "seconds": result["seconds"], "exit_code": result["exit_code"],
            "raw_prediction": result.get("raw_prediction", ""),
            "error": result.get("error", ""),
            "stderr_tail": result.get("stderr_tail", ""),
        })
        print("sample", mid, x["visibility"], "ok" if result["parsed"] else "invalid",
              "seconds", result["seconds"], flush=True)

    report = {
        "experiment": "qwen2vl-2b-q4-caption-shadow-12-v1",
        "input_reference_origin": reference_data["reference_origin"],
        "selection": "fixed-seed 8 clear + 4 no-text; not a population sample",
        "labels_not_used_in_model_prompt": True,
        "prompt": PROMPT,
        "snapshot_sha256": hash_file(db_path),
        "reference_sha256": hash_file(reference),
        "model_sha256": hash_file(model),
        "mmproj_sha256": hash_file(mmproj),
        "binary_sha256": hash_file(binary),
        "output": str(output),
        "metrics": summary(rows),
        "total_inference_seconds": round(sum(x["seconds"] for x in rows), 3),
        "rows": rows,
        "limitations": [
            "All references made by previous assistant, not independent human experts.",
            "12 selected static stickers only; no GIF, mixed-script or random full population.",
            "The sample was stratified by assistant visual labels, not actual OCR confidence.",
            "No retrieval A/B, so no claim of increased RU/EN Recall.",
            "Model raw outputs may contain hallucinated or truncated text.",
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("final", json.dumps({"metrics": report["metrics"],
                               "seconds": report["total_inference_seconds"],
                               "output": str(output)}, ensure_ascii=False))
    return 0 if all(x["exit_code"] == 0 for x in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
