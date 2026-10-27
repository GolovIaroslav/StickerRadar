"""Prevent exact query leakage in public human-caption optimistic scenario."""
import csv
import hashlib
import io

import numpy as np
import pytest

from scripts.eval_public_human_caption_upper_bound import grade, prepare


def fixture():
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=["sticker_id", "labeled_queries"])
    w.writeheader()
    items = []
    for i in range(1115):
        name = f"{101000000000000+i}.png"
        labels = f"red cat {i}, a cat number {i}, meme, funny thing"
        w.writerow({"sticker_id": name, "labeled_queries": labels})
        if i < 48:
            items.append({
                "sticker_id": name, "format": ("png", "gif", "webm")[i % 3],
                "queries": [f"red cat {i}", f"a cat number {i}"],
            })
    raw = s.getvalue().encode("utf-8")
    sample = {"source_csv_sha256": hashlib.sha256(raw).hexdigest(),
              "selected_stickers": 48, "selected_queries": 96,
              "items": items}
    return sample, raw


def test_preparation_excludes_exact_query_terms_without_losing_doc():
    sample, raw = fixture()
    docs = prepare(sample, raw)
    assert len(docs) == 48
    assert all("red cat " not in doc["remaining_caption_text"] and
               "cat number " not in doc["remaining_caption_text"] for doc in docs)
    assert all(doc["remaining_label_count"] == 2 for doc in docs)
    with pytest.raises(ValueError, match="changed"):
        prepare(sample, raw + b"\n")


def test_missing_label_document_keeps_target_and_penalizes():
    sample, raw = fixture()
    docs = prepare(sample, raw)
    docs[0]["remaining_caption_text"] = ""
    n = len(docs)-1
    vectors = np.eye(1024, dtype=np.float32)[:n]
    queries = np.vstack([vectors[0] for _ in range(96)])
    baseline = {"metric": {"results": [
        {"query_id":i, "sticker_id":row["sticker_id"], "query":q, "target_rank":1}
        for i,(row,q) in enumerate(
            (r,q) for r in docs for q in r["held_out_queries"]
        )
    ]}}
    result = grade(docs, vectors, queries, baseline)
    assert result["summary"]["all"]["queries"] == 96
    assert result["summary"]["all"]["missing_target_caption_queries"] == 2
    assert result["rows"][0]["human_caption_rank"] == 48


def test_bad_model_vectors_and_mismatched_frozen_identity_fail():
    sample, raw = fixture()
    docs = prepare(sample, raw)
    vectors = np.eye(1024, dtype=np.float32)[:48]
    queries = np.repeat(vectors, 2, axis=0)
    base = {"metric":{"results":[
        {"query_id":i,"sticker_id":row["sticker_id"],"query":q,"target_rank":1}
        for i,(row,q) in enumerate((r,q) for r in docs for q in r["held_out_queries"])
    ]}}
    assert grade(docs, vectors, queries, base)["summary"]["all"]["caption_hits"]["1"] == 96
    with pytest.raises(ValueError, match="vector"):
        grade(docs, vectors[:4], queries, base)
    base["metric"]["results"][0]["query"] = "leaked"
    with pytest.raises(ValueError, match="identity"):
        grade(docs, vectors, queries, base)
