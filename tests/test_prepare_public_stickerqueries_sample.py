"""Pinned external human queries must be chosen before model scores are known."""
import csv
import io

import pytest

from scripts.prepare_public_stickerqueries_sample import select


def fake_csv():
    s = io.StringIO()
    out = csv.DictWriter(s, fieldnames=["sticker_id", "labeled_queries"])
    out.writeheader()
    for fmt, count in (("png", 578), ("gif", 228), ("webm", 309)):
        for i in range(count):
            out.writerow({
                "sticker_id": f"{101000000000+i+1000*['png','gif','webm'].index(fmt)}.{fmt}",
                "labeled_queries": "feels happy, good job, congratulations, thanks a lot",
            })
    return s.getvalue().encode("utf-8")


def test_public_sample_fixed_balanced_and_language_explicit():
    raw = fake_csv()
    first = select(raw, count_per_format=5)
    second = select(raw, count_per_format=5)
    assert first == second
    assert first["total_csv_rows"] == 1115
    assert first["source_revision"]
    assert first["selected_stickers"] == 15
    assert first["selected_queries"] == 30
    assert len({r["sticker_id"] for r in first["items"]}) == 15
    assert {fmt: sum(row["format"] == fmt for row in first["items"])
            for fmt in ("png","gif","webm")} == {"png": 5, "gif": 5, "webm": 5}
    assert all(len(row["queries"]) == 2 and len(set(row["queries"])) == 2
               for row in first["items"])
    assert "not the only relevant result" in " ".join(first["limitations"])


@pytest.mark.parametrize("problem", ["missing", "duplicate", "path", "one_query"])
def test_invalid_or_changed_source_fails_closed(problem):
    s = io.StringIO(fake_csv().decode())
    rows = list(csv.DictReader(s))
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows[1]["sticker_id"] = rows[0]["sticker_id"]
    elif problem == "path":
        rows[2]["sticker_id"] = "../a.png"
    elif problem == "one_query":
        for row in rows:
            if row["sticker_id"].endswith(".gif"):
                row["labeled_queries"] = "only query"
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["sticker_id","labeled_queries"])
    writer.writeheader()
    writer.writerows(rows)
    with pytest.raises(ValueError):
        select(buffer.getvalue().encode(), count_per_format=4)


def test_fixed_subset_source_hash_is_preserved():
    raw = fake_csv()
    a = select(raw, count_per_format=3)
    b = select(raw + b"\n", count_per_format=3)
    assert a["source_csv_sha256"] != b["source_csv_sha256"]
    assert a["items"] == b["items"]
