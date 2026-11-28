"""
app/scanner.py — metadata sync, media downloads, and preview extraction.

Usage:
    python -m app.scanner --metadata-only [--limit N]
    python -m app.scanner --download [--limit N]
    python -m app.scanner --preview [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from app import config, db, media_store, preview
from app.tg_user import GifDoc, StickerDoc, TgUserClient


def _upsert_sticker(doc: StickerDoc, *, is_installed: bool = False,
                    is_favorite: bool = False, is_recent: bool = False) -> None:
    sm = doc.set_meta
    db.upsert_media_item(
        tg_document_id=doc.tg_document_id,
        access_hash=doc.access_hash,
        file_reference=doc.file_reference,
        media_kind="sticker",
        sticker_format=doc.sticker_format,
        mime_type=doc.mime_type,
        file_ext=doc.file_ext,
        emoji=doc.emoji,
        set_id=str(sm.id) if sm else None,
        set_access_hash=str(sm.access_hash) if sm else None,
        set_short_name=sm.short_name if sm else None,
        set_title=sm.title if sm else None,
        is_installed=is_installed,
        is_favorite=is_favorite,
        is_recent=is_recent,
        is_saved_gif=False,
    )


def _upsert_gif(doc: GifDoc) -> None:
    db.upsert_media_item(
        tg_document_id=doc.tg_document_id,
        access_hash=doc.access_hash,
        file_reference=doc.file_reference,
        media_kind="gif",
        sticker_format=None,
        mime_type=doc.mime_type,
        file_ext=doc.file_ext,
        emoji=None,
        set_id=None,
        set_access_hash=None,
        set_short_name=None,
        set_title=None,
        is_installed=False,
        is_favorite=False,
        is_recent=False,
        is_saved_gif=True,
    )


async def _run_metadata_sync(limit: int | None, client: TgUserClient | None = None) -> None:
    config.ensure_dirs()
    db.get_conn()

    async def _sync(c: TgUserClient) -> None:
        installed_ids: set[str] = set()
        favorite_ids: set[str] = set()
        recent_ids: set[str] = set()
        saved_gif_ids: set[str] = set()

        sets = await c.get_installed_sticker_sets()
        if limit is not None:
            sets = sets[:limit]
        for i, set_meta in enumerate(sets, start=1):
            pack_hash = int(getattr(set_meta, "hash", 0) or 0)
            cache_key = f"installed_pack_hash:{set_meta.id}" if pack_hash else None
            fingerprint = f"{pack_hash}:{set_meta.count}"
            if cache_key and db.get_app_state(cache_key) == fingerprint:
                cached_ids = db.list_installed_pack_ids(str(set_meta.id))
                if len(cached_ids) == set_meta.count:
                    installed_ids.update(cached_ids)
                    print(f"Pack {i}/{len(sets)}: {set_meta.title!r} (unchanged, skipped)")
                    continue
            print(f"Pack {i}/{len(sets)}: {set_meta.title!r} ({set_meta.count} stickers)")
            docs = await c.get_sticker_set_documents(set_meta)
            if set_meta.count > 0 and not docs:
                raise RuntimeError(
                    f"Sticker pack {set_meta.short_name!r} unexpectedly returned no documents; "
                    "source flags will not be cleared"
                )
            if len(docs) < set_meta.count:
                raise RuntimeError(
                    f"Sticker pack {set_meta.short_name!r} incomplete: "
                    f"received {len(docs)} of {set_meta.count} documents; "
                    "source flags will not be cleared"
                )
            for doc in docs:
                _upsert_sticker(doc, is_installed=True)
                installed_ids.add(doc.tg_document_id)
            if cache_key:
                db.set_app_state(cache_key, fingerprint)

        print("Syncing favorite stickers…")
        favs = await c.get_favorite_stickers()
        for doc in favs:
            _upsert_sticker(doc, is_favorite=True)
            favorite_ids.add(doc.tg_document_id)
        print(f"  {len(favs)} favorites synced")

        print("Syncing recent stickers…")
        recents = await c.get_recent_stickers()
        for doc in recents:
            _upsert_sticker(doc, is_recent=True)
            recent_ids.add(doc.tg_document_id)
        print(f"  {len(recents)} recents synced")

        print("Syncing saved GIFs…")
        gifs = await c.get_saved_gifs()
        for doc in gifs:
            _upsert_gif(doc)
            saved_gif_ids.add(doc.tg_document_id)
        print(f"  {len(gifs)} GIFs synced")

        # A limited scan is not a complete inventory. Never use it to remove
        # installed-pack membership for packs that were not inspected.
        db.clear_stale_source_flags(
            installed_ids, favorite_ids, recent_ids, saved_gif_ids,
            clear_installed=limit is None,
        )

    if client is not None:
        await _sync(client)
    else:
        async with TgUserClient(config.TG_API_ID, config.TG_API_HASH, config.SESSION_PATH) as c:
            await _sync(c)

    counts = db.get_status_counts()
    print("\n── Sync complete ──────────────────────────────")
    print(f"  Total media items : {counts['total']}")
    print(f"  Downloaded        : {counts['downloaded']}")
    print(f"  Previewed         : {counts['previewed']}")
    print(f"  Embedded          : {counts['embedded']}")
    print(f"  Failed            : {counts['failed']}")
    print("───────────────────────────────────────────────")


async def _run_download(limit: int | None, client: TgUserClient | None = None) -> None:
    config.ensure_dirs()
    db.get_conn()

    rows = db.list_pending_downloads(limit if limit is not None else 10 ** 9)
    total = len(rows)
    if not total:
        print("No pending downloads.")
        _print_counts()
        return

    sem = asyncio.Semaphore(config.SCAN_CONCURRENCY)

    async def _download(c: TgUserClient) -> None:
        tasks = [
            media_store.download_one(
                c, row, sem, label=f"File {i}/{total}: {row['tg_document_id']}"
            )
            for i, row in enumerate(rows, start=1)
        ]
        await asyncio.gather(*tasks)

    if client is not None:
        await _download(client)
    else:
        async with TgUserClient(config.TG_API_ID, config.TG_API_HASH, config.SESSION_PATH) as c:
            await _download(c)

    _print_counts()


def _run_ocr(limit: int | None) -> None:
    from pathlib import Path
    from app import ocr as ocr_mod

    config.ensure_dirs()
    db.get_conn()

    if not ocr_mod.is_available():
        print(
            f"OCR skipped — backend '{config.OCR_BACKEND}' is not available. "
            f"To enable it: {ocr_mod.backend_install_hint()}"
        )
        return

    effective_backend = ocr_mod.effective_backend_name()
    if effective_backend == "ppocrv5-eslav":
        _run_ppocr_stage(limit)
        return
    if effective_backend and effective_backend != config.OCR_BACKEND.lower():
        print(
            f"OCR primary backend '{config.OCR_BACKEND}' is unavailable; using '{effective_backend}' instead."
        )
    backend_name, model_ref, pipeline_version = ocr_mod.current_provenance(effective_backend)

    rows = db.list_pending_ocr(limit if limit is not None else 10 ** 9)
    total = len(rows)
    if not total:
        print("No pending OCR.")
        _print_counts()
        return

    print(f"Running OCR on {total} items …")
    done = skipped = 0
    for i, row in enumerate(rows, start=1):
        media_id = row["id"]
        frames = db.list_frames_for_media(media_id)
        if not frames:
            db.mark_ocr_failed(media_id, "no preview frames available for OCR")
            skipped += 1
            continue

        frame_inputs = [(frame, Path(frame["preview_path"])) for frame in frames]
        existing_pairs = [(frame, path) for frame, path in frame_inputs if path.exists()]
        if not existing_pairs:
            db.mark_ocr_failed(media_id, "preview frames missing (re-run preview stage)")
            skipped += 1
            continue
        if len(existing_pairs) != len(frame_inputs):
            db.mark_ocr_failed(media_id, "preview frames missing (partial frame set)")
            skipped += 1
            continue

        try:
            results = ocr_mod.ocr_frames_with_provenance([path for _, path in existing_pairs])
            norm_parts: list[str] = []
            for (frame, _path), result in zip(existing_pairs, results, strict=True):
                raw, norm, conf = result.raw_text, result.norm_text, result.confidence
                frame_backend, frame_model_ref, frame_pipeline_version = ocr_mod.current_provenance(result.backend)
                db.upsert_frame_ocr(
                    frame["id"],
                    raw,
                    norm,
                    conf,
                    backend=frame_backend,
                    model_ref=frame_model_ref,
                    pipeline_version=frame_pipeline_version,
                )
                if norm.strip():
                    norm_parts.append(norm)
            # Keep the configured hybrid pipeline identity on the media row. The
            # frame rows above carry the actual final source used for statistics.
            db.mark_ocr_ok(
                media_id,
                " ".join(norm_parts) if norm_parts else "",
                backend=backend_name,
                model_ref=model_ref,
                pipeline_version=pipeline_version,
            )
            done += 1
        except Exception as exc:
            db.mark_ocr_failed(media_id, str(exc)[:200])
            print(f"  OCR ERROR {media_id}: {exc}")
            continue

        if i % 100 == 0 or i == total:
            print(f"  OCR {i}/{total}  (text found: {done}, no-preview: {skipped}) …")

    _print_counts()



def _run_ppocr_stage(limit: int | None) -> None:
    """OCR previews in bounded batches, not one Paddle subprocess per sticker."""
    from pathlib import Path
    from app.ocr import current_provenance, normalize_text
    from app.shadow_ocr import run_ppocr_worker

    rows = db.list_pending_ocr(limit if limit is not None else 10 ** 9)
    backend, model_ref, pipeline_version = current_provenance("ppocrv5-eslav")
    if not rows:
        print("No pending PP-OCR.")
        return

    completed = failed = 0
    # Paddle model initialization costs several seconds per child process;
    # reuse each load across a bounded batch of media (up to 300 frames).
    batch_size = 60
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        pending = []
        frame_paths = []
        for row in batch:
            frames = db.list_frames_for_media(row["id"])
            pairs = [(frame, Path(frame["preview_path"])) for frame in frames]
            if not pairs or not all(path.is_file() for _frame, path in pairs):
                db.mark_ocr_failed(row["id"], "preview frames missing for PP-OCR")
                failed += 1
                continue
            pending.append((row["id"], pairs))
            frame_paths.extend(path for _frame, path in pairs)

        if frame_paths:
            try:
                results = run_ppocr_worker(frame_paths)
                if len(results) != len(frame_paths):
                    raise RuntimeError("PP-OCR returned incorrect frame count")
            except Exception as exc:
                for media_id, _pairs in pending:
                    db.mark_ocr_failed(media_id, f"PP-OCR batch failed: {str(exc)[:160]}")
                    failed += 1
                continue

            offset = 0
            for media_id, pairs in pending:
                selected = results[offset:offset + len(pairs)]
                offset += len(pairs)
                if any(result.error for result in selected):
                    db.mark_ocr_failed(media_id, "PP-OCR worker reported a frame error")
                    failed += 1
                    continue
                parts = []
                for (frame, _path), result in zip(pairs, selected, strict=True):
                    norm = normalize_text(result.text)
                    confidence = sum(result.scores) / len(result.scores) if result.scores else 0.0
                    db.upsert_frame_ocr(
                        frame["id"], result.text, norm, confidence,
                        backend=backend, model_ref=model_ref,
                        pipeline_version=pipeline_version,
                    )
                    if norm:
                        parts.append(norm)
                db.mark_ocr_ok(
                    media_id, " ".join(parts), backend=backend,
                    model_ref=model_ref, pipeline_version=pipeline_version,
                )
                completed += 1
        print(f"PP-OCR {min(start + len(batch), len(rows))}/{len(rows)}")
    print(f"PP-OCR complete: {completed} completed, {failed} failed")
    _print_counts()


def _run_ocr_text_embed(limit: int | None) -> None:
    config.ensure_dirs()
    db.get_conn()

    from app.embeddings import get_shared_embedder

    embedder = get_shared_embedder()
    rows = db.list_media_missing_text_embeddings(embedder.model_name, limit if limit is not None else 10 ** 9)
    total = len(rows)
    if not total:
        print("No pending OCR-text embeddings.")
        return

    print(f"Embedding OCR text for {total} items …")
    done = 0
    failed = 0
    for i, row in enumerate(rows, start=1):
        media_id = row["id"]
        print(f"OCR-text embed {i}/{total}: {row['tg_document_id']}")
        try:
            text = (row["ocr_text"] or "").strip()
            encode_caption = getattr(embedder, "embed_document_text", embedder.embed_text)
            text_vec = encode_caption(text)
            db.upsert_media_text_embedding(
                media_id=media_id,
                model_name=embedder.model_name,
                dim=len(text_vec),
                vector_bytes=text_vec.tobytes(),
                source_text=text,
            )
            done += 1
        except Exception as exc:
            failed += 1
            print(f"  OCR-text embed failed: {exc}")
    print(f"OCR-text embedding complete: ok={done}, failed={failed}")


def _run_text_embed_backfill(limit: int | None) -> None:
    """Embed persisted OCR text with the optional dedicated text branch."""
    config.ensure_dirs()
    db.get_conn()

    if not config.TEXT_EMBED_ENABLED:
        print("Text embedding branch is disabled (set TEXT_EMBED_ENABLED=true).")
        return

    from app.text_embed import get_shared_text_embedder

    embedder = get_shared_text_embedder()
    model_name = embedder.model_id()
    rows = db.list_media_missing_text_embeddings(model_name, limit if limit is not None else 10 ** 9)
    total = len(rows)
    if not total:
        print(f"No pending text-embedding backfill for {model_name}.")
        return

    print(f"Backfilling OCR text with {model_name}: {total} items …")
    done = 0
    failed = 0
    batch_size = 32
    for start in range(0, total, batch_size):
        batch = rows[start : start + batch_size]
        texts = [(row["ocr_text"] or "").strip() for row in batch]
        try:
            vectors = embedder.embed_texts(texts, is_query=False)
            for row, text, vector in zip(batch, texts, vectors, strict=True):
                db.upsert_media_text_embedding(
                    media_id=row["id"],
                    model_name=model_name,
                    dim=len(vector),
                    vector_bytes=vector.tobytes(),
                    source_text=text,
                )
            done += len(batch)
        except Exception as exc:
            failed += len(batch)
            print(f"  Text-embedding batch failed ({start + 1}-{start + len(batch)}): {exc}")
        print(f"  Text-embed backfill {min(start + len(batch), total)}/{total} …")
    print(f"Text-embedding backfill complete: ok={done}, failed={failed}")


def _run_embed(limit: int | None, keep_previews: bool = False) -> None:
    config.ensure_dirs()
    db.get_conn()

    rows = db.list_pending_embeddings(limit if limit is not None else 10 ** 9)
    total = len(rows)
    if not total:
        print("No pending embeddings.")
        _print_counts()
        return

    from app.embeddings import get_shared_embedder
    from app.preview import delete_previews
    from pathlib import Path

    embedder = get_shared_embedder()
    try:
        embedder.embed_text("warmup")
    except Exception as exc:
        print(f"  Model failed to load — aborting embed run:\n  {exc}")
        return

    print(f"Embedding {total} items …")

    done = 0
    freed = 0
    for row in rows:
        media_id = row["id"]
        frames = db.list_frames_for_media(media_id)
        if not frames:
            db.mark_embed_failed(media_id, "no frames")
            continue

        paths = [Path(f["preview_path"]) for f in frames]
        if not all(p.exists() for p in paths):
            db.mark_embed_failed(media_id, "preview frames missing (re-run preview stage)")
            continue

        try:
            vecs = embedder.embed_images(paths)
            for frame, vec in zip(frames, vecs):
                db.upsert_frame_embedding(
                    frame_id=frame["id"],
                    model_name=embedder.model_name,
                    dim=len(vec),
                    vector_bytes=vec.tobytes(),
                )

            ocr_text = (row["ocr_text"] or "").strip()
            if row["ocr_status"] == "ok" and ocr_text:
                encode_caption = getattr(embedder, "embed_document_text", embedder.embed_text)
                text_vec = encode_caption(ocr_text)
                db.upsert_media_text_embedding(
                    media_id=media_id,
                    model_name=embedder.model_name,
                    dim=len(text_vec),
                    vector_bytes=text_vec.tobytes(),
                    source_text=ocr_text,
                )

            db.mark_embed_ok(media_id)
            if not keep_previews:
                freed += delete_previews(media_id)
        except Exception as exc:
            db.mark_embed_failed(media_id, str(exc)[:200])
            print(f"  ERROR {media_id}: {exc}")
            continue

        done += 1
        if done % 50 == 0 or done == total:
            print(f"  Embedded {done}/{total} …")

    if freed and not keep_previews:
        print(f"  Freed {freed / 1024 / 1024:.1f} MB of preview frames.")

    _print_counts()


def _run_preview(limit: int | None) -> None:
    config.ensure_dirs()
    db.get_conn()
    ffmpeg = config.require_ffmpeg()

    # Rebuilding an entire media library can exhaust disk space unexpectedly.
    # Require an explicit command rather than deleting thousands of frames.
    current_fc = str(config.FRAME_COUNT)
    stored_fc = db.get_app_state("frame_count")
    if stored_fc is not None and stored_fc != current_fc:
        raise RuntimeError(
            f"FRAME_COUNT changed from {stored_fc} to {current_fc}. "
            "Run 'python -m app sync --reindex' explicitly to rebuild previews."
        )

    rows = db.list_pending_previews(limit if limit is not None else 10 ** 9)
    total = len(rows)
    if not total:
        print("No pending previews.")
        db.set_app_state("frame_count", current_fc)
        _print_counts()
        return

    done = 0
    with ThreadPoolExecutor(max_workers=config.SCAN_CONCURRENCY) as pool:
        futures = {
            pool.submit(preview.extract_previews, row, ffmpeg): (i, row)
            for i, row in enumerate(rows, start=1)
        }
        for fut in as_completed(futures):
            i, row = futures[fut]
            done += 1
            fmt = row["sticker_format"] or row["mime_type"]
            print(f"Preview {done}/{total}: [{fmt}] {row['tg_document_id']}")
            exc = fut.exception()
            if exc:
                print(f"  ERROR: {exc}")

    db.set_app_state("frame_count", current_fc)
    _print_counts()


def _print_counts() -> None:
    counts = db.get_status_counts()
    print("\n── Status ──────────────────────────────────────")
    print(f"  Total         : {counts['total']}")
    print(f"  Downloaded    : {counts['downloaded']}")
    print(f"  Previewed     : {counts['previewed']}")
    print(f"  Embedded      : {counts['embedded']}")
    print(f"  Failed        : {counts['failed']}")
    print("────────────────────────────────────────────────")


def main() -> None:
    parser = argparse.ArgumentParser(description="StickerRadar scanner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--metadata-only",
        action="store_true",
        help="Sync metadata only (no file downloads)",
    )
    group.add_argument(
        "--download",
        action="store_true",
        help="Download pending media files",
    )
    group.add_argument(
        "--preview",
        action="store_true",
        help="Extract preview frames for downloaded media",
    )
    group.add_argument(
        "--ocr",
        action="store_true",
        help="Run OCR on preview frames (needs: uv add easyocr)",
    )
    group.add_argument(
        "--embed",
        action="store_true",
        help="Compute CLIP embeddings for preview frames",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N items",
    )
    args = parser.parse_args()

    try:
        if args.metadata_only:
            asyncio.run(_run_metadata_sync(args.limit))
        elif args.download:
            asyncio.run(_run_download(args.limit))
        elif args.preview:
            _run_preview(args.limit)
        elif args.ocr:
            _run_ocr(args.limit)
        else:
            _run_embed(args.limit)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)
    finally:
        db.close()


if __name__ == "__main__":
    main()
