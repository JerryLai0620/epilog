"""Optional lazy fastembed passage embedding support."""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from .vectors import (
    EMBED_DIM,
    EMBED_MODEL,
    EMBED_VIEWS,
    episode_text,
    episode_view_texts,
    save_embedding,
    save_view_embedding,
    text_hash,
)


def load_model(model_name: str = EMBED_MODEL):
    try:
        from fastembed import TextEmbedding
    except ImportError:
        return None
    try:
        return TextEmbedding(model_name=model_name)
    except ValueError as exc:
        if model_name != EMBED_MODEL or "not supported" not in str(exc):
            raise
        from fastembed.common.model_description import ModelSource, PoolingType

        TextEmbedding.add_custom_model(
            model=EMBED_MODEL,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=EMBED_MODEL),
            dim=EMBED_DIM,
            model_file="onnx/model.onnx",
        )
        return TextEmbedding(model_name=model_name)


def embed_texts(
    texts: Sequence[str],
    *,
    model: Any = None,
    model_name: str = EMBED_MODEL,
    batch_size: int = 16,
    prefix: str = "passage: ",
) -> list[list[float]] | None:
    if not texts:
        return []
    engine = model if model is not None else load_model(model_name)
    if engine is None:
        return None
    documents = [prefix + str(text) for text in texts]
    try:
        vectors = list(engine.embed(documents, batch_size=max(1, batch_size)))
    except TypeError:
        vectors = list(engine.embed(documents))
    return [[float(value) for value in vec] for vec in vectors]


def _has_view_table(conn: Any) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episode_view_embeddings'"
        ).fetchone()
        return row is not None
    except Exception:  # noqa: BLE001
        return False


def embed_missing(
    conn: Any,
    rows: Iterable[Any],
    *,
    model_name: str = EMBED_MODEL,
    limit: int | None = None,
    now: str | None = None,
    dry_run: bool = False,
    allowed: Iterable[str] | None = None,
    force: bool = False,
    batch_size: int = 16,
    views: Sequence[str] = EMBED_VIEWS,
) -> dict:
    gate = {str(i) for i in allowed} if allowed is not None else None
    has_views = _has_view_table(conn)
    active_views = tuple(str(v) for v in views if v) if has_views else ()
    deferred = 0
    # Each entry: (episode_id, need_legacy_text_and_hash | None, [(view, text, digest), ...])
    pending: list[tuple[str, tuple[str, str] | None, list[tuple[str, str, str]]]] = []
    skipped = 0

    for row in rows:
        item = dict(row)
        episode_id = str(item.get("id") or "")
        if not episode_id:
            continue
        if gate is not None and episode_id not in gate:
            deferred += 1
            continue
        view_map = episode_view_texts(item)
        full_text = view_map.get("full") or episode_text(item)
        full_digest = text_hash(full_text)

        need_legacy: tuple[str, str] | None = (full_text, full_digest)
        if not force:
            prior = conn.execute(
                "SELECT model, text_hash FROM episode_embeddings WHERE episode_id=?",
                (episode_id,),
            ).fetchone()
            if prior is not None and str(prior[0]) == model_name and str(prior[1]) == full_digest:
                need_legacy = None

        need_views: list[tuple[str, str, str]] = []
        if active_views:
            existing_views: dict[str, str] = {}
            if not force:
                for vrow in conn.execute(
                    "SELECT view, text_hash FROM episode_view_embeddings WHERE episode_id=? AND model=?",
                    (episode_id, model_name),
                ).fetchall():
                    existing_views[str(vrow[0])] = str(vrow[1] or "")
            for vname in active_views:
                vtext = view_map.get(vname) or full_text
                vdigest = text_hash(vtext)
                if not force and existing_views.get(vname) == vdigest:
                    continue
                need_views.append((vname, vtext, vdigest))

        if need_legacy is None and not need_views:
            skipped += 1
            continue
        pending.append((episode_id, need_legacy, need_views))

    if limit is not None and int(limit) >= 0:
        pending = pending[: int(limit)]
    if not pending:
        return {
            "embedded": 0,
            "views_embedded": 0,
            "skipped": skipped,
            "deferred": deferred,
            "unavailable": False,
        }
    if dry_run:
        return {
            "embedded": 0,
            "would_embed": len(pending),
            "skipped": skipped,
            "deferred": deferred,
            "unavailable": False,
        }

    engine = load_model(model_name)
    if engine is None:
        return {
            "embedded": 0,
            "views_embedded": 0,
            "skipped": skipped,
            "deferred": deferred,
            "unavailable": True,
        }

    # Deduplicate identical strings across episodes/views so short episodes with
    # identical event & full texts only run ONNX inference once.
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for _eid, legacy_pair, view_items in pending:
        if legacy_pair is not None:
            ltext = legacy_pair[0]
            if ltext not in text_to_idx:
                text_to_idx[ltext] = len(unique_texts)
                unique_texts.append(ltext)
        for _vname, vtext, _vdigest in view_items:
            if vtext not in text_to_idx:
                text_to_idx[vtext] = len(unique_texts)
                unique_texts.append(vtext)

    vectors = embed_texts(
        unique_texts,
        model=engine,
        model_name=model_name,
        batch_size=batch_size,
    )
    if vectors is None:
        return {
            "embedded": 0,
            "views_embedded": 0,
            "skipped": skipped,
            "deferred": deferred,
            "unavailable": True,
        }

    views_written = 0
    for episode_id, legacy_pair, view_items in pending:
        if legacy_pair is not None:
            ltext, ldigest = legacy_pair
            save_embedding(
                conn,
                episode_id,
                vectors[text_to_idx[ltext]],
                model=model_name,
                text_hash=ldigest,
                now=now,
            )
        for vname, vtext, vdigest in view_items:
            save_view_embedding(
                conn,
                episode_id,
                vname,
                vectors[text_to_idx[vtext]],
                model=model_name,
                text_hash=vdigest,
                now=now,
            )
            views_written += 1

    return {
        "embedded": len(pending),
        "views_embedded": views_written,
        "skipped": skipped,
        "deferred": deferred,
        "unavailable": False,
    }
