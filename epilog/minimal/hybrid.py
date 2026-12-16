"""Hybrid recall: parallel FTS5 + centered cosine + 1-hop typed links with RRF."""
from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from .. import links as link_layer
from ..scoring import ScoringConfig, detect_domain
from ..vectors import (
    HAS_NUMPY,
    CenteredVectors,
    center_corpus,
    center_query,
    cosine,
    load_centered_corpus,
    load_embeddings,
)
from .contracts import Evidence
from .recall import (
    DECAY_FLOOR,
    DECAY_HALF_LIFE_DAYS,
    FTS_TOP_K,
    LINK_TOP_K,
    SEMANTIC_FLOOR,
    _fts_hits,
    _fuse_and_rank,
    _link_hits,
    _rank_key,
    _semantic_hits,
    lexical_hits,
    recall,
    situation_of,
)

FTS_PREFETCH = 40
SEMANTIC_PREFETCH = 40
LINK_SEEDS = 3


def prepare_vectors(store: Any) -> tuple[Mapping[str, list[float]], list[float]]:
    try:
        return load_centered_corpus(store.conn)
    except Exception:  # noqa: BLE001
        pass
    try:
        raw = load_embeddings(store.conn)
    except Exception:  # noqa: BLE001
        return {}, []
    try:
        return center_corpus(raw)
    except (TypeError, ValueError, ZeroDivisionError):
        return {}, []


def semantic_ids(
    vectors: Mapping[str, Sequence[float]],
    query_vec: Sequence[float],
    *,
    floor: float = SEMANTIC_FLOOR,
    k: int = SEMANTIC_PREFETCH,
) -> list[tuple[str, float]]:
    if k <= 0 or not vectors or not query_vec:
        return []
    if isinstance(vectors, CenteredVectors):
        return vectors.score_query(query_vec, floor=floor, k=k)
    if HAS_NUMPY and len(vectors) >= 8:
        import numpy as _np

        q = _np.asarray(query_vec, dtype=_np.float64)
        q_dim = q.shape[0] if q.ndim == 1 else -1
        q_norm = float(_np.linalg.norm(q)) if q_dim > 0 else 0.0
        ids: list[str] = []
        rows: list[Sequence[float]] = []
        for episode_id, vec in vectors.items():
            try:
                if len(vec) != q_dim:
                    continue
            except TypeError:
                continue
            ids.append(str(episode_id))
            rows.append(vec)
        if not ids:
            return []
        if q_norm == 0.0:
            if floor <= 0.0:
                out = [(eid, 0.0) for eid in ids]
                out.sort(key=lambda pair: (-pair[1], pair[0]))
                return out[:k]
            return []
        mat = _np.asarray(rows, dtype=_np.float64)
        norms = _np.linalg.norm(mat, axis=1)
        dots = mat @ q
        denom = norms * q_norm
        with _np.errstate(divide="ignore", invalid="ignore"):
            scores_arr = _np.where(denom == 0.0, 0.0, dots / denom)
        _np.clip(scores_arr, -1.0, 1.0, out=scores_arr)
        indices = _np.flatnonzero(scores_arr >= floor)
        if indices.size == 0:
            return []
        vals = scores_arr[indices].tolist()
        scored_np = [(ids[idx], float(val)) for idx, val in zip(indices.tolist(), vals)]
        scored_np.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored_np[:k]
    scored: list[tuple[str, float]] = []
    for episode_id, vec in vectors.items():
        try:
            score = cosine(query_vec, vec)
        except ValueError:
            continue
        if score >= floor:
            scored.append((str(episode_id), score))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def linked_neighbours(
    store: Any,
    seeds: Iterable[str],
    *,
    hops: int = 1,
    max_extra: int = 3,
    min_score: float = 0.5,
) -> dict[str, float]:
    seed_ids = [str(seed) for seed in seeds if seed]
    if not seed_ids:
        return {}
    try:
        rows = link_layer.expand(
            store, seed_ids, hops=hops, max_extra=max_extra, min_score=min_score
        )
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, float] = {}
    for row in rows or ():
        episode_id = str((row or {}).get("episode_id") or "")
        if not episode_id:
            continue
        try:
            out[episode_id] = float(row.get("score") or 0.0)
        except (TypeError, ValueError):
            continue
    return out


def _candidates(
    store: Any,
    *,
    chat: str,
    limit: int,
    include_ids: Iterable[str] = (),
    include_unapproved: bool = False,
) -> list[dict]:
    kwargs = {"chat": chat, "limit": limit, "include_ids": list(include_ids)}
    try:
        accepts = "include_unapproved" in inspect.signature(store.recall_candidates).parameters
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        kwargs["include_unapproved"] = include_unapproved
    return list(store.recall_candidates(**kwargs))


def _fts_ids(
    store: Any,
    query: str,
    *,
    chat: str = "",
    limit: int = FTS_PREFETCH,
    include_unapproved: bool = False,
) -> list[tuple[str, float]]:
    fts_fn = getattr(store, "fts_recall", None)
    if fts_fn is None or limit <= 0:
        return []
    try:
        return list(
            fts_fn(query, chat=chat, limit=limit, include_unapproved=include_unapproved)
        )
    except Exception:  # noqa: BLE001
        return []


def _semantic_from_prefetched(
    pool: list[dict],
    by_id: dict[str, dict],
    prefetched: list[tuple[str, float]],
    *,
    vectors: Mapping[str, Any] | None,
    projected: Sequence[float] | None,
    semantic_floor: float,
    semantic_k: int,
    semantic_prefetch: int,
) -> list[tuple[str, float]]:
    if semantic_k <= 0 or projected is None or not vectors:
        return []
    filtered = [(eid, score) for eid, score in prefetched if eid in by_id]
    # Because `prefetched` is the global top-`semantic_prefetch` sorted by (-score, id),
    # whenever we already have at least `semantic_k` hits in `pool` OR `prefetched`
    # was not truncated by `semantic_prefetch`, no other row in `pool` can outrank them.
    if len(filtered) >= semantic_k or len(prefetched) < semantic_prefetch:
        return filtered[:semantic_k]
    return _semantic_hits(pool, vectors, projected, floor=semantic_floor, k=semantic_k)


def hybrid_recall(
    store: Any,
    query: str,
    *,
    chat: str = "",
    limit: int = 4,
    window: int = 200,
    query_vec: Sequence[float] | None = None,
    corpus: tuple[Mapping[str, Sequence[float]], Sequence[float]] | None = None,
    extra_rows: Iterable[Mapping[str, Any]] = (),
    fts_hits: Sequence[tuple[str, float]] | None = None,
    fts_k: int = FTS_TOP_K,
    fts_prefetch: int = FTS_PREFETCH,
    semantic_floor: float = SEMANTIC_FLOOR,
    semantic_k: int = 8,
    semantic_prefetch: int = SEMANTIC_PREFETCH,
    link_scores: Mapping[str, float] | None = None,
    rrf_k: int = 60,
    include_unapproved: bool = False,
    now: datetime | float | int | str | None = None,
    decay_half_life_days: float = DECAY_HALF_LIFE_DAYS,
    decay_floor: float = DECAY_FLOOR,
    scoring: ScoringConfig | None = None,
    cutoff: float | None = None,
) -> list[Evidence]:
    """Parallel FTS5 + Dense Vector recall, 1-hop link expansion, and bounded decay."""
    text = str(query or "")
    fts_lane = (
        list(fts_hits)
        if fts_hits is not None
        else _fts_ids(
            store,
            text,
            chat=chat,
            limit=fts_prefetch,
            include_unapproved=include_unapproved,
        )
    )

    vectors: Mapping[str, Sequence[float]] = {}
    projected: list[float] | None = None
    prefetched: list[tuple[str, float]] = []
    if query_vec is not None:
        vectors, mean = corpus if corpus is not None else prepare_vectors(store)
        if vectors:
            projected = center_query(query_vec, mean)
            prefetched = semantic_ids(
                vectors, projected, floor=semantic_floor, k=semantic_prefetch
            )

    include_ids = list(
        dict.fromkeys(
            [episode_id for episode_id, _ in fts_lane]
            + [episode_id for episode_id, _ in prefetched]
        )
    )
    extra_list = [dict(row) for row in extra_rows or ()]
    pool = list(
        _candidates(
            store,
            chat=chat,
            limit=window,
            include_ids=include_ids,
            include_unapproved=include_unapproved,
        )
    )
    if extra_list:
        pool.extend(extra_list)

    if not fts_lane and projected is None:
        return recall(
            pool,
            text,
            limit=limit,
            link_scores=link_scores,
            rrf_k=rrf_k,
            now=now,
            decay_half_life_days=decay_half_life_days,
            decay_floor=decay_floor,
            scoring=scoring,
            cutoff=cutoff,
        )

    cfg = scoring or ScoringConfig(
        decay_half_life_days=decay_half_life_days,
        decay_floor=decay_floor,
        rrf_k=rrf_k,
    )
    by_id = {str(row.get("id") or ""): row for row in pool}
    want_situation = situation_of(text)
    query_domain = detect_domain(text, situation_class=want_situation)

    # Single-pass lane computation (reused across seed selection and final ranking).
    lexical = lexical_hits(pool, text)
    fts = _fts_hits(pool, fts_lane, k=fts_k)
    active_vectors = vectors if projected is not None else None
    semantic = _semantic_from_prefetched(
        pool,
        by_id,
        prefetched,
        vectors=active_vectors,
        projected=projected,
        semantic_floor=semantic_floor,
        semantic_k=semantic_k,
        semantic_prefetch=semantic_prefetch,
    )

    if link_scores is None:
        first_pass = _fuse_and_rank(
            pool,
            by_id,
            want_situation=want_situation,
            query_domain=query_domain,
            lexical=lexical,
            fts=fts,
            semantic=semantic,
            links=[],
            limit=max(limit, LINK_SEEDS),
            now=now,
            cfg=cfg,
            cutoff=cutoff,
        )
        seeds = [e.episode_id for e in first_pass[:LINK_SEEDS]]
        link_scores = linked_neighbours(store, seeds)
        if not link_scores:
            return first_pass[:limit]

    if link_scores:
        missing_link_ids = [eid for eid in link_scores if str(eid) not in by_id]
        if missing_link_ids:
            include_all = list(dict.fromkeys(include_ids + missing_link_ids))
            new_pool = list(
                _candidates(
                    store,
                    chat=chat,
                    limit=window,
                    include_ids=include_all,
                    include_unapproved=include_unapproved,
                )
            )
            if extra_list:
                new_pool.extend(extra_list)
            added_rows = [row for row in new_pool if str(row.get("id") or "") not in by_id]
            pool = new_pool
            by_id = {str(row.get("id") or ""): row for row in pool}
            if added_rows:
                # Only score newly added link-expanded rows lexically, then merge.
                extra_lex = lexical_hits(added_rows, text)
                if extra_lex:
                    lexical = lexical + extra_lex
                    lexical.sort(key=lambda hit: _rank_key(hit, want_situation))
                fts = _fts_hits(pool, fts_lane, k=fts_k)
                semantic = _semantic_from_prefetched(
                    pool,
                    by_id,
                    prefetched,
                    vectors=active_vectors,
                    projected=projected,
                    semantic_floor=semantic_floor,
                    semantic_k=semantic_k,
                    semantic_prefetch=semantic_prefetch,
                )

    links = _link_hits(pool, link_scores or {}, k=LINK_TOP_K)
    return _fuse_and_rank(
        pool,
        by_id,
        want_situation=want_situation,
        query_domain=query_domain,
        lexical=lexical,
        fts=fts,
        semantic=semantic,
        links=links,
        limit=limit,
        now=now,
        cfg=cfg,
        cutoff=cutoff,
    )
