"""Hybrid recall: parallel FTS5 + centered cosine + 1-hop typed links with RRF."""
from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from .. import links as link_layer
from .. import query_embed
from ..query_norm import is_trivial_query, normalize_query
from ..scoring import ScoringConfig, detect_domain
from ..store import normalize_kinds, normalize_scopes
from ..vectors import (
    EMBED_DIM,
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
    SEMANTIC_TOP_K,
    _fts_hits,
    _fuse_and_rank,
    _link_hits,
    _query_concepts,
    _rank_key,
    _semantic_hits,
    lexical_hits,
    recall,
    situation_of,
)

FTS_PREFETCH = 48
SEMANTIC_PREFETCH = 48
LINK_SEEDS = 3
SMALL_CORPUS_MIN_VECTORS = 30
ADAPTIVE_Z_THRESHOLD = 1.8
ADAPTIVE_MIN_FLOOR = 0.15


def prepare_vectors(
    store: Any,
    *,
    kinds: Iterable[str] | None = None,
    allowed_scopes: Iterable[str] | None = None,
    reference_mean: Sequence[float] | None = None,
    query_reference_mean: Sequence[float] | None = None,
) -> tuple[Mapping[str, list[float]], list[float]]:
    try:
        return load_centered_corpus(
            store.conn,
            kinds=tuple(kinds) if kinds is not None else None,
            allowed_scopes=tuple(allowed_scopes) if allowed_scopes is not None else None,
            reference_mean=reference_mean,
            query_reference_mean=query_reference_mean,
        )
    except ValueError:
        raise
    except Exception:  # noqa: BLE001
        pass
    if kinds is not None or allowed_scopes is not None or reference_mean is not None or query_reference_mean is not None:
        return {}, []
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
    allowed_scopes: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> dict[str, float]:
    seed_ids = [str(seed) for seed in seeds if seed]
    if not seed_ids:
        return {}
    try:
        rows = link_layer.expand(
            store,
            seed_ids,
            hops=hops,
            max_extra=max_extra,
            min_score=min_score,
            allowed_scopes=allowed_scopes,
            kinds=kinds,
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
    allowed_scopes: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> list[dict]:
    kwargs: dict[str, Any] = {"chat": chat, "limit": limit, "include_ids": list(include_ids)}
    try:
        params = inspect.signature(store.recall_candidates).parameters
    except (TypeError, ValueError):
        params = {}
    if "include_unapproved" in params:
        kwargs["include_unapproved"] = include_unapproved
    if allowed_scopes is not None and "allowed_scopes" in params:
        kwargs["allowed_scopes"] = tuple(allowed_scopes)
    if kinds is not None and "kinds" in params:
        kwargs["kinds"] = tuple(kinds)
    return list(store.recall_candidates(**kwargs))


def _fts_ids(
    store: Any,
    query: str,
    *,
    chat: str = "",
    limit: int = FTS_PREFETCH,
    include_unapproved: bool = False,
    allowed_scopes: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> list[tuple[str, float]]:
    fts_fn = getattr(store, "fts_recall", None)
    if fts_fn is None or limit <= 0:
        return []
    kwargs: dict[str, Any] = {
        "chat": chat,
        "limit": limit,
        "include_unapproved": include_unapproved,
    }
    try:
        params = inspect.signature(fts_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if allowed_scopes is not None and "allowed_scopes" in params:
        kwargs["allowed_scopes"] = tuple(allowed_scopes)
    if kinds is not None and "kinds" in params:
        kwargs["kinds"] = tuple(kinds)
    try:
        return list(fts_fn(query, **kwargs))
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


def _resolve_raw_queries(
    text: str,
    query_vec: Sequence[float] | None,
    query_vecs: Sequence[Sequence[float]] | None,
    *,
    auto_embed: bool,
    has_corpus: bool,
) -> list[Sequence[float]]:
    if query_vecs is not None:
        return [q for q in query_vecs if q]
    if query_vec is not None:
        out: list[Sequence[float]] = [query_vec]
        if auto_embed and has_corpus and len(query_vec) == EMBED_DIM:
            norm = normalize_query(text)
            if norm.has_deframed_core and query_embed.available():
                core_v = query_embed.query_vector(norm.core)
                if core_v and len(core_v) == EMBED_DIM:
                    out.append(core_v)
        return out
    if auto_embed and has_corpus:
        return query_embed.query_vectors(text)
    return []


def _filter_adaptive_semantic(
    candidates: Sequence[tuple[str, float]],
    *,
    corroborated_ids: set[str],
    has_any_lexical_or_fts: bool,
    corroborated_floor: float,
    solo_floor: float,
    pure_semantic_floor: float,
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or not candidates:
        return []
    out: list[tuple[str, float]] = []
    for eid, score in candidates:
        if eid in corroborated_ids:
            if score >= corroborated_floor:
                out.append((eid, score))
        elif has_any_lexical_or_fts:
            if score >= solo_floor:
                out.append((eid, score))
        else:
            if score >= pure_semantic_floor:
                out.append((eid, score))
        if len(out) >= k:
            break
    return out


def hybrid_recall(
    store: Any,
    query: str,
    *,
    chat: str = "",
    allowed_scopes: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    limit: int = 4,
    window: int = 200,
    query_vec: Sequence[float] | None = None,
    query_vecs: Sequence[Sequence[float]] | None = None,
    auto_embed: bool = True,
    corpus: tuple[Mapping[str, Sequence[float]], Sequence[float]] | None = None,
    reference_mean: Sequence[float] | None = None,
    query_reference_mean: Sequence[float] | None = None,
    extra_rows: Iterable[Mapping[str, Any]] = (),
    fts_hits: Sequence[tuple[str, float]] | None = None,
    fts_k: int = FTS_TOP_K,
    fts_prefetch: int = FTS_PREFETCH,
    semantic_floor: float = SEMANTIC_FLOOR,
    semantic_k: int = SEMANTIC_TOP_K,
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
    """Parallel FTS5 + Multi-View Vector recall, 1-hop link expansion, and bounded decay."""
    text = str(query or "")
    scopes_norm = normalize_scopes(allowed_scopes, chat=chat)
    kinds_norm = normalize_kinds(kinds)
    if (scopes_norm is not None and not scopes_norm) or (kinds_norm is not None and not kinds_norm):
        return []
    if (
        is_trivial_query(text)
        and query_vec is None
        and query_vecs is None
        and fts_hits is None
        and link_scores is None
    ):
        return []
    fts_lane = (
        list(fts_hits)
        if fts_hits is not None
        else _fts_ids(
            store,
            text,
            chat=chat,
            limit=fts_prefetch,
            include_unapproved=include_unapproved,
            allowed_scopes=scopes_norm,
            kinds=kinds_norm,
        )
    )

    vectors: Mapping[str, Sequence[float]] = {}
    mean: Sequence[float] = ()
    if query_vec is not None or query_vecs is not None or auto_embed:
        vectors, mean = (
            corpus
            if corpus is not None
            else prepare_vectors(
                store,
                kinds=kinds_norm,
                allowed_scopes=scopes_norm,
                reference_mean=reference_mean,
                query_reference_mean=query_reference_mean,
            )
        )

    raw_qvecs = _resolve_raw_queries(
        text,
        query_vec,
        query_vecs,
        auto_embed=auto_embed,
        has_corpus=bool(vectors),
    )

    projected: list[float] | None = None
    prefetched: list[tuple[str, float]] = []
    use_adaptive = False
    corroborated_floor = float(semantic_floor)
    solo_floor = float(semantic_floor)
    pure_semantic_floor = float(semantic_floor)
    has_semantic_query = False

    if raw_qvecs and vectors:
        if isinstance(vectors, CenteredVectors):
            has_semantic_query = True
            corpus_n = len(vectors)
            # Small-corpus protection: < 30 vectors strictly uses pure absolute floor.
            use_adaptive = (
                corpus_n >= SMALL_CORPUS_MIN_VECTORS
                and abs(float(semantic_floor) - SEMANTIC_FLOOR) < 1e-6
            )
            fetch_floor = ADAPTIVE_MIN_FLOOR if use_adaptive else float(semantic_floor)
            prefetched, sem_mu, sem_sd = vectors.score_raw_queries(
                raw_qvecs,
                mean,
                floor=fetch_floor,
                k=semantic_prefetch,
            )
            if use_adaptive:
                corroborated_floor = max(
                    ADAPTIVE_MIN_FLOOR, sem_mu + ADAPTIVE_Z_THRESHOLD * sem_sd
                )
                solo_floor = max(float(semantic_floor), sem_mu + 2.2 * sem_sd)
                pure_semantic_floor = max(0.28, sem_mu + 3.2 * sem_sd)
                prefetched = [
                    (eid, sc) for eid, sc in prefetched if sc >= corroborated_floor
                ]
        else:
            projected = center_query(raw_qvecs[0], mean)
            has_semantic_query = True
            prefetched = semantic_ids(
                vectors, projected, floor=semantic_floor, k=semantic_prefetch
            )

    include_ids = list(
        dict.fromkeys(
            [episode_id for episode_id, _ in fts_lane]
            + [episode_id for episode_id, _ in prefetched]
        )
    )
    scopes_set = set(scopes_norm) if scopes_norm is not None else None
    kinds_set = set(kinds_norm) if kinds_norm is not None else None
    extra_list = [
        dict(row)
        for row in extra_rows or ()
        if (scopes_set is None or str(row.get("chat") or "").strip() in scopes_set)
        and (kinds_set is None or str(row.get("kind") or "").strip() in kinds_set)
    ]
    pool = list(
        _candidates(
            store,
            chat=chat,
            limit=window,
            include_ids=include_ids,
            include_unapproved=include_unapproved,
            allowed_scopes=scopes_norm,
            kinds=kinds_norm,
        )
    )
    if extra_list:
        pool.extend(extra_list)

    idf_fn = getattr(store, "corpus_idf_stats", None)
    idf_stats = idf_fn() if callable(idf_fn) else None

    cfg = scoring or ScoringConfig(
        decay_half_life_days=decay_half_life_days,
        decay_floor=decay_floor,
        rrf_k=rrf_k,
    )
    by_id = {str(row.get("id") or ""): row for row in pool}
    want_situation = situation_of(text)
    query_domain = detect_domain(text, situation_class=want_situation)

    # Single-pass lane computation (reused across seed selection and final ranking).
    lexical = lexical_hits(pool, text, idf_stats=idf_stats)
    if not fts_lane and not has_semantic_query:
        links_only = _link_hits(pool, link_scores or {}, k=LINK_TOP_K)
        return _fuse_and_rank(
            pool,
            by_id,
            want_situation=want_situation,
            query_domain=query_domain,
            lexical=lexical,
            fts=[],
            semantic=[],
            links=links_only,
            limit=limit,
            now=now,
            cfg=cfg,
            cutoff=cutoff,
        )
    fts = _fts_hits(pool, fts_lane, k=fts_k)

    def _has_unseen_entity(idf: tuple[int, Mapping[str, int]] | None) -> bool:
        if idf is None or idf[0] < 20 or not idf[1]:
            return False
        n_docs, df_map = idf
        entity_cap = max(3, int(0.05 * n_docs))
        concepts = _query_concepts(text)
        unseen = 0
        spec = 0
        for cg in concepts:
            if not cg.has_original_ascii:
                continue
            c_df = min(n_docs, sum(int(df_map.get(t, 0)) for t in cg.terms))
            if c_df <= entity_cap:
                spec += 1
            if c_df == 0 and any(tok.isascii() and len(tok) >= 4 for tok in cg.original_terms):
                unseen += 1
        return unseen >= 1 or spec >= 2

    def _compute_semantic(cur_pool: list[dict], cur_by_id: dict[str, dict], cur_lex: list, cur_fts: list) -> list[tuple[str, float]]:
        if semantic_k <= 0 or not has_semantic_query or not vectors:
            return []
        if isinstance(vectors, CenteredVectors):
            in_pool = [(eid, sc) for eid, sc in prefetched if eid in cur_by_id]
            if len(in_pool) < semantic_k and len(prefetched) >= semantic_prefetch:
                fetch_fl = corroborated_floor if use_adaptive else float(semantic_floor)
                in_pool, _, _ = vectors.score_raw_queries(
                    raw_qvecs,
                    mean,
                    floor=fetch_fl,
                    k=semantic_prefetch,
                    subset_ids=cur_by_id.keys(),
                )
            if not use_adaptive:
                return in_pool[:semantic_k]
            corroborated = {h[0].episode_id for h in cur_lex} | {eid for eid, _ in cur_fts}
            eff_pure_floor = pure_semantic_floor
            if not corroborated and _has_unseen_entity(idf_stats):
                # Hard-negative protection: when query names unseen ASCII entities with 0 lexical/FTS
                # hits anywhere in the corpus, require stronger semantic evidence.
                eff_pure_floor = max(pure_semantic_floor, 0.32)
            return _filter_adaptive_semantic(
                in_pool,
                corroborated_ids=corroborated,
                has_any_lexical_or_fts=bool(corroborated),
                corroborated_floor=corroborated_floor,
                solo_floor=solo_floor,
                pure_semantic_floor=eff_pure_floor,
                k=semantic_k,
            )
        return _semantic_from_prefetched(
            cur_pool,
            cur_by_id,
            prefetched,
            vectors=vectors if projected is not None else None,
            projected=projected,
            semantic_floor=semantic_floor,
            semantic_k=semantic_k,
            semantic_prefetch=semantic_prefetch,
        )

    semantic = _compute_semantic(pool, by_id, lexical, fts)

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
        def _is_confident_seed(ev: Evidence) -> bool:
            lanes = (ev.score_breakdown or {}).get("lanes") or {}
            if len(lanes) >= 2:
                return True
            if float(lanes.get("semantic") or 0.0) >= 0.35:
                return True
            if float(lanes.get("lexical") or 0.0) >= 0.45:
                return True
            if float(lanes.get("fts") or 0.0) >= 2.5:
                return True
            return False

        seeds = [e.episode_id for e in first_pass[:LINK_SEEDS] if _is_confident_seed(e)]
        link_scores = (
            linked_neighbours(store, seeds, allowed_scopes=scopes_norm, kinds=kinds_norm)
            if seeds
            else {}
        )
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
                    allowed_scopes=scopes_norm,
                    kinds=kinds_norm,
                )
            )
            if extra_list:
                new_pool.extend(extra_list)
            added_rows = [row for row in new_pool if str(row.get("id") or "") not in by_id]
            pool = new_pool
            by_id = {str(row.get("id") or ""): row for row in pool}
            if added_rows:
                extra_lex = lexical_hits(added_rows, text, idf_stats=idf_stats)
                if extra_lex:
                    lexical = lexical + extra_lex
                    lexical.sort(key=lambda hit: _rank_key(hit, want_situation))
                fts = _fts_hits(pool, fts_lane, k=fts_k)
                semantic = _compute_semantic(pool, by_id, lexical, fts)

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
