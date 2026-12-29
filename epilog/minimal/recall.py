"""Pure lexical + RRF recall powered by the unified read-time scoring pipeline."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

from ..episode import parse_anchors
from ..query_norm import CJK_FRAMING_STOP, cjk_segments, is_trivial_query, normalize_query
from ..scoring import (
    DECAY_FLOOR,
    DECAY_HALF_LIFE_DAYS,
    EPHEMERAL_HALF_LIFE_DAYS,
    PROTECTED_KINDS,
    ScoringConfig,
    classify_decay_tier,
    detect_domain,
    normalize_lexical_score,
    normalize_rrf_score,
    read_time_decay,
    score_candidate,
)
from ..situations import CANONICAL_SITUATIONS, normalise_situation_class
from ..store import episode_readable
from ..synonyms import ConceptGroup, expand_concepts, expand_set
from ..vectors import HAS_NUMPY, CenteredVectors, cosine
from .contracts import Evidence

SITUATIONS = (
    ("對話", ("hi～", "hi!", "hello", "嗨", "你好", "早晨", "在嗎", "在？", "在?", "喺唔喺", "喂", "問你", "搵你", "午安", "晚安")),
    ("收線", ("好咯", "好啦", "得啦", "ok", "okay", "bye", "再見", "收線", "算啦", "冇嘢")),
    ("求救", ("救命", "幫我", "點算", "急", "出事", "唔識", "help")),
    ("抱怨", ("攰", "煩", "嬲", "唔開心", "崩潰", "頂唔順", "灰")),
    ("炫耀", ("成功", "搞掂", "勁", "贏", "出咗", "上市")),
    ("身份", ("邊個", "是誰", "who am i", "身份", "你係邊", "我叫咩", "人格", "價值觀", "價值", "原則", "信念", "道德", "倫理")),
    ("語氣", ("語氣", "點講", "說話方式", "tone", "voice", "溝通", "風格")),
    ("偏好", ("偏好", "鍾意", "喜歡", "prefer", "語言")),
    ("邊界", ("邊界", "私隱", "唔講得", "privacy", "關係", "朋友", "信任", "底線", "反迎合", "討好")),
    ("事實", ("事實", "fact", "確認", "電話", "手機", "號碼")),
    ("工作", ("工作", "返工", "deploy", "project", "上線")),
    ("測試", ("test", "測試", "ping", "hello world")),
    ("提問", ("點解", "如何", "點樣", "咩", "why", "how", "?")),
)

TAG_SITUATIONS = (
    ("對話", ("conversation",)),
    ("身份", ("identity", "persona", "continuity", "values", "ethics", "judgment")),
    ("語氣", ("voice", "taste", "tone")),
    ("偏好", ("preferences", "communication", "work-style")),
    ("邊界", ("boundaries", "privacy", "relationship", "trust")),
    ("事實", ("facts", "confirmed", "uncertainty")),
    ("工作", ("work", "deploy", "tests")),
)

SITUATION_NAMES = frozenset(CANONICAL_SITUATIONS)

_STOP = {"既", "嘅", "係", "同", "我", "你", "佢", "地", "得", "啦", "喇", "咗", "嘢", "一", "個", "就", "都", "唔"}

SEMANTIC_FLOOR = 0.20
FTS_TOP_K = 24
SEMANTIC_TOP_K = 20
LINK_TOP_K = 5
RRF_K = 60
FTS_WEIGHT = 1.15
SEMANTIC_WEIGHT = 1.25
LINK_WEIGHT = 0.6

DECAY_HALF_LIFE_DAYS = 45.0
DECAY_FLOOR = 0.35
PROTECTED_KINDS: frozenset[str] = frozenset({"soul", "decision", "owner_profile", "policy"})


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _hint_matches(lowered: str, hint: str) -> bool:
    h = hint.strip().lower()
    if not h:
        return False
    prefix = r"(?<![a-z0-9_])" if (h[0].isascii() and (h[0].isalnum() or h[0] == "_")) else ""
    suffix = r"(?![a-z0-9_])" if (h[-1].isascii() and (h[-1].isalnum() or h[-1] == "_")) else ""
    if prefix or suffix:
        return re.search(f"{prefix}{re.escape(h)}{suffix}", lowered) is not None
    return h in lowered


def situation_of(text: str) -> str:
    low = _normalise(text)
    for name, hints in SITUATIONS:
        if any(_hint_matches(low, h) for h in hints):
            return name
    return "unknown"


def situation_from_tags(tags: str) -> str:
    tag_tokens = {tok for tok in re.split(r"[,;\s]+", str(tags or "").lower()) if tok}
    if not tag_tokens:
        return ""
    for name, hints in TAG_SITUATIONS:
        if any(h.lower() in tag_tokens for h in hints):
            return name
    return ""


def topics(text: str) -> set[str]:
    low = _normalise(text)
    words = set(re.findall(r"[a-z0-9_]{2,}", low))
    for run in cjk_segments(low, keep_boundaries=True):
        if len(run) <= 2:
            words.add(run)
        else:
            words.update(run[i : i + 2] for i in range(len(run) - 1))
    return {w for w in words if w and w not in _STOP}


def _query_concepts(text: str) -> tuple[ConceptGroup, ...]:
    norm = normalize_query(text)
    if norm.has_deframed_core:
        core_toks = sorted(t for t in topics(norm.core) if t not in CJK_FRAMING_STOP)
        if core_toks:
            return expand_concepts(core_toks)
    raw_toks = sorted(topics(text))
    non_framing = [t for t in raw_toks if t not in CJK_FRAMING_STOP]
    return expand_concepts(non_framing if non_framing else raw_toks)


@lru_cache(maxsize=2048)
def _episode_topics(title: str, body: str, tags: str, anchors: str = "") -> frozenset[str]:
    return frozenset(topics(" ".join((title, body, tags, anchors))))


@lru_cache(maxsize=2048)
def _anchor_topics(anchors: str) -> frozenset[str]:
    if not anchors:
        return frozenset()
    return frozenset(topics(anchors))


def _event_ts(row: Mapping[str, Any]) -> str:
    return str(row.get("ended_at") or row.get("started_at") or row.get("ts") or "").strip()


def _readable(row: dict) -> bool:
    return episode_readable(
        row,
        str(row.get("review_decision") or ""),
        str(row.get("superseded_by") or ""),
    )


def _prepare_concept_weights(
    concepts: Sequence[ConceptGroup],
    idf_stats: tuple[int, Mapping[str, int]] | None,
) -> tuple[bool, float, list[tuple[ConceptGroup, float, bool, bool, bool, bool]]]:
    if not concepts:
        return False, 0.0, []
    if idf_stats is not None and idf_stats[0] >= 20 and idf_stats[1]:
        n_docs, df_map = idf_stats
        rare_cap = max(3, int(0.10 * n_docs))
        ultra_rare_cap = max(2, int(0.03 * n_docs))
        entity_ascii_cap = max(3, int(0.05 * n_docs))
        specs: list[tuple[ConceptGroup, float, bool, bool, bool, bool]] = []
        total_w = 0.0
        for cg in concepts:
            c_df = min(n_docs, sum(int(df_map.get(t, 0)) for t in cg.terms))
            w = max(0.15, math.log(1.0 + (n_docs - c_df + 0.5) / (c_df + 0.5)))
            is_rare = (0 < c_df <= rare_cap) or (c_df == 0 and cg.has_original_ascii)
            is_ultra_rare = (0 < c_df <= ultra_rare_cap) or (
                c_df == 0 and cg.has_original_ascii
            )
            is_specific_ascii = cg.has_original_ascii and (c_df <= entity_ascii_cap)
            is_unseen_entity = cg.has_original_ascii and c_df == 0 and any(
                tok.isascii() and len(tok) >= 4 for tok in cg.original_terms
            )
            specs.append((cg, w, is_rare, is_ultra_rare, is_specific_ascii, is_unseen_entity))
            total_w += w
        return True, total_w, specs
    return (
        False,
        float(len(concepts)),
        [(cg, 1.0, cg.has_original_ascii, cg.has_original_ascii, cg.has_original_ascii, False) for cg in concepts],
    )


def _score_row(
    row: dict,
    want_situation: str,
    concept_specs: Sequence[tuple[ConceptGroup, float, bool, bool, bool, bool]],
    use_idf: bool,
    total_concept_weight: float,
    idf_stats: tuple[int, Mapping[str, int]] | None,
    min_score: float,
) -> tuple[Evidence, str, str] | None:
    body = str(row.get("body") or "")
    title = str(row.get("title") or "")
    tags = str(row.get("tags") or "")
    anchors_joined = " ".join(parse_anchors(row.get("anchors")))
    review = str(row.get("review_decision") or "")
    if not episode_readable(row, review, str(row.get("superseded_by") or "")):
        return None
    have_raw = str(row.get("situation_class") or "")
    if have_raw and str(row.get("kind") or "") == "conversation":
        have_raw = normalise_situation_class(have_raw) or have_raw
    have_situation = have_raw or situation_from_tags(tags)
    score = 0.0
    matched: list[str] = []

    ep_toks = _episode_topics(title, body, tags, anchors_joined)
    anc_toks = _anchor_topics(anchors_joined) if anchors_joined else frozenset()

    hit_concepts = 0
    hit_weight = 0.0
    eff_units = 0.0
    has_anchor_hit = False
    has_orig_ascii_hit = False
    has_rare_hit = False
    has_ultra_rare_hit = False
    has_specific_ascii_hit = False
    spec_ascii_hits = 0
    anchor_ubiq_cap = (
        max(3, int(0.35 * idf_stats[0]))
        if (use_idf and idf_stats is not None)
        else 10**9
    )
    df_lookup = idf_stats[1] if (use_idf and idf_stats is not None) else {}

    for cg, weight, is_rare, is_ultra_rare, is_spec_ascii, _unseen in concept_specs:
        ov = cg.terms & ep_toks
        if not ov:
            continue
        hit_concepts += 1
        hit_weight += weight
        eff_units += min(1.8, weight / 2.2) if use_idf else 1.0
        # Prefer original query token in matched trace for explainability
        orig_ov = cg.original_terms & ep_toks
        matched.extend(sorted(orig_ov if orig_ov else ov)[:1])
        if anc_toks and (cg.terms & anc_toks):
            if not use_idf or any(int(df_lookup.get(t, 0)) <= anchor_ubiq_cap for t in (cg.terms & anc_toks)):
                has_anchor_hit = True
        if cg.has_original_ascii and orig_ov:
            if any(
                tok.isascii() and len(tok) >= 3 and (not use_idf or int(df_lookup.get(tok, 0)) <= anchor_ubiq_cap)
                for tok in orig_ov
            ):
                has_orig_ascii_hit = True
                if is_spec_ascii:
                    has_specific_ascii_hit = True
                    spec_ascii_hits += 1
        if is_rare:
            has_rare_hit = True
        if is_ultra_rare:
            has_ultra_rare_hit = True

    if hit_concepts == 0:
        return None

    # Hard-negative entity gate: if query has >=2 high-specificity ASCII entities
    # (or an unseen >=4-char ASCII entity alongside other concepts) and NONE matched,
    # or >=2 completely unseen ASCII entities with <2 specific ASCII hits, reject.
    spec_ascii_count = sum(1 for _, _, _, _, is_spec, _ in concept_specs if is_spec)
    unseen_entity_count = sum(1 for _, _, _, _, _, is_unseen in concept_specs if is_unseen)
    if (
        (spec_ascii_count >= 2 or (unseen_entity_count >= 1 and len(concept_specs) >= 2))
        and not has_specific_ascii_hit
        and not has_orig_ascii_hit
    ) or (unseen_entity_count >= 2 and spec_ascii_hits < 2):
        return None

    situation_hit = False
    if want_situation != "unknown" and have_situation == want_situation:
        score += 0.60
        situation_hit = True
        matched.append(want_situation)
    elif want_situation != "unknown" and have_situation and have_situation not in SITUATION_NAMES:
        score += 0.15
        matched.append(have_situation)

    idf_cov = (hit_weight / total_concept_weight) if (use_idf and total_concept_weight > 0.0) else 0.0
    query_has_ascii = any(cg.has_original_ascii for cg, _, _, _, _, _ in concept_specs)
    multi_concept = len(concept_specs) >= 3

    if multi_concept and hit_concepts == 1:
        distinctive = (
            has_anchor_hit
            or has_orig_ascii_hit
            or (not query_has_ascii and has_ultra_rare_hit and (not use_idf or idf_cov >= 0.25))
        )
    else:
        distinctive = has_anchor_hit or has_orig_ascii_hit or has_rare_hit

    if use_idf and total_concept_weight > 0.0:
        score += min(0.45, 0.12 * eff_units + 0.15 * idf_cov)
    else:
        score += min(0.40, 0.10 * hit_concepts)
    if distinctive:
        score += 0.10

    multi_hit_ok = hit_concepts >= 2 and not (
        use_idf
        and len(concept_specs) >= 5
        and query_has_ascii
        and not has_orig_ascii_hit
        and not has_anchor_hit
        and idf_cov < 0.22
    )
    strong = situation_hit or distinctive or multi_hit_ok
    if score < min_score or not strong:
        return None
    return (
        Evidence(
            episode_id=str(row["id"]),
            title=title,
            narrative=str(row.get("narrative_summary") or body)[:1200],
            situation_class=have_situation,
            tags=tuple(t.strip() for t in tags.split(",") if t.strip()),
            score=round(score, 4),
            matched=tuple(dict.fromkeys(matched)),
            kind=str(row.get("kind") or ""),
            unapproved=(review not in ("approved", "provisional")),
            review_status=review or "unreviewed",
            provisional=(review == "provisional"),
            ts=_event_ts(row),
        ),
        str(row.get("kind") or ""),
        tags,
    )


def _rank_key(hit: tuple[Evidence, str, str], want_situation: str) -> tuple:
    ev, kind, tags = hit
    self_rank = 2
    if want_situation == "身份":
        low = tags.lower()
        if kind == "soul" and ("persona" in low or "identity" in low):
            self_rank = 0
        elif kind == "soul":
            self_rank = 1
    return (-ev.score, self_rank, ev.episode_id)


def _fused_key(hit: tuple[Evidence, str, str], want_situation: str) -> tuple:
    ev = hit[0]
    return (-round(ev.fused, 9),) + _rank_key(hit, want_situation)


def _pool_idf_stats(rows: Sequence[dict]) -> tuple[int, dict[str, int]] | None:
    n = len(rows)
    if n < 30:
        return None
    counts: Counter[str] = Counter()
    for row in rows:
        anchors_joined = " ".join(parse_anchors(row.get("anchors")))
        ep_toks = _episode_topics(
            str(row.get("title") or ""),
            str(row.get("body") or ""),
            str(row.get("tags") or ""),
            anchors_joined,
        )
        counts.update(ep_toks)
    return n, dict(counts)


def lexical_hits(
    candidates: Iterable[dict],
    text: str,
    *,
    min_score: float = 0.20,
    idf_stats: tuple[int, Mapping[str, int]] | None = None,
) -> list[tuple[Evidence, str, str]]:
    rows = candidates if isinstance(candidates, list) else list(candidates)
    want_situation = situation_of(text)
    concepts = _query_concepts(text)
    effective_idf = idf_stats if idf_stats is not None else _pool_idf_stats(rows)
    use_idf, total_w, specs = _prepare_concept_weights(concepts, effective_idf)
    hits = [
        scored
        for scored in (
            _score_row(
                row,
                want_situation,
                specs,
                use_idf,
                total_w,
                effective_idf,
                min_score,
            )
            for row in rows
        )
        if scored is not None
    ]
    hits.sort(key=lambda hit: _rank_key(hit, want_situation))
    return hits


def _semantic_hits(
    rows: list[dict],
    vectors: Mapping[str, Any],
    query_vec: Sequence[float],
    *,
    floor: float,
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or not vectors or not query_vec:
        return []
    if isinstance(vectors, CenteredVectors):
        return vectors.score_query(
            query_vec,
            floor=floor,
            k=k,
            subset_ids=(str(row.get("id") or "") for row in rows),
        )
    scored: list[tuple[str, float]] = []
    if HAS_NUMPY and len(rows) >= 8:
        import numpy as _np

        q = _np.asarray(query_vec, dtype=_np.float64)
        q_dim = q.shape[0] if q.ndim == 1 else -1
        q_norm = float(_np.linalg.norm(q)) if q_dim > 0 else 0.0
        ids: list[str] = []
        vecs: list[Any] = []
        for row in rows:
            episode_id = str(row.get("id") or "")
            vec = vectors.get(episode_id)
            if not vec or len(vec) != q_dim:
                continue
            ids.append(episode_id)
            vecs.append(vec)
        if not ids:
            return []
        if q_norm == 0.0:
            if floor <= 0.0:
                scored = [(eid, 0.0) for eid in ids]
                scored.sort(key=lambda pair: (-pair[1], pair[0]))
                return scored[:k]
            return []
        mat = _np.asarray(vecs, dtype=_np.float64)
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
        scored = [(ids[idx], float(val)) for idx, val in zip(indices.tolist(), vals)]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]
    for row in rows:
        episode_id = str(row.get("id") or "")
        vec = vectors.get(episode_id)
        if not vec:
            continue
        try:
            score = cosine(query_vec, vec)
        except ValueError:
            continue
        if score >= floor:
            scored.append((episode_id, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def _fts_hits(
    rows: list[dict],
    fts_scores: Sequence[tuple[str, float]],
    *,
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or not fts_scores:
        return []
    present = {str(row.get("id") or "") for row in rows if _readable(row)}
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for episode_id, score in fts_scores:
        eid = str(episode_id or "")
        if not eid or eid in seen or eid not in present:
            continue
        seen.add(eid)
        out.append((eid, float(score)))
        if len(out) >= k:
            break
    return out


def _link_hits(
    rows: list[dict],
    link_scores: Mapping[str, float],
    *,
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or not link_scores:
        return []
    present = {str(row.get("id") or "") for row in rows if _readable(row)}
    scored = [
        (str(episode_id), float(score))
        for episode_id, score in link_scores.items()
        if str(episode_id) in present
    ]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def _reciprocal_rank_fusion(
    lanes: Iterable[Sequence[str]],
    *,
    k: int,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    lanes = list(lanes)
    if weights is None:
        weights = [1.0] * len(lanes)
    fused: dict[str, float] = {}
    for lane, weight in zip(lanes, weights):
        try:
            scale = float(weight)
        except (TypeError, ValueError):
            scale = 1.0
        for rank, episode_id in enumerate(lane, start=1):
            if not episode_id:
                continue
            fused[episode_id] = fused.get(episode_id, 0.0) + scale / (k + rank)
    return fused


def _fuse_and_rank(
    rows: list[dict],
    by_id: dict[str, dict],
    *,
    want_situation: str,
    query_domain: str,
    lexical: list[tuple[Evidence, str, str]],
    fts: list[tuple[str, float]],
    semantic: list[tuple[str, float]],
    links: list[tuple[str, float]],
    limit: int,
    now: datetime | float | int | str | None,
    cfg: ScoringConfig,
    cutoff: float | None,
) -> list[Evidence]:
    if not fts and not semantic and not links:
        ranked_lexical: list[tuple[float, float, tuple[Evidence, str, str]]] = []
        for hit in lexical:
            ev, kind, tags = hit
            row_meta = by_id.get(ev.episode_id) or {}
            breakdown = score_candidate(
                row_meta,
                mode="lexical",
                base_raw=ev.score,
                base_norm=normalize_lexical_score(ev.score, config=cfg),
                query_domain=query_domain,
                lanes={"lexical": ev.score},
                now=now,
                config=cfg,
                cutoff_override=cutoff,
            )
            if not breakdown["passed_gate"]:
                continue
            final_score = breakdown["final_score"]
            unclamped = breakdown["pre_salience_score"] * breakdown["salience_multiplier"]
            scored_ev = replace(
                ev,
                score=round(
                    ev.score
                    * breakdown["governance_multiplier"]
                    * breakdown["domain_multiplier"]
                    * breakdown["salience_multiplier"],
                    4,
                ),
                score_breakdown=breakdown,
            )
            ranked_lexical.append((final_score, unclamped, (scored_ev, kind, tags)))
        ranked_lexical.sort(
            key=lambda item: (-item[0], -round(item[1], 9), _rank_key(item[2], want_situation)[1:])
        )
        return [ev for _, _, (ev, _, _) in ranked_lexical[:limit]]

    lane_pairs: list[tuple[list[str], float]] = []
    if lexical:
        lane_pairs.append(([ev.episode_id for ev, _, _ in lexical], cfg.lexical_weight))
    if fts:
        lane_pairs.append(([episode_id for episode_id, _ in fts], cfg.fts_weight))
    if semantic:
        lane_pairs.append(([episode_id for episode_id, _ in semantic], cfg.semantic_weight))
    if links:
        lane_pairs.append(([episode_id for episode_id, _ in links], cfg.link_weight))
    fused = _reciprocal_rank_fusion(
        [ids for ids, _ in lane_pairs],
        k=cfg.rrf_k,
        weights=[weight for _, weight in lane_pairs],
    )
    max_rrf = sum(weight / (cfg.rrf_k + 1) for ids, weight in lane_pairs if ids)

    lexicon = {hit[0].episode_id: hit for hit in lexical}
    fts_map = dict(fts)
    sem_map = dict(semantic)
    link_map = dict(links)
    markers: dict[str, list[str]] = {}
    for episode_id, score in fts:
        markers.setdefault(episode_id, []).append("fts:%.3f" % score)
    for episode_id, score in semantic:
        markers.setdefault(episode_id, []).append("semantic:%.3f" % score)
    for episode_id, score in links:
        markers.setdefault(episode_id, []).append("link:%.3f" % score)

    out: list[tuple[float, float, tuple[Evidence, str, str]]] = []
    for episode_id, raw_rrf in fused.items():
        row_meta = by_id.get(episode_id) or {}
        hit = lexicon.get(episode_id)
        if hit is None and not _readable(row_meta):
            continue
        lane_scores: dict[str, float] = {}
        if hit is not None:
            lane_scores["lexical"] = hit[0].score
        if episode_id in fts_map:
            lane_scores["fts"] = fts_map[episode_id]
        if episode_id in sem_map:
            lane_scores["semantic"] = sem_map[episode_id]
        if episode_id in link_map:
            lane_scores["link"] = link_map[episode_id]

        if raw_rrf <= 0.0:
            continue
        base_norm = normalize_rrf_score(raw_rrf, max_rrf)
        # Preserve unnormalized confidence on weak single-lane semantic/link hits so
        # normalizing by a 1-lane max_rrf cannot inflate a 0.23 cosine hit to ~1.0.
        if len(lane_scores) == 1:
            if "semantic" in lane_scores:
                base_norm = min(base_norm, max(0.0, float(lane_scores["semantic"])))
            elif "link" in lane_scores:
                base_norm = min(base_norm, max(0.0, float(lane_scores["link"]) * 0.5))

        breakdown = score_candidate(
            row_meta,
            mode="hybrid_rrf",
            base_raw=raw_rrf,
            base_norm=base_norm,
            query_domain=query_domain,
            lanes=lane_scores,
            now=now,
            config=cfg,
            cutoff_override=cutoff,
        )
        if not breakdown["passed_gate"]:
            continue
        final_score = breakdown["final_score"]
        unclamped = breakdown["pre_salience_score"] * breakdown["salience_multiplier"]

        adj_rrf = (
            raw_rrf
            * breakdown["governance_multiplier"]
            * breakdown["decay_multiplier"]
            * breakdown["domain_multiplier"]
            * breakdown["salience_multiplier"]
        )
        if round(adj_rrf, 6) <= 0.0:
            continue
        if hit is not None:
            evidence, kind, tags = hit
            matched = tuple(evidence.matched) + tuple(
                marker for marker in markers.get(episode_id, ()) if marker not in evidence.matched
            )
            out.append(
                (
                    final_score,
                    unclamped,
                    (
                        replace(
                            evidence,
                            matched=matched,
                            fused=round(adj_rrf, 6),
                            score_breakdown=breakdown,
                        ),
                        kind,
                        tags,
                    ),
                )
            )
            continue
        row = row_meta
        row_review = str(row.get("review_decision") or "")
        tags = str(row.get("tags") or "")
        have_situation = str(row.get("situation_class") or "") or situation_from_tags(tags)
        out.append(
            (
                final_score,
                unclamped,
                (
                    Evidence(
                        episode_id=episode_id,
                        title=str(row.get("title") or ""),
                        narrative=str(row.get("narrative_summary") or row.get("body") or "")[:1200],
                        situation_class=have_situation,
                        tags=tuple(t.strip() for t in tags.split(",") if t.strip()),
                        score=0.0,
                        matched=tuple(markers.get(episode_id, ())),
                        fused=round(adj_rrf, 6),
                        kind=str(row.get("kind") or ""),
                        unapproved=(row_review not in ("approved", "provisional")),
                        review_status=row_review or "unreviewed",
                        provisional=(row_review == "provisional"),
                        ts=_event_ts(row),
                        score_breakdown=breakdown,
                    ),
                    str(row.get("kind") or ""),
                    tags,
                ),
            )
        )
    out.sort(key=lambda item: (-item[0], -round(item[1], 9), _rank_key(item[2], want_situation)[1:]))
    return [ev for _, _, (ev, _, _) in out[:limit]]


def recall(
    candidates: Iterable[dict],
    text: str,
    *,
    limit: int = 5,
    min_score: float = 0.20,
    fts_hits: Sequence[tuple[str, float]] | None = None,
    fts_k: int = FTS_TOP_K,
    vectors: Mapping[str, Any] | None = None,
    query_vec: Sequence[float] | None = None,
    semantic_floor: float = SEMANTIC_FLOOR,
    semantic_k: int = SEMANTIC_TOP_K,
    link_scores: Mapping[str, float] | None = None,
    link_k: int = LINK_TOP_K,
    rrf_k: int = RRF_K,
    now: datetime | float | int | str | None = None,
    decay_half_life_days: float = DECAY_HALF_LIFE_DAYS,
    decay_floor: float = DECAY_FLOOR,
    scoring: ScoringConfig | None = None,
    cutoff: float | None = None,
    allowed_scopes: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> list[Evidence]:
    """Return relevant Episodes ranked by the unified scoring pipeline."""
    if (
        is_trivial_query(text)
        and query_vec is None
        and not fts_hits
        and not link_scores
    ):
        return []
    scopes_set: set[str] | None = None
    if allowed_scopes is not None:
        scopes_set = {str(s).strip() for s in allowed_scopes if str(s or "").strip()}
        if not scopes_set:
            return []
    kinds_set: set[str] | None = None
    if kinds is not None:
        kinds_set = {str(k).strip() for k in kinds if str(k or "").strip()}
        if not kinds_set:
            return []
    cfg = scoring or ScoringConfig(
        decay_half_life_days=decay_half_life_days,
        decay_floor=decay_floor,
        rrf_k=rrf_k,
    )
    rows = [
        row
        for row in candidates
        if (scopes_set is None or str(row.get("chat") or "").strip() in scopes_set)
        and (kinds_set is None or str(row.get("kind") or "").strip() in kinds_set)
    ]
    by_id = {str(row.get("id") or ""): row for row in rows}
    want_situation = situation_of(text)
    query_domain = detect_domain(text, situation_class=want_situation)
    lexical = lexical_hits(rows, text, min_score=min_score)
    fts = _fts_hits(rows, fts_hits or (), k=fts_k)
    semantic = (
        _semantic_hits(rows, vectors, query_vec, floor=semantic_floor, k=semantic_k)
        if vectors and query_vec
        else []
    )
    links = _link_hits(rows, link_scores or {}, k=link_k)
    return _fuse_and_rank(
        rows,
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


RAW_LABEL = "[未摘要]"
RAW_FALLBACK_LIMIT = 6


def recent_raw_evidence(store, chat: str, *, limit: int = RAW_FALLBACK_LIMIT) -> list[Evidence]:
    if not chat:
        return []
    try:
        if store.chat_has_episodes(chat):
            return []
        rows = store.recent_raw_events(chat, limit=limit)
    except Exception:  # noqa: BLE001
        return []
    out: list[Evidence] = []
    for row in rows:
        body = str(row.get("body") or "").strip()
        if not body:
            continue
        who = str(row.get("sender") or row.get("source") or "").strip()
        out.append(
            Evidence(
                episode_id=f"raw:{row.get('id')}",
                title=f"{RAW_LABEL} {who}".strip(),
                narrative=body[:400],
                situation_class="",
                tags=(RAW_LABEL,),
                score=0.0,
                kind="raw",
                matched=(),
                ts=str(row.get("ts") or "").strip(),
            )
        )
    return out
