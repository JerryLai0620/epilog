"""Deterministic Episode linker (stdlib-only, append-only typed edges)."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from .config import TZ
from .situations import normalise_situation_class

try:  # pragma: no cover
    from . import vectors as _vectors
except Exception:  # noqa: BLE001
    _vectors = None

try:  # pragma: no cover - optional accelerator; pure-Python fallback always preserved
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

HAS_NUMPY: bool = _np is not None

LINKER_ACTOR = "linker:v1"
SEMANTIC_ACTOR = "linker:semantic-v1"
SEMANTIC_MIN = 0.55

WEAK_TAGS = frozenset({
    "episode", "image", "voice", "video", "text", "audio",
    "split", "memory", "identity", "continuity", "owner", "epilog",
    "from-draft", "reviewed", "draft", "auto-summary", "bulk-summary",
})
DATE_TAG = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SEMANTIC_TOP_K = 4
ENTITY_MIN = 0.5
ENTITY_TOP_K = 8
ENTITY_DF_FLOOR = 3
ENTITY_DF_RATIO = 0.03
SAME_THREAD_DEFAULT_SECONDS = 0
SAME_THREAD_MAX_SECONDS = 6 * 3600
SHARED_TAG_MIN = 0.7
TITLE_MIN_SCORE = 0.50

_CONTAINER_TAGS = frozenset({
    "conversation", "block", "dm", "group", "curated", "live",
})

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff"
_CJK_RUN = re.compile(f"[{_CJK}]{{2,}}")
_PHONE = re.compile(r"(?<![\w@])\+?\d[\d\s()\-]{5,}\d(?![\w@])")
_DATE_TEXT = re.compile(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")
_SIZE_TOKEN = re.compile(r"^\d+(?:mb|kb|gb|tb|ms|s|px|kg|cm|mm)$", re.IGNORECASE)
_HEX_TOKEN = re.compile(r"^[0-9a-f]{8,}$")
_HEXISH_TOKEN = re.compile(r"^[0-9a-f][0-9a-f\-]{7,}$")
_TEMPLATE_TITLE = re.compile(r"^(?:dm|group|群組?)\s*[·:：]", re.IGNORECASE)
_MODEL_PAIR = re.compile(r"\b([A-Za-z][A-Za-z0-9]{0,15})[\s\-]?(\d{1,4}[A-Za-z]?)\b")
_ALNUM_TOKEN = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_\-/]{1,31}\b")
_CAMEL_WORD = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b")
_CAP_WORD = re.compile(r"\b[A-Z][a-z]{2,15}\b")
_ALLCAPS_WORD = re.compile(r"\b[A-Z]{2,8}\b")
_QUOTES = (
    re.compile(r"「([^」\n]{2,24})」"),
    re.compile(r"『([^』\n]{2,24})』"),
    re.compile(r"“([^”\n]{2,24})”"),
    re.compile(r"\"([^\"\n]{2,24})\""),
    re.compile(r"'([^'\n]{2,24})'"),
)

_ASCII_STOP = {
    "the", "and", "but", "for", "with", "from", "this", "that", "these",
    "those", "you", "your", "our", "their", "his", "her", "its", "they",
    "them", "then", "than", "when", "where", "what", "which", "while",
    "have", "has", "had", "was", "were", "will", "would", "could", "should",
    "can", "may", "must", "not", "yes", "ok", "okay", "just", "now", "today",
    "new", "old", "one", "two", "all", "any", "some", "more", "most", "very",
    "page", "line", "step", "part", "version", "ver", "example", "http",
    "https", "www", "com", "jpg", "png", "gif", "pdf", "txt", "json", "db",
    "id", "uid", "url", "uri", "api", "gpu", "cpu", "ram", "os", "app",
    "web", "dm", "group", "block", "live", "episode", "episodes", "test",
    "tests", "file", "files", "code", "true", "false", "none", "null",
    "phone", "users", "user", "msg", "message", "chat", "in", "out",
}

_CJK_SEPARATORS = set("嘅咗喺唔係有我你佢她就都而同呢嗎啦呀囉喇嘛啩喎咩乜把被將啲個佢")
_CJK_STOP = {
    "今日", "而家", "依家", "之前", "之後", "因為", "所以", "可以", "應該",
    "需要", "已經", "其實", "或者", "如果", "但係", "不過", "咁樣", "呢個",
    "嗰個", "一個", "兩個", "三個", "啲嘢", "嘅嘢", "做嘢", "問題", "時間",
    "工作", "內容", "對話", "記錄", "全部", "一樣", "自己", "大家", "發現",
}
_NAME_CUE = re.compile(f"叫(?:做)?([{_CJK}]{{2,4}})")
_NAME_TITLE = re.compile(f"([{_CJK}]{{2,4}})(?:先生|小姐|老師|醫生|老闆|同學|哥|姐|太)")
_DATE_LIKE = re.compile(r"^\d{4}[-/]\d{1,2}")


def is_container_episode(row: Any) -> bool:
    return bool(_TEMPLATE_TITLE.match(str(_get(row, "title") or "").strip()))


def _get(row: Any, key: str, default: str = "") -> str:
    if isinstance(row, Mapping):
        value = row.get(key, default)
    else:
        try:
            value = row[key]
        except (KeyError, IndexError, TypeError):
            value = default
    return default if value is None else str(value)


def _episode_id(row: Any) -> str:
    return _get(row, "id").strip()


def _parse_ts(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)
    return dt


def _as_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=TZ)
    return _parse_ts(value)


def _tags(row: Any) -> set[str]:
    raw = _get(row, "tags")
    tags: set[str] = set()
    for part in raw.replace(";", ",").split(","):
        token = part.strip().lower()
        if token and token not in _CONTAINER_TAGS:
            tags.add(token)
    return tags


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _title_tokens(title: str) -> set[str]:
    text = title.lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))
    for run in re.findall(f"[{_CJK}]+", text):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def _title_similarity(a: str, b: str) -> float:
    return _jaccard(_title_tokens(a), _title_tokens(b))


def _add(entities: set[str], kind: str, value: str) -> None:
    value = " ".join(value.split()).strip().lower()
    if value:
        entities.add(f"{kind}:{value}")


def _cjk_entities(text: str, entities: set[str]) -> None:
    runs = Counter(_CJK_RUN.findall(text))
    for run, count in runs.items():
        if count < 2 or not 2 <= len(run) <= 4:
            continue
        if run in _CJK_STOP or (set(run) & _CJK_SEPARATORS):
            continue
        _add(entities, "name", run)
    for pattern in (_NAME_CUE, _NAME_TITLE):
        for match in pattern.finditer(text):
            name = match.group(1)
            if name not in _CJK_STOP and not (set(name) & _CJK_SEPARATORS):
                _add(entities, "name", name)


def extract_entities(row: Any) -> set[str]:
    text = "\n".join(_get(row, key) for key in ("title", "body"))
    entities: set[str] = set()

    for match in _PHONE.finditer(text):
        start, end = match.span()
        if (end < len(text) and text[end] == "@") or (start > 0 and text[start - 1] == "@"):
            continue
        raw = match.group(0).strip()
        if _DATE_TEXT.fullmatch(raw):
            continue
        digits = re.sub(r"\D", "", raw)
        if not 7 <= len(digits) <= 15:
            continue
        if (
            len(digits) == 8
            and digits[:2] in {"19", "20"}
            and 1 <= int(digits[4:6]) <= 12
            and 1 <= int(digits[6:8]) <= 31
        ):
            continue
        _add(entities, "phone", digits)

    for match in _MODEL_PAIR.finditer(text):
        brand = match.group(1)
        if not brand.isalpha() or brand.lower() in _ASCII_STOP:
            continue
        token = brand + match.group(2)
        if _DATE_LIKE.match(token) or _HEXISH_TOKEN.match(token) or "/" in token:
            continue
        _add(entities, "model", token)

    for match in _ALNUM_TOKEN.finditer(text):
        token = match.group(0)
        if len(token) < 3 or token.lower() in _ASCII_STOP:
            continue
        if _DATE_LIKE.match(token) or "/" in token:
            continue
        if _SIZE_TOKEN.match(token) or _HEX_TOKEN.match(token) or _HEXISH_TOKEN.match(token):
            continue
        if not (re.search(r"[A-Za-z]", token) and re.search(r"\d", token)):
            continue
        if len(re.findall(r"[A-Za-z]", token)) < 2:
            continue
        _add(entities, "model", token)

    for pattern in (_CAMEL_WORD, _CAP_WORD, _ALLCAPS_WORD):
        for match in pattern.finditer(text):
            token = match.group(0)
            if token.lower() in _ASCII_STOP:
                continue
            _add(entities, "name", token)

    for pattern in _QUOTES:
        for match in pattern.finditer(text):
            quoted = match.group(1).strip()
            if quoted and not re.fullmatch(r"[\W_]+", quoted):
                _add(entities, "quote", quoted)

    _cjk_entities(text, entities)
    return entities


def _round(value: float) -> float:
    return round(float(value), 4)


def _suggestion(to_id: str, relation: str, score: float, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "to_episode_id": to_id,
        "relation": relation,
        "score": _round(score),
        "evidence": evidence,
    }


def _safe_cosine(a: Any, b: Any) -> float:
    if _vectors is None:
        return 0.0
    try:
        return float(_vectors.cosine(a, b))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _centered_vectors(vectors: Mapping[str, Any]) -> dict[str, list[float]]:
    if _vectors is None:
        return {}
    try:
        return _vectors.center_corpus(vectors)[0]
    except (TypeError, ValueError, ZeroDivisionError):
        return {}


def centered_vectors(vectors: Mapping[str, Any]) -> dict[str, list[float]]:
    return _centered_vectors(vectors)


def entity_cap(corpus_size: int) -> int:
    return _entity_df_cap(corpus_size)


def _entity_df_cap(corpus_size: int) -> int:
    return max(ENTITY_DF_FLOOR, int(corpus_size * ENTITY_DF_RATIO))


class _RowView:
    """Pre-extracted episode fields to avoid repeated Mapping/regex checks in O(N^2) loops."""

    __slots__ = (
        "ep_id",
        "ts",
        "tags",
        "situation_class",
        "chat",
        "kind",
        "title",
        "is_template_title",
        "title_tokens",
        "entities",
    )

    def __init__(self, row: Any, entity_sets: Mapping[str, set[str]] | None = None) -> None:
        if isinstance(row, dict):
            raw_id = row.get("id")
            raw_ts = row.get("ts")
            raw_tags = row.get("tags")
            raw_class = row.get("situation_class")
            raw_chat = row.get("chat")
            raw_kind = row.get("kind")
            raw_title = row.get("title")
        else:
            raw_id = _get(row, "id")
            raw_ts = _get(row, "ts")
            raw_tags = _get(row, "tags")
            raw_class = _get(row, "situation_class")
            raw_chat = _get(row, "chat")
            raw_kind = _get(row, "kind")
            raw_title = _get(row, "title")

        ep_id = "" if raw_id is None else str(raw_id).strip()
        self.ep_id = ep_id
        self.ts = _parse_ts(raw_ts)
        tags_str = "" if raw_tags is None else str(raw_tags)
        tags: set[str] = set()
        if tags_str:
            for part in tags_str.replace(";", ",").split(","):
                token = part.strip().lower()
                if token and token not in _CONTAINER_TAGS:
                    tags.add(token)
        self.tags = tags
        self.situation_class = "" if raw_class is None else str(raw_class).strip()
        self.chat = "" if raw_chat is None else str(raw_chat).strip()
        self.kind = "" if raw_kind is None else str(raw_kind).strip()
        title = "" if raw_title is None else str(raw_title)
        self.title = title
        self.is_template_title = bool(_TEMPLATE_TITLE.match(title))
        self.title_tokens = set() if self.is_template_title else _title_tokens(title)
        if entity_sets is not None and ep_id in entity_sets:
            self.entities = entity_sets[ep_id]
        else:
            self.entities = extract_entities(row)


def _precompute_semantic_hits_numpy(
    views: Sequence[_RowView],
    vectors: Mapping[str, Any],
    centered: Mapping[str, Sequence[float]],
    *,
    semantic_min: float,
    semantic_top_k: int,
) -> dict[str, dict[str, dict[str, Any]]] | None:
    """Compute pairwise semantic top-k hits for older rows via ``cm @ cm.T``."""
    if not HAS_NUMPY or not vectors or not centered:
        return None
    limit = max(0, int(semantic_top_k))
    if limit <= 0:
        return {}

    vec_ids: list[str] = []
    c_rows: list[Any] = []
    r_rows: list[Any] = []
    dim: int | None = None
    for v in views:
        eid = v.ep_id
        if not eid or eid not in centered or eid not in vectors:
            continue
        cv = centered[eid]
        rv = vectors[eid]
        try:
            clen = len(cv)
            rlen = len(rv)
        except TypeError:
            continue
        if clen == 0 or rlen == 0:
            continue
        if dim is None:
            dim = clen
        elif clen != dim or rlen != dim:
            return None
        vec_ids.append(eid)
        c_rows.append(cv)
        r_rows.append(rv)

    n = len(vec_ids)
    if n < 2:
        return {}

    cm = _np.asarray(c_rows, dtype=_np.float64)
    c_norms = _np.linalg.norm(cm, axis=1, keepdims=True)
    cm_safe = _np.where(c_norms == 0.0, 0.0, cm / _np.where(c_norms == 0.0, 1.0, c_norms))

    rm = _np.asarray(r_rows, dtype=_np.float64)
    r_norms = _np.linalg.norm(rm, axis=1, keepdims=True)
    rm_safe = _np.where(r_norms == 0.0, 0.0, rm / _np.where(r_norms == 0.0, 1.0, r_norms))

    centered_sim = cm_safe @ cm_safe.T
    _np.clip(centered_sim, -1.0, 1.0, out=centered_sim)

    by_from: dict[str, dict[str, dict[str, Any]]] = {}
    for i in range(n - 1):
        row_scores = centered_sim[i, i + 1 :]
        above = _np.flatnonzero(row_scores >= semantic_min)
        if above.size == 0:
            continue
        candidates = [
            (float(row_scores[offset]), vec_ids[i + 1 + offset], i + 1 + offset)
            for offset in above.tolist()
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        hits: dict[str, dict[str, Any]] = {}
        rm_i = rm_safe[i]
        for rank, (score, other_id, j) in enumerate(candidates[:limit], 1):
            raw = float(_np.dot(rm_i, rm_safe[j]))
            raw = max(-1.0, min(1.0, raw))
            hits[other_id] = _suggestion(
                other_id,
                "semantic",
                score,
                {"cosine_centered": _round(score), "cosine_raw": _round(raw), "rank": rank},
            )
        if hits:
            by_from[vec_ids[i]] = hits
    return by_from


def _suggest_links_views(
    ep: _RowView,
    others: Sequence[_RowView],
    *,
    vectors: Mapping[str, Any],
    centered: Mapping[str, Any],
    clock: datetime | None,
    semantic_min: float,
    semantic_top_k: int,
    entity_min: float,
    entity_top_k: int,
    entity_df: Mapping[str, int] | None,
    corpus_size: int | None,
    same_thread_seconds: int,
    precomputed_semantic: dict[str, dict[str, Any]] | None = None,
) -> list[dict]:
    ep_id = ep.ep_id
    if not ep_id:
        return []
    ep_ts = ep.ts
    if clock is not None and ep_ts is not None and ep_ts > clock:
        return []

    ep_tags = ep.tags
    ep_class = ep.situation_class
    ep_chat = ep.chat
    ep_kind = ep.kind
    ep_entities = ep.entities

    df_cap: int | None = None
    allowed_entities: set[str] | None = None
    if entity_df is not None:
        size = corpus_size if corpus_size is not None else len(others) + 1
        df_cap = _entity_df_cap(max(1, int(size)))
        allowed_entities = {
            entity for entity in ep_entities if int(entity_df.get(entity, 0)) <= df_cap
        }

    eligible: list[_RowView] = []
    for other in others:
        other_id = other.ep_id
        if not other_id or other_id == ep_id:
            continue
        if clock is not None and other.ts is not None and other.ts > clock:
            continue
        eligible.append(other)

    if precomputed_semantic is not None:
        semantic_hits = precomputed_semantic
    else:
        semantic_hits = {}
        ep_vec = vectors.get(ep_id)
        if ep_vec is not None and centered and ep_id in centered:
            limit = max(0, int(semantic_top_k))
            if HAS_NUMPY and limit > 0 and len(eligible) >= 8:
                c_ep = _np.asarray(centered[ep_id], dtype=_np.float64)
                c_ep_norm = float(_np.linalg.norm(c_ep))
                r_ep = _np.asarray(ep_vec, dtype=_np.float64)
                r_ep_norm = float(_np.linalg.norm(r_ep))
                c_dim = c_ep.shape[0] if c_ep.ndim == 1 else -1
                cand_ids: list[str] = []
                cand_c: list[Any] = []
                for other in eligible:
                    if other.ep_id not in centered:
                        continue
                    cv = centered[other.ep_id]
                    if len(cv) != c_dim:
                        continue
                    cand_ids.append(other.ep_id)
                    cand_c.append(cv)
                if cand_ids and c_ep_norm > 0.0:
                    mat = _np.asarray(cand_c, dtype=_np.float64)
                    norms = _np.linalg.norm(mat, axis=1)
                    dots = mat @ c_ep
                    denom = norms * c_ep_norm
                    with _np.errstate(divide="ignore", invalid="ignore"):
                        scores_arr = _np.where(denom == 0.0, 0.0, dots / denom)
                    _np.clip(scores_arr, -1.0, 1.0, out=scores_arr)
                    above = _np.flatnonzero(scores_arr >= semantic_min)
                    if above.size > 0:
                        scored_np = [
                            (float(scores_arr[idx]), cand_ids[idx])
                            for idx in above.tolist()
                        ]
                        scored_np.sort(key=lambda item: (-item[0], item[1]))
                        for rank, (score, other_id) in enumerate(scored_np[:limit], 1):
                            raw = _safe_cosine(ep_vec, vectors.get(other_id)) if r_ep_norm > 0.0 else 0.0
                            semantic_hits[other_id] = _suggestion(
                                other_id,
                                "semantic",
                                score,
                                {"cosine_centered": _round(score), "cosine_raw": _round(raw), "rank": rank},
                            )
            else:
                scored: list[tuple[float, float, str]] = []
                c_ep_py = centered[ep_id]
                for other in eligible:
                    other_id = other.ep_id
                    if other_id not in centered:
                        continue
                    raw = _safe_cosine(ep_vec, vectors.get(other_id))
                    score = _safe_cosine(c_ep_py, centered[other_id])
                    scored.append((score, raw, other_id))
                scored.sort(key=lambda item: (-item[0], item[2]))
                for rank, (score, raw, other_id) in enumerate(scored, 1):
                    if rank > limit:
                        break
                    if score < semantic_min:
                        continue
                    semantic_hits[other_id] = _suggestion(
                        other_id,
                        "semantic",
                        score,
                        {"cosine_centered": _round(score), "cosine_raw": _round(raw), "rank": rank},
                    )

    found: dict[tuple[str, str], dict[str, Any]] = {}
    ep_can_supersede = bool(ep_kind and ep_ts is not None and not ep.is_template_title)
    ep_title_tokens = ep.title_tokens

    for other in eligible:
        other_id = other.ep_id

        if other_id in semantic_hits:
            found[(other_id, "semantic")] = semantic_hits[other_id]

        other_tags = other.tags
        if ep_tags and other_tags:
            shared = ep_tags & other_tags
            if shared:
                score = len(shared) / len(ep_tags | other_tags)
                if score > 0:
                    found[(other_id, "shared_tag")] = _suggestion(
                        other_id,
                        "shared_tag",
                        score,
                        {
                            "tags": sorted(shared),
                            "from_class": ep_class,
                            "to_class": other.situation_class,
                        },
                    )

        other_ts = other.ts
        if (
            same_thread_seconds > 0
            and ep_chat
            and ep_chat == other.chat
            and ep_ts is not None
            and other_ts is not None
        ):
            delta = abs((ep_ts - other_ts).total_seconds())
            if delta <= same_thread_seconds:
                score = 1.0 - delta / same_thread_seconds
                found[(other_id, "same_thread")] = _suggestion(
                    other_id,
                    "same_thread",
                    score,
                    {"hours_apart": _round(delta / 3600), "chat": ep_chat},
                )

        other_entities = other.entities
        if ep_entities and other_entities:
            shared_entities = ep_entities & other_entities
            if allowed_entities is not None:
                shared_entities &= allowed_entities
            if shared_entities:
                score = len(shared_entities) / min(len(ep_entities), len(other_entities))
                if score >= entity_min:
                    evidence = {"entities": sorted(shared_entities)[:8], "shared": len(shared_entities)}
                    if df_cap is not None:
                        evidence["df_max"] = df_cap
                    found[(other_id, "entity")] = _suggestion(other_id, "entity", score, evidence)

        if (
            ep_can_supersede
            and ep_kind == other.kind
            and other_ts is not None
            and ep_ts > other_ts
            and not other.is_template_title
        ):
            score = _jaccard(ep_title_tokens, other.title_tokens)
            if score >= TITLE_MIN_SCORE:
                found[(other_id, "supersedes")] = _suggestion(
                    other_id,
                    "supersedes",
                    score,
                    {"title_jaccard": _round(score), "kind": ep_kind},
                )

    entity_hits = [(key, item) for key, item in found.items() if item["relation"] == "entity"]
    if len(entity_hits) > max(0, int(entity_top_k)):
        entity_hits.sort(key=lambda pair: (-pair[1]["score"], pair[1]["to_episode_id"]))
        keep = {key for key, _item in entity_hits[: max(0, int(entity_top_k))]}
        for key, _item in entity_hits:
            if key not in keep:
                del found[key]

    return sorted(
        found.values(),
        key=lambda item: (-item["score"], item["relation"], item["to_episode_id"]),
    )


def suggest_links(
    ep: Any,
    others: Iterable[Any],
    *,
    vectors: Mapping[str, Any] | None = None,
    now: Any = None,
    semantic_min: float = SEMANTIC_MIN,
    semantic_top_k: int = SEMANTIC_TOP_K,
    entity_min: float = ENTITY_MIN,
    entity_top_k: int = ENTITY_TOP_K,
    entity_df: Mapping[str, int] | None = None,
    corpus_size: int | None = None,
    entity_sets: Mapping[str, set[str]] | None = None,
    centered: Mapping[str, list[float]] | None = None,
) -> list[dict]:
    ep_view = _RowView(ep, entity_sets)
    if not ep_view.ep_id:
        return []
    clock = _as_dt(now)
    if clock is not None and ep_view.ts is not None and ep_view.ts > clock:
        return []
    other_views = [_RowView(other, entity_sets) for other in others]
    vec_map = vectors or {}
    if centered is None:
        centered = _centered_vectors(vec_map)
    return _suggest_links_views(
        ep_view,
        other_views,
        vectors=vec_map,
        centered=centered,
        clock=clock,
        semantic_min=semantic_min,
        semantic_top_k=semantic_top_k,
        entity_min=entity_min,
        entity_top_k=entity_top_k,
        entity_df=entity_df,
        corpus_size=corpus_size,
        same_thread_seconds=_same_thread_seconds(),
    )


def _load_vectors(store: Any) -> dict[str, list[float]]:
    if _vectors is None:
        return {}
    loader = getattr(_vectors, "load_embeddings", None)
    if not callable(loader):
        return {}
    try:
        loaded = loader(store.conn)
    except Exception:  # noqa: BLE001
        return {}
    return loaded or {}


def _episode_rows(store: Any, limit: int | None) -> list[dict]:
    rows = [dict(row) for row in store.conn.execute("SELECT * FROM episodes")]
    rows.sort(
        key=lambda row: (
            _parse_ts(_get(row, "ts")) or datetime.min.replace(tzinfo=TZ),
            _episode_id(row),
        ),
        reverse=True,
    )
    forgotten = getattr(store, "forgotten_map", None)
    if callable(forgotten):
        hidden = set(forgotten([_episode_id(row) for row in rows]))
        rows = [row for row in rows if _episode_id(row) not in hidden]
    retracted = getattr(store, "retracted_ids", None)
    if callable(retracted):
        gone = retracted([_episode_id(row) for row in rows])
        rows = [row for row in rows if _episode_id(row) not in gone]
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    return rows


def approved_episode_ids(store: Any) -> set[str]:
    rows = _episode_rows(store, None)
    ids = [str(_episode_id(row)) for row in rows]
    if not ids:
        return set()
    try:
        latest = store.latest_reviews(ids)
    except Exception:  # noqa: BLE001
        return set()
    return {
        str(key) for key, row in latest.items() if str(_get(row, "decision") or "") == "approved"
    }


def consolidatable_episode_ids(store: Any) -> set[str]:
    rows = _episode_rows(store, None)
    ids = [str(_episode_id(row)) for row in rows]
    if not ids:
        return set()
    try:
        latest = store.latest_reviews(ids)
    except Exception:  # noqa: BLE001
        return set()
    return {
        str(key)
        for key, row in latest.items()
        if str(_get(row, "decision") or "") in ("approved", "provisional")
    }


def needs_revision_episode_ids(store: Any) -> set[str]:
    ids = [str(_episode_id(row)) for row in _episode_rows(store, None)]
    if not ids:
        return set()
    try:
        latest = store.latest_reviews(ids)
    except Exception:  # noqa: BLE001
        return set()
    return {
        str(key)
        for key, row in latest.items()
        if str(_get(row, "decision") or "") == "needs_revision"
    }


def visible_episodes(store: Any, limit: int | None = None) -> list[dict]:
    return _episode_rows(store, limit)


def _existing_link_keys(store: Any) -> set[tuple[str, str, str]]:
    try:
        rows = store.conn.execute(
            "SELECT from_episode_id, to_episode_id, relation FROM episode_links"
        ).fetchall()
    except sqlite3.Error:
        return set()
    return {
        (str(row["from_episode_id"]), str(row["to_episode_id"]), str(row["relation"]))
        for row in rows
    }


@contextmanager
def _write_scope(store: Any):
    with ExitStack() as stack:
        lock = getattr(store, "write_lock", None)
        if callable(lock):
            stack.enter_context(lock())
        conn = getattr(store, "conn", None)
        transaction = getattr(store, "transaction", None)
        if callable(transaction) and not getattr(conn, "in_transaction", False):
            stack.enter_context(transaction())
        yield


def build_links(
    store: Any,
    *,
    limit: int | None = None,
    dry_run: bool = False,
    min_score: float = 0.0,
    semantic_min: float = SEMANTIC_MIN,
    semantic_top_k: int = SEMANTIC_TOP_K,
    entity_min: float = ENTITY_MIN,
    entity_top_k: int = ENTITY_TOP_K,
    created_by: str | None = None,
    allowed: set[str] | None = None,
    allow_unreviewed: bool = False,
    allow_needs_revision: bool = False,
    relations: set[str] | None = None,
) -> dict:
    rows = _episode_rows(store, limit)
    if allowed is not None:
        gate = allowed
    elif allow_unreviewed:
        gate = None
    else:
        gate = approved_episode_ids(store)
        if allow_needs_revision:
            gate = gate | needs_revision_episode_ids(store)
    approved = approved_episode_ids(store) if allow_needs_revision else None
    scanned_rows = len(rows)
    if gate is not None:
        rows = [row for row in rows if _episode_id(row) in gate]
    views = [_RowView(row) for row in rows]
    vectors = _load_vectors(store)
    if vectors:
        visible = {v.ep_id for v in views}
        vectors = {key: value for key, value in vectors.items() if key in visible}
    centered = _centered_vectors(vectors)
    entity_df: Counter[str] = Counter()
    for view in views:
        entity_df.update(view.entities)
    existing = _existing_link_keys(store)
    threshold = float(min_score)
    corpus_size = len(views)
    same_thread_seconds = _same_thread_seconds()

    precomputed_sem = _precompute_semantic_hits_numpy(
        views,
        vectors,
        centered,
        semantic_min=semantic_min,
        semantic_top_k=semantic_top_k,
    )

    planned: list[dict[str, Any]] = []
    planned_keys: set[tuple[str, str, str]] = set()
    scanned = 0
    skipped = 0

    for index, ep_view in enumerate(views):
        scanned += 1
        ep_id = ep_view.ep_id
        older = views[index + 1 :]
        sem_for_ep = (
            precomputed_sem.get(ep_id, {}) if precomputed_sem is not None else None
        )
        for item in _suggest_links_views(
            ep_view,
            older,
            vectors=vectors,
            centered=centered,
            clock=None,
            entity_df=entity_df,
            corpus_size=corpus_size,
            semantic_min=semantic_min,
            semantic_top_k=semantic_top_k,
            entity_min=entity_min,
            entity_top_k=entity_top_k,
            same_thread_seconds=same_thread_seconds,
            precomputed_semantic=sem_for_ep,
        ):
            if relations is not None and item["relation"] not in relations:
                continue
            if item["score"] < threshold:
                continue
            key = (ep_id, item["to_episode_id"], item["relation"])
            if key in existing or key in planned_keys:
                skipped += 1
                continue
            planned_keys.add(key)
            planned.append({"from_episode_id": ep_id, **item})

    by_relation: dict[str, int] = {}
    inserted = 0
    if dry_run:
        inserted = len(planned)
        for item in planned:
            relation = item["relation"]
            by_relation[relation] = by_relation.get(relation, 0) + 1
    elif planned:
        with _write_scope(store):
            for item in planned:
                relation = item["relation"]
                actor = created_by or (SEMANTIC_ACTOR if relation == "semantic" else LINKER_ACTOR)
                score = item["score"]
                if approved is not None and (
                    item["from_episode_id"] not in approved
                    or item["to_episode_id"] not in approved
                ):
                    actor = "linker:unreviewed"
                    score = score * 0.6
                if store.insert_episode_link(
                    from_episode_id=item["from_episode_id"],
                    to_episode_id=item["to_episode_id"],
                    relation=relation,
                    score=score,
                    evidence=item["evidence"],
                    created_by=actor,
                ):
                    inserted += 1
                    by_relation[relation] = by_relation.get(relation, 0) + 1
                else:
                    skipped += 1

    return {
        "scanned": scanned,
        "inserted": inserted,
        "skipped": skipped,
        "deferred_unreviewed": scanned_rows - len(rows),
        "by_relation": dict(sorted(by_relation.items())),
    }


def _class_rank(seed_classes: set[str], row: dict | None) -> int:
    if not seed_classes:
        return 1
    klass = str((row or {}).get("situation_class") or "").strip()
    if not klass:
        return 1
    if str((row or {}).get("kind") or "") == "conversation":
        klass = normalise_situation_class(klass) or klass
        seed_classes = {normalise_situation_class(item) or item for item in seed_classes}
    return 0 if klass in seed_classes else 2


def _same_thread_seconds() -> int:
    raw = os.environ.get("EPILOG_SAME_THREAD_SECONDS")
    if raw is None or not str(raw).strip():
        return SAME_THREAD_DEFAULT_SECONDS
    try:
        return max(0, int(float(str(raw).strip())))
    except (TypeError, ValueError):
        return SAME_THREAD_DEFAULT_SECONDS


def _meaningful_shared_tag(evidence: Any) -> bool:
    tags = evidence
    if isinstance(evidence, (bytes, bytearray)):
        try:
            tags = json.loads(evidence.decode("utf-8"))
        except (UnicodeDecodeError, TypeError, ValueError):
            return False
    elif isinstance(evidence, str):
        try:
            tags = json.loads(evidence)
        except (TypeError, ValueError):
            return False
    if isinstance(tags, dict):
        tags = tags.get("tags") or tags.get("tag") or ()
    if isinstance(tags, str):
        tags = [tags]
    seen_any = False
    for tag in tags or ():
        text = str(tag or "").strip().lower()
        if not text:
            continue
        seen_any = True
        if text in WEAK_TAGS or DATE_TAG.match(text):
            continue
        return True
    return not seen_any


def link_semantic_neighbors(
    store: Any,
    episode_id: str,
    *,
    min_sim: float,
    max_links: int = 3,
    same_kind_only: bool = True,
    same_scope_only: bool = True,
    vectors: Any = None,
    created_by: str = SEMANTIC_ACTOR,
) -> list[dict[str, Any]]:
    """Explicitly link one episode to up to ``max_links`` highest-similarity neighbors.

    ``min_sim`` is required (no hardcoded model-specific default). Defaults to
    ``same_kind_only=True`` and ``same_scope_only=True`` to prevent accidental
    cross-scope or cross-type edges. Enforces ``max_links`` across existing plus
    newly inserted outgoing semantic edges for ``episode_id``.
    """
    ep_id = str(episode_id or "").strip()
    cap = int(max_links)
    if not ep_id or cap <= 0:
        return []
    threshold = float(min_sim)
    src = store.get_episode(ep_id, include_forgotten=False)
    if not src or src.get("forgotten"):
        return []
    retracted_of = getattr(store, "retracted_ids", None)
    if callable(retracted_of) and ep_id in set(retracted_of([ep_id])):
        return []

    src_kind = str(src.get("kind") or "")
    src_chat = str(src.get("chat") or "").strip()
    if same_scope_only and not src_chat:
        return []

    existing_rows = store.conn.execute(
        "SELECT to_episode_id FROM episode_links WHERE from_episode_id=? AND relation='semantic'",
        (ep_id,),
    ).fetchall()
    existing_targets = {str(r[0]) for r in existing_rows}
    remaining = cap - len(existing_targets)
    if remaining <= 0:
        return []

    # Candidate query strictly honours same_kind_only / same_scope_only.
    clauses = ["id <> ?"]
    params: list[Any] = [ep_id]
    if same_kind_only:
        clauses.append("kind = ?")
        params.append(src_kind)
    if same_scope_only:
        clauses.append("chat = ?")
        params.append(src_chat)
    rows = store.conn.execute(
        f"SELECT id, kind, chat FROM episodes WHERE {' AND '.join(clauses)}",
        tuple(params),
    ).fetchall()
    if not rows:
        return []

    candidate_ids = [str(r[0]) for r in rows]
    gone: set[str] = set(retracted_of(candidate_ids)) if callable(retracted_of) else set()
    forgotten_fn = getattr(store, "forgotten_map", None)
    fgt: set[str] = set(forgotten_fn(candidate_ids)) if callable(forgotten_fn) else set()
    sup_fn = getattr(store, "superseded_map", None)
    if callable(sup_fn):
        sup_scope = (src_chat,) if same_scope_only else None
        sup: set[str] = set(sup_fn(candidate_ids, allowed_scopes=sup_scope))
    else:
        sup = set()
    eligible_ids = [
        cid for cid in candidate_ids
        if cid not in gone and cid not in fgt and cid not in sup and cid not in existing_targets
    ]
    if not eligible_ids:
        return []

    vec_space = vectors
    if vec_space is None:
        if _vectors is None:
            return []
        loader = getattr(_vectors, "load_centered_corpus", None)
        if not callable(loader):
            return []
        kind_filter = (src_kind,) if same_kind_only and src_kind else None
        scope_filter = (src_chat,) if same_scope_only else None
        vec_space, _ = loader(store.conn, kinds=kind_filter, allowed_scopes=scope_filter)
    if not vec_space or ep_id not in vec_space:
        return []

    src_vec = vec_space[ep_id]
    if hasattr(vec_space, "score_query"):
        scored = vec_space.score_query(
            src_vec,
            floor=threshold,
            k=remaining,
            exclude=existing_targets | {ep_id},
            subset_ids=eligible_ids,
        )
    else:
        tmp_scored: list[tuple[str, float]] = []
        for cid in eligible_ids:
            if cid not in vec_space:
                continue
            sim = _safe_cosine(src_vec, vec_space[cid])
            if sim >= threshold:
                tmp_scored.append((cid, sim))
        tmp_scored.sort(key=lambda pair: (-pair[1], pair[0]))
        scored = tmp_scored[:remaining]

    if not scored:
        return []

    inserted: list[dict[str, Any]] = []
    with _write_scope(store):
        for rank, (target_id, sim_score) in enumerate(scored, start=1):
            evidence = {
                "cosine_centered": _round(sim_score),
                "rank": rank,
                "same_kind_only": bool(same_kind_only),
                "same_scope_only": bool(same_scope_only),
            }
            if store.insert_episode_link(
                from_episode_id=ep_id,
                to_episode_id=target_id,
                relation="semantic",
                score=sim_score,
                evidence=evidence,
                created_by=created_by,
            ):
                inserted.append(
                    {
                        "from_episode_id": ep_id,
                        "to_episode_id": target_id,
                        "relation": "semantic",
                        "score": _round(sim_score),
                        "evidence": evidence,
                    }
                )
    return inserted


def expand(
    store: Any,
    episode_ids: Sequence[str],
    *,
    hops: int = 1,
    max_extra: int = 3,
    min_score: float = 0.5,
    allowed_scopes: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> list[dict]:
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

    seeds: list[str] = []
    for value in episode_ids or ():
        seed = str(value or "").strip()
        if seed and seed not in seeds:
            seeds.append(seed)
    hops = int(hops)
    max_extra = int(max_extra)
    if not seeds or hops <= 0 or max_extra <= 0:
        return []

    def _row_allowed(row: Mapping[str, Any] | None) -> bool:
        if not row or row.get("forgotten"):
            return False
        if scopes_set is not None and str(row.get("chat") or "").strip() not in scopes_set:
            return False
        if kinds_set is not None and str(row.get("kind") or "").strip() not in kinds_set:
            return False
        return True

    threshold = float(min_score)
    seen: set[str] = set(seeds)
    best: dict[str, dict[str, Any]] = {}
    frontier = list(seeds)
    get_episode = getattr(store, "get_episode", None)
    seed_classes: set[str] = set()
    if callable(get_episode):
        filtered_frontier: list[str] = []
        for seed in seeds:
            seed_row = get_episode(seed)
            if (scopes_set is not None or kinds_set is not None) and not _row_allowed(seed_row):
                continue
            filtered_frontier.append(seed)
            klass = str((seed_row or {}).get("situation_class") or "").strip()
            if klass:
                seed_classes.add(normalise_situation_class(klass) or klass)
        if scopes_set is not None or kinds_set is not None:
            frontier = filtered_frontier
            if not frontier:
                return []
    retracted_of = getattr(store, "retracted_ids", None)
    gone: set[str] = set(retracted_of()) if callable(retracted_of) else set()

    for _ in range(hops):
        candidates: dict[str, dict[str, Any]] = {}
        for source_id in frontier:
            for link in store.links_for_episode(source_id):
                relation = str(link.get("relation") or "")
                try:
                    score = float(link.get("score") or 0.0)
                except (TypeError, ValueError):
                    continue
                if score < threshold:
                    continue
                if relation == "shared_tag":
                    if score < SHARED_TAG_MIN:
                        continue
                    if not _meaningful_shared_tag(link.get("evidence")):
                        continue
                if str(link.get("from_episode_id") or "") == source_id:
                    target = str(link.get("to_episode_id") or "")
                else:
                    target = str(link.get("from_episode_id") or "")
                if not target or target in seen or target in gone:
                    continue
                row = None
                if callable(get_episode):
                    row = get_episode(target)
                    if not _row_allowed(row):
                        continue
                elif scopes_set is not None or kinds_set is not None:
                    continue
                current = candidates.get(target)
                proposal = {
                    "episode_id": target,
                    "via_episode_id": source_id,
                    "relation": relation,
                    "score": _round(score),
                    "_class_rank": _class_rank(seed_classes, row),
                }
                if current is None or (
                    proposal["score"], proposal["relation"], proposal["via_episode_id"]
                ) > (
                    current["score"], current["relation"], current["via_episode_id"]
                ):
                    candidates[target] = proposal

        if not candidates:
            break
        next_frontier: list[str] = []
        for target, proposal in candidates.items():
            best[target] = proposal
            seen.add(target)
            next_frontier.append(target)
        frontier = next_frontier

    ranked = sorted(
        best.values(),
        key=lambda item: (-item["score"], item["_class_rank"], item["episode_id"]),
    )
    return [{k: v for k, v in item.items() if k != "_class_rank"} for item in ranked[:max_extra]]
