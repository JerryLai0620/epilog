"""Episode embedding storage and centered-cosine similarity (optional NumPy fast path)."""
from __future__ import annotations

import hashlib
import math
import struct
import threading
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from .episode import parse_anchors
from .episode_format import HEADERS as _SECTION_HEADERS

try:  # pragma: no cover - optional accelerator; pure-Python fallback always preserved
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

HAS_NUMPY: bool = _np is not None

EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_DIM = 384
EMBED_VIEWS: tuple[str, ...] = ("event", "full")
_REFLECTION_HEADERS: tuple[str, ...] = _SECTION_HEADERS[1:]

_CACHE_LOCK = threading.RLock()
# Per-DB write generation counter incremented on every embedding mutation.
_DB_WRITE_GEN: dict[str, int] = {}
# Last observed PRAGMA data_version per connection id (detects external writes).
_CONN_DATA_VERSION: dict[int, int] = {}
# Cached centered corpora keyed by (db_key, model, kinds_key, scopes_key, ref_hash, qref_hash)
_CORPUS_CACHE: dict[
    tuple[Any, ...], tuple[tuple[Any, ...], "CenteredVectors", list[float]]
] = {}
_MAX_CACHED_CORPORA = 32
_MAX_TRACKED_CONNS = 256


def _validate_reference_means(
    reference_mean: Sequence[float] | None,
    query_reference_mean: Sequence[float] | None,
    *,
    expected_dim: int | None = None,
) -> tuple[list[float] | None, list[float] | None]:
    """Normalise optional symmetric or asymmetric external reference means."""
    if query_reference_mean is not None and reference_mean is None:
        raise ValueError("query_reference_mean requires reference_mean")
    ref = [float(x) for x in reference_mean] if reference_mean is not None else None
    qref = [float(x) for x in query_reference_mean] if query_reference_mean is not None else None
    if ref is not None and len(ref) == 0:
        raise ValueError("reference_mean must not be empty")
    if qref is not None and len(qref) == 0:
        raise ValueError("query_reference_mean must not be empty")
    if ref is not None and qref is not None and len(ref) != len(qref):
        raise ValueError(
            f"reference_mean ({len(ref)}) and query_reference_mean ({len(qref)}) dimensions differ"
        )
    if expected_dim is not None:
        if ref is not None and len(ref) != expected_dim:
            raise ValueError(
                f"reference_mean dimension {len(ref)} does not match vector dimension {expected_dim}"
            )
        if qref is not None and len(qref) != expected_dim:
            raise ValueError(
                f"query_reference_mean dimension {len(qref)} does not match vector dimension {expected_dim}"
            )
    return ref, qref


def _mean_digest(mean: Sequence[float] | None) -> str:
    if mean is None:
        return ""
    return hashlib.sha256(pack_vector(mean)).hexdigest()[:16]


class CenteredVectors(Mapping[str, list[float]]):
    """Read-only mapping of centered unit vectors with optional multi-view MaxSim.

    Supports optional external ``reference_mean`` (document centering) and
    ``query_reference_mean`` (query centering for asymmetric bi-encoders).
    """

    __slots__ = (
        "ids",
        "id_to_index",
        "matrix",
        "_dict",
        "extra_views",
        "reference_mean",
        "query_reference_mean",
    )

    def __init__(
        self,
        ids: Sequence[str],
        *,
        matrix: Any = None,
        vectors: dict[str, list[float]] | None = None,
        extra_views: Mapping[str, tuple["CenteredVectors", list[float]]] | None = None,
        reference_mean: Sequence[float] | None = None,
        query_reference_mean: Sequence[float] | None = None,
    ) -> None:
        ref, qref = _validate_reference_means(reference_mean, query_reference_mean)
        self.ids: tuple[str, ...] = tuple(str(i) for i in ids)
        self.id_to_index: dict[str, int] = {eid: idx for idx, eid in enumerate(self.ids)}
        self.matrix = matrix
        self._dict: dict[str, list[float]] | None = vectors
        self.extra_views: dict[str, tuple["CenteredVectors", list[float]]] = (
            dict(extra_views) if extra_views else {}
        )
        self.reference_mean: list[float] | None = ref
        self.query_reference_mean: list[float] | None = qref

    @classmethod
    def from_raw(
        cls,
        ids: Sequence[str],
        raw_vectors: Sequence[Sequence[float]],
        *,
        reference_mean: Sequence[float] | None = None,
        query_reference_mean: Sequence[float] | None = None,
        extra_views: Mapping[str, tuple["CenteredVectors", list[float]]] | None = None,
    ) -> "CenteredVectors":
        """Center raw document vectors using self-mean or injected reference mean(s)."""
        ref, qref = _validate_reference_means(reference_mean, query_reference_mean)
        id_list = [str(i) for i in ids]
        if not id_list or len(id_list) != len(raw_vectors):
            if id_list and len(id_list) != len(raw_vectors):
                raise ValueError("ids and raw_vectors must have the same length")
            return cls((), reference_mean=ref, query_reference_mean=qref, extra_views=extra_views)
        raw_map = dict(zip(id_list, raw_vectors))
        dim = len(raw_vectors[0])
        _validate_reference_means(ref, qref, expected_dim=dim)
        if HAS_NUMPY:
            mat = _np.asarray(raw_vectors, dtype=_np.float64)
            cv, _ = _center_matrix_numpy(id_list, mat, reference_mean=ref)
            cv.extra_views = dict(extra_views) if extra_views else {}
            cv.reference_mean = ref
            cv.query_reference_mean = qref
            return cv
        centered_dict, _ = _center_corpus_python(raw_map, reference_mean=ref)
        return cls(
            list(centered_dict.keys()),
            vectors=centered_dict,
            extra_views=extra_views,
            reference_mean=ref,
            query_reference_mean=qref,
        )

    def effective_query_mean(self, fallback_mean: Sequence[float] = ()) -> Sequence[float]:
        """Return query centering mean: query_reference_mean -> reference_mean -> fallback."""
        if self.query_reference_mean is not None:
            return self.query_reference_mean
        if self.reference_mean is not None:
            return self.reference_mean
        return fallback_mean

    def __getitem__(self, key: str) -> list[float]:
        if self._dict is not None:
            return self._dict[key]
        idx = self.id_to_index[key]
        return self.matrix[idx].tolist()

    def __iter__(self) -> Iterator[str]:
        return iter(self.ids)

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, key: object) -> bool:
        return key in self.id_to_index

    def as_dict(self) -> dict[str, list[float]]:
        if self._dict is None:
            if self.matrix is not None and len(self.ids):
                rows = self.matrix.tolist()
                self._dict = dict(zip(self.ids, rows))
            else:
                self._dict = {}
        return self._dict

    def score_query(
        self,
        query_vec: Sequence[float],
        *,
        floor: float = -1.0,
        k: int = 0,
        exclude: Iterable[str] = (),
        subset_ids: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Score a query vector against all (or a subset of) centered unit vectors."""
        if not self.ids or not query_vec:
            return []
        excluded = {str(item) for item in exclude} if exclude else set()
        if HAS_NUMPY and self.matrix is not None:
            q = _np.asarray(query_vec, dtype=_np.float64)
            if q.ndim != 1 or q.shape[0] != self.matrix.shape[1]:
                return []
            q_norm = float(_np.linalg.norm(q))
            if q_norm == 0.0:
                if floor > 0.0:
                    return []
                q_unit = q
            else:
                q_unit = q / q_norm
            if subset_ids is not None:
                sub_indices: list[int] = []
                sub_eids: list[str] = []
                seen: set[str] = set()
                for raw_id in subset_ids:
                    eid = str(raw_id)
                    if not eid or eid in seen or eid in excluded:
                        continue
                    idx = self.id_to_index.get(eid)
                    if idx is not None:
                        seen.add(eid)
                        sub_indices.append(idx)
                        sub_eids.append(eid)
                if not sub_indices:
                    return []
                scores_arr = self.matrix[sub_indices] @ q_unit
                _np.clip(scores_arr, -1.0, 1.0, out=scores_arr)
                scored = [
                    (eid, float(s))
                    for eid, s in zip(sub_eids, scores_arr.tolist())
                    if s >= floor
                ]
            else:
                scores_arr = self.matrix @ q_unit
                _np.clip(scores_arr, -1.0, 1.0, out=scores_arr)
                mask = scores_arr >= floor
                indices = _np.flatnonzero(mask)
                if indices.size == 0:
                    return []
                if excluded:
                    scored = [
                        (self.ids[idx], float(scores_arr[idx]))
                        for idx in indices.tolist()
                        if self.ids[idx] not in excluded
                    ]
                else:
                    vals = scores_arr[indices].tolist()
                    scored = [
                        (self.ids[idx], float(val))
                        for idx, val in zip(indices.tolist(), vals)
                    ]
            scored.sort(key=lambda pair: (-pair[1], pair[0]))
            return scored[:k] if k > 0 else scored

        # Pure-Python fallback
        vec_map = self.as_dict()
        scored_py: list[tuple[str, float]] = []
        if subset_ids is not None:
            seen_py: set[str] = set()
            for raw_id in subset_ids:
                eid = str(raw_id)
                if not eid or eid in seen_py or eid in excluded:
                    continue
                vec = vec_map.get(eid)
                if not vec:
                    continue
                seen_py.add(eid)
                try:
                    score = cosine(query_vec, vec)
                except ValueError:
                    continue
                if score >= floor:
                    scored_py.append((eid, score))
        else:
            for eid, vec in vec_map.items():
                if eid in excluded:
                    continue
                try:
                    score = cosine(query_vec, vec)
                except ValueError:
                    continue
                if score >= floor:
                    scored_py.append((eid, score))
        scored_py.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored_py[:k] if k > 0 else scored_py

    def _dense_scores_for_projected(self, projected_vec: Sequence[float]) -> list[float] | Any:
        """Compute cosine against every row in ``self.ids`` in index order."""
        n = len(self.ids)
        if n == 0 or not projected_vec:
            return _np.zeros(0, dtype=_np.float64) if HAS_NUMPY else []
        if HAS_NUMPY and self.matrix is not None:
            q = _np.asarray(projected_vec, dtype=_np.float64)
            if q.ndim != 1 or q.shape[0] != self.matrix.shape[1]:
                return _np.zeros(0, dtype=_np.float64)
            q_norm = float(_np.linalg.norm(q))
            if q_norm == 0.0:
                return _np.zeros(n, dtype=_np.float64)
            scores = self.matrix @ (q / q_norm)
            _np.clip(scores, -1.0, 1.0, out=scores)
            return scores
        vec_map = self.as_dict()
        out_py: list[float] = []
        for eid in self.ids:
            vec = vec_map.get(eid)
            if not vec:
                out_py.append(0.0)
                continue
            try:
                out_py.append(cosine(projected_vec, vec))
            except ValueError:
                out_py.append(0.0)
        return out_py

    def score_raw_queries(
        self,
        raw_queries: Sequence[Sequence[float]],
        primary_mean: Sequence[float],
        *,
        floor: float = -1.0,
        k: int = 0,
        exclude: Iterable[str] = (),
        subset_ids: Iterable[str] | None = None,
    ) -> tuple[list[tuple[str, float]], float, float]:
        """MaxSim score across multiple query variants and all indexed views.

        Returns ``(top_hits, corpus_mean_sim, corpus_std_sim)``.
        """
        n = len(self.ids)
        if n == 0 or not raw_queries:
            return [], 0.0, 0.0
        valid_queries = [q for q in raw_queries if q]
        if not valid_queries:
            return [], 0.0, 0.0
        excluded = {str(item) for item in exclude} if exclude else set()

        primary_q_mean = self.effective_query_mean(primary_mean)
        if HAS_NUMPY and self.matrix is not None:
            best = _np.full(n, -1.0, dtype=_np.float64)
            has_any = False
            for rq in valid_queries:
                try:
                    pq = center_query(rq, primary_q_mean)
                except ValueError:
                    continue
                arr = self._dense_scores_for_projected(pq)
                if arr.size == n:
                    _np.maximum(best, arr, out=best)
                    has_any = True
            for view_cv, view_mean in self.extra_views.values():
                if not len(view_cv):
                    continue
                aligned_idx = [self.id_to_index.get(eid, -1) for eid in view_cv.ids]
                valid_pairs = [(v_i, p_i) for v_i, p_i in enumerate(aligned_idx) if p_i >= 0]
                if not valid_pairs:
                    continue
                v_indices = [pair[0] for pair in valid_pairs]
                p_indices = [pair[1] for pair in valid_pairs]
                view_q_mean = view_cv.effective_query_mean(
                    self.query_reference_mean if self.query_reference_mean is not None else view_mean
                )
                for rq in valid_queries:
                    try:
                        pq_v = center_query(rq, view_q_mean)
                    except ValueError:
                        continue
                    v_arr = view_cv._dense_scores_for_projected(pq_v)
                    if isinstance(v_arr, _np.ndarray) and v_arr.size == len(view_cv.ids):
                        best[p_indices] = _np.maximum(best[p_indices], v_arr[v_indices])
                        has_any = True
            if not has_any:
                return [], 0.0, 0.0
            mu = float(best.mean())
            sd = float(best.std())
            if subset_ids is not None:
                scored_sub: list[tuple[str, float]] = []
                seen: set[str] = set()
                for raw_id in subset_ids:
                    eid = str(raw_id)
                    if not eid or eid in seen or eid in excluded:
                        continue
                    idx = self.id_to_index.get(eid)
                    if idx is not None:
                        seen.add(eid)
                        val = float(best[idx])
                        if val >= floor:
                            scored_sub.append((eid, val))
                scored_sub.sort(key=lambda pair: (-pair[1], pair[0]))
                return (scored_sub[:k] if k > 0 else scored_sub), mu, sd
            indices = _np.flatnonzero(best >= floor)
            if indices.size == 0:
                return [], mu, sd
            vals = best[indices].tolist()
            scored_all = [
                (self.ids[idx], float(val))
                for idx, val in zip(indices.tolist(), vals)
                if self.ids[idx] not in excluded
            ]
            scored_all.sort(key=lambda pair: (-pair[1], pair[0]))
            return (scored_all[:k] if k > 0 else scored_all), mu, sd

        # Pure-Python fallback with exact arithmetic parity
        best_py = [-1.0] * n
        has_any_py = False
        for rq in valid_queries:
            try:
                pq = center_query(rq, primary_q_mean)
            except ValueError:
                continue
            arr_py = self._dense_scores_for_projected(pq)
            if len(arr_py) == n:
                for i, val in enumerate(arr_py):
                    if val > best_py[i]:
                        best_py[i] = val
                has_any_py = True
        for view_cv, view_mean in self.extra_views.values():
            if not len(view_cv):
                continue
            view_q_mean = view_cv.effective_query_mean(
                self.query_reference_mean if self.query_reference_mean is not None else view_mean
            )
            for rq in valid_queries:
                try:
                    pq_v = center_query(rq, view_q_mean)
                except ValueError:
                    continue
                v_arr_py = view_cv._dense_scores_for_projected(pq_v)
                if len(v_arr_py) == len(view_cv.ids):
                    for eid, val in zip(view_cv.ids, v_arr_py):
                        p_idx = self.id_to_index.get(eid)
                        if p_idx is not None and val > best_py[p_idx]:
                            best_py[p_idx] = val
                    has_any_py = True
        if not has_any_py:
            return [], 0.0, 0.0
        mu_py = sum(best_py) / n
        sd_py = math.sqrt(sum((x - mu_py) * (x - mu_py) for x in best_py) / n)
        scored_out: list[tuple[str, float]] = []
        if subset_ids is not None:
            seen_py: set[str] = set()
            for raw_id in subset_ids:
                eid = str(raw_id)
                if not eid or eid in seen_py or eid in excluded:
                    continue
                idx = self.id_to_index.get(eid)
                if idx is not None:
                    seen_py.add(eid)
                    val = best_py[idx]
                    if val >= floor:
                        scored_out.append((eid, val))
        else:
            for idx, eid in enumerate(self.ids):
                if eid in excluded:
                    continue
                val = best_py[idx]
                if val >= floor:
                    scored_out.append((eid, val))
        scored_out.sort(key=lambda pair: (-pair[1], pair[0]))
        return (scored_out[:k] if k > 0 else scored_out), mu_py, sd_py


def _field(ep: Any, name: str, default: str = "") -> str:
    if isinstance(ep, Mapping):
        value = ep.get(name, default)
    else:
        value = getattr(ep, name, default)
    return default if value is None else str(value)


def _tags(ep: Any) -> str:
    if isinstance(ep, Mapping):
        value = ep.get("tags", "")
    else:
        value = getattr(ep, "tags", "")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Iterable):
        return ",".join(str(tag) for tag in value)
    return str(value)


def _anchors(ep: Any) -> str:
    raw = ep.get("anchors", "") if isinstance(ep, Mapping) else getattr(ep, "anchors", ())
    parsed = parse_anchors(raw)
    return ",".join(parsed) if parsed else ""


def episode_text(ep: Any) -> str:
    """Canonical full embedding text for an Episode (dict row or dataclass)."""
    base = "\n".join(
        (
            _field(ep, "title"),
            _field(ep, "narrative_summary"),
            _field(ep, "body"),
            _tags(ep),
        )
    )
    extra = _anchors(ep)
    return f"{base}\n{extra}" if extra else base


def _extract_factual_body(body: str) -> str:
    """Isolate the factual ``【內容】`` section when four-part format is present."""
    text = str(body or "").strip()
    if not text:
        return ""
    cut_positions = [text.find(hdr) for hdr in _REFLECTION_HEADERS if text.find(hdr) >= 0]
    if cut_positions:
        text = text[: min(cut_positions)].strip()
    content_hdr = _SECTION_HEADERS[0]
    if text.startswith(content_hdr):
        text = text[len(content_hdr) :].strip()
    return text


def episode_event_text(ep: Any) -> str:
    """Focused factual-event embedding text stripped of reflective monologue sections."""
    title = _field(ep, "title").strip()
    summary = _field(ep, "narrative_summary").strip()
    factual_body = _extract_factual_body(_field(ep, "body"))
    tags = _tags(ep).strip()
    anchors = _anchors(ep).strip()

    parts: list[str] = []
    if title:
        parts.append(title)
    if summary and summary != title and summary != factual_body:
        parts.append(summary)
    if factual_body and factual_body != title:
        parts.append(factual_body)
    if tags:
        parts.append(tags)
    if anchors:
        parts.append(anchors)
    return "\n".join(parts)


def episode_view_texts(ep: Any) -> dict[str, str]:
    """Return canonical texts for all multi-view embedding perspectives."""
    return {
        "event": episode_event_text(ep),
        "full": episode_text(ep),
    }


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pack_vector(vec: Iterable[float]) -> bytes:
    if HAS_NUMPY and isinstance(vec, _np.ndarray):
        return _np.asarray(vec, dtype="<f4").tobytes()
    values = [float(x) for x in vec]
    return struct.pack(f"<{len(values)}f", *values)


def unpack_vector(blob: bytes) -> list[float]:
    if not blob:
        return []
    if len(blob) % 4 != 0:
        raise ValueError(f"vector blob length {len(blob)} is not a multiple of 4")
    if HAS_NUMPY:
        return _np.frombuffer(blob, dtype="<f4").astype(_np.float64).tolist()
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def normalize(vec: Iterable[float]) -> list[float]:
    if HAS_NUMPY:
        arr = _np.asarray(list(vec) if not isinstance(vec, (list, tuple, _np.ndarray)) else vec, dtype=_np.float64)
        if arr.size == 0:
            return []
        norm = float(_np.linalg.norm(arr))
        if norm == 0.0:
            return [0.0] * int(arr.size)
        return (arr / norm).tolist()
    values = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in values))
    if norm == 0.0:
        return [0.0 for _ in values]
    return [x / norm for x in values]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector dimensions differ: {len(a)} != {len(b)}")
    if HAS_NUMPY and (isinstance(a, _np.ndarray) or isinstance(b, _np.ndarray) or len(a) >= 64):
        va = _np.asarray(a, dtype=_np.float64)
        vb = _np.asarray(b, dtype=_np.float64)
        na = float(_np.dot(va, va))
        nb = float(_np.dot(vb, vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        score = float(_np.dot(va, vb)) / math.sqrt(na * nb)
        return max(-1.0, min(1.0, score))
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        norm_a += fx * fx
        norm_b += fy * fy
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = dot / math.sqrt(norm_a * norm_b)
    return max(-1.0, min(1.0, score))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _conn_db_key(conn: Any) -> str:
    """Stable identifier for the SQLite database backing ``conn``."""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        for row in rows:
            name = row[1] if len(row) > 1 else ""
            if name == "main":
                filename = str(row[2] or "").strip() if len(row) > 2 else ""
                if filename:
                    return f"file:{filename}"
                break
    except Exception:  # noqa: BLE001
        pass
    return f"mem:{id(conn)}"


def _conn_data_version(conn: Any) -> int:
    try:
        row = conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def bump_embedding_write_gen(conn: Any) -> int:
    """Increment the in-process write generation for ``conn``'s database."""
    db_key = _conn_db_key(conn)
    with _CACHE_LOCK:
        gen = _DB_WRITE_GEN.get(db_key, 0) + 1
        _DB_WRITE_GEN[db_key] = gen
        return gen


def invalidate_embedding_cache(conn: Any | None = None) -> None:
    """Drop cached centered corpora (all or for a specific connection's DB)."""
    with _CACHE_LOCK:
        if conn is None:
            _CORPUS_CACHE.clear()
            _DB_WRITE_GEN.clear()
            _CONN_DATA_VERSION.clear()
            return
        db_key = _conn_db_key(conn)
        _DB_WRITE_GEN[db_key] = _DB_WRITE_GEN.get(db_key, 0) + 1
        for key in [k for k in _CORPUS_CACHE if k[0] == db_key]:
            _CORPUS_CACHE.pop(key, None)


def save_embedding(
    conn: Any,
    episode_id: str,
    vec: Iterable[float],
    *,
    model: str = EMBED_MODEL,
    text_hash: str = "",
    now: str | None = None,
) -> None:
    values = [float(x) for x in vec]
    conn.execute(
        "INSERT OR REPLACE INTO episode_embeddings"
        " (episode_id, model, dim, vector, text_hash, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (
            str(episode_id),
            str(model),
            len(values),
            pack_vector(values),
            str(text_hash or ""),
            str(now) if now is not None else _now_iso(),
        ),
    )
    bump_embedding_write_gen(conn)


def save_view_embedding(
    conn: Any,
    episode_id: str,
    view: str,
    vec: Iterable[float],
    *,
    model: str = EMBED_MODEL,
    text_hash: str = "",
    now: str | None = None,
) -> None:
    """Persist one named view embedding (e.g. ``event`` or ``full``)."""
    values = [float(x) for x in vec]
    conn.execute(
        "INSERT OR REPLACE INTO episode_view_embeddings"
        " (episode_id, view, model, dim, vector, text_hash, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            str(episode_id),
            str(view),
            str(model),
            len(values),
            pack_vector(values),
            str(text_hash or ""),
            str(now) if now is not None else _now_iso(),
        ),
    )
    bump_embedding_write_gen(conn)


def delete_embedding(
    conn: Any,
    episode_id: str,
    *,
    model: str | None = None,
) -> int:
    """Delete stored embedding(s) across legacy and multi-view tables."""
    if model is not None:
        cur = conn.execute(
            "DELETE FROM episode_embeddings WHERE episode_id=? AND model=?",
            (str(episode_id), str(model)),
        )
    else:
        cur = conn.execute(
            "DELETE FROM episode_embeddings WHERE episode_id=?",
            (str(episode_id),),
        )
    deleted = int(cur.rowcount or 0)
    try:
        if model is not None:
            vcur = conn.execute(
                "DELETE FROM episode_view_embeddings WHERE episode_id=? AND model=?",
                (str(episode_id), str(model)),
            )
        else:
            vcur = conn.execute(
                "DELETE FROM episode_view_embeddings WHERE episode_id=?",
                (str(episode_id),),
            )
        deleted += int(vcur.rowcount or 0)
    except Exception:  # noqa: BLE001 - table optional on legacy read-only DBs
        pass
    bump_embedding_write_gen(conn)
    return deleted


def load_view_embeddings(
    conn: Any,
    view: str,
    *,
    model: str = EMBED_MODEL,
) -> dict[str, list[float]]:
    try:
        rows = conn.execute(
            "SELECT episode_id, vector FROM episode_view_embeddings WHERE model=? AND view=?",
            (str(model), str(view)),
        ).fetchall()
    except Exception:  # noqa: BLE001
        return {}
    return {str(row[0]): unpack_vector(bytes(row[1])) for row in rows}


def load_embeddings(conn: Any, *, model: str = EMBED_MODEL) -> dict[str, list[float]]:
    rows = conn.execute(
        "SELECT episode_id, vector FROM episode_embeddings WHERE model=?",
        (str(model),),
    ).fetchall()
    return {str(row[0]): unpack_vector(bytes(row[1])) for row in rows}


def _center_matrix_numpy(
    ids: list[str],
    mat: Any,
    *,
    reference_mean: Sequence[float] | None = None,
    query_reference_mean: Sequence[float] | None = None,
) -> tuple[CenteredVectors, list[float]]:
    if reference_mean is not None:
        mean_arr = _np.asarray(reference_mean, dtype=_np.float64)
        if mean_arr.shape != (mat.shape[1],):
            raise ValueError(
                f"reference_mean dimension {mean_arr.shape} does not match matrix dim {mat.shape[1]}"
            )
    else:
        mean_arr = mat.mean(axis=0)
    shifted = mat - mean_arr
    norms = _np.linalg.norm(shifted, axis=1, keepdims=True)
    safe_norms = _np.where(norms == 0.0, 1.0, norms)
    normalized = shifted / safe_norms
    # Zero out rows that had zero norm so they stay exact 0.0
    zero_mask = norms[:, 0] == 0.0
    if bool(_np.any(zero_mask)):
        normalized[zero_mask] = 0.0
    return (
        CenteredVectors(
            ids,
            matrix=normalized,
            reference_mean=reference_mean,
            query_reference_mean=query_reference_mean,
        ),
        mean_arr.tolist(),
    )


def _build_centered_from_rows(
    rows: Sequence[Any],
    *,
    reference_mean: Sequence[float] | None = None,
    query_reference_mean: Sequence[float] | None = None,
) -> tuple[CenteredVectors, list[float]]:
    ref, qref = _validate_reference_means(reference_mean, query_reference_mean)
    if not rows:
        return CenteredVectors((), reference_mean=ref, query_reference_mean=qref), (list(ref) if ref is not None else [])
    if HAS_NUMPY:
        ids: list[str] = []
        blobs: list[bytes] = []
        byte_len: int | None = None
        valid = True
        for row in rows:
            blob = bytes(row[1])
            blen = len(blob)
            if blen == 0 or blen % 4 != 0:
                valid = False
                break
            if byte_len is None:
                byte_len = blen
            elif blen != byte_len:
                valid = False
                break
            ids.append(str(row[0]))
            blobs.append(blob)
        if valid and byte_len is not None and ids:
            dim = byte_len // 4
            _validate_reference_means(ref, qref, expected_dim=dim)
            buf = b"".join(blobs)
            mat = _np.frombuffer(buf, dtype="<f4").reshape(len(ids), dim).astype(_np.float64)
            return _center_matrix_numpy(ids, mat, reference_mean=ref, query_reference_mean=qref)
        return CenteredVectors((), reference_mean=ref, query_reference_mean=qref), (list(ref) if ref is not None else [])
    raw = {str(row[0]): unpack_vector(bytes(row[1])) for row in rows}
    centered_dict, mean = _center_corpus_python(raw, reference_mean=ref)
    return (
        CenteredVectors(
            list(centered_dict.keys()),
            vectors=centered_dict,
            reference_mean=ref,
            query_reference_mean=qref,
        ),
        mean,
    )


def _norm_filter_tuple(values: Sequence[str] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = str(raw or "").strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def load_centered_corpus(
    conn: Any,
    *,
    model: str = EMBED_MODEL,
    kinds: Sequence[str] | None = None,
    allowed_scopes: Sequence[str] | None = None,
    reference_mean: Sequence[float] | None = None,
    query_reference_mean: Sequence[float] | None = None,
) -> tuple[CenteredVectors, list[float]]:
    """Load, mean-center, and cache legacy + multi-view embeddings.

    Optional ``kinds`` and ``allowed_scopes`` strictly filter via ``episodes``
    (empty whitelist fails closed to an empty corpus). Optional external
    ``reference_mean`` (and ``query_reference_mean`` for asymmetric bi-encoders)
    override corpus self-centering for zero-drift vector spaces.
    """
    ref, qref = _validate_reference_means(reference_mean, query_reference_mean)
    kinds_key = _norm_filter_tuple(kinds)
    scopes_key = _norm_filter_tuple(allowed_scopes)
    if (kinds_key is not None and not kinds_key) or (scopes_key is not None and not scopes_key):
        return CenteredVectors((), reference_mean=ref, query_reference_mean=qref), (list(ref) if ref is not None else [])

    model_str = str(model)
    db_key = _conn_db_key(conn)
    dv = _conn_data_version(conn)
    conn_id = id(conn)
    cache_key = (
        db_key,
        model_str,
        tuple(sorted(kinds_key)) if kinds_key is not None else None,
        tuple(sorted(scopes_key)) if scopes_key is not None else None,
        _mean_digest(ref),
        _mean_digest(qref),
    )

    # Cheap metadata fingerprint across both legacy and multi-view tables.
    try:
        meta_row = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(MAX(updated_at), '')"
            " FROM episode_embeddings WHERE model=?",
            (model_str,),
        ).fetchone()
        if meta_row is None:
            row_count, max_rowid, max_updated = 0, 0, ""
        else:
            row_count = int(meta_row[0] or 0)
            max_rowid = int(meta_row[1] or 0)
            max_updated = str(meta_row[2] or "")
    except Exception:  # noqa: BLE001
        row_count, max_rowid, max_updated = 0, 0, ""

    try:
        vmeta_row = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(MAX(updated_at), '')"
            " FROM episode_view_embeddings WHERE model=?",
            (model_str,),
        ).fetchone()
        if vmeta_row is None:
            v_count, v_max_rowid, v_max_updated = 0, 0, ""
        else:
            v_count = int(vmeta_row[0] or 0)
            v_max_rowid = int(vmeta_row[1] or 0)
            v_max_updated = str(vmeta_row[2] or "")
    except Exception:  # noqa: BLE001
        v_count, v_max_rowid, v_max_updated = 0, 0, ""

    if row_count == 0 and v_count == 0:
        with _CACHE_LOCK:
            _CONN_DATA_VERSION[conn_id] = dv
            write_gen = _DB_WRITE_GEN.get(db_key, 0)
            version = (write_gen, 0, 0, "", 0, 0, "")
            cached = _CORPUS_CACHE.get(cache_key)
            if cached is not None and cached[0] == version:
                return cached[1], cached[2]
            empty = CenteredVectors((), reference_mean=ref, query_reference_mean=qref)
            empty_mean = list(ref) if ref is not None else []
            _CORPUS_CACHE[cache_key] = (version, empty, empty_mean)
            return empty, empty_mean

    with _CACHE_LOCK:
        prev_dv = _CONN_DATA_VERSION.get(conn_id)
        if prev_dv is not None and dv != prev_dv:
            _DB_WRITE_GEN[db_key] = _DB_WRITE_GEN.get(db_key, 0) + 1
        _CONN_DATA_VERSION[conn_id] = dv
        if len(_CONN_DATA_VERSION) > _MAX_TRACKED_CONNS:
            _CONN_DATA_VERSION.clear()
            _CONN_DATA_VERSION[conn_id] = dv

        write_gen = _DB_WRITE_GEN.get(db_key, 0)
        version = (
            write_gen,
            row_count,
            max_rowid,
            max_updated,
            v_count,
            v_max_rowid,
            v_max_updated,
        )
        cached = _CORPUS_CACHE.get(cache_key)
        if cached is not None and cached[0] == version:
            return cached[1], cached[2]

    # When kinds or allowed_scopes are explicitly specified, restrict strictly via episodes.
    eligible_ids: set[str] | None = None
    if kinds_key is not None or scopes_key is not None:
        clauses: list[str] = []
        ep_params: list[Any] = []
        if kinds_key is not None:
            k_marks = ",".join("?" for _ in kinds_key)
            clauses.append(f"kind IN ({k_marks})")
            ep_params.extend(kinds_key)
        if scopes_key is not None:
            s_marks = ",".join("?" for _ in scopes_key)
            clauses.append(f"chat IN ({s_marks})")
            ep_params.extend(scopes_key)
        where_sql = " AND ".join(clauses)
        eligible_ids = {
            str(r[0])
            for r in conn.execute(
                f"SELECT id FROM episodes WHERE {where_sql}",
                tuple(ep_params),
            ).fetchall()
        }
        if not eligible_ids:
            empty = CenteredVectors((), reference_mean=ref, query_reference_mean=qref)
            empty_mean = list(ref) if ref is not None else []
            with _CACHE_LOCK:
                _CORPUS_CACHE[cache_key] = (version, empty, empty_mean)
            return empty, empty_mean

    full_by_id: dict[str, bytes] = {}
    if row_count > 0:
        for row in conn.execute(
            "SELECT episode_id, vector FROM episode_embeddings WHERE model=?",
            (model_str,),
        ).fetchall():
            eid = str(row[0])
            if eligible_ids is None or eid in eligible_ids:
                full_by_id[eid] = bytes(row[1])

    extra_rows_by_view: dict[str, list[tuple[str, bytes]]] = {}
    if v_count > 0:
        for row in conn.execute(
            "SELECT episode_id, view, vector FROM episode_view_embeddings WHERE model=?",
            (model_str,),
        ).fetchall():
            eid = str(row[0])
            if eligible_ids is not None and eid not in eligible_ids:
                continue
            view_name = str(row[1])
            blob = bytes(row[2])
            if view_name == "full":
                full_by_id[eid] = blob
            else:
                extra_rows_by_view.setdefault(view_name, []).append((eid, blob))

    # Ensure every episode with an extra view also has a primary slot so ids is complete.
    for v_rows in extra_rows_by_view.values():
        for eid, blob in v_rows:
            full_by_id.setdefault(eid, blob)

    if not full_by_id:
        empty = CenteredVectors((), reference_mean=ref, query_reference_mean=qref)
        empty_mean = list(ref) if ref is not None else []
        with _CACHE_LOCK:
            _CORPUS_CACHE[cache_key] = (version, empty, empty_mean)
        return empty, empty_mean

    centered, mean = _build_centered_from_rows(
        list(full_by_id.items()),
        reference_mean=ref,
        query_reference_mean=qref,
    )
    if len(centered):
        for view_name, v_rows in extra_rows_by_view.items():
            if not v_rows:
                continue
            view_cv, view_mean = _build_centered_from_rows(
                v_rows,
                reference_mean=ref,
                query_reference_mean=qref,
            )
            if len(view_cv):
                centered.extra_views[view_name] = (view_cv, view_mean)

    with _CACHE_LOCK:
        if len(_CORPUS_CACHE) >= _MAX_CACHED_CORPORA:
            _CORPUS_CACHE.clear()
        _CORPUS_CACHE[cache_key] = (version, centered, mean)
    return centered, mean


def _center_corpus_python(
    vectors: Mapping[str, Any],
    *,
    reference_mean: Sequence[float] | None = None,
) -> tuple[dict[str, list[float]], list[float]]:
    if not vectors:
        return {}, ([float(x) for x in reference_mean] if reference_mean is not None else [])
    try:
        dims = {len(vec) for vec in vectors.values()}
    except TypeError:
        return {}, []
    if len(dims) != 1:
        return {}, []
    dim = dims.pop()
    if not dim:
        return {}, []
    if reference_mean is not None:
        if len(reference_mean) != dim:
            raise ValueError(
                f"reference_mean dimension {len(reference_mean)} does not match vector dimension {dim}"
            )
        mean = [float(x) for x in reference_mean]
    else:
        count = len(vectors)
        mean = [0.0] * dim
        for vec in vectors.values():
            for index, value in enumerate(vec):
                mean[index] += float(value)
        mean = [value / count for value in mean]
    centered: dict[str, list[float]] = {}
    for episode_id, vec in vectors.items():
        centered[str(episode_id)] = normalize(
            [float(value) - mean[index] for index, value in enumerate(vec)]
        )
    return centered, mean


def center_corpus(
    vectors: Mapping[str, Any],
    *,
    reference_mean: Sequence[float] | None = None,
    query_reference_mean: Sequence[float] | None = None,
) -> tuple[dict[str, list[float]], list[float]]:
    """Mean-center and L2-normalize a corpus; return ``(centered, mean)``."""
    ref, _qref = _validate_reference_means(reference_mean, query_reference_mean)
    if not vectors:
        return {}, (list(ref) if ref is not None else [])
    if HAS_NUMPY:
        ids: list[str] = []
        rows: list[Any] = []
        dim: int | None = None
        for episode_id, vec in vectors.items():
            try:
                vlen = len(vec)
            except TypeError:
                return {}, []
            if dim is None:
                dim = vlen
            elif vlen != dim:
                return {}, []
            ids.append(str(episode_id))
            rows.append(vec)
        if not dim:
            return {}, []
        _validate_reference_means(ref, _qref, expected_dim=dim)
        mat = _np.asarray(rows, dtype=_np.float64)
        centered_obj, mean = _center_matrix_numpy(
            ids, mat, reference_mean=ref, query_reference_mean=_qref
        )
        return centered_obj.as_dict(), mean
    return _center_corpus_python(vectors, reference_mean=ref)


def center_query(query: Any, mean: Sequence[float]) -> list[float]:
    """Project one query vector into a mean-centered corpus space."""
    if not mean:
        return normalize(query)
    if len(query) != len(mean):
        raise ValueError(
            f"query dimension {len(query)} does not match corpus mean {len(mean)}"
        )
    if HAS_NUMPY:
        q = _np.asarray(query, dtype=_np.float64)
        m = _np.asarray(mean, dtype=_np.float64)
        shifted = q - m
        norm = float(_np.linalg.norm(shifted))
        if norm == 0.0:
            return [0.0] * int(shifted.size)
        return (shifted / norm).tolist()
    return normalize(
        [float(value) - mean[index] for index, value in enumerate(query)]
    )


def top_neighbors(
    query: Any,
    vectors: Mapping[str, Sequence[float]],
    *,
    k: int = 8,
    min_score: float = 0.75,
    exclude: Iterable[str] = (),
) -> list[tuple[str, float]]:
    if k <= 0:
        return []
    base = vectors[query] if isinstance(query, str) else query
    if isinstance(vectors, CenteredVectors):
        return vectors.score_query(base, floor=min_score, k=k, exclude=exclude)
    excluded = {str(item) for item in exclude}
    if HAS_NUMPY and len(vectors) >= 8:
        q = _np.asarray(base, dtype=_np.float64)
        q_dim = q.shape[0] if q.ndim == 1 else -1
        q_norm = float(_np.linalg.norm(q)) if q_dim > 0 else 0.0
        ids: list[str] = []
        rows: list[Sequence[float]] = []
        for episode_id, vec in vectors.items():
            key = str(episode_id)
            if key in excluded:
                continue
            if len(vec) != q_dim:
                raise ValueError(f"vector dimensions differ: {q_dim} != {len(vec)}")
            ids.append(key)
            rows.append(vec)
        if not ids:
            return []
        if q_norm == 0.0:
            scored = [(eid, 0.0) for eid in ids if 0.0 >= min_score]
            scored.sort(key=lambda pair: (-pair[1], pair[0]))
            return scored[:k]
        mat = _np.asarray(rows, dtype=_np.float64)
        norms = _np.linalg.norm(mat, axis=1)
        dots = mat @ q
        denom = norms * q_norm
        with _np.errstate(divide="ignore", invalid="ignore"):
            scores_arr = _np.where(denom == 0.0, 0.0, dots / denom)
        _np.clip(scores_arr, -1.0, 1.0, out=scores_arr)
        indices = _np.flatnonzero(scores_arr >= min_score)
        if indices.size == 0:
            return []
        vals = scores_arr[indices].tolist()
        scored = [(ids[idx], float(val)) for idx, val in zip(indices.tolist(), vals)]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    scored_py: list[tuple[str, float]] = []
    for episode_id, vec in vectors.items():
        key = str(episode_id)
        if key in excluded:
            continue
        score = cosine(base, vec)
        if score >= min_score:
            scored_py.append((key, score))
    scored_py.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored_py[:k]
