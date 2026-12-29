"""Pluggable SQLite-backed conversational SessionBuffer with semantic shift & hot merge.

Zero external LLM SDK dependencies: turn settlement invokes a host-injected
``summarizer_fn(turns) -> EpisodeDraft`` callback and commits via ``Stance``
using Epilog's append-only ledger and tombstone supersession primitives.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from .config import ACTOR, iso
from .episode import Episode
from .minimal.hybrid import SMALL_CORPUS_MIN_VECTORS, prepare_vectors
from .scoring import _parse_ts_seconds
from .stance import Stance
from .store import SESSION_BUFFER_SCHEMA, Store
from .vectors import (
    EMBED_MODEL,
    center_query,
    cosine,
    delete_embedding,
    episode_view_texts,
    normalize,
    pack_vector,
    save_embedding,
    save_view_embedding,
    text_hash,
    unpack_vector,
)

VALID_DECAY_TIERS: frozenset[str] = frozenset({"protected", "durable", "ephemeral"})

# Empirically calibrated on multilingual-e5-small using in-distribution turn-mean centering
# (unified ``passage: `` prefix):
# - Raw uncentered cosine clusters tightly in [0.89, 0.96] even across unrelated topics.
# - Centering short conversational turns with long-summary episode_embeddings mean leaves
#   a strong stylistic residual (~0.50-0.62 even across unrelated topics).
# - Using an online persisted in-distribution turn mean (falling back to episode corpus_mean
#   when < 30 turns have been observed):
#   same-topic median ~ +0.16..+0.30, unrelated 2-turn topic shift pair_max <= +0.043
#   -> calibrated 2-turn shift gate = 0.08 (0/5 false splits, 5/5 true splits on 5+5 eval).
# - Mean-centered summary-to-summary cosine: different-event p90 ~ +0.415,
#   same-event continuation median ~ +0.48 -> calibrated hot-merge gate = 0.45.
DEFAULT_SHIFT_THRESHOLD = 0.08
DEFAULT_MERGE_THRESHOLD = 0.45
_TURN_MEAN_KV_PREFIX = "session_buffer:turn_mean:"

_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_LATIN_RUN_RE = re.compile(r"[A-Za-z0-9_]+")


def estimate_tokens(text: str) -> int:
    """Deterministic stdlib token estimate for mixed CJK and Latin text."""
    s = str(text or "").strip()
    if not s:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(s))
    non_cjk = _CJK_CHAR_RE.sub(" ", s)
    latin_tokens = sum(max(1, math.ceil(len(m.group(0)) / 4.0)) for m in _LATIN_RUN_RE.finditer(non_cjk))
    punct = len(re.findall(r"[^\sA-Za-z0-9_]", non_cjk))
    return max(1, cjk_count + latin_tokens + math.ceil(punct / 2.0))


def _coerce_iso_ts(raw: datetime | float | int | str | None) -> str:
    if raw is None:
        return iso()
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.isoformat(timespec="seconds")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return datetime.fromtimestamp(float(raw), tz=timezone.utc).isoformat(timespec="seconds")
    text = str(raw).strip()
    return text if text else iso()


@dataclass(frozen=True)
class SessionBufferConfig:
    """Tunable triggers and calibrated centered-cosine thresholds for SessionBuffer."""

    idle_timeout_seconds: float = 20.0 * 60.0
    max_turns: int = 25
    max_tokens: int = 3000
    min_turns_before_shift: int = 4
    window_turns: int = 5
    consecutive_shift_turns: int = 2
    shift_threshold: float = DEFAULT_SHIFT_THRESHOLD
    merge_window_seconds: float = 10.0 * 60.0
    merge_threshold: float = DEFAULT_MERGE_THRESHOLD
    use_mean_centering: bool = True
    embed_model: str = EMBED_MODEL


@dataclass(frozen=True)
class BufferedTurn:
    """One persisted pending turn isolated by ``chat_id``."""

    seq_id: int
    chat_id: str
    turn_id: str
    ts: str
    role: str
    speaker: str
    content: str
    token_count: int
    vector: tuple[float, ...] = ()
    low_sim_streak: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "chat_id": self.chat_id,
            "turn_id": self.turn_id,
            "ts": self.ts,
            "role": self.role,
            "speaker": self.speaker,
            "content": self.content,
            "token_count": self.token_count,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> "BufferedTurn":
        raw_meta = data.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            seq_id=int(data.get("seq_id") or 0),
            chat_id=str(data.get("chat_id") or ""),
            turn_id=str(data.get("turn_id") or ""),
            ts=str(data.get("ts") or ""),
            role=str(data.get("role") or "user"),
            speaker=str(data.get("speaker") or ""),
            content=str(data.get("content") or ""),
            token_count=int(data.get("token_count") or 0),
            vector=(),
            low_sim_streak=0,
            metadata=meta,
        )


@dataclass(frozen=True)
class EpisodeDraft:
    """Host-produced objective summary, decay tier, and metadata for one Episode."""

    title: str
    body: str
    narrative_summary: str = ""
    decay_tier: str = "durable"
    kind: str = "conversation"
    tags: tuple[str, ...] = ()
    anchors: tuple[str, ...] = ()
    situation_class: str = "對話"
    subjective_thought: str = ""
    confidence: str = "observed"
    review_decision: str = "approved"
    validate: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
    anchor: str = ""
    salience: float = 1.0


@dataclass(frozen=True)
class FlushResult:
    """Audit record returned whenever SessionBuffer settles buffered turns."""

    chat_id: str
    episode: Episode
    reason: str
    turn_count: int
    merged_from: str = ""
    merge_similarity: float | None = None


SummarizerFn = Callable[[Sequence[BufferedTurn]], EpisodeDraft]
EmbedTextsFn = Callable[[Sequence[str]], Sequence[Sequence[float]] | None]


def _default_embed_passages(texts: Sequence[str], model_name: str, *, prefix: str = "passage: ") -> list[list[float]] | None:
    from . import local_embed

    return local_embed.embed_texts(texts, model_name=model_name, prefix=prefix)


def _project_vec(
    vec: Sequence[float],
    corpus_mean: Sequence[float],
    *,
    use_centering: bool,
) -> list[float]:
    if use_centering and corpus_mean and len(vec) == len(corpus_mean):
        return center_query(vec, corpus_mean)
    return normalize(vec)


def _window_centered_similarity(
    candidate_vec: Sequence[float],
    window_vecs: Sequence[Sequence[float]],
    corpus_mean: Sequence[float],
    *,
    use_centering: bool,
) -> float | None:
    if not candidate_vec or not window_vecs:
        return None
    dim = len(candidate_vec)
    valid_win = [v for v in window_vecs if len(v) == dim]
    if not valid_win:
        return None
    proj_win = [
        _project_vec(v, corpus_mean, use_centering=use_centering)
        for v in valid_win
    ]
    proj_win = [v for v in proj_win if any(v)]
    if not proj_win:
        return None
    count = float(len(proj_win))
    win_avg = [0.0] * dim
    for v in proj_win:
        for idx, val in enumerate(v):
            win_avg[idx] += float(val) / count
    win_unit = normalize(win_avg)
    cand_unit = _project_vec(candidate_vec, corpus_mean, use_centering=use_centering)
    if not any(win_unit) or not any(cand_unit):
        return None
    return cosine(win_unit, cand_unit)


class SessionBuffer:
    """SQLite-backed turn buffer with 3-trigger flush and 10-minute hot merge."""

    def __init__(
        self,
        store: Store,
        summarizer_fn: SummarizerFn,
        *,
        config: SessionBufferConfig | None = None,
        embed_fn: EmbedTextsFn | None = None,
        auto_embed: bool = True,
        actor: str = ACTOR,
        sanitizer: Callable[[str], str] | None = ...,  # type: ignore[assignment]
    ) -> None:
        if not callable(summarizer_fn):
            raise TypeError("summarizer_fn must be callable")
        self.store = store
        self.summarizer_fn = summarizer_fn
        self.config = config or SessionBufferConfig()
        self._embed_fn = embed_fn
        self.auto_embed = bool(auto_embed)
        self.actor = str(actor or ACTOR)
        self._sanitizer = sanitizer
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self.store.write_lock():
            self.store.conn.executescript(SESSION_BUFFER_SCHEMA)

    def _embed_many(self, texts: Sequence[str], *, symmetric: bool = False) -> list[list[float]] | None:
        if not texts:
            return []
        if self._embed_fn is not None:
            res = self._embed_fn(texts)
            if res is None:
                return None
            return [[float(x) for x in vec] for vec in res]
        if not self.auto_embed:
            return None
        try:
            prefix = "query: " if symmetric else "passage: "
            return _default_embed_passages(texts, self.config.embed_model, prefix=prefix)
        except Exception:  # noqa: BLE001
            return None

    def _embed_one(self, text: str, *, symmetric: bool = False) -> tuple[float, ...]:
        clean = str(text or "").strip()
        if not clean:
            return ()
        vecs = self._embed_many([clean], symmetric=symmetric)
        if not vecs or not vecs[0]:
            return ()
        return tuple(float(x) for x in vecs[0])

    def _corpus_mean(self) -> list[float]:
        if not self.config.use_mean_centering:
            return []
        vectors, mean = prepare_vectors(self.store)
        if len(vectors) < SMALL_CORPUS_MIN_VECTORS:
            return []
        return list(mean) if mean else []

    def _turn_mean_kv_key(self) -> str:
        return f"{_TURN_MEAN_KV_PREFIX}{self.config.embed_model}"

    def _load_turn_mean_state(self) -> tuple[int, list[float]]:
        try:
            raw = self.store.kv_get(self._turn_mean_kv_key())
        except Exception:  # noqa: BLE001
            return 0, []
        if not raw:
            return 0, []
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(data, Mapping):
                return 0, []
            count = int(data.get("count") or 0)
            mean = [float(x) for x in (data.get("mean") or ())]
            if count > 0 and mean:
                return count, mean
        except (TypeError, ValueError):
            pass
        return 0, []

    def _update_turn_mean(self, vec: Sequence[float]) -> None:
        if not vec:
            return
        vals = [float(x) for x in vec]
        key = self._turn_mean_kv_key()
        with self.store.write_lock():
            count, mean = self._load_turn_mean_state()
            if count > 0 and len(mean) == len(vals):
                new_count = count + 1
                inv = 1.0 / float(new_count)
                new_mean = [m + (x - m) * inv for m, x in zip(mean, vals)]
            else:
                new_count = 1
                new_mean = vals
            self.store.kv_set(key, {"count": new_count, "mean": new_mean})

    def _turn_mean(self) -> list[float]:
        """Return in-distribution turn mean when >= 30 turns observed, else corpus mean."""
        if not self.config.use_mean_centering:
            return []
        count, mean = self._load_turn_mean_state()
        if count >= SMALL_CORPUS_MIN_VECTORS and mean:
            return mean
        return self._corpus_mean()

    @staticmethod
    def _row_to_turn(row: Any) -> BufferedTurn:
        blob = row["vector"]
        vec = tuple(unpack_vector(bytes(blob))) if blob else ()
        try:
            meta = json.loads(row["metadata"] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except ValueError:
            meta = {}
        return BufferedTurn(
            seq_id=int(row["id"]),
            chat_id=str(row["chat_id"]),
            turn_id=str(row["turn_id"] or ""),
            ts=str(row["ts"]),
            role=str(row["role"] or "user"),
            speaker=str(row["speaker"] or ""),
            content=str(row["content"] or ""),
            token_count=int(row["token_count"] or 0),
            vector=vec,
            low_sim_streak=int(row["low_sim_streak"] or 0),
            metadata=meta,
        )

    def pending_turns(self, chat_id: str) -> list[BufferedTurn]:
        clean_chat = str(chat_id or "").strip()
        if not clean_chat:
            return []
        rows = self.store.conn.execute(
            "SELECT id, chat_id, turn_id, ts, role, speaker, content, token_count,"
            " vector, low_sim_streak, metadata"
            " FROM pending_turns WHERE chat_id = ? ORDER BY id ASC",
            (clean_chat,),
        ).fetchall()
        return [self._row_to_turn(r) for r in rows]

    def pending_chat_ids(self) -> list[str]:
        rows = self.store.conn.execute(
            "SELECT DISTINCT chat_id FROM pending_turns ORDER BY chat_id ASC"
        ).fetchall()
        return [str(r[0]) for r in rows if r[0]]

    def _insert_pending_turn(
        self,
        *,
        chat_id: str,
        turn_id: str,
        ts_iso: str,
        role: str,
        speaker: str,
        content: str,
        tok_count: int,
        vec: Sequence[float],
        low_sim_streak: int,
        metadata: Mapping[str, Any] | None,
    ) -> BufferedTurn:
        blob = pack_vector(vec) if vec else None
        meta_dict = dict(metadata) if isinstance(metadata, Mapping) else {}
        meta_json = json.dumps(meta_dict, ensure_ascii=False)
        with self.store.write_lock():
            cur = self.store.conn.execute(
                "INSERT INTO pending_turns"
                " (chat_id, turn_id, ts, role, speaker, content, token_count,"
                "  vector, low_sim_streak, metadata, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chat_id,
                    turn_id,
                    ts_iso,
                    role,
                    speaker,
                    content,
                    int(tok_count),
                    blob,
                    int(low_sim_streak),
                    meta_json,
                    self.store.now_iso(),
                ),
            )
            seq_id = int(cur.lastrowid)
        return BufferedTurn(
            seq_id=seq_id,
            chat_id=chat_id,
            turn_id=turn_id,
            ts=ts_iso,
            role=role,
            speaker=speaker,
            content=content,
            token_count=int(tok_count),
            vector=tuple(float(x) for x in vec),
            low_sim_streak=int(low_sim_streak),
            metadata=meta_dict,
        )

    def _set_streak_value(self, seq_ids: Iterable[int], value: int) -> None:
        ids = [int(i) for i in seq_ids if i]
        if not ids:
            return
        marks = ",".join("?" for _ in ids)
        with self.store.write_lock():
            self.store.conn.execute(
                f"UPDATE pending_turns SET low_sim_streak = ? WHERE id IN ({marks})",
                (int(value), *ids),
            )

    def append(
        self,
        chat_id: str,
        content: str,
        *,
        role: str = "user",
        speaker: str = "",
        ts: datetime | float | int | str | None = None,
        turn_id: str = "",
        token_count: int | None = None,
        vector: Sequence[float] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> list[FlushResult]:
        """Append one turn for ``chat_id`` and trigger flush if any condition fires."""
        clean_chat = str(chat_id or "").strip()
        if not clean_chat:
            raise ValueError("chat_id is required")
        text = str(content or "")
        ts_iso = _coerce_iso_ts(ts)
        ts_sec = _parse_ts_seconds(ts_iso)
        tok_count = (
            max(0, int(token_count))
            if token_count is not None
            else estimate_tokens(text)
        )
        cfg = self.config
        flushed: list[FlushResult] = []

        # Resolve turn embedding outside any DB lock using unified passage prefix.
        turn_vec: tuple[float, ...] = (
            tuple(float(x) for x in vector)
            if vector is not None
            else self._embed_one(text, symmetric=False)
        )

        # Persist the incoming turn FIRST so summarizer/network failures never drop messages.
        inserted = self._insert_pending_turn(
            chat_id=clean_chat,
            turn_id=str(turn_id or ""),
            ts_iso=ts_iso,
            role=str(role or "user"),
            speaker=str(speaker or ""),
            content=text,
            tok_count=tok_count,
            vec=turn_vec,
            low_sim_streak=0,
            metadata=metadata,
        )
        new_id = inserted.seq_id
        if turn_vec:
            self._update_turn_mean(turn_vec)

        prior = [t for t in self.pending_turns(clean_chat) if t.seq_id < new_id]

        # 1. Idle Timeout check against turns preceding new_id
        if prior and ts_sec is not None:
            last_sec = _parse_ts_seconds(prior[-1].ts)
            if last_sec is not None and (ts_sec - last_sec) > cfg.idle_timeout_seconds:
                res = self._settle_turns(
                    clean_chat,
                    prior,
                    reason="idle_timeout",
                    flushed_at=ts_iso,
                )
                if res is not None:
                    flushed.append(res)
                prior = [t for t in self.pending_turns(clean_chat) if t.seq_id < new_id]

        # 2. Capacity Cap check (> max_turns or > max_tokens)
        if prior:
            cur_tokens = sum(t.token_count for t in prior)
            exceeds_turns = (len(prior) + 1) > cfg.max_turns
            exceeds_tokens = (cur_tokens + tok_count) > cfg.max_tokens
            if exceeds_turns or exceeds_tokens:
                cap_reason = "max_turns" if exceeds_turns else "max_tokens"
                res = self._settle_turns(
                    clean_chat,
                    prior,
                    reason=cap_reason,
                    flushed_at=ts_iso,
                )
                if res is not None:
                    flushed.append(res)
                prior = [t for t in self.pending_turns(clean_chat) if t.seq_id < new_id]

        # 3. Semantic Shift check (>= 4 anchor turns, compare vs recent 5 on-topic turns, 2-turn streak)
        if len(prior) >= cfg.min_turns_before_shift and turn_vec:
            prev_streak = max(0, int(prior[-1].low_sim_streak))
            anchor_end = max(0, len(prior) - prev_streak)
            anchor_turns = prior[:anchor_end]
            if len(anchor_turns) >= cfg.min_turns_before_shift:
                # Exclude recovered single-line interjections (low_sim_streak == -1) from centroid
                on_topic = [t for t in anchor_turns if t.low_sim_streak == 0 and t.vector]
                window_pool = on_topic if on_topic else [t for t in anchor_turns if t.vector]
                win_vecs = [t.vector for t in window_pool[-cfg.window_turns :]]
                turn_mean = self._turn_mean()
                sim = _window_centered_similarity(
                    turn_vec,
                    win_vecs,
                    turn_mean,
                    use_centering=cfg.use_mean_centering,
                )
                if sim is not None:
                    if sim < cfg.shift_threshold:
                        next_streak = prev_streak + 1
                        self._set_streak_value([new_id], next_streak)
                        if next_streak >= cfg.consecutive_shift_turns:
                            # Confirmed shift: flush pure anchor turns, keep trailing new-topic turns!
                            res = self._settle_turns(
                                clean_chat,
                                anchor_turns,
                                reason="semantic_shift",
                                flushed_at=ts_iso,
                            )
                            if res is not None:
                                flushed.append(res)
                            trailing_new = prior[anchor_end:]
                            self._set_streak_value(
                                [*(t.seq_id for t in trailing_new), new_id],
                                0,
                            )
                            prior = [t for t in self.pending_turns(clean_chat) if t.seq_id < new_id]
                    else:
                        if prev_streak > 0:
                            # Mark recovered single interjection (-1) so it stays in Episode
                            # transcript without polluting future 5-turn topic centroid.
                            self._set_streak_value((t.seq_id for t in prior[anchor_end:]), -1)

        # Single oversized turn (> max_tokens) on an empty prior buffer flushes immediately.
        if not prior and inserted.token_count > cfg.max_tokens:
            res = self._settle_turns(
                clean_chat,
                [inserted],
                reason="max_tokens",
                flushed_at=ts_iso,
            )
            if res is not None:
                flushed.append(res)

        return flushed

    def flush_idle(
        self,
        *,
        now: datetime | float | int | str | None = None,
    ) -> list[FlushResult]:
        """Sweep all ``chat_id`` buffers and flush any idle past ``idle_timeout_seconds``."""
        now_iso = _coerce_iso_ts(now)
        now_sec = _parse_ts_seconds(now_iso)
        if now_sec is None:
            return []
        results: list[FlushResult] = []
        for chat_id in self.pending_chat_ids():
            turns = self.pending_turns(chat_id)
            if not turns:
                continue
            last_sec = _parse_ts_seconds(turns[-1].ts)
            if last_sec is not None and (now_sec - last_sec) > self.config.idle_timeout_seconds:
                res = self._settle_turns(
                    chat_id,
                    turns,
                    reason="idle_timeout",
                    flushed_at=now_iso,
                )
                if res is not None:
                    results.append(res)
        return results

    def flush_chat(
        self,
        chat_id: str,
        *,
        reason: str = "manual",
        now: datetime | float | int | str | None = None,
    ) -> FlushResult | None:
        """Explicitly flush all currently buffered turns for ``chat_id``."""
        clean_chat = str(chat_id or "").strip()
        turns = self.pending_turns(clean_chat)
        if not turns:
            return None
        return self._settle_turns(
            clean_chat,
            turns,
            reason=reason,
            flushed_at=_coerce_iso_ts(now),
        )

    def _summary_representation(self, draft: EpisodeDraft) -> str:
        parts = [
            str(draft.title or "").strip(),
            str(draft.narrative_summary or "").strip(),
        ]
        if not parts[1]:
            parts[1] = str(draft.body or "").strip()[:400]
        if draft.anchors:
            parts.append(", ".join(str(a) for a in draft.anchors if a))
        return "\n".join(p for p in parts if p)

    def _load_merge_candidate(self, chat_id: str) -> dict[str, Any] | None:
        row = self.store.conn.execute(
            "SELECT episode_id, flushed_at, summary_text, vector, turns_json"
            " FROM session_merge_windows WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        if row is None:
            return None
        ep_id = str(row["episode_id"] or "").strip()
        if not ep_id or not self.store.episode_exists(ep_id):
            return None
        if ep_id in self.store.retracted_ids([ep_id]):
            return None
        if self.store.forgotten_map([ep_id]).get(ep_id):
            return None
        if self.store.superseded_map([ep_id]).get(ep_id):
            return None
        blob = row["vector"]
        vec = tuple(unpack_vector(bytes(blob))) if blob else ()
        try:
            raw_turns = json.loads(row["turns_json"] or "[]")
            prev_turns = (
                [BufferedTurn.from_payload(item) for item in raw_turns if isinstance(item, Mapping)]
                if isinstance(raw_turns, list)
                else []
            )
        except ValueError:
            prev_turns = []
        return {
            "episode_id": ep_id,
            "flushed_at": str(row["flushed_at"] or ""),
            "summary_text": str(row["summary_text"] or ""),
            "vector": vec,
            "turns": prev_turns,
        }

    def _compute_episode_vectors(
        self, ep: Episode
    ) -> tuple[dict[str, str], dict[str, int], list[list[float]]] | None:
        view_map = episode_view_texts(ep)
        unique_texts: list[str] = []
        t2i: dict[str, int] = {}
        for vtext in view_map.values():
            if vtext and vtext not in t2i:
                t2i[vtext] = len(unique_texts)
                unique_texts.append(vtext)
        if not unique_texts:
            return None
        vecs = self._embed_many(unique_texts)
        if not vecs or len(vecs) != len(unique_texts):
            return None
        return view_map, t2i, vecs

    def _save_episode_vectors(
        self,
        ep: Episode,
        computed: tuple[dict[str, str], dict[str, int], list[list[float]]] | None,
    ) -> None:
        if computed is None:
            return
        view_map, t2i, vecs = computed
        full_text = view_map["full"]
        if full_text in t2i:
            save_embedding(
                self.store.conn,
                ep.id,
                vecs[t2i[full_text]],
                model=self.config.embed_model,
                text_hash=text_hash(full_text),
                now=ep.ts,
            )
        for vname, vtext in view_map.items():
            if vtext in t2i:
                save_view_embedding(
                    self.store.conn,
                    ep.id,
                    vname,
                    vecs[t2i[vtext]],
                    model=self.config.embed_model,
                    text_hash=text_hash(vtext),
                    now=ep.ts,
                )

    def _settle_turns(
        self,
        chat_id: str,
        turns: Sequence[BufferedTurn],
        *,
        reason: str,
        flushed_at: str,
    ) -> FlushResult | None:
        if not turns:
            return None

        # Step 1: Call host-injected summarizer BEFORE mutating SQLite so errors never drop pending_turns.
        draft = self.summarizer_fn(list(turns))
        if not isinstance(draft, EpisodeDraft):
            raise TypeError(f"summarizer_fn must return EpisodeDraft, got {type(draft).__name__}")

        summary_text = self._summary_representation(draft)
        summary_vec = self._embed_one(summary_text)
        corpus_mean = self._corpus_mean()

        merged_from = ""
        merge_sim: float | None = None
        effective_turns = list(turns)
        effective_draft = draft
        effective_summary_text = summary_text
        effective_summary_vec = summary_vec

        # Step 2: 10-minute same-event Hot Merge check
        prev = self._load_merge_candidate(chat_id)
        flush_sec = _parse_ts_seconds(flushed_at)
        if prev is not None and flush_sec is not None and self.config.merge_window_seconds > 0:
            prev_sec = _parse_ts_seconds(prev["flushed_at"])
            if prev_sec is not None and 0.0 <= (flush_sec - prev_sec) <= self.config.merge_window_seconds:
                prev_vec = prev["vector"]
                if not prev_vec and prev["summary_text"]:
                    prev_vec = self._embed_one(prev["summary_text"])
                if prev_vec and summary_vec and len(prev_vec) == len(summary_vec):
                    p_old = _project_vec(
                        prev_vec, corpus_mean, use_centering=self.config.use_mean_centering
                    )
                    p_new = _project_vec(
                        summary_vec, corpus_mean, use_centering=self.config.use_mean_centering
                    )
                    if any(p_old) and any(p_new):
                        sim = cosine(p_old, p_new)
                        if sim >= self.config.merge_threshold:
                            merged_from = str(prev["episode_id"])
                            merge_sim = round(float(sim), 4)
                            combined = list(prev["turns"]) + list(turns)
                            merged_draft = self.summarizer_fn(combined)
                            if not isinstance(merged_draft, EpisodeDraft):
                                raise TypeError("summarizer_fn must return EpisodeDraft on merge")
                            effective_turns = combined
                            effective_draft = merged_draft
                            effective_summary_text = self._summary_representation(merged_draft)
                            effective_summary_vec = self._embed_one(effective_summary_text)

        tier = str(effective_draft.decay_tier or "durable").strip().lower()
        if tier not in VALID_DECAY_TIERS:
            raise ValueError(
                f"EpisodeDraft.decay_tier must be one of {sorted(VALID_DECAY_TIERS)}, got {effective_draft.decay_tier!r}"
            )
        merged_meta = dict(effective_draft.metadata or {})
        merged_meta.setdefault("lifetime", tier)
        merged_meta["decay_tier"] = tier
        merged_meta["flush_reason"] = reason
        if merged_from:
            merged_meta["merged_from"] = merged_from
            if merge_sim is not None:
                merged_meta["merge_similarity"] = merge_sim

        msg_ids = tuple(t.turn_id for t in effective_turns if t.turn_id)
        started_at = effective_turns[0].ts
        ended_at = effective_turns[-1].ts
        start_msg = msg_ids[0] if msg_ids else ""
        end_msg = msg_ids[-1] if msg_ids else ""
        seq_ids_to_delete = [t.seq_id for t in turns if t.seq_id]

        stance_kwargs: dict[str, Any] = {"actor": self.actor}
        if self._sanitizer is not ...:
            stance_kwargs["sanitizer"] = self._sanitizer
        stance = Stance(self.store, **stance_kwargs)

        # Precompute episode view embeddings OUTSIDE store.write_lock() / transaction()
        # using the exact sanitized text fields Stance.remember will persist.
        preview_ep = {
            "title": stance.sanitize(effective_draft.title),
            "narrative_summary": stance.sanitize(
                effective_draft.narrative_summary or effective_draft.title
            ),
            "body": stance.sanitize(effective_draft.body),
            "tags": tuple(effective_draft.tags),
            "anchors": tuple(
                cleaned
                for item in effective_draft.anchors
                for cleaned in (" ".join(stance.sanitize(str(item)).split()),)
                if cleaned
            ),
        }
        computed_vecs = self._compute_episode_vectors(preview_ep)  # type: ignore[arg-type]

        with self.store.write_lock(), self.store.transaction():
            # Concurrency / already-settled guard: verify every target turn is still pending.
            if seq_ids_to_delete:
                marks = ",".join("?" for _ in seq_ids_to_delete)
                live_rows = self.store.conn.execute(
                    f"SELECT id FROM pending_turns WHERE chat_id = ? AND id IN ({marks})",
                    (chat_id, *seq_ids_to_delete),
                ).fetchall()
                if len(live_rows) != len(seq_ids_to_delete):
                    return None
            if merged_from:
                live_prev = self._load_merge_candidate(chat_id)
                if live_prev is None or str(live_prev["episode_id"]) != merged_from:
                    return None

            ep = stance.remember(
                title=effective_draft.title,
                body=effective_draft.body,
                kind=effective_draft.kind,
                confidence=effective_draft.confidence,
                tags=tuple(effective_draft.tags),
                anchors=tuple(effective_draft.anchors),
                actor=self.actor,
                supersedes=merged_from,
                narrative_summary=effective_draft.narrative_summary or effective_draft.title,
                subjective_thought=effective_draft.subjective_thought,
                situation_class=effective_draft.situation_class,
                validate=effective_draft.validate,
                chat=chat_id,
                message_ids=msg_ids,
                started_at=started_at,
                ended_at=ended_at,
                start_msg_id=start_msg,
                end_msg_id=end_msg,
                ts=flushed_at,
                metadata=merged_meta,
                anchor=effective_draft.anchor,
                salience=effective_draft.salience,
            )

            if effective_draft.review_decision:
                rev_hash = hashlib.sha256(
                    f"{ep.id}:{effective_draft.review_decision}:{flushed_at}".encode("utf-8")
                ).hexdigest()[:8]
                self.store.insert_episode_review(
                    f"rev_sb_{rev_hash}",
                    ep.id,
                    effective_draft.review_decision,
                    note=f"session_buffer:{reason}",
                    reviewer=self.actor,
                    created_at=flushed_at,
                )

            if merged_from:
                # Apply append-only tombstone + purge old search/vector index entries.
                self.store._apply_tombstone(
                    merged_from,
                    reason=f"superseded_by:{ep.id}",
                    review_id="",
                    forgotten_at=flushed_at,
                )
                delete_embedding(self.store.conn, merged_from)

            if computed_vecs is not None:
                self._save_episode_vectors(ep, computed_vecs)

            if seq_ids_to_delete:
                marks = ",".join("?" for _ in seq_ids_to_delete)
                self.store.conn.execute(
                    f"DELETE FROM pending_turns WHERE id IN ({marks})",
                    tuple(seq_ids_to_delete),
                )

            turns_payload_json = json.dumps(
                [t.to_payload() for t in effective_turns],
                ensure_ascii=False,
            )
            vec_blob = pack_vector(effective_summary_vec) if effective_summary_vec else None
            self.store.conn.execute(
                "INSERT INTO session_merge_windows"
                " (chat_id, episode_id, flushed_at, summary_text, vector, turns_json, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(chat_id) DO UPDATE SET"
                " episode_id=excluded.episode_id,"
                " flushed_at=excluded.flushed_at,"
                " summary_text=excluded.summary_text,"
                " vector=excluded.vector,"
                " turns_json=excluded.turns_json,"
                " updated_at=excluded.updated_at",
                (
                    chat_id,
                    ep.id,
                    flushed_at,
                    effective_summary_text,
                    vec_blob,
                    turns_payload_json,
                    self.store.now_iso(),
                ),
            )

        return FlushResult(
            chat_id=chat_id,
            episode=ep,
            reason=reason,
            turn_count=len(effective_turns),
            merged_from=merged_from,
            merge_similarity=merge_sim,
        )
