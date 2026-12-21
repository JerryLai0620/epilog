"""Automated regression tests for Epilog v1.2 Phase 2 SessionBuffer."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pytest

from epilog import (
    BufferedTurn,
    EpisodeDraft,
    SessionBuffer,
    SessionBufferConfig,
    Store,
    classify_decay_tier,
    hybrid_recall,
    vectors,
)

_T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)


def _ts(minutes: float) -> str:
    return (_T0 + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def _keyword_embed(texts: Sequence[str]) -> list[list[float]]:
    """Deterministic 4D unit embedder without external model dependencies."""
    out: list[list[float]] = []
    for raw in texts:
        low = raw.lower()
        if "sqlite" in low or "database" in low or "wal" in low:
            out.append([1.0, 0.0, 0.0, 0.0])
        elif "hotpot" in low or "dinner" in low or "火鍋" in low:
            out.append([0.0, 1.0, 0.0, 0.0])
        elif "guitar" in low or "bass" in low or "music" in low:
            out.append([0.0, 0.0, 1.0, 0.0])
        else:
            out.append([0.0, 0.0, 0.0, 1.0])
    return out


def _simple_summarizer(turns: Sequence[BufferedTurn]) -> EpisodeDraft:
    joined = " | ".join(t.content for t in turns)
    first = turns[0].content
    return EpisodeDraft(
        title=f"Summary ({len(turns)} turns): {first[:28]}",
        body=f"Objective summary of {len(turns)} turn(s): {joined}",
        narrative_summary=joined[:240],
        decay_tier="durable",
        tags=("session-buffer",),
        anchors=(turns[0].speaker or "chat",),
        metadata={"affect": "calm", "stance": "direct"},
    )


def test_pending_turns_persistence_and_chat_isolation_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    store1 = Store(db_path)
    try:
        buf1 = SessionBuffer(
            store1,
            _simple_summarizer,
            embed_fn=_keyword_embed,
        )
        assert buf1.append("chat-alpha", "SQLite WAL tuning step 1", speaker="Vera", ts=_ts(0), turn_id="m1") == []
        assert buf1.append("chat-beta", "Dinner hotpot tonight?", speaker="Chuck", ts=_ts(1), turn_id="b1") == []
        assert buf1.append("chat-alpha", "SQLite WAL checkpoint step 2", speaker="Dave", ts=_ts(2), turn_id="m2") == []
    finally:
        store1.close()

    # Reopen brand-new Store + SessionBuffer simulating full process restart
    store2 = Store(db_path)
    try:
        buf2 = SessionBuffer(
            store2,
            _simple_summarizer,
            embed_fn=_keyword_embed,
        )
        assert buf2.pending_chat_ids() == ["chat-alpha", "chat-beta"]
        alpha = buf2.pending_turns("chat-alpha")
        beta = buf2.pending_turns("chat-beta")
        assert [t.turn_id for t in alpha] == ["m1", "m2"]
        assert [t.turn_id for t in beta] == ["b1"]
        assert alpha[0].vector == (1.0, 0.0, 0.0, 0.0)

        res = buf2.flush_chat("chat-alpha", now=_ts(3))
        assert res is not None
        assert res.turn_count == 2
        assert buf2.pending_turns("chat-alpha") == []
        # chat-beta remains strictly untouched
        assert [t.turn_id for t in buf2.pending_turns("chat-beta")] == ["b1"]
    finally:
        store2.close()


def test_idle_timeout_and_capacity_caps_trigger_flush(tmp_path: Path) -> None:
    store = Store(tmp_path / "triggers.db")
    try:
        buf = SessionBuffer(
            store,
            _simple_summarizer,
            embed_fn=_keyword_embed,
        )
        # 1) Idle Timeout (> 20 minutes)
        assert buf.append("chat-idle", "SQLite note 1", ts=_ts(0), turn_id="i1") == []
        assert buf.append("chat-idle", "SQLite note 2", ts=_ts(15), turn_id="i2") == []
        # 21 minutes after last message -> flushes i1+i2 before buffering i3
        flushed_idle = buf.append("chat-idle", "Music bass practice", ts=_ts(36.5), turn_id="i3")
        assert len(flushed_idle) == 1
        assert flushed_idle[0].reason == "idle_timeout"
        assert flushed_idle[0].turn_count == 2
        assert [t.turn_id for t in buf.pending_turns("chat-idle")] == ["i3"]

        # Background sweep flush_idle
        swept = buf.flush_idle(now=_ts(60))
        assert len(swept) == 1 and swept[0].reason == "idle_timeout"
        assert buf.pending_turns("chat-idle") == []

        # 2) Turn Cap (> 25 turns)
        for idx in range(1, 26):
            assert buf.append("chat-cap", f"SQLite line {idx}", ts=_ts(100 + idx * 0.1), turn_id=f"c{idx}") == []
        assert len(buf.pending_turns("chat-cap")) == 25
        flushed_turns = buf.append("chat-cap", "SQLite line 26", ts=_ts(103), turn_id="c26")
        assert len(flushed_turns) == 1
        assert flushed_turns[0].reason == "max_turns"
        assert flushed_turns[0].turn_count == 25
        assert [t.turn_id for t in buf.pending_turns("chat-cap")] == ["c26"]

        # 3) Token Cap (> 3,000 tokens)
        assert buf.append("chat-tok", "SQLite chunk A", ts=_ts(200), token_count=1800, turn_id="t1") == []
        flushed_tok = buf.append("chat-tok", "SQLite chunk B", ts=_ts(201), token_count=1500, turn_id="t2")
        assert len(flushed_tok) == 1
        assert flushed_tok[0].reason == "max_tokens"
        assert flushed_tok[0].turn_count == 1
        assert [t.turn_id for t in buf.pending_turns("chat-tok")] == ["t2"]
    finally:
        store.close()


def test_semantic_shift_ignores_single_interjection_and_splits_on_two_consecutive(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "shift.db")
    try:
        # Seed 32 background corpus embeddings with a strong shared positive bias [10, 0, 0, 0]
        # so raw uncentered cosine between ANY two vectors is > 0.96 (well above 0.45!),
        # proving mean-centering is used rather than naive raw cosine.
        bias = [10.0, 0.0, 0.0, 0.0]
        for i in range(32):
            ep_row_id = f"ep_seed_{i:02d}"
            angle_vec = [
                bias[0],
                1.0 if i % 4 == 0 else (-1.0 if i % 4 == 1 else 0.0),
                1.0 if i % 4 == 2 else (-1.0 if i % 4 == 3 else 0.0),
                0.1 * ((i % 3) - 1),
            ]
            vectors.save_embedding(store.conn, ep_row_id, angle_vec, text_hash=f"s{i}")

        def _anisotropic_embed(texts: Sequence[str]) -> list[list[float]]:
            vecs_out: list[list[float]] = []
            for text in texts:
                low = text.lower()
                if "sqlite" in low:
                    v = [10.0, 1.5, 0.0, 0.0]
                elif "火鍋" in low or "hotpot" in low:
                    v = [10.0, -1.5, 0.0, 0.0]
                else:
                    v = [10.0, 0.0, 1.5, 0.0]
                vecs_out.append(v)
            return vecs_out

        # Verify raw cosine between SQLite and Hotpot vectors is > 0.95 (would never split at raw 0.45!)
        v_sql, v_pot = _anisotropic_embed(["sqlite", "火鍋"])
        assert vectors.cosine(v_sql, v_pot) > 0.95

        buf = SessionBuffer(
            store,
            _simple_summarizer,
            embed_fn=_anisotropic_embed,
        )

        # 4 on-topic SQLite turns
        for i in range(4):
            assert buf.append("grp-dev", f"SQLite WAL discussion {i}", ts=_ts(i), turn_id=f"s{i}") == []

        # Single off-topic group interjection ("今晚食火鍋？") -> streak=1, MUST NOT split!
        assert buf.append("grp-dev", "今晚食火鍋？", ts=_ts(4), turn_id="interject_1") == []
        assert len(buf.pending_turns("grp-dev")) == 5

        # Next turn returns to SQLite -> streak resets to 0, NO split!
        assert buf.append("grp-dev", "SQLite index rebuild finished", ts=_ts(5), turn_id="s4") == []
        assert len(buf.pending_turns("grp-dev")) == 6
        assert all(t.low_sim_streak <= 0 for t in buf.pending_turns("grp-dev"))

        # Now 2 CONSECUTIVE turns on Hotpot -> MUST split cleanly!
        assert buf.append("grp-dev", "收工去食麻辣火鍋啦", ts=_ts(6), turn_id="p1") == []
        flushed = buf.append("grp-dev", "好呀訂咗火鍋位未", ts=_ts(7), turn_id="p2")
        assert len(flushed) == 1
        assert flushed[0].reason == "semantic_shift"
        # Flushed Episode contains ONLY the 6 prior turns, keeping BOTH new-topic turns p1 & p2 together!
        assert flushed[0].turn_count == 6
        assert "p1" not in flushed[0].episode.message_ids
        remaining = buf.pending_turns("grp-dev")
        assert [t.turn_id for t in remaining] == ["p1", "p2"]
    finally:
        store.close()


def test_hot_merge_within_10_min_supersedes_and_tombstones_old_episode(tmp_path: Path) -> None:
    store = Store(tmp_path / "merge.db")
    try:
        calls: list[list[str]] = []

        def _tracking_summarizer(turns: Sequence[BufferedTurn]) -> EpisodeDraft:
            ids = [t.turn_id for t in turns]
            calls.append(ids)
            joined = " ; ".join(t.content for t in turns)
            tier = "protected" if any("allergy" in t.content.lower() for t in turns) else "ephemeral"
            return EpisodeDraft(
                title=f"SQLite Event ({len(turns)} turns)" if "sqlite" in joined.lower() else f"Music Event ({len(turns)} turns)",
                body=joined,
                narrative_summary=joined,
                decay_tier=tier,
                tags=("ops",),
                anchors=("SQLite",) if "sqlite" in joined.lower() else ("Music",),
                metadata={"affect": "focused", "stance": "collaborative"},
            )

        buf = SessionBuffer(
            store,
            _tracking_summarizer,
            config=SessionBufferConfig(max_turns=2),
            embed_fn=_keyword_embed,
        )

        # Flush 1 at t=0..1m (via manual flush of 2 turns)
        buf.append("dm-1", "SQLite WAL tuning part 1", ts=_ts(0), turn_id="t1")
        buf.append("dm-1", "SQLite WAL tuning part 2", ts=_ts(1), turn_id="t2")
        f1 = buf.flush_chat("dm-1", now=_ts(1))
        assert f1 is not None and f1.merged_from == ""
        ep1_id = f1.episode.id
        ep1_row = store.get_episode(ep1_id)
        assert ep1_row is not None
        assert classify_decay_tier(ep1_row) == "ephemeral"
        assert json.loads(ep1_row["metadata"])["affect"] == "focused"

        # Flush 2 at t=6m (within 10-minute merge window, same SQLite topic -> centered/unit sim = 1.0 >= 0.45)
        buf.append("dm-1", "SQLite WAL tuning part 3 and peanut allergy reminder", ts=_ts(5), turn_id="t3")
        buf.append("dm-1", "SQLite WAL tuning part 4", ts=_ts(6), turn_id="t4")
        f2 = buf.flush_chat("dm-1", now=_ts(6))
        assert f2 is not None
        assert f2.merged_from == ep1_id
        assert f2.merge_similarity is not None and f2.merge_similarity >= 0.45
        assert f2.turn_count == 4
        # Summarizer was re-invoked with combined [t1, t2, t3, t4]
        assert calls[-1] == ["t1", "t2", "t3", "t4"]

        ep2_id = f2.episode.id
        assert ep2_id != ep1_id
        # Old episode is preserved in append-only raw audit, tombstoned, and marked superseded!
        assert store.superseded_map([ep1_id]).get(ep1_id) == ep2_id
        ep1_redacted = store.get_episode(ep1_id)
        assert ep1_redacted is not None and ep1_redacted["forgotten"]["state"] == "applied"
        ep1_raw = store.get_episode(ep1_id, include_forgotten=True)
        assert ep1_raw is not None and "part 1" in ep1_raw["body"]

        # New merged episode has updated decay_tier="protected", combined message_ids, and is sole recall hit!
        ep2_row = store.get_episode(ep2_id)
        assert ep2_row is not None
        assert classify_decay_tier(ep2_row) == "protected"
        assert ep2_row["message_ids"] == "t1,t2,t3,t4"

        hits = hybrid_recall(store, "SQLite WAL tuning", chat="dm-1", auto_embed=False, now=_T0)
        assert [h.episode_id for h in hits] == [ep2_id]

        # Flush 3 at t=9m (within 10m) on a DIFFERENT topic (Music) -> must NOT merge!
        buf.append("dm-1", "Bass guitar practice session", ts=_ts(8), turn_id="m1")
        f3 = buf.flush_chat("dm-1", now=_ts(9))
        assert f3 is not None and f3.merged_from == ""

        # Flush 4 at t=25m (> 10m after f3) on SAME Music topic -> outside 10m window, must NOT merge!
        buf.append("dm-1", "Bass guitar solo scales", ts=_ts(24), turn_id="m2")
        f4 = buf.flush_chat("dm-1", now=_ts(25))
        assert f4 is not None and f4.merged_from == ""
    finally:
        store.close()


def test_summarizer_error_preserves_pending_turns_without_data_loss(tmp_path: Path) -> None:
    store = Store(tmp_path / "err.db")
    try:
        should_fail = True

        def _flaky_summarizer(turns: Sequence[BufferedTurn]) -> EpisodeDraft:
            if should_fail:
                raise RuntimeError("transient host summarizer outage")
            return _simple_summarizer(turns)

        buf = SessionBuffer(store, _flaky_summarizer, embed_fn=_keyword_embed)
        buf.append("chat-err", "Important turn 1", ts=_ts(0), turn_id="e1")
        buf.append("chat-err", "Important turn 2", ts=_ts(1), turn_id="e2")

        with pytest.raises(RuntimeError, match="outage"):
            buf.flush_chat("chat-err", now=_ts(2))

        # Pending turns remain 100% intact for retry
        assert [t.turn_id for t in buf.pending_turns("chat-err")] == ["e1", "e2"]

        should_fail = False
        recovered = buf.flush_chat("chat-err", now=_ts(3))
        assert recovered is not None and recovered.turn_count == 2
        assert buf.pending_turns("chat-err") == []
    finally:
        store.close()


def test_in_distribution_turn_mean_overrides_mismatched_episode_corpus_mean(
    tmp_path: Path,
) -> None:
    """M4 regression: once >=30 turns are observed, SessionBuffer centers with in-distribution turn_mean."""
    store = Store(tmp_path / "m4_turn_mean.db")
    try:
        # Episode corpus has a completely different mean [0, 0, 0, 10] (long structured summaries)
        for i in range(32):
            vectors.save_embedding(
                store.conn,
                f"ep_sum_{i:02d}",
                [0.1 * ((i % 3) - 1), 0.1 * ((i % 5) - 2), 0.0, 10.0],
                text_hash=f"m{i}",
            )

        # Conversational turns live in a shifted subspace with shared bias [10, 0, 0, 0]
        def _turn_embed(texts: Sequence[str]) -> list[list[float]]:
            out: list[list[float]] = []
            for text in texts:
                low = text.lower()
                if "topic_a" in low:
                    out.append([10.0, 1.0, 0.0, 0.0])
                elif "topic_b" in low:
                    out.append([10.0, -1.0, 0.0, 0.0])
                else:
                    out.append([10.0, 0.0, 1.0, 0.0])
            return out

        buf = SessionBuffer(store, _simple_summarizer, embed_fn=_turn_embed)
        # Observe 30 turns across chats so in-distribution turn_mean (~[10, 0, 0, 0]) activates.
        for i in range(30):
            tag = "topic_a" if i % 2 == 0 else "topic_b"
            buf.append(f"warm-{i // 10}", f"{tag} warm turn {i}", ts=_ts(i * 0.1), turn_id=f"w{i}")

        # Now on a fresh chat: 4 turns of topic_a followed by 2 turns of topic_b MUST split!
        # (With mismatched episode mean [0,0,0,10], centered cosine between topic_a & topic_b would be +0.98!)
        for i in range(4):
            assert buf.append("live-chat", f"topic_a line {i}", ts=_ts(50 + i), turn_id=f"a{i}") == []
        assert buf.append("live-chat", "topic_b line 1", ts=_ts(54), turn_id="b1") == []
        flushed = buf.append("live-chat", "topic_b line 2", ts=_ts(55), turn_id="b2")
        assert len(flushed) == 1
        assert flushed[0].reason == "semantic_shift"
        assert flushed[0].turn_count == 4
        assert [t.turn_id for t in buf.pending_turns("live-chat")] == ["b1", "b2"]
    finally:
        store.close()


def test_settle_turns_runs_episode_embedding_outside_write_lock(tmp_path: Path) -> None:
    """Minor 1 regression: ONNX / host embed_fn during flush must not run while holding store.write_lock()."""
    from epilog.store import _WRITE_LOCK_STATE

    store = Store(tmp_path / "lock_check.db")
    try:
        lock_held_during_embed: list[bool] = []

        def _lock_checking_embed(texts: Sequence[str]) -> list[list[float]]:
            held = getattr(_WRITE_LOCK_STATE, "held", None) or {}
            is_held = str(store.path.resolve()) in held
            lock_held_during_embed.append(is_held)
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        buf = SessionBuffer(store, _simple_summarizer, embed_fn=_lock_checking_embed)
        buf.append("c-lock", "SQLite lock test", ts=_ts(0), turn_id="l1")
        lock_held_during_embed.clear()
        res = buf.flush_chat("c-lock", now=_ts(1))
        assert res is not None
        assert lock_held_during_embed  # embed_fn was called for summary & episode views
        assert all(not held for held in lock_held_during_embed)
    finally:
        store.close()
