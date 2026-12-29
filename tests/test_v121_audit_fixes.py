"""Regression tests for Epilog v1.2.1 audit bugfixes."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pytest

from epilog import (
    BufferedTurn,
    Episode,
    EpisodeDraft,
    ScoringConfig,
    SessionBuffer,
    Stance,
    Store,
    detect_domain,
    hybrid_recall,
    recall,
    render_body,
    vectors,
)
from epilog.minimal.recall import situation_from_tags, situation_of
from epilog.semantic import RuleBasedAnalyzer
from epilog.stance import redact
from epilog.store import _WRITE_LOCK_STATE

_T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)


def _ts(minutes: float) -> str:
    return (_T0 + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def _unit_embed(texts: Sequence[str]) -> list[list[float]]:
    return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def _make_ep(
    ep_id: str,
    *,
    title: str,
    body: str,
    chat: str = "team-sync",
    kind: str = "curated",
    tags: tuple[str, ...] = ("tech", "work"),
    anchors: tuple[str, ...] = (),
    situation_class: str = "工作",
    supersedes: str = "",
) -> Episode:
    return Episode(
        id=ep_id,
        kind=kind,
        owner="owner",
        ts=_ts(0),
        source="test",
        confidence="confirmed",
        title=title,
        body=render_body(
            content=body,
            thread="audit-regression",
            understanding="Verified unit test case.",
            response="Recorded.",
        ),
        tags=tags,
        chat=chat,
        anchors=anchors,
        narrative_summary=body,
        subjective_thought="Deterministic test.",
        situation_class=situation_class,
        reconciliation_log={"supersedes": supersedes} if supersedes else {},
    )


# ---------------------------------------------------------------------------
# Bug 1: _all_superseded_map approved-only active whitelist
# ---------------------------------------------------------------------------
def test_bug1_supersession_whitelist_requires_active_approved_replacement(tmp_path: Path) -> None:
    store = Store(tmp_path / "supersede.db")
    stance = Stance(store, actor="owner")
    try:
        ep_orig = _make_ep(
            "ep_orig",
            title="Primary Database Port",
            body="Primary database port is 5432 on internal network.",
            anchors=("database", "port", "5432"),
        )
        store.insert_episode(ep_orig)
        store.insert_episode_review("rev_orig", "ep_orig", "approved")
        vectors.save_embedding(store.conn, "ep_orig", [1.0, 0.0, 0.0, 0.0], text_hash="h_orig")

        # 1) Unreviewed replacement must NOT hide ep_orig
        ep_rep = _make_ep(
            "ep_rep",
            title="Primary Database Port",
            body="Primary database port moved to 6432.",
            anchors=("database", "port", "6432"),
            supersedes="ep_orig",
        )
        store.insert_episode(ep_rep)
        assert store.superseded_map(["ep_orig"]) == {}
        hits = hybrid_recall(store, "Primary database port", chat="team-sync", auto_embed=False, now=_T0)
        assert [h.episode_id for h in hits] == ["ep_orig"]

        # 2) needs_revision replacement must still NOT hide ep_orig
        store.insert_episode_review("rev_rep_1", "ep_rep", "needs_revision")
        assert store.superseded_map(["ep_orig"]) == {}

        # 3) Once approved, ep_rep legitimately supersedes ep_orig (cache must invalidate immediately!)
        store.insert_episode_review("rev_rep_2", "ep_rep", "approved")
        assert store.superseded_map(["ep_orig"]) == {"ep_orig": "ep_rep"}
        hits_approved = hybrid_recall(store, "Primary database port", chat="team-sync", auto_embed=False, now=_T0)
        assert [h.episode_id for h in hits_approved] == ["ep_rep"]

        # 4) Rejecting (quarantining) ep_rep immediately restores ep_orig AND preserves its embeddings
        stance.review_episode("ep_rep", "rejected", note="bad port change")
        assert store.superseded_map(["ep_orig"]) == {}
        hits_restored = hybrid_recall(store, "Primary database port", chat="team-sync", auto_embed=False, now=_T0)
        assert [h.episode_id for h in hits_restored] == ["ep_orig"]
        store.rebuild_search_indexes(rebuild_embeddings=False)
        assert "ep_orig" in vectors.load_embeddings(store.conn)

        # 5) An approved replacement that is later retracted also restores ep_orig
        ep_rep2 = _make_ep(
            "ep_rep2",
            title="Primary Database Port",
            body="Primary database port moved to 7432.",
            anchors=("database", "port", "7432"),
            supersedes="ep_orig",
        )
        store.insert_episode(ep_rep2)
        store.insert_episode_review("rev_rep2", "ep_rep2", "approved")
        assert store.superseded_map(["ep_orig"]) == {"ep_orig": "ep_rep2"}

        store.retract_episode("ep_rep2", "rolled back")
        assert store.superseded_map(["ep_orig"]) == {}
        hits_after_retract = hybrid_recall(store, "Primary database port", chat="team-sync", auto_embed=False, now=_T0)
        assert [h.episode_id for h in hits_after_retract] == ["ep_orig"]

        # 6) Chained 3-step supersession (ep_orig -> ep_mid -> ep_head) where ep_mid was retracted
        #    as superseded by active approved ep_head must keep ep_orig hidden until ep_head itself is retracted.
        ep_mid = _make_ep(
            "ep_mid",
            title="Primary Database Port",
            body="Primary database port moved to 8432.",
            anchors=("database", "port", "8432"),
            supersedes="ep_orig",
        )
        ep_head = _make_ep(
            "ep_head",
            title="Primary Database Port",
            body="Primary database port moved to 9432.",
            anchors=("database", "port", "9432"),
            supersedes="ep_mid",
        )
        store.insert_episode(ep_mid)
        store.insert_episode_review("rev_mid", "ep_mid", "approved")
        store.insert_episode(ep_head)
        store.insert_episode_review("rev_head", "ep_head", "approved")
        store.retract_episode("ep_mid", "superseded by ep_head")
        assert store.superseded_map(["ep_orig", "ep_mid"]) == {
            "ep_orig": "ep_head",
            "ep_mid": "ep_head",
        }
        store.retract_episode("ep_head", "bad head")
        assert store.superseded_map(["ep_orig", "ep_mid"]) == {}

        # 7) Cycle guard: mutual supersession (A -> B -> A) must terminate and never self-hide
        ep_cyc_a = _make_ep("ep_cyc_a", title="Cycle A", body="Mutual ref A", supersedes="ep_cyc_b")
        ep_cyc_b = _make_ep("ep_cyc_b", title="Cycle B", body="Mutual ref B", supersedes="ep_cyc_a")
        store.insert_episode(ep_cyc_a)
        store.insert_episode_review("rev_cyc_a", "ep_cyc_a", "approved")
        store.insert_episode(ep_cyc_b)
        store.insert_episode_review("rev_cyc_b", "ep_cyc_b", "approved")
        assert store.superseded_map(["ep_cyc_a", "ep_cyc_b"]) == {}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Bug 2: SessionBuffer persist-before-settle, lock-outside compute, atomic tx
# ---------------------------------------------------------------------------
def test_bug2_append_persists_new_turn_before_flush_and_settles_atomically(tmp_path: Path) -> None:
    store = Store(tmp_path / "atomic_buf.db")
    try:
        fail_summarizer = True
        lock_states_in_summarizer: list[tuple[bool, bool]] = []

        def _summarizer(turns: Sequence[BufferedTurn]) -> EpisodeDraft:
            held = getattr(_WRITE_LOCK_STATE, "held", None) or {}
            lock_held = str(store.path.resolve()) in held
            in_tx = bool(store.conn.in_transaction)
            lock_states_in_summarizer.append((lock_held, in_tx))
            if fail_summarizer:
                raise RuntimeError("upstream summarizer timeout")
            joined = " | ".join(t.content for t in turns)
            return EpisodeDraft(
                title=f"Summary ({len(turns)})",
                body=joined,
                narrative_summary=joined,
                decay_tier="durable",
            )

        buf = SessionBuffer(store, _summarizer, embed_fn=_unit_embed)
        buf.append("chat-a", "Turn 1", ts=_ts(0), turn_id="m1")
        buf.append("chat-a", "Turn 2", ts=_ts(2), turn_id="m2")

        # Idle timeout fires during append(m3) at t=30m; summarizer raises,
        # yet m3 MUST already be persisted in pending_turns alongside m1 & m2!
        with pytest.raises(RuntimeError, match="upstream summarizer timeout"):
            buf.append("chat-a", "Turn 3 after idle gap", ts=_ts(30), turn_id="m3")

        assert [t.turn_id for t in buf.pending_turns("chat-a")] == ["m1", "m2", "m3"]
        assert lock_states_in_summarizer == [(False, False)]

        # Recover summarizer: manual flush settles all 3 persisted turns cleanly
        fail_summarizer = False
        flushed = buf.flush_chat("chat-a", now=_ts(31))
        assert flushed is not None
        assert flushed.turn_count == 3
        assert buf.pending_turns("chat-a") == []
        assert all(not lk and not tx for lk, tx in lock_states_in_summarizer)

        # Mid-transaction crash rollback check: episode & pending_turns stay consistent
        buf.append("chat-b", "Batch line 1", ts=_ts(40), turn_id="b1")
        buf.append("chat-b", "Batch line 2", ts=_ts(41), turn_id="b2")
        before_ep_count = store.count_episodes()

        orig_insert_review = store.insert_episode_review

        def _boom_review(*args, **kwargs):
            raise sqlite3.OperationalError("simulated disk I/O error mid-settle")

        store.insert_episode_review = _boom_review  # type: ignore[method-assign]
        try:
            with pytest.raises(sqlite3.OperationalError, match="simulated disk I/O"):
                buf.flush_chat("chat-b", now=_ts(42))
        finally:
            store.insert_episode_review = orig_insert_review  # type: ignore[method-assign]

        # Entire transaction rolled back: 0 orphan episodes written, pending_turns untouched!
        assert store.count_episodes() == before_ep_count
        assert [t.turn_id for t in buf.pending_turns("chat-b")] == ["b1", "b2"]

        # Already-settled concurrency check: if turns disappear while summarizer runs outside lock,
        # _settle_turns must detect empty pending match inside transaction and skip duplicate write.
        stale_turns = buf.pending_turns("chat-b")
        ok_res = buf.flush_chat("chat-b", now=_ts(43))
        assert ok_res is not None
        count_after_first = store.count_episodes()
        dup_res = buf._settle_turns("chat-b", stale_turns, reason="manual", flushed_at=_ts(44))
        assert dup_res is None
        assert store.count_episodes() == count_after_first
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Bug 3: PRAGMA recursive_triggers = ON blocks INSERT OR REPLACE on append-only
#        while mutable tables upsert without regression
# ---------------------------------------------------------------------------
def test_bug3_recursive_triggers_block_replace_and_allow_mutable_upserts(tmp_path: Path) -> None:
    store = Store(tmp_path / "triggers.db")
    try:
        ep1 = _make_ep("ep_imm_1", title="Immutable 1", body="First body")
        ep2 = _make_ep("ep_imm_2", title="Immutable 2", body="Second body")
        assert store.insert_episode(ep1)
        assert store.insert_episode(ep2)
        assert store.insert_claim("cl_1", "Original claim", situation_class="工作")
        assert store.insert_episode_review("rv_1", "ep_imm_1", "approved")
        assert store.insert_episode_link(
            from_episode_id="ep_imm_2",
            to_episode_id="ep_imm_1",
            relation="related",
            score=0.8,
        )
        assert store.retract_episode("ep_imm_2", "initial retraction")

        # Append-only tables MUST block INSERT OR REPLACE overwrite via BEFORE DELETE trigger
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.conn.execute(
                "INSERT OR REPLACE INTO episodes (id, ts, kind, owner, source, confidence,"
                " title, body, tags, created_at) VALUES (?, ?, 'note', 'owner', 'test',"
                " 'high', 'Tampered', 'Overwritten', '', ?)",
                ("ep_imm_1", _ts(1), _ts(1)),
            )
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.conn.execute(
                "INSERT OR REPLACE INTO claims (id, text, created_at) VALUES ('cl_1', 'Tampered', ?)",
                (_ts(1),),
            )
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.conn.execute(
                "INSERT OR REPLACE INTO episode_reviews (id, episode_id, decision, reviewer, created_at)"
                " VALUES ('rv_1', 'ep_imm_1', 'rejected', 'attacker', ?)",
                (_ts(1),),
            )
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.conn.execute(
                "INSERT OR REPLACE INTO episode_links (id, from_episode_id, to_episode_id,"
                " relation, score, evidence, created_by, created_at)"
                " VALUES ('lnk_x', 'ep_imm_2', 'ep_imm_1', 'related', 0.1, '{}', 'test', ?)",
                (_ts(1),),
            )
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.conn.execute(
                "INSERT OR REPLACE INTO episode_retractions (episode_id, reason, created_by, created_at)"
                " VALUES ('ep_imm_2', 'tampered', 'attacker', ?)",
                (_ts(1),),
            )

        # Bidirectional check: mutable tables MUST still upsert cleanly!
        store.kv_set("cursor", {"seq": 1})
        store.kv_set("cursor", {"seq": 2})
        assert store.kv_get("cursor") == {"seq": 2}

        vectors.save_embedding(store.conn, "ep_imm_1", [1.0, 0.0, 0.0, 0.0], text_hash="h1")
        vectors.save_embedding(store.conn, "ep_imm_1", [0.0, 1.0, 0.0, 0.0], text_hash="h2")
        assert vectors.load_embeddings(store.conn)["ep_imm_1"] == [0.0, 1.0, 0.0, 0.0]

        vectors.save_view_embedding(store.conn, "ep_imm_1", "event", [1.0, 0.0, 0.0, 0.0], text_hash="vh1")
        vectors.save_view_embedding(store.conn, "ep_imm_1", "event", [0.0, 0.0, 1.0, 0.0], text_hash="vh2")
        assert vectors.load_view_embeddings(store.conn, "event")["ep_imm_1"] == [0.0, 0.0, 1.0, 0.0]

        store.set_meters(closeness=0.5, safety=0.8, confusion=0.1, energy=0.7)
        store.set_meters(closeness=0.6, safety=0.9, confusion=0.1, energy=0.8)
        assert store.meters()["closeness"] == pytest.approx(0.6)

        buf = SessionBuffer(
            store,
            lambda turns: EpisodeDraft(title="Upsert Check", body=turns[-1].content, narrative_summary=turns[-1].content),
            embed_fn=_unit_embed,
        )
        buf.append("c-upsert", "First window", ts=_ts(0), turn_id="u1")
        assert buf.flush_chat("c-upsert", now=_ts(1)) is not None
        buf.append("c-upsert", "Second window", ts=_ts(20), turn_id="u2")
        assert buf.flush_chat("c-upsert", now=_ts(21)) is not None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Bug 4: ASCII word boundaries ("token" != "ok", "show" != "how") + 0.25 domain mismatch
# ---------------------------------------------------------------------------
def test_bug4_word_boundaries_and_domain_mismatch_no_hidden_veto(tmp_path: Path) -> None:
    assert situation_of("Which docker token expired?") != "收線"
    assert situation_of("Please check auth token and socket lock") != "收線"
    assert situation_of("okay bye") == "收線"
    assert detect_domain("Which docker token expired?", situation_class=situation_of("Which docker token expired?")) == "tech"

    assert situation_from_tags("network,framework,invoice,artifact") == ""
    assert situation_from_tags("work,deploy") == "工作"

    store = Store(tmp_path / "boundary.db")
    stance = Stance(store, actor="owner")
    try:
        # Stance.appraise & RuleBasedAnalyzer ASCII boundary checks
        ap = stance.appraise("show me overall skill coverage", is_group=True, addressed=None)
        assert ap.addressed is False  # "overall" must not match "vera"
        assert ap.question is False  # "show" must not match "how"
        analyzer = RuleBasedAnalyzer()
        assert analyzer.analyze("show me overall report", []).intent == "statement"
        assert analyzer.analyze("how does this work", []).intent == "question"

        # Recall check: "Which docker token expired?" must retrieve technical token memory
        ep_tok = _make_ep(
            "ep_docker_tok",
            title="Docker Registry Token Rotation",
            body="Rotated expired docker registry token on staging node.",
            tags=("work", "tech"),
            anchors=("docker", "token", "expired"),
            situation_class="工作",
        )
        store.insert_episode(ep_tok)
        store.insert_episode_review("rv_tok", "ep_docker_tok", "approved")

        hits = hybrid_recall(
            store,
            "Which docker token expired?",
            chat="team-sync",
            auto_embed=False,
            now=_T0,
        )
        assert [h.episode_id for h in hits] == ["ep_docker_tok"]

        # Domain mismatch is a strong demotion (0.25) rather than a <0.08 hard veto on high-confidence matches
        assert ScoringConfig().domain_mismatch_multiplier == pytest.approx(0.25)
        rows = store.recall_candidates(chat="team-sync")
        cross_hits = recall(
            rows,
            "週末食飯午餐飲奶茶順便問下 expired token",
            fts_hits=[("ep_docker_tok", 4.0)],
            now=_T0,
        )
        assert [h.episode_id for h in cross_hits] == ["ep_docker_tok"]
        assert cross_hits[0].score_breakdown["domain_multiplier"] == pytest.approx(0.25)
        assert cross_hits[0].score_breakdown["final_score"] >= 0.08
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Bug 5: Naive timestamps normalized / parsed without TypeError crash
# ---------------------------------------------------------------------------
def test_bug5_naive_timestamps_do_not_crash_block_lifecycle_or_backfill(tmp_path: Path) -> None:
    store = Store(tmp_path / "naive_ts.db")
    stance = Stance(store, actor="owner")
    try:
        r1 = stance.ingest_message(
            text="First message with naive timestamp",
            chat="c-naive",
            ts="2026-12-29T10:00:00",
            message_id="n1",
        )
        assert r1["block"] is not None
        # Second message invokes close_stale_blocks() + open_block() on the stored block
        r2 = stance.ingest_message(
            text="Second message five minutes later",
            chat="c-naive",
            ts="2026-12-29T10:05:00",
            message_id="n2",
        )
        assert r2["block"] is not None

        # Force naive timestamps into turns & episode_reviews to verify read paths never crash
        store.conn.execute(
            "INSERT INTO turns (id, chat, inbound_id, route, status, created_at, updated_at)"
            " VALUES ('t_naive', 'c-naive', 'in1', 'cli', 'running', '2026-12-29T10:00:00', '2026-12-29T10:00:00')"
        )
        ep = _make_ep("ep_naive_rev", title="Naive Review", body="Testing naive review timestamp")
        store.insert_episode(ep)
        store.insert_episode_review(
            "rv_naive",
            "ep_naive_rev",
            "rejected",
            created_at="2026-12-20T08:30:00",
        )
        # Neither blocks_to_close nor backfill_rejected_forgets may raise TypeError
        store.blocks_to_close(max_gap_seconds=1200)
        scheduled = stance.backfill_rejected_forgets()
        assert scheduled == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Bug 6: Precision redaction preserves tech models/dates/paths & catches real PII
# ---------------------------------------------------------------------------
def test_bug6_redaction_preserves_tech_tokens_and_dates_and_catches_pii(tmp_path: Path) -> None:
    tech_sample = (
        "Deployed ComfyUI on RTX 4090 and A100 with RX-78-2 workflow on 20261229 "
        "(2026-12-29), ISO 8601, RFC 9110, PR 123, release v1.2.0.1 at /srv/app/config.yaml"
    )
    assert redact(tech_sample) == tech_sample

    pii_sample = "Contact me@example.com or +852 9123 4567 or +44 7700 900123 from 192.168.1.42"
    cleaned = redact(pii_sample)
    assert "me@example.com" not in cleaned
    assert "9123 4567" not in cleaned
    assert "7700 900123" not in cleaned
    assert "192.168.1.42" not in cleaned

    # Pluggable sanitizer hook on Stance (e.g. custom or None passthrough)
    store = Store(tmp_path / "sanitizer.db")
    try:
        custom_stance = Stance(store, actor="owner", sanitizer=None)
        ep = custom_stance.remember(
            title="Raw Tech Note",
            body=" GPU RTX 4090 IP 192.168.1.42 ",
            kind="note",
            validate=False,
        )
        assert "RTX 4090" in ep.body
        assert "192.168.1.42" in ep.body
    finally:
        store.close()
