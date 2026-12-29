"""Golden regression tests for the unified read-time scoring pipeline."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from epilog.episode import Episode
from epilog.minimal.hybrid import hybrid_recall
from epilog.minimal.recall import recall
from epilog.scoring import ScoringConfig, classify_decay_tier, detect_domain, read_time_decay
from epilog.store import Store

_NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
_REQUIRED_BREAKDOWN_KEYS = {
    "mode",
    "base_raw",
    "base_norm",
    "lanes",
    "decay_tier",
    "decay_multiplier",
    "governance_status",
    "governance_multiplier",
    "query_domain",
    "episode_domain",
    "domain_multiplier",
    "final_score",
    "cutoff",
}


def _iso_days_ago(days: float) -> str:
    return (_NOW - timedelta(days=days)).isoformat()


def _approved_ep(
    store: Store,
    ep_id: str,
    *,
    title: str,
    body: str,
    kind: str = "note",
    tags: tuple[str, ...] = (),
    anchors: tuple[str, ...] = (),
    situation_class: str = "",
    days_ago: float = 0.0,
    metadata: dict | None = None,
) -> None:
    store.insert_episode(
        Episode(
            id=ep_id,
            kind=kind,
            owner="owner",
            ts=_iso_days_ago(days_ago),
            source="test",
            confidence="confirmed",
            title=title,
            body=body,
            tags=tags,
            anchors=anchors,
            situation_class=situation_class,
            narrative_summary=body,
            metadata=metadata or {},
        )
    )
    store.insert_episode_review(f"rev_{ep_id}", ep_id, "approved", note="ok", reviewer="test")


def test_golden_tech_query_excludes_or_demotes_casual_chitchat(tmp_path: Path) -> None:
    store = Store(tmp_path / "memory.db")
    try:
        _approved_ep(
            store,
            "ep_tech",
            title="SQLite FTS5 Schema Migration",
            body="Deploy SQLite FTS5 schema migration pipeline with pytest verification.",
            tags=("tech", "work"),
            anchors=("SQLite", "FTS5", "migration", "deploy"),
            situation_class="工作",
            days_ago=1.0,
        )
        _approved_ep(
            store,
            "ep_chitchat",
            title="Lunch chitchat about weekend weather",
            body="Casual lunch gossip and milk tea chat; someone mentioned deploy in passing.",
            tags=("chitchat", "casual"),
            anchors=("lunch", "weather", "deploy"),
            situation_class="閒聊",
            days_ago=1.0,
        )

        # Lexical / hybrid store path
        hits = hybrid_recall(
            store,
            "SQLite FTS5 schema migration deploy",
            limit=5,
            now=_NOW,
        )
        assert hits
        assert hits[0].episode_id == "ep_tech"
        assert hits[0].score_breakdown["query_domain"] == "tech"
        assert hits[0].score_breakdown["episode_domain"] == "tech"
        assert hits[0].score_breakdown["domain_multiplier"] == 1.0
        for h in hits[1:]:
            if h.episode_id == "ep_chitchat":
                assert h.score_breakdown["domain_multiplier"] == pytest.approx(0.25)
                assert h.score_breakdown["final_score"] < 0.25

        # Even if FTS forces the chitchat row into the hybrid pool, domain mismatch
        # penalises it so it ranks far below tech or drops below cutoff.
        forced_rows = store.recall_candidates(limit=10)
        hybrid_hits = recall(
            forced_rows,
            "SQLite FTS5 schema migration deploy",
            fts_hits=[("ep_tech", 2.0), ("ep_chitchat", 1.5)],
            vectors={"ep_tech": [1.0, 0.0], "ep_chitchat": [0.2, 0.98]},
            query_vec=[1.0, 0.0],
            now=_NOW,
        )
        assert hybrid_hits
        assert hybrid_hits[0].episode_id == "ep_tech"
        for h in hybrid_hits[1:]:
            if h.episode_id == "ep_chitchat":
                assert h.score_breakdown["domain_multiplier"] == pytest.approx(0.25)
                assert h.score_breakdown["final_score"] < hits[0].score_breakdown["final_score"] * 0.3

        # With cutoff=0.0, verify explicit domain_multiplier penalty in breakdown
        unfiltered = recall(
            forced_rows,
            "SQLite FTS5 schema migration deploy",
            fts_hits=[("ep_tech", 2.0), ("ep_chitchat", 1.5)],
            cutoff=0.0,
            now=_NOW,
        )
        by_id = {h.episode_id: h for h in unfiltered}
        assert by_id["ep_chitchat"].score_breakdown["domain_multiplier"] == pytest.approx(0.25)
        assert by_id["ep_tech"].score_breakdown["final_score"] > by_id["ep_chitchat"].score_breakdown["final_score"]
    finally:
        store.close()


def test_golden_unrelated_query_returns_empty_and_cutoff_blocks_padding(tmp_path: Path) -> None:
    store = Store(tmp_path / "memory.db")
    try:
        _approved_ep(
            store,
            "ep_1",
            title="Python API Config",
            body="Configured FastAPI server and SQLite WAL mode.",
            tags=("tech",),
            anchors=("Python", "SQLite"),
        )
        _approved_ep(
            store,
            "ep_2",
            title="Coffee Beans",
            body="Bought Ethiopian washed coffee beans for pour-over.",
            tags=("preferences",),
            anchors=("coffee", "beans"),
        )

        # Totally unrelated novel topic -> strictly [] (never pads Top-K)
        hits = hybrid_recall(
            store,
            "antarctic penguin migration underwater acoustics",
            limit=5,
            now=_NOW,
        )
        assert hits == []

        # High explicit cutoff filters marginal hits cleanly
        strict_hits = recall(
            store.recall_candidates(limit=10),
            "Python SQLite",
            cutoff=0.95,
            now=_NOW,
        )
        assert strict_hits == []
    finally:
        store.close()


def test_golden_three_decay_tiers_and_read_only_ledger(tmp_path: Path) -> None:
    store = Store(tmp_path / "memory.db")
    try:
        _approved_ep(
            store,
            "ep_protected_old",
            title="Core Safety Boundary",
            body="Never fabricate server deployment results or SQLite migration checks.",
            kind="policy",
            tags=("protected", "safety"),
            anchors=("SQLite", "migration", "deployment"),
            days_ago=400.0,
            metadata={"lifetime": "protected"},
        )
        _approved_ep(
            store,
            "ep_durable_old",
            title="SQLite Migration Runbook",
            body="Standard SQLite migration runbook for deployment checklist.",
            kind="note",
            tags=("tech", "runbook"),
            anchors=("SQLite", "migration", "deployment"),
            days_ago=400.0,
        )
        _approved_ep(
            store,
            "ep_ephemeral_old",
            title="Ephemeral SQLite Migration Note",
            body="Quick transient chat about SQLite migration earlier this year.",
            kind="ephemeral",
            tags=("ephemeral", "tech"),
            anchors=("SQLite", "migration"),
            days_ago=180.0,
            metadata={"lifetime": "ephemeral"},
        )

        rows_before = {r["id"]: dict(r) for r in store.conn.execute("SELECT * FROM episodes").fetchall()}
        assert classify_decay_tier(rows_before["ep_protected_old"]) == "protected"
        assert classify_decay_tier(rows_before["ep_durable_old"]) == "durable"
        assert classify_decay_tier(rows_before["ep_ephemeral_old"]) == "ephemeral"

        assert read_time_decay(rows_before["ep_protected_old"], now=_NOW) == 1.0
        assert read_time_decay(rows_before["ep_durable_old"], now=_NOW) == pytest.approx(0.35, abs=1e-2)
        assert read_time_decay(rows_before["ep_ephemeral_old"], now=_NOW) < 0.01

        hits = hybrid_recall(
            store,
            "SQLite migration deployment",
            limit=5,
            now=_NOW,
        )
        ids = [h.episode_id for h in hits]
        assert ids == ["ep_protected_old", "ep_durable_old"]
        assert "ep_ephemeral_old" not in ids
        assert hits[0].score_breakdown["decay_tier"] == "protected"
        assert hits[0].score_breakdown["decay_multiplier"] == 1.0
        assert hits[1].score_breakdown["decay_tier"] == "durable"
        assert hits[1].score_breakdown["decay_multiplier"] >= 0.35

        # Read-time decay must NEVER mutate the append-only SQLite ledger
        rows_after = {r["id"]: dict(r) for r in store.conn.execute("SELECT * FROM episodes").fetchall()}
        assert rows_after == rows_before
    finally:
        store.close()


def test_golden_score_breakdown_completeness_and_normalization_bounds() -> None:
    rows = [
        {
            "id": "ep_strong",
            "kind": "note",
            "title": "Python Pytest API Server",
            "body": "Python pytest API server configuration and SQLite schema.",
            "tags": "tech,work",
            "situation_class": "工作",
            "review_decision": "approved",
            "ts": _iso_days_ago(0.0),
        },
        {
            "id": "ep_prov",
            "kind": "note",
            "title": "Python API Note",
            "body": "Python API server draft notes.",
            "tags": "tech",
            "situation_class": "工作",
            "review_decision": "provisional",
            "ts": _iso_days_ago(10.0),
        },
    ]

    # Lexical mode breakdown
    lex_hits = recall(rows, "Python pytest API server", now=_NOW)
    assert len(lex_hits) == 2
    for ev in lex_hits:
        bd = ev.score_breakdown
        assert _REQUIRED_BREAKDOWN_KEYS.issubset(bd.keys())
        assert bd["mode"] == "lexical"
        assert 0.0 <= bd["base_norm"] <= 1.0
        assert 0.0 <= bd["final_score"] <= 1.0
        expected = round(
            bd["base_norm"]
            * bd["governance_multiplier"]
            * bd["decay_multiplier"]
            * bd["domain_multiplier"],
            6,
        )
        assert bd["final_score"] == pytest.approx(expected, abs=1e-5)

    # Hybrid RRF mode breakdown
    hyb_hits = recall(
        rows,
        "Python pytest API server",
        fts_hits=[("ep_strong", 3.5), ("ep_prov", 1.2)],
        vectors={"ep_strong": [1.0, 0.0], "ep_prov": [0.7, 0.7]},
        query_vec=[1.0, 0.0],
        link_scores={"ep_prov": 0.6},
        now=_NOW,
        scoring=ScoringConfig(cutoff=0.08),
    )
    assert [h.episode_id for h in hyb_hits] == ["ep_strong", "ep_prov"]
    for ev in hyb_hits:
        bd = ev.score_breakdown
        assert _REQUIRED_BREAKDOWN_KEYS.issubset(bd.keys())
        assert bd["mode"] == "hybrid_rrf"
        assert 0.0 <= bd["base_norm"] <= 1.0
        assert 0.0 <= bd["final_score"] <= 1.0
        expected = round(
            bd["base_norm"]
            * bd["governance_multiplier"]
            * bd["decay_multiplier"]
            * bd["domain_multiplier"],
            6,
        )
        assert bd["final_score"] == pytest.approx(expected, abs=1e-5)


def test_detect_domain_is_deterministic_and_neutral_for_ambiguous_queries() -> None:
    assert detect_domain("SQLite FTS5 migration pytest") == "tech"
    assert detect_domain("天氣好好，一陣去食午餐飲奶茶") == "casual"
    assert detect_domain("我叫咩名？") == "neutral"
    assert detect_domain("工作", situation_class="技術閒聊") == "tech"
