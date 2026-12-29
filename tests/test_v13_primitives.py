"""Unit tests for Epilog v1.3 universal memory primitives and v1.2.1 migration."""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from epilog import (
    CenteredVectors,
    Episode,
    ScoringConfig,
    Stance,
    Store,
    center_corpus,
    hybrid_recall,
    link_semantic_neighbors,
    load_centered_corpus,
    recall,
    vectors,
)
from epilog.links import expand as expand_links
from epilog.scoring import score_candidate

_NOW = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)


def _ep(
    ep_id: str,
    *,
    title: str,
    body: str,
    kind: str = "episode",
    chat: str = "room-a",
    anchor: str = "",
    salience: float = 1.0,
    ts: str = "2026-12-28T12:00:00+00:00",
    tags: tuple[str, ...] = (),
    anchors: tuple[str, ...] = (),
    supersedes: str = "",
) -> Episode:
    return Episode(
        id=ep_id,
        kind=kind,
        owner="owner",
        ts=ts,
        source="test",
        confidence="confirmed",
        title=title,
        body=body,
        tags=tags,
        chat=chat,
        anchor=anchor,
        salience=salience,
        anchors=anchors,
        narrative_summary=body,
        situation_class="工作",
        reconciliation_log={"supersedes": supersedes} if supersedes else {},
    )


def _add_approved(store: Store, ep: Episode) -> None:
    assert store.insert_episode(ep)
    store.insert_episode_review(f"rev_{ep.id}", ep.id, "approved")


# ---------------------------------------------------------------------------
# 0. Smooth migration from a v1.2.1 database (no anchor / salience columns)
# ---------------------------------------------------------------------------
def test_v121_schema_migrates_smoothly_to_v13(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v121.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE episodes (
            id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            kind TEXT NOT NULL,
            owner TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence TEXT NOT NULL,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TRIGGER episodes_no_update BEFORE UPDATE ON episodes
        BEGIN SELECT RAISE(ABORT, 'episodes are append-only'); END;
        CREATE TRIGGER episodes_no_delete BEFORE DELETE ON episodes
        BEGIN SELECT RAISE(ABORT, 'episodes are append-only'); END;
        INSERT INTO episodes VALUES (
            'ep_legacy', '2026-12-01T00:00:00+00:00', 'note', 'owner', 'test',
            'confirmed', 'Legacy Note', 'Pre-v1.3 database row.', '', '2026-12-01T00:00:00+00:00'
        );
        """
    )
    conn.commit()
    conn.close()

    store = Store(db_path)
    try:
        cols = {r[1] for r in store.conn.execute("PRAGMA table_info(episodes)").fetchall()}
        assert "anchor" in cols
        assert "salience" in cols
        row = store.get_episode("ep_legacy")
        assert row is not None
        assert row["anchor"] == ""
        assert row["salience"] == pytest.approx(1.0)
        assert row["body"] == "Pre-v1.3 database row."
        # Append-only trigger remains intact after migration
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            store.conn.execute("DELETE FROM episodes WHERE id='ep_legacy'")
        # Index on anchor exists
        indexes = {r[1] for r in store.conn.execute("PRAGMA index_list(episodes)").fetchall()}
        assert "idx_episodes_anchor" in indexes
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 1. Generic kinds isolation (SQL + vectors + pinned_kinds + 1-hop expand)
# ---------------------------------------------------------------------------
def test_kinds_filter_isolates_sql_vectors_pinned_and_1hop_links(tmp_path: Path) -> None:
    store = Store(tmp_path / "kinds.db")
    try:
        ep_ev = _ep(
            "ep_event",
            kind="episode",
            title="Storage Design Review",
            body="Reviewed storage design tradeoffs and indexing.",
            chat="proj-x",
            anchors=("storage", "design", "indexing"),
        )
        ep_card = _ep(
            "ep_card",
            kind="entity_card",
            title="Storage Design Expert Card",
            body="Entity card about storage design and indexing.",
            chat="proj-x",
            anchors=("storage", "design", "indexing"),
        )
        ep_soul = _ep(
            "ep_soul",
            kind="soul",
            title="Core Storage Design Rule",
            body="Pinned soul rule mentioning storage design and indexing.",
            chat="proj-x",
            anchors=("storage", "design", "indexing"),
        )
        ep_linked_card = _ep(
            "ep_linked_card",
            kind="principle",
            title="Unrelated Principle",
            body="High-level principle linked to storage event.",
            chat="proj-x",
        )
        for ep in (ep_ev, ep_card, ep_soul, ep_linked_card):
            _add_approved(store, ep)

        # Save identical high-similarity vectors so vector lane would otherwise rank all equally
        for eid in ("ep_event", "ep_card", "ep_soul", "ep_linked_card"):
            vectors.save_embedding(store.conn, eid, [1.0, 0.0, 0.0, 0.0], text_hash=eid)
        store.insert_episode_link(from_episode_id="ep_event", to_episode_id="ep_linked_card", relation="semantic", score=0.99)
        store.insert_episode_link(from_episode_id="ep_event", to_episode_id="ep_card", relation="semantic", score=0.99)

        # Filtering kinds=["episode"] MUST exclude entity_card, pinned soul, and linked principle
        hits = hybrid_recall(
            store,
            "storage design indexing",
            allowed_scopes=["proj-x"],
            kinds=["episode"],
            query_vec=[1.0, 0.0, 0.0, 0.0],
            auto_embed=False,
            limit=10,
            now=_NOW,
        )
        assert [h.episode_id for h in hits] == ["ep_event"]

        # Direct 1-hop graph expansion must also respect kinds
        exp_ep_only = expand_links(
            store,
            ["ep_event"],
            hops=1,
            max_extra=5,
            min_score=0.5,
            allowed_scopes=["proj-x"],
            kinds=["episode"],
        )
        assert exp_ep_only == []

        exp_all = expand_links(
            store,
            ["ep_event"],
            hops=1,
            max_extra=5,
            min_score=0.5,
            allowed_scopes=["proj-x"],
            kinds=["episode", "principle"],
        )
        assert [x["episode_id"] for x in exp_all] == ["ep_linked_card"]

        # Vector corpus loader filters strictly by kinds
        cv, _ = load_centered_corpus(store.conn, kinds=["entity_card"])
        assert set(cv.ids) == {"ep_card"}

        # Empty kinds whitelist fails closed
        assert (
            hybrid_recall(
                store,
                "storage design",
                allowed_scopes=["proj-x"],
                kinds=[],
                auto_embed=False,
                now=_NOW,
            )
            == []
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Mutable entity anchor + get_latest_by_anchor + cross-scope supersession
# ---------------------------------------------------------------------------
def test_anchor_latest_snapshot_and_cross_scope_supersession_no_oracle(tmp_path: Path) -> None:
    store = Store(tmp_path / "anchor.db")
    try:
        ep_v1 = _ep(
            "ep_v1",
            kind="profile",
            chat="group:alpha",
            anchor="subject:alex",
            title="Alex Profile v1",
            body="Alex works on compilers.",
            ts="2026-12-01T10:00:00+00:00",
        )
        _add_approved(store, ep_v1)
        assert store.get_latest_by_anchor("subject:alex", allowed_scopes=["group:alpha"])["id"] == "ep_v1"

        # Same-scope approved v2 supersedes v1
        ep_v2 = _ep(
            "ep_v2",
            kind="profile",
            chat="group:alpha",
            anchor="subject:alex",
            title="Alex Profile v2",
            body="Alex now leads runtime systems.",
            ts="2026-12-02T10:00:00+00:00",
            supersedes="ep_v1",
        )
        _add_approved(store, ep_v2)
        assert store.get_latest_by_anchor("subject:alex", allowed_scopes=["group:alpha"])["id"] == "ep_v2"

        # Unapproved v3 must NOT replace v2
        ep_v3_draft = _ep(
            "ep_v3_draft",
            kind="profile",
            chat="group:alpha",
            anchor="subject:alex",
            title="Alex Draft v3",
            body="Unverified draft.",
            ts="2026-12-03T10:00:00+00:00",
            supersedes="ep_v2",
        )
        assert store.insert_episode(ep_v3_draft)
        assert store.get_latest_by_anchor("subject:alex", allowed_scopes=["group:alpha"])["id"] == "ep_v2"

        # Private DM v4 supersedes group:alpha v2:
        # - Inside group:alpha alone: v4 is invisible AND v2 MUST STAY VISIBLE (no existence oracle!).
        # - Unscoped (or both scopes): v4 supersedes v2 and is returned.
        ep_v4_priv = _ep(
            "ep_v4_priv",
            kind="profile",
            chat="dm:owner",
            anchor="subject:alex",
            title="Alex Private v4",
            body="Private DM note superseding public profile.",
            ts="2026-12-04T10:00:00+00:00",
            supersedes="ep_v2",
        )
        _add_approved(store, ep_v4_priv)

        grp_latest = store.get_latest_by_anchor("subject:alex", allowed_scopes=["group:alpha"])
        assert grp_latest is not None and grp_latest["id"] == "ep_v2"

        # Scoped recall must also keep v2 visible inside group:alpha (zero existence leak!)
        grp_hits = hybrid_recall(
            store,
            "runtime systems Alex",
            allowed_scopes=["group:alpha"],
            auto_embed=False,
            now=_NOW,
        )
        assert any(h.episode_id == "ep_v2" for h in grp_hits)
        assert all(h.episode_id != "ep_v4_priv" for h in grp_hits)

        # Unscoped view sees v4 superseding v2
        global_latest = store.get_latest_by_anchor("subject:alex", allowed_scopes=None)
        assert global_latest is not None and global_latest["id"] == "ep_v4_priv"

        # Kind filter and empty allowed_scopes fail closed
        assert store.get_latest_by_anchor("subject:alex", allowed_scopes=["group:alpha"], kind="episode") is None
        assert store.get_latest_by_anchor("subject:alex", allowed_scopes=[]) is None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Injectable symmetric & asymmetric reference means (zero drift invariant)
# ---------------------------------------------------------------------------
def test_injectable_reference_mean_symmetric_and_asymmetric_zero_drift() -> None:
    docs_small = {
        "d1": [1.0, 0.2, 0.0, 0.0],
        "d2": [0.9, -0.2, 0.3, 0.0],
    }
    docs_large = {
        **docs_small,
        "d3": [0.0, 0.0, 1.0, 0.5],
        "d4": [0.1, 0.9, 0.2, 0.8],
        "d5": [0.3, 0.8, 0.4, 0.7],
    }
    doc_ref = [0.5, 0.0, 0.0, 0.0]
    qry_ref = [0.0, 0.0, 0.0, 0.5]
    raw_q = [1.0, 0.2, 0.0, 0.5]

    # Symmetric: only reference_mean provided -> doc & query share doc_ref; zero drift when corpus grows
    c_sym_s, m_sym_s = center_corpus(docs_small, reference_mean=doc_ref)
    c_sym_l, m_sym_l = center_corpus(docs_large, reference_mean=doc_ref)
    assert m_sym_s == pytest.approx(doc_ref)
    assert m_sym_l == pytest.approx(doc_ref)
    assert c_sym_s["d1"] == pytest.approx(c_sym_l["d1"], abs=1e-9)

    cv_sym_s = CenteredVectors.from_raw(list(docs_small), list(docs_small.values()), reference_mean=doc_ref)
    cv_sym_l = CenteredVectors.from_raw(list(docs_large), list(docs_large.values()), reference_mean=doc_ref)
    s_small, _, _ = cv_sym_s.score_raw_queries([raw_q], doc_ref, subset_ids=["d1"])
    s_large, _, _ = cv_sym_l.score_raw_queries([raw_q], doc_ref, subset_ids=["d1"])
    assert s_small[0][1] == pytest.approx(s_large[0][1], abs=1e-9)

    # Asymmetric: doc uses doc_ref, query uses qry_ref -> exact match with manual shift
    cv_asym_s = CenteredVectors.from_raw(
        list(docs_small), list(docs_small.values()), reference_mean=doc_ref, query_reference_mean=qry_ref
    )
    cv_asym_l = CenteredVectors.from_raw(
        list(docs_large), list(docs_large.values()), reference_mean=doc_ref, query_reference_mean=qry_ref
    )
    # raw_q - qry_ref == [1.0, 0.2, 0.0, 0.0], parallel to d1 shifted by [0.5, 0.2, 0.0, 0.0]
    def _unit(v: list[float]) -> list[float]:
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    d1_u = _unit([1.0 - 0.5, 0.2, 0.0, 0.0])
    q_u = _unit([1.0, 0.2, 0.0, 0.0])
    expected_cos = sum(a * b for a, b in zip(d1_u, q_u))
    a_small, _, _ = cv_asym_s.score_raw_queries([raw_q], doc_ref, subset_ids=["d1"])
    a_large, _, _ = cv_asym_l.score_raw_queries([raw_q], doc_ref, subset_ids=["d1"])
    assert a_small[0][1] == pytest.approx(expected_cos, abs=1e-9)
    assert a_large[0][1] == pytest.approx(expected_cos, abs=1e-9)
    # Must differ from symmetric score (proves query_reference_mean was actually applied)
    assert abs(a_small[0][1] - s_small[0][1]) > 1e-3

    # query_reference_mean alone without reference_mean must fail loudly
    with pytest.raises(ValueError, match="reference_mean"):
        center_corpus(docs_small, query_reference_mean=qry_ref)

    # Multi-view generic load_centered_corpus honors external dual means + zero drift
    store = Store(":memory:")
    try:
        vectors.save_view_embedding(store.conn, "d1", "view_a", [1.0, 0.2, 0.0, 0.0])
        vectors.save_view_embedding(store.conn, "d1", "view_b", [0.5, 0.9, 0.0, 0.0])
        cv_mv, mean_mv = load_centered_corpus(
            store.conn,
            reference_mean=doc_ref,
            query_reference_mean=qry_ref,
        )
        assert mean_mv == pytest.approx(doc_ref)
        assert "view_a" in cv_mv.extra_views and "view_b" in cv_mv.extra_views
        mv_hits, _, _ = cv_mv.score_raw_queries([[0.0, 0.9, 0.0, 0.5]], mean_mv)
        assert mv_hits and mv_hits[0][0] == "d1"
        assert mv_hits[0][1] > 0.99
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Bounded configurable salience (orthogonal to decay_tier, relevance-first)
# ---------------------------------------------------------------------------
def test_salience_validation_bounds_and_no_relevance_hijack(tmp_path: Path) -> None:
    # Storage validates positive finite salience
    with pytest.raises(ValueError, match="salience"):
        _ep("bad_zero", title="Bad", body="Zero salience", salience=0.0)
    with pytest.raises(ValueError, match="salience"):
        _ep("bad_neg", title="Bad", body="Negative salience", salience=-0.5)
    with pytest.raises(ValueError, match="salience"):
        _ep("bad_nan", title="Bad", body="NaN salience", salience=float("nan"))

    cfg = ScoringConfig(salience_enabled=True, salience_min=0.75, salience_max=1.35, cutoff=0.08)

    # 1) High salience (even 999.0) MUST NOT push a below-cutoff hit across the relevance gate
    bd_low_rel = score_candidate(
        {"salience": 999.0, "ts": "2026-12-29T12:00:00+00:00", "kind": "episode"},
        mode="hybrid_rrf",
        base_raw=0.06,
        base_norm=0.06,
        query_domain="neutral",
        now=_NOW,
        config=cfg,
    )
    assert bd_low_rel["salience_multiplier"] == pytest.approx(1.35)
    assert bd_low_rel["pre_salience_score"] == pytest.approx(0.06)
    assert bd_low_rel["passed_gate"] is False

    # 2) Bounded salience cannot let marginal hit beat high-relevance hit
    marginal_hi_sal = score_candidate(
        {"salience": 10.0, "ts": "2026-12-29T12:00:00+00:00", "kind": "episode"},
        mode="hybrid_rrf",
        base_raw=0.30,
        base_norm=0.30,
        query_domain="neutral",
        now=_NOW,
        config=cfg,
    )
    strong_lo_sal = score_candidate(
        {"salience": 0.1, "ts": "2026-12-29T12:00:00+00:00", "kind": "episode"},
        mode="hybrid_rrf",
        base_raw=0.80,
        base_norm=0.80,
        query_domain="neutral",
        now=_NOW,
        config=cfg,
    )
    assert marginal_hi_sal["salience_multiplier"] == pytest.approx(1.35)
    assert strong_lo_sal["salience_multiplier"] == pytest.approx(0.75)
    assert strong_lo_sal["final_score"] > marginal_hi_sal["final_score"]

    # 3) Equal relevance: higher salience wins cleanly, orthogonal to decay_tier,
    #    and salience_enabled=False restores exact neutral parity.
    store = Store(tmp_path / "sal.db")
    try:
        ep_hi = _ep(
            "ep_hi",
            title="Release Checklist",
            body="Production release checklist verification steps.",
            salience=1.3,
            anchors=("release", "checklist"),
            ts="2026-12-28T12:00:00+00:00",
        )
        ep_lo = _ep(
            "ep_lo",
            title="Release Checklist",
            body="Production release checklist verification steps.",
            salience=0.8,
            anchors=("release", "checklist"),
            ts="2026-12-28T12:00:00+00:00",
        )
        _add_approved(store, ep_lo)
        _add_approved(store, ep_hi)
        rows = store.recall_candidates(allowed_scopes=["room-a"])
        hits = recall(rows, "release checklist", now=_NOW, scoring=cfg)
        assert [h.episode_id for h in hits] == ["ep_hi", "ep_lo"]
        assert hits[0].score_breakdown["decay_multiplier"] == pytest.approx(
            hits[1].score_breakdown["decay_multiplier"]
        )
        assert hits[0].score_breakdown["salience_multiplier"] > hits[1].score_breakdown["salience_multiplier"]

        # Below-cutoff row with huge salience stays excluded from recall()
        # (pre_salience_score=0.70 < cutoff=0.80, even though 0.70 * 1.35 = 0.945 > 0.80!)
        ep_weak = _ep(
            "ep_weak",
            title="Unrelated Topic",
            body="Completely different subject matter.",
            salience=50.0,
            ts="2026-12-28T12:00:00+00:00",
        )
        _add_approved(store, ep_weak)
        rows_all = store.recall_candidates(allowed_scopes=["room-a"])
        filtered = recall(
            rows_all,
            "quantum submarine",
            vectors={"ep_weak": [0.70, 0.71414284, 0.0, 0.0]},
            query_vec=[1.0, 0.0, 0.0, 0.0],
            now=_NOW,
            scoring=ScoringConfig(cutoff=0.80, salience_max=1.35),
        )
        assert filtered == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Strict allowed_scopes whitelist (no OR chat='' fallback, 1-hop safe)
# ---------------------------------------------------------------------------
def test_allowed_scopes_fail_closed_across_sql_vector_and_1hop_links(tmp_path: Path) -> None:
    store = Store(tmp_path / "scopes.db")
    try:
        ep_pub_a = _ep(
            "ep_a",
            chat="group:a",
            title="Deployment Note",
            body="Deployment pipeline uses canary rollout.",
            anchors=("deployment", "canary"),
        )
        ep_empty = _ep(
            "ep_empty",
            chat="",
            title="Deployment Global Secret",
            body="Empty-chat deployment note must never leak into scoped whitelist.",
            anchors=("deployment", "canary"),
        )
        ep_dm = _ep(
            "ep_dm",
            chat="dm:owner",
            title="Deployment DM Secret",
            body="Private DM deployment password note.",
            anchors=("deployment", "canary"),
        )
        ep_b = _ep(
            "ep_b",
            chat="group:b",
            title="Deployment Group B",
            body="Group B deployment rollout note.",
            anchors=("deployment", "canary"),
        )
        for ep in (ep_pub_a, ep_empty, ep_dm, ep_b):
            _add_approved(store, ep)
            vectors.save_embedding(store.conn, ep.id, [1.0, 0.0, 0.0, 0.0], text_hash=ep.id)

        # Link ep_a -> ep_dm -> ep_b to test multi-hop bridge prevention
        store.insert_episode_link(from_episode_id="ep_a", to_episode_id="ep_dm", relation="semantic", score=0.99)
        store.insert_episode_link(from_episode_id="ep_dm", to_episode_id="ep_b", relation="semantic", score=0.99)
        store.insert_episode_link(from_episode_id="ep_a", to_episode_id="ep_empty", relation="semantic", score=0.99)

        # Whitelist ["group:a"] MUST return ONLY ep_a (blocks "", dm:owner, group:b)
        hits = hybrid_recall(
            store,
            "deployment canary rollout",
            allowed_scopes=["group:a"],
            query_vec=[1.0, 0.0, 0.0, 0.0],
            auto_embed=False,
            limit=10,
            now=_NOW,
        )
        assert [h.episode_id for h in hits] == ["ep_a"]

        # Direct 1-hop AND 2-hop link expansion must NOT cross scope boundary
        assert (
            expand_links(
                store,
                ["ep_a"],
                hops=2,
                max_extra=10,
                min_score=0.5,
                allowed_scopes=["group:a"],
            )
            == []
        )
        assert (
            store.expand_related(
                ["ep_a"],
                max_extra=10,
                min_score=0.5,
                allowed_scopes=["group:a"],
            )
            == []
        )
        # Empty whitelist fails closed everywhere (including whitespace-only entries)
        assert hybrid_recall(store, "deployment", allowed_scopes=[], auto_embed=False, now=_NOW) == []
        assert hybrid_recall(store, "deployment", allowed_scopes=[""], auto_embed=False, now=_NOW) == []
        assert store.fts_recall("deployment", allowed_scopes=[]) == []
        assert store.recall_candidates(allowed_scopes=[]) == []
        assert expand_links(store, ["ep_a"], allowed_scopes=[]) == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Explicit bounded link_semantic_neighbors (max_links, same_kind/scope)
# ---------------------------------------------------------------------------
def test_link_semantic_neighbors_caps_degree_and_defaults_same_scope_kind(tmp_path: Path) -> None:
    store = Store(tmp_path / "link_sem.db")
    try:
        src = _ep("src", kind="episode", chat="room-1", title="Source", body="Core vector node.")
        _add_approved(store, src)
        # 6 very similar same-kind, same-scope nodes
        for i in range(6):
            ep = _ep(f"same_{i}", kind="episode", chat="room-1", title=f"Same {i}", body=f"Neighbor {i}.")
            _add_approved(store, ep)
        # Cross-scope and cross-kind nodes with identical direction
        other_scope = _ep("x_scope", kind="episode", chat="room-2", title="Other Scope", body="Private.")
        other_kind = _ep("x_kind", kind="entity_card", chat="room-1", title="Other Kind", body="Card.")
        _add_approved(store, other_scope)
        _add_approved(store, other_kind)

        raw_vecs = {
            "src": [1.0, 0.0, 0.0, 0.0],
            "same_0": [0.99, 0.01, 0.0, 0.0],
            "same_1": [0.98, 0.02, 0.0, 0.0],
            "same_2": [0.97, 0.03, 0.0, 0.0],
            "same_3": [0.96, 0.04, 0.0, 0.0],
            "same_4": [0.95, 0.05, 0.0, 0.0],
            "same_5": [0.20, 0.98, 0.0, 0.0],  # below threshold
            "x_scope": [1.0, 0.0, 0.0, 0.0],
            "x_kind": [1.0, 0.0, 0.0, 0.0],
        }
        ref_mean = [0.0, 0.0, 0.0, 0.0]
        cv = CenteredVectors.from_raw(list(raw_vecs), list(raw_vecs.values()), reference_mean=ref_mean)

        # min_sim is required keyword-only (no hardcoded magic threshold)
        with pytest.raises(TypeError):
            link_semantic_neighbors(store, "src")  # type: ignore[call-arg]

        # Default same_kind_only=True, same_scope_only=True, max_links=3
        created = store.link_semantic_neighbors("src", min_sim=0.5, max_links=3, vectors=cv)
        assert len(created) == 3
        targets = [c["to_episode_id"] for c in created]
        assert targets == ["same_0", "same_1", "same_2"]
        assert "x_scope" not in targets
        assert "x_kind" not in targets
        assert "same_5" not in targets

        # Repeated call respects hard max_links=3 cap (0 additional edges written!)
        created_again = link_semantic_neighbors(store, "src", min_sim=0.5, max_links=3, vectors=cv)
        assert created_again == []
        out_edges = store.conn.execute(
            "SELECT to_episode_id FROM episode_links WHERE from_episode_id='src' AND relation='semantic'"
        ).fetchall()
        assert len(out_edges) == 3

        # Explicitly disabling guards allows cross-scope / cross-kind edges up to remaining quota
        created_cross = link_semantic_neighbors(
            store,
            "src",
            min_sim=0.5,
            max_links=5,
            same_kind_only=False,
            same_scope_only=False,
            vectors=cv,
        )
        assert len(created_cross) == 2
        assert {c["to_episode_id"] for c in created_cross} == {"x_scope", "x_kind"}

        # Stance.remember preserves anchor & salience cleanly
        stance = Stance(store, actor="owner")
        st_ep = stance.remember(
            title="Stance Anchor",
            body="Testing anchor and salience persistence.",
            kind="profile",
            chat="room-1",
            anchor="subject:vera",
            salience=1.2,
            validate=False,
        )
        st_row = store.get_episode(st_ep.id)
        assert st_row is not None
        assert st_row["anchor"] == "subject:vera"
        assert st_row["salience"] == pytest.approx(1.2)
    finally:
        store.close()


def test_link_semantic_neighbors_empty_scope_fails_closed_when_same_scope_only(tmp_path: Path) -> None:
    store = Store(tmp_path / "link_empty_scope.db")
    try:
        ep_empty_a = _ep("empty_a", kind="episode", chat="", title="Empty A", body="Unscoped A.")
        ep_empty_b = _ep("empty_b", kind="episode", chat="", title="Empty B", body="Unscoped B.")
        ep_scoped = _ep("scoped_1", kind="episode", chat="room-1", title="Scoped", body="Scoped node.")
        for ep in (ep_empty_a, ep_empty_b, ep_scoped):
            _add_approved(store, ep)
            vectors.save_embedding(store.conn, ep.id, [1.0, 0.0, 0.0, 0.0], text_hash=ep.id)

        cv = CenteredVectors.from_raw(
            ["empty_a", "empty_b", "scoped_1"],
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            reference_mean=[0.0, 0.0, 0.0, 0.0],
        )
        # With default same_scope_only=True, an empty-scope source MUST fail closed (0 links created)
        assert store.link_semantic_neighbors("empty_a", min_sim=0.5, max_links=3, vectors=cv) == []
        assert store.link_semantic_neighbors("empty_a", min_sim=0.5, max_links=3) == []
        assert (
            store.conn.execute(
                "SELECT COUNT(*) FROM episode_links WHERE from_episode_id='empty_a'"
            ).fetchone()[0]
            == 0
        )
    finally:
        store.close()
