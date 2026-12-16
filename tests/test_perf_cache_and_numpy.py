"""Tests for vector corpus caching, optional NumPy parity, and FTS sync."""
from __future__ import annotations

import random
import sqlite3
from pathlib import Path

from epilog import links, vectors
from epilog.episode import Episode
from epilog.minimal.hybrid import hybrid_recall, prepare_vectors, semantic_ids
from epilog.store import Store


def _seed_store(db_path: Path, n: int = 20) -> tuple[Store, list[float]]:
    store = Store(db_path)
    rng = random.Random(123)
    for i in range(n):
        ep = Episode(
            id=f"ep_perf_{i:03d}",
            ts=f"2026-12-{(i % 10) + 1:02d}T12:{i % 60:02d}:00+08:00",
            kind="live",
            owner="tester",
            source="test",
            confidence="observed",
            title=f"Topic {i % 5} note {i}",
            body=f"Alpha beta topic {i % 5} item {i} memory recall",
            tags=(f"tag{i % 5}", "bench"),
            chat="chat-1",
        )
        store.insert_episode(ep)
        store.insert_episode_review(f"rev_{i}", ep.id, "approved")
        vec = [rng.gauss(0, 1) for _ in range(32)]
        vectors.save_embedding(store.conn, ep.id, vec, text_hash=f"h{i}")
    store.conn.commit()
    query_vec = [rng.gauss(0, 1) for _ in range(32)]
    return store, query_vec


def test_vector_cache_invalidates_on_same_conn_and_external_conn(tmp_path: Path) -> None:
    db = tmp_path / "cache.db"
    store, qvec = _seed_store(db, n=12)
    try:
        v1, m1 = prepare_vectors(store)
        v2, m2 = prepare_vectors(store)
        # Cache hit returns exact same cached object.
        assert v1 is v2
        assert m1 is m2

        # Same-connection mutation via save_embedding invalidates via write_gen.
        vectors.save_embedding(store.conn, "ep_perf_000", [1.0] + [0.0] * 31, text_hash="new")
        store.conn.commit()
        v3, m3 = prepare_vectors(store)
        assert v3 is not v1
        assert m3 != m1

        # Same-connection delete_embedding invalidates via write_gen.
        deleted = vectors.delete_embedding(store.conn, "ep_perf_000")
        store.conn.commit()
        assert deleted == 1
        v4, _ = prepare_vectors(store)
        assert v4 is not v3
        assert "ep_perf_000" not in v4

        # Cross-connection write invalidates via PRAGMA data_version.
        other = sqlite3.connect(str(db), isolation_level=None)
        try:
            other.execute(
                "INSERT OR REPLACE INTO episode_embeddings"
                " (episode_id, model, dim, vector, text_hash, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    "ep_perf_000",
                    vectors.EMBED_MODEL,
                    32,
                    vectors.pack_vector([0.5] * 32),
                    "ext",
                    "2099-01-01T00:00:00+00:00",
                ),
            )
        finally:
            other.close()

        v5, _ = prepare_vectors(store)
        assert v5 is not v4
        assert "ep_perf_000" in v5
        assert hybrid_recall(store, "Topic 1 recall", chat="chat-1", query_vec=qvec)
    finally:
        store.close()


def test_numpy_and_pure_python_parity(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "parity.db"
    store, qvec = _seed_store(db, n=25)
    try:
        vectors.invalidate_embedding_cache(store.conn)
        res_fast = hybrid_recall(store, "Topic 2 memory recall", chat="chat-1", query_vec=qvec, limit=4)
        links_fast = links.build_links(store, dry_run=True)

        # Force pure-Python fallback path
        monkeypatch.setattr(vectors, "HAS_NUMPY", False)
        monkeypatch.setattr(links, "HAS_NUMPY", False)
        vectors.invalidate_embedding_cache(store.conn)

        res_py = hybrid_recall(store, "Topic 2 memory recall", chat="chat-1", query_vec=qvec, limit=4)
        links_py = links.build_links(store, dry_run=True)

        assert [e.episode_id for e in res_fast] == [e.episode_id for e in res_py]
        assert links_fast == links_py

        # Also verify semantic_ids skips mismatched dims cleanly
        bad_corpus = {"ok": [1.0, 0.0], "bad": [1.0, 0.0, 0.0]}
        hits = semantic_ids(bad_corpus, [1.0, 0.0], floor=0.5, k=5)
        assert [eid for eid, _ in hits] == ["ok"]
    finally:
        store.close()


def test_fts_recall_syncs_forgotten_and_retracted_without_subquery(tmp_path: Path) -> None:
    db = tmp_path / "fts.db"
    store = Store(db)
    try:
        for i in range(3):
            ep = Episode(
                id=f"ep_fts_{i}",
                ts=f"2026-12-10T10:0{i}:00+08:00",
                kind="live",
                owner="tester",
                source="test",
                confidence="observed",
                title=f"Quantum pineapple {i}",
                body=f"Unique quantum pineapple record {i}",
                tags=("test",),
                chat="c1",
            )
            store.insert_episode(ep)
            store.insert_episode_review(f"r_{i}", ep.id, "approved")
        store.conn.commit()

        assert {eid for eid, _ in store.fts_recall("quantum pineapple")} == {
            "ep_fts_0",
            "ep_fts_1",
            "ep_fts_2",
        }
        store.schedule_forget("ep_fts_0", "2026-12-20T00:00:00+08:00", reason="test")
        store.retract_episode("ep_fts_1", reason="test")
        store.conn.commit()
        assert [eid for eid, _ in store.fts_recall("quantum pineapple")] == ["ep_fts_2"]

        # Simulate stale FTS row left by an older DB and verify startup sync deletes it.
        store._index_episode_fts(
            {
                "id": "ep_fts_0",
                "title": "Quantum pineapple 0",
                "narrative_summary": "",
                "body": "Unique quantum pineapple record 0",
                "tags": "test",
                "anchors": "[]",
            }
        )
        store.conn.commit()
    finally:
        store.close()

    reopened = Store(db)
    try:
        assert [eid for eid, _ in reopened.fts_recall("quantum pineapple")] == ["ep_fts_2"]
        # Pooled-style init_schema=False connection should also see FTS enabled cleanly.
        pooled = Store(db, init_schema=False, check_same_thread=False)
        try:
            assert [eid for eid, _ in pooled.fts_recall("quantum pineapple")] == ["ep_fts_2"]
        finally:
            pooled.close()
    finally:
        reopened.close()
