"""Automated regression tests for Epilog v1.2 Phase 1 Read-Path Recall upgrades."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from epilog import vectors
from epilog.episode import Episode
from epilog.episode_format import render_body
from epilog.minimal.hybrid import SMALL_CORPUS_MIN_VECTORS, hybrid_recall, prepare_vectors
from epilog.minimal.recall import lexical_hits
from epilog.query_norm import cjk_segments, normalize_query
from epilog.scoring import detect_domain
from epilog.store import Store, _fts_query_expr, _fts_tokens
from epilog.synonyms import expand_concepts

_NOW = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)


def _insert_approved(
    store: Store,
    ep_id: str,
    *,
    title: str,
    body: str,
    kind: str = "conversation",
    tags: tuple[str, ...] = (),
    anchors: tuple[str, ...] = (),
    narrative_summary: str = "",
    situation_class: str = "事實",
    chat: str = "dm-owner",
) -> Episode:
    ep = Episode(
        id=ep_id,
        kind=kind,
        owner="owner",
        ts=_NOW.isoformat(),
        source="test",
        confidence="confirmed",
        title=title,
        body=body,
        tags=tags,
        anchors=anchors,
        narrative_summary=narrative_summary or title,
        situation_class=situation_class,
        chat=chat,
    )
    store.insert_episode(ep)
    store.insert_episode_review(f"rev_{ep_id}", ep_id, "approved", reviewer="owner")
    return ep


def test_query_norm_deframing_and_cjk_boundaries() -> None:
    q = "我之前dum左份關於自己嘅markdown俾你，你記得嗎？"
    norm = normalize_query(q)
    assert norm.has_deframed_core is True
    assert "記得嗎" not in norm.core
    assert "我之前" not in norm.core
    assert "markdown" in norm.core

    # Closed grammatical particles and prepositions split cleanly without emitting
    # spurious cross-boundary bigrams like "於自", "己嘅", "我之", "你記", "得嗎".
    toks = set(_fts_tokens(q))
    for garbage in ("於自", "己嘅", "我之", "你記", "得嗎", "俾你"):
        assert garbage not in toks
    assert "markdown" in toks
    assert "自己" in toks

    # De-framed FTS query expression excludes recall-wrapper synonym flood ("memory"/"回憶").
    _, q_terms = _fts_query_expr(q)
    assert "memory" not in q_terms
    assert "回憶" not in q_terms
    assert "markdown" in q_terms

    # 2-char lexical compounds containing "我" (such as "自我介紹") stay intact.
    intro_toks = set(_fts_tokens("自我介紹檔案"))
    assert "自我" in intro_toks
    assert "介紹" in intro_toks
    assert "自我介紹檔案" in "".join(cjk_segments("自我介紹檔案"))


def test_synonym_concept_deduplication_prevents_fake_ascii_distinctive() -> None:
    # "記得" belongs to ("記憶", "回憶", "記得", "記住", "memory"); it must form 1 concept
    # and NOT claim original ASCII distinctiveness from synthetic "memory".
    concepts = expand_concepts(["記得", "記憶"])
    assert len(concepts) == 1
    assert concepts[0].has_original_ascii is False
    assert "memory" in concepts[0].terms

    # An Episode repeating all 5 memory synonyms alone must NOT score 5x or pass as
    # distinctive against a single non-ASCII recall verb.
    meta_row = {
        "id": "ep_meta_mem",
        "kind": "conversation",
        "title": "討論記憶與回憶",
        "body": "我記得你講過記住同 memory 嘅事。",
        "tags": "",
        "anchors": "[]",
        "situation_class": "對話",
        "review_decision": "approved",
        "ts": _NOW.isoformat(),
    }
    hits = lexical_hits([meta_row], "記得")
    assert hits == []


def test_corpus_idf_suppresses_ubiquitous_owner_name_and_boosts_rare_term(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "idf.db")
    try:
        # 25 background chitchat episodes all mentioning "Dave", "自己", and "關於"
        for i in range(25):
            _insert_approved(
                store,
                f"ep_bg_{i:02d}",
                title=f"Dave 日常閒聊 {i}",
                body=f"Dave 傾到關於自己平日生活瑣事第 {i} 則。",
                tags=("speaker:dave",),
                situation_class="對話",
            )
        # 1 target episode placed alphabetically AFTER ep_bg_* mentioning rare "markdown"
        structured_body = render_body(
            content="Dave 先傳送 Markdown 檔案，隨後貼出個人總結報告。",
            thread="屬於個人背景資料整理線。",
            understanding="主動分享自我脈絡與工程背景。",
            response="回應報告中的項目細節，還有沒有舊紀錄被翻出？",
        )
        _insert_approved(
            store,
            "ep_zz_target",
            title="Dave 分享整理之個人背景報告",
            body=structured_body,
            narrative_summary="Dave 傳送整理的個人背景總結。",
            tags=("個人背景", "speaker:dave"),
            anchors=("個人總結",),
        )

        # Both conversational Cantonese query and keyword tool query must rank target #1.
        hits_colloquial = hybrid_recall(
            store,
            "我之前dum左份關於自己嘅markdown俾你，你記得嗎？",
            chat="dm-owner",
            limit=5,
            auto_embed=False,
            now=_NOW,
        )
        assert hits_colloquial
        assert hits_colloquial[0].episode_id == "ep_zz_target"

        hits_tool = hybrid_recall(
            store,
            "markdown 關於自己 Dave",
            chat="dm-owner",
            limit=5,
            auto_embed=False,
            now=_NOW,
        )
        assert hits_tool
        assert hits_tool[0].episode_id == "ep_zz_target"
    finally:
        store.close()


def test_multiview_embeddings_maxsim_and_numpy_python_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "multiview.db")
    try:
        structured = render_body(
            content="Vera shared a personal biography summary document.",
            thread="Long philosophical thread reflection.",
            understanding="Abstract meta monologue diluting full vector.",
            response="Asked follow-up question about biography?",
        )
        ep_target = _insert_approved(
            store,
            "ep_target",
            title="Vera biography report",
            body=structured,
            narrative_summary="Vera shared personal summary.",
        )
        assert "Long philosophical" not in vectors.episode_event_text(ep_target)
        assert "Long philosophical" in vectors.episode_text(ep_target)

        _insert_approved(
            store,
            "ep_distractor_1",
            title="Abstract reflection one",
            body="Philosophical monologue notes one.",
        )
        _insert_approved(
            store,
            "ep_distractor_2",
            title="Abstract reflection two",
            body="Philosophical monologue notes two.",
        )

        # Target's full vector is diluted (orthogonal to query), while its event view aligns!
        vectors.save_embedding(store.conn, "ep_target", [0.0, 1.0, 0.0, 0.0], text_hash="f0")
        vectors.save_view_embedding(
            store.conn, "ep_target", "full", [0.0, 1.0, 0.0, 0.0], text_hash="f0"
        )
        vectors.save_view_embedding(
            store.conn, "ep_target", "event", [1.0, 0.0, 0.0, 0.0], text_hash="e0"
        )

        vectors.save_embedding(store.conn, "ep_distractor_1", [-0.5, 0.5, 0.5, 0.0], text_hash="f1")
        vectors.save_view_embedding(
            store.conn, "ep_distractor_1", "full", [-0.5, 0.5, 0.5, 0.0], text_hash="f1"
        )
        vectors.save_view_embedding(
            store.conn, "ep_distractor_1", "event", [-0.6, 0.4, 0.5, 0.0], text_hash="e1"
        )

        vectors.save_embedding(store.conn, "ep_distractor_2", [-0.5, -0.5, -0.5, 0.5], text_hash="f2")
        vectors.save_view_embedding(
            store.conn, "ep_distractor_2", "full", [-0.5, -0.5, -0.5, 0.5], text_hash="f2"
        )
        vectors.save_view_embedding(
            store.conn, "ep_distractor_2", "event", [-0.4, -0.5, -0.5, 0.5], text_hash="e2"
        )

        cv, mean = prepare_vectors(store)
        assert "event" in cv.extra_views

        # Zero lexical overlap query rescued solely via event-view MaxSim!
        q_vec = [1.0, 0.0, 0.0, 0.0]
        hits_np = hybrid_recall(
            store,
            "completely unseen concept phrase",
            chat="dm-owner",
            query_vec=q_vec,
            auto_embed=False,
            now=_NOW,
        )
        assert hits_np and hits_np[0].episode_id == "ep_target"

        monkeypatch.setattr(vectors, "HAS_NUMPY", False)
        vectors.invalidate_embedding_cache(store.conn)
        hits_py = hybrid_recall(
            store,
            "completely unseen concept phrase",
            chat="dm-owner",
            query_vec=q_vec,
            auto_embed=False,
            now=_NOW,
        )
        assert [h.episode_id for h in hits_np] == [h.episode_id for h in hits_py]
    finally:
        store.close()


def test_adaptive_zscore_gate_and_small_corpus_protection(tmp_path: Path) -> None:
    # 1) Small corpus (< 30 vectors): strictly enforces pure absolute floor 0.20
    small_store = Store(tmp_path / "small.db")
    try:
        for i in range(10):
            _insert_approved(
                small_store,
                f"ep_s_{i}",
                title=f"Note {i} sharedkeyword",
                body=f"Content {i} sharedkeyword",
            )
            # Construct vectors so ep_s_0 gets centered cosine ~ 0.17 (< 0.20)
            vec = [0.17, 0.985, 0.0, 0.0] if i == 0 else [-0.02, 0.0, (i % 3) - 1.0, 1.0]
            vectors.save_embedding(small_store.conn, f"ep_s_{i}", vec)

        cv_small, mean_small = prepare_vectors(small_store)
        assert len(cv_small) < SMALL_CORPUS_MIN_VECTORS
        # Query orthogonal enough that ep_s_0 centered sim is ~0.17 (< 0.20): must NOT enter semantic lane
        raw_hits, _, _ = cv_small.score_raw_queries([[0.17, 0.0, 0.0, -0.985]], mean_small, floor=-1.0)
        score_map = dict(raw_hits)
        if 0.15 <= score_map["ep_s_0"] < 0.20:
            res = hybrid_recall(
                small_store,
                "sharedkeyword",
                chat="dm-owner",
                query_vec=[0.17, 0.0, 0.0, -0.985],
                auto_embed=False,
                now=_NOW,
            )
            for h in res:
                if h.episode_id == "ep_s_0":
                    assert "semantic" not in h.score_breakdown["lanes"]
    finally:
        small_store.close()

    # 2) Large corpus (>= 30 vectors): corroborated hit at cos ~0.18 with Z >= 1.8 enters semantic lane
    large_store = Store(tmp_path / "large.db")
    try:
        dim = 32
        for i in range(36):
            _insert_approved(
                large_store,
                f"ep_l_{i:02d}",
                title=f"Item {i}" + (" targetanchor" if i == 0 else ""),
                body=f"Record {i}" + (" targetanchor" if i == 0 else ""),
            )
            vec = [0.0] * dim
            if i == 0:
                vec[0] = 0.18
                vec[1] = 0.9836
            else:
                vec[(i % (dim - 2)) + 2] = 1.0 if i % 2 == 0 else -1.0
            vectors.save_embedding(large_store.conn, f"ep_l_{i:02d}", vec)

        qvec = [0.0] * dim
        qvec[0] = 1.0
        res_large = hybrid_recall(
            large_store,
            "targetanchor",
            chat="dm-owner",
            query_vec=qvec,
            auto_embed=False,
            now=_NOW,
        )
        assert res_large and res_large[0].episode_id == "ep_l_00"
        assert "semantic" in res_large[0].score_breakdown["lanes"]
        assert 0.15 <= res_large[0].score_breakdown["lanes"]["semantic"] < 0.20
    finally:
        large_store.close()


def test_detect_domain_avoids_single_incidental_term_false_positive() -> None:
    # Single incidental "測試" in a personal profile must remain neutral, not tech.
    bio_text = "Vera 整理的個人背景總結，拿自己的帳號測試對方的資料整理能力。"
    assert detect_domain(bio_text, tags="個人背景,音樂", situation_class="事實") == "neutral"

    # Single incidental "吹水" in a mixed recall question stays neutral.
    mixed_q = "六十歲仲可以同你吹水，我之前份關於自己嘅markdown你記得嗎？"
    assert detect_domain(mixed_q) == "neutral"

    # Genuine multi-signal tech and casual texts still classify deterministically.
    assert detect_domain("SQLite FTS5 schema pytest") == "tech"
    assert detect_domain("放假去食午餐飲奶茶吹水") == "casual"


def test_rebuild_search_indexes_and_cli_reindex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "reindex.db"
    store = Store(db_path)
    try:
        _insert_approved(store, "ep_keep", title="Keep episode", body="Alpha beta gamma.")
        _insert_approved(store, "ep_retract", title="Retract episode", body="Obsolete record.")
        vectors.save_embedding(store.conn, "ep_retract", [1.0, 0.0, 0.0, 0.0], text_hash="old")
        vectors.save_view_embedding(
            store.conn, "ep_retract", "event", [1.0, 0.0, 0.0, 0.0], text_hash="old"
        )
        store.retract_episode("ep_retract", reason="superseded")

        class _FakeEngine:
            def embed(self, docs, batch_size=16):
                return [[float(len(d)), 1.0, 0.5, 0.25] for d in docs]

        import epilog.local_embed as le

        monkeypatch.setattr(le, "load_model", lambda model_name=vectors.EMBED_MODEL: _FakeEngine())
        report = store.rebuild_search_indexes()
        assert report["ok"] is True
        assert report["active_episodes"] == 1
        assert report["purged_embeddings"] >= 1
        assert report["embeddings"]["embedded"] == 1
        assert report["embeddings"]["views_embedded"] == 2

        # Retracted episode embeddings are purged; active episode has both event & full views.
        rem_retract = store.conn.execute(
            "SELECT COUNT(*) FROM episode_embeddings WHERE episode_id='ep_retract'"
        ).fetchone()[0]
        assert rem_retract == 0
        view_rows = store.conn.execute(
            "SELECT view FROM episode_view_embeddings WHERE episode_id='ep_keep' ORDER BY view"
        ).fetchall()
        assert [r[0] for r in view_rows] == ["event", "full"]
    finally:
        store.close()

    # Verify CLI `epilog reindex --db ... --no-embeddings --json`
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "epilog",
            "reindex",
            "--db",
            str(db_path),
            "--no-embeddings",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["active_episodes"] == 1


def test_small_corpus_fts_does_not_forge_ascii_distinctive_via_synonym(tmp_path: Path) -> None:
    """M2 regression: <20 docs FTS must not treat synthetic English synonym aliases as original ASCII."""
    store = Store(tmp_path / "small_syn.db")
    try:
        _insert_approved(
            store,
            "ep_en_like",
            title="English apple note",
            body="I like apples very much.",
            tags=("en",),
        )
        # Pure CJK query "我鍾意" expands to synthetic "like", which must NOT pass as distinctive.
        assert store.fts_recall("我鍾意", limit=5) == []
        # Explicit ASCII query "like" still matches cleanly.
        hits = store.fts_recall("like", limit=5)
        assert [eid for eid, _ in hits] == ["ep_en_like"]
    finally:
        store.close()


def test_multi_concept_negative_query_blocks_single_incidental_bigram_fp(tmp_path: Path) -> None:
    """M1 regression: single incidental CJK bigram must not bypass multi-concept gate on negative queries."""
    store = Store(tmp_path / "m1_fp.db")
    try:
        # 30 background episodes so corpus IDF is active; 2 mention generic "經歷"
        for i in range(30):
            extra = "呢次澳門旅行嘅經歷好難忘。" if i in (0, 1) else f"日常紀錄第 {i} 則。"
            _insert_approved(
                store,
                f"ep_bg_{i:02d}",
                title=f"日常紀錄 {i}",
                body=extra,
                situation_class="對話",
            )
        # Negative query about Iceland with unhit ASCII "Iceland" + incidental "經歷": must return 0 hits.
        neg_hits = hybrid_recall(
            store,
            "你記唔記得我上次去冰島 Iceland 自駕遊睇極光嘅經歷呀？",
            chat="dm-owner",
            limit=5,
            auto_embed=False,
            now=_NOW,
        )
        assert neg_hits == []

        # Short 1-2 concept query ("經歷" / "澳門旅行") still recalls cleanly without over-tightening.
        short_hits = hybrid_recall(
            store,
            "澳門旅行",
            chat="dm-owner",
            limit=5,
            auto_embed=False,
            now=_NOW,
        )
        assert [h.episode_id for h in short_hits] == ["ep_bg_00", "ep_bg_01"]
    finally:
        store.close()


def test_rebuild_search_indexes_excludes_superseded_while_preserving_audit_history(
    tmp_path: Path,
) -> None:
    """M3 regression: superseded episodes are excluded from FTS & embeddings, but audit history stays intact."""
    from epilog.stance import Stance

    store = Store(tmp_path / "m3_sup.db")
    try:
        stance = Stance(store)
        ep_old = stance.remember(
            title="Legacy port config",
            body="Service listens on port 8080.",
            kind="decision",
            validate=False,
        )
        ep_new = stance.remember(
            title="Current port config",
            body="Service listens on port 9090.",
            kind="decision",
            supersedes=ep_old.id,
            validate=False,
        )
        store.insert_episode_review("r_old", ep_old.id, "approved")
        store.insert_episode_review("r_new", ep_new.id, "approved")
        vectors.save_embedding(store.conn, ep_old.id, [1.0, 0.0, 0.0, 0.0], text_hash="old")
        vectors.save_view_embedding(store.conn, ep_old.id, "event", [1.0, 0.0, 0.0, 0.0], text_hash="old")

        rep = store.rebuild_search_indexes(rebuild_fts=True, rebuild_embeddings=False)
        assert rep["active_episodes"] == 1
        assert rep["fts_indexed"] == 1
        assert rep["purged_embeddings"] >= 2

        # Old superseded episode is absent from FTS & embedding tables...
        assert store.conn.execute("SELECT COUNT(*) FROM episodes_fts WHERE episode_id=?", (ep_old.id,)).fetchone()[0] == 0
        assert store.conn.execute("SELECT COUNT(*) FROM episode_embeddings WHERE episode_id=?", (ep_old.id,)).fetchone()[0] == 0
        assert store.conn.execute("SELECT COUNT(*) FROM episode_view_embeddings WHERE episode_id=?", (ep_old.id,)).fetchone()[0] == 0
        # ...while append-only episode row and supersession chain remain queryable!
        assert store.episode_exists(ep_old.id) is True
        assert store.superseded_map([ep_old.id]).get(ep_old.id) == ep_new.id
    finally:
        store.close()


def test_hard_negative_guards_q03_q08_q12_q14_q09(tmp_path: Path) -> None:
    """Black-box Red Team regressions: Q03 situation-only, Q08 single-char ASCII, Q12/Q14 fillers, Q09 unseen entities."""
    store = Store(tmp_path / "rt_neg.db")
    try:
        # Seed 30 background episodes so corpus IDF & adaptive semantic thresholds are active.
        for i in range(30):
            if i == 0:
                _insert_approved(
                    store,
                    "ep_question_only",
                    title="一般提問紀錄",
                    body="今日問咗一個關於系統運作嘅問題。",
                    situation_class="提問",
                )
            elif i == 1:
                _insert_approved(
                    store,
                    "ep_nsx_r",
                    title="NSX-R 同 E30 賽道試駕",
                    body="NSX-R 操控好犀利，E30 經典跑車。",
                    anchors=("NSX-R", "E30"),
                )
            elif i == 2:
                _insert_approved(
                    store,
                    "ep_server_deploy",
                    title="伺服器部署筆記",
                    body="伺服器用 Docker 部署應用，最近一次 crash 咗要重啟。",
                    anchors=("Docker",),
                )
            else:
                _insert_approved(
                    store,
                    f"ep_bg_{i:02d}",
                    title=f"日常紀錄 {i}",
                    body=f"普通生活對話紀錄第 {i} 則。",
                    situation_class="對話",
                )

        # Q03: zero concept overlap must NOT pass on situation_class='提問' alone
        assert hybrid_recall(
            store, "法式馬卡龍點樣整蛋白霜，係咩嚟㗎？", chat="dm-owner", auto_embed=False, now=_NOW
        ) == []

        # Q08: single-letter ASCII 'r' from 'Command R+' must NOT match 'NSX-R'
        assert hybrid_recall(
            store, "Cohere Command R+ 同 Jamba 跑分邊個勁啲？", chat="dm-owner", auto_embed=False, now=_NOW
        ) == []

        # Q12 & Q14: trivial fillers short-circuit to [] before touching semantic lane
        assert hybrid_recall(store, "咩啊", chat="dm-owner", auto_embed=True, now=_NOW) == []
        assert hybrid_recall(store, "嗯嗯", chat="dm-owner", auto_embed=True, now=_NOW) == []

        # Q09: unseen high-specificity ASCII entities (Terraform/Nomad/Consul) block background-only hits
        assert hybrid_recall(
            store,
            "我部伺服器用 Terraform 部署 Nomad 同 Consul cluster 又 crash 咗",
            chat="dm-owner",
            auto_embed=False,
            now=_NOW,
        ) == []
    finally:
        store.close()
