"""Tests for DB symlink rejection, 0600 permissions, and generic Episode metadata."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from epilog.stance import Stance
from epilog.store import Store


def test_store_sets_0600_permissions_on_db_file(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    store = Store(db_path)
    try:
        assert db_path.exists()
        mode = stat.S_IMODE(db_path.stat().st_mode)
        assert mode == 0o600
    finally:
        store.close()


def test_store_rejects_symlink_db_path(tmp_path: Path) -> None:
    real_db = tmp_path / "real.db"
    Store(real_db).close()

    link_db = tmp_path / "link.db"
    os.symlink(real_db, link_db)
    with pytest.raises(ValueError, match="symlink"):
        Store(link_db)

    dangling = tmp_path / "dangling.db"
    os.symlink(tmp_path / "missing.db", dangling)
    with pytest.raises(ValueError, match="symlink"):
        Store(dangling)


def test_store_rejects_symlink_wal_sidecar(tmp_path: Path) -> None:
    db_path = tmp_path / "guarded.db"
    os.symlink(tmp_path / "evil.wal", f"{db_path}-wal")
    with pytest.raises(ValueError, match="symlink"):
        Store(db_path)


def test_episode_metadata_json_roundtrip_and_redaction(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.db"
    store = Store(db_path)
    stance = Stance(store, actor="owner")
    try:
        ep = stance.remember(
            title="Custom app state",
            body="Stored generic state without modifying core schema.",
            kind="note",
            metadata={"energy": 0.72, "domain": "tech", "flags": ["a", "b"]},
            validate=False,
        )
        row = store.get_episode(ep.id)
        assert row is not None
        meta = json.loads(row["metadata"])
        assert meta == {"energy": 0.72, "domain": "tech", "flags": ["a", "b"]}

        stance.review_episode(ep.id, "rejected", note="remove me")
        redacted = store.get_episode(ep.id)
        assert redacted is not None
        assert redacted["metadata"] == "{}"
    finally:
        store.close()
