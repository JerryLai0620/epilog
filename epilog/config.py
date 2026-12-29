"""Configuration helpers and path defaults for Epilog."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("EPILOG_DATA", str(ROOT / ".epilog")))


def _default_db_path() -> Path:
    """Resolve the default SQLite path consistently across CLI and API."""
    env = os.environ.get("EPILOG_DB")
    if env:
        return Path(env).expanduser()
    home = Path(os.environ.get("EPILOG_HOME") or ".epilog").expanduser()
    try:
        cfg = json.loads((home / "config.json").read_text(encoding="utf-8"))
        raw = str((cfg.get("memory") or {}).get("db") or "").strip()
        if raw:
            path = Path(raw).expanduser()
            return path if path.is_absolute() else home / path
    except (OSError, ValueError):
        pass
    return home / "memory.db"


DB_PATH = _default_db_path()
TZ = ZoneInfo(os.environ.get("EPILOG_TZ", "UTC"))
ACTOR = os.environ.get("EPILOG_ACTOR", "owner")

NIGHTLY_START_HOUR = int(os.environ.get("EPILOG_NIGHTLY_START", "2"))
NIGHTLY_END_HOUR = int(os.environ.get("EPILOG_NIGHTLY_END", "5"))
FORGET_GRACE_DAYS = int(os.environ.get("EPILOG_FORGET_GRACE_DAYS", "7"))

SILENCE_REASONS = {
    "killed": "kill switch is engaged",
    "paused": "runtime is paused",
    "bulk_approval": "bulk-change approval is pending",
    "group_unaddressed": "group message not addressed to assistant",
    "ambient": "ambient message; no action requested",
}


def now() -> datetime:
    return datetime.now(TZ)


def iso(dt: datetime | None = None) -> str:
    return (dt or now()).isoformat(timespec="seconds")


def parse_ts_strict(value: object) -> datetime | None:
    """Parse an ISO timestamp into a timezone-aware datetime, or None if invalid."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=TZ)
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=TZ)
    return parsed


def normalize_ts(value: object) -> str:
    """Normalise an optional timestamp to a timezone-aware ISO string."""
    parsed = parse_ts_strict(value)
    if parsed is not None:
        return parsed.isoformat(timespec="seconds")
    text = str(value or "").strip()
    return text if text else iso()


def parse_ts(value: object) -> datetime:
    """Parse an ISO timestamp; missing or malformed sorts as oldest."""
    parsed = parse_ts_strict(value)
    return parsed if parsed is not None else datetime.min.replace(tzinfo=timezone.utc)


def nightly(dt: datetime | None = None) -> bool:
    """True during the nightly consolidation window."""
    d = dt or now()
    h = d.hour
    if NIGHTLY_START_HOUR <= NIGHTLY_END_HOUR:
        return NIGHTLY_START_HOUR <= h < NIGHTLY_END_HOUR
    return h >= NIGHTLY_START_HOUR or h < NIGHTLY_END_HOUR


def ensure_dirs() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
