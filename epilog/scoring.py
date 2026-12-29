"""Unified, deterministic read-time scoring pipeline for Epilog recall.

Separates ranking, bounded/tiered decay, governance weights, domain-mismatch
penalties, base-score normalization, cutoff filtering, and explainable
``score_breakdown`` construction from storage and candidate retrieval.

Pure read-time computation only: never mutates the append-only SQLite ledger
and never invokes an LLM or external service.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .situations import normalise_situation_class

DECAY_HALF_LIFE_DAYS = 45.0
DECAY_FLOOR = 0.35
EPHEMERAL_HALF_LIFE_DAYS = 14.0

PROTECTED_KINDS: frozenset[str] = frozenset({"soul", "decision", "owner_profile", "policy"})
EPHEMERAL_KINDS: frozenset[str] = frozenset({"ephemeral", "chitchat", "smalltalk", "ambient", "transient"})
EPHEMERAL_TAGS: frozenset[str] = frozenset({
    "ephemeral", "chitchat", "smalltalk", "transient", "casual", "gossip", "閒聊", "吹水",
})

_TECH_ASCII_TERMS: frozenset[str] = frozenset({
    "api", "architecture", "auth", "backend", "benchmark", "bug", "cache", "cli", "code",
    "coding", "comfyui", "config", "container", "database", "db", "debug", "deploy",
    "devops", "docker", "endpoint", "engineering", "error", "exception", "frontend",
    "fts", "fts5", "git", "gpu", "http", "infra", "json", "latency", "launchd",
    "linux", "lock", "lora", "mcp", "migration", "pipeline", "pytest", "python", "query",
    "refactor", "repo", "runtime", "schema", "script", "server", "socket", "sql", "sqlite",
    "ssh", "systemd", "tech", "technical", "test", "tests", "token", "traceback", "vram",
    "webhook", "work", "workflow",
})
_TECH_CJK_TERMS: tuple[str, ...] = (
    "程式碼", "架構", "資料庫", "數據庫", "測試", "部署", "報錯", "重構",
    "效能", "腳本", "技術", "開發", "除錯", "檢索", "緩存", "快取",
    "延遲", "索引", "管道", "端口", "服務器", "伺服器",
)

_CASUAL_ASCII_TERMS: frozenset[str] = frozenset({
    "breakfast", "casual", "chitchat", "dinner", "gossip", "lunch",
    "movie", "smalltalk", "snack", "weekend", "weather",
})
_CASUAL_CJK_TERMS: tuple[str, ...] = (
    "閒聊", "吹水", "食飯", "吃飯", "午餐", "晚餐", "早餐", "奶茶",
    "天氣", "睇戲", "看電影", "放假", "八卦", "無聊", "廢話", "逛街",
)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class ScoringConfig:
    """Tunable weights and thresholds for the unified read-time scoring pipeline."""

    decay_half_life_days: float = DECAY_HALF_LIFE_DAYS
    decay_floor: float = DECAY_FLOOR
    ephemeral_half_life_days: float = EPHEMERAL_HALF_LIFE_DAYS
    provisional_multiplier: float = 0.85
    needs_revision_multiplier: float = 0.50
    domain_mismatch_multiplier: float = 0.25
    cutoff: float = 0.08
    lexical_norm_cap: float = 1.10
    lexical_weight: float = 1.0
    fts_weight: float = 1.15
    semantic_weight: float = 1.25
    link_weight: float = 0.60
    rrf_k: int = 60
    salience_enabled: bool = True
    salience_min: float = 0.75
    salience_max: float = 1.35


def _parse_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return {}
    return {}


def _split_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        parts = [str(item).strip() for item in raw]
    else:
        parts = [part.strip() for part in str(raw).split(",")]
    return [part for part in parts if part]


def _event_ts(row: Mapping[str, Any]) -> str:
    return str(row.get("ended_at") or row.get("started_at") or row.get("ts") or "").strip()


def _parse_ts_seconds(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def is_protected_row(row: Mapping[str, Any]) -> bool:
    """Return True if an Episode is exempt from read-time decay."""
    if row.get("protected"):
        return True
    if str(row.get("kind") or "").strip().lower() in PROTECTED_KINDS:
        return True
    tags = {t.lower() for t in _split_tags(row.get("tags"))}
    if "protected" in tags:
        return True
    meta = _parse_metadata(row.get("metadata"))
    if str(meta.get("lifetime") or "").strip().lower() == "protected":
        return True
    return False


def classify_decay_tier(row: Mapping[str, Any]) -> str:
    """Classify an Episode into ``protected``, ``durable``, or ``ephemeral``."""
    if is_protected_row(row):
        return "protected"
    kind = str(row.get("kind") or "").strip().lower()
    if kind in EPHEMERAL_KINDS:
        return "ephemeral"
    tags = {t.lower() for t in _split_tags(row.get("tags"))}
    if tags & EPHEMERAL_TAGS:
        return "ephemeral"
    meta = _parse_metadata(row.get("metadata"))
    lifetime = str(meta.get("lifetime") or "").strip().lower()
    if lifetime == "ephemeral":
        return "ephemeral"
    return "durable"


def read_time_decay(
    row: Mapping[str, Any],
    *,
    now: datetime | float | int | str | None = None,
    half_life_days: float = DECAY_HALF_LIFE_DAYS,
    floor: float = DECAY_FLOOR,
    ephemeral_half_life_days: float = EPHEMERAL_HALF_LIFE_DAYS,
) -> float:
    """Compute read-time exponential decay weight by tier (never mutates DB).

    - ``protected``: locked to ``1.0``
    - ``durable``: bounded in ``[floor, 1.0]`` with ``half_life_days``
    - ``ephemeral``: unbounded toward ``0.0`` with ``ephemeral_half_life_days``
    """
    try:
        hl = float(half_life_days)
    except (TypeError, ValueError):
        return 1.0
    if hl <= 0.0:
        return 1.0
    tier = classify_decay_tier(row)
    if tier == "protected":
        return 1.0
    raw_ts = _event_ts(row) or row.get("created_at")
    created_ts = _parse_ts_seconds(raw_ts)
    if created_ts is None:
        return 1.0
    now_ts = _parse_ts_seconds(now) if now is not None else time.time()
    if now_ts is None:
        now_ts = time.time()
    age_days = max(0.0, (now_ts - created_ts) / 86400.0)
    if tier == "ephemeral":
        try:
            eph_hl = float(ephemeral_half_life_days)
        except (TypeError, ValueError):
            eph_hl = EPHEMERAL_HALF_LIFE_DAYS
        if eph_hl <= 0.0:
            return 1.0
        return 0.5 ** (age_days / eph_hl)
    try:
        f = max(0.0, min(1.0, float(floor)))
    except (TypeError, ValueError):
        f = DECAY_FLOOR
    return f + (1.0 - f) * (0.5 ** (age_days / hl))


def detect_domain(
    text: str,
    *,
    tags: Iterable[str] | str = "",
    situation_class: str = "",
    metadata: Mapping[str, Any] | str | None = None,
) -> str:
    """Deterministically classify query or episode domain: ``tech``, ``casual``, or ``neutral``."""
    meta = _parse_metadata(metadata)
    explicit = str(meta.get("domain") or "").strip().lower()
    if explicit in ("tech", "casual"):
        return explicit

    tag_list = _split_tags(tags)
    tag_low = {t.lower() for t in tag_list}
    joined = " ".join([str(text or ""), " ".join(tag_list)]).lower()
    ascii_tokens = set(_ASCII_TOKEN_RE.findall(joined))

    tech_hits = len(ascii_tokens & _TECH_ASCII_TERMS)
    casual_hits = len(ascii_tokens & _CASUAL_ASCII_TERMS)

    tech_hits += sum(1 for term in _TECH_CJK_TERMS if term in joined)
    casual_hits += sum(1 for term in _CASUAL_CJK_TERMS if term in joined)

    if tag_low & {"tech", "work", "engineering", "coding", "devops", "infra", "技術", "工作"}:
        tech_hits += 2
    if tag_low & EPHEMERAL_TAGS:
        casual_hits += 2

    raw_sit = str(situation_class or "").strip()
    norm_sit = normalise_situation_class(raw_sit) if raw_sit else ""
    if norm_sit == "工作":
        tech_hits += 2
    elif raw_sit in ("閒聊", "收線") or norm_sit == "收線":
        casual_hits += 2

    if tech_hits > casual_hits and tech_hits >= 2:
        return "tech"
    if casual_hits > tech_hits and casual_hits >= 2:
        return "casual"
    return "neutral"


def episode_domain(row: Mapping[str, Any]) -> str:
    """Infer deterministic domain for an Episode row."""
    text = " ".join(
        str(row.get(k) or "")
        for k in ("title", "narrative_summary", "body", "anchors")
    )
    return detect_domain(
        text,
        tags=str(row.get("tags") or ""),
        situation_class=str(row.get("situation_class") or ""),
        metadata=row.get("metadata"),
    )


def domain_multiplier(
    query_domain: str,
    ep_domain: str,
    *,
    mismatch_multiplier: float = 0.25,
    protected: bool = False,
) -> float:
    """Apply mismatch penalty when query and non-protected episode domains conflict."""
    if protected:
        return 1.0
    if query_domain == "neutral" or ep_domain == "neutral" or query_domain == ep_domain:
        return 1.0
    return max(0.0, min(1.0, float(mismatch_multiplier)))


def governance_multiplier(review_decision: str, *, config: ScoringConfig | None = None) -> float:
    cfg = config or ScoringConfig()
    review = str(review_decision or "").strip().lower()
    if review == "needs_revision":
        return float(cfg.needs_revision_multiplier)
    if review == "provisional":
        return float(cfg.provisional_multiplier)
    return 1.0


def normalize_lexical_score(raw_score: float, *, config: ScoringConfig | None = None) -> float:
    cfg = config or ScoringConfig()
    cap = max(1e-9, float(cfg.lexical_norm_cap))
    return min(1.0, max(0.0, float(raw_score) / cap))


def normalize_rrf_score(raw_rrf: float, max_rrf: float) -> float:
    if max_rrf <= 0.0:
        return 0.0
    return min(1.0, max(0.0, float(raw_rrf) / float(max_rrf)))


def salience_multiplier(
    row: Mapping[str, Any],
    *,
    config: ScoringConfig | None = None,
) -> tuple[float, float]:
    """Return ``(raw_salience, bounded_multiplier)`` orthogonal to decay tiers."""
    cfg = config or ScoringConfig()
    raw = row.get("salience")
    if raw is None:
        meta = _parse_metadata(row.get("metadata"))
        raw = meta.get("salience", 1.0)
    if isinstance(raw, bool):
        sal = 1.0
    else:
        try:
            sal = float(raw)
        except (TypeError, ValueError):
            sal = 1.0
        if not math.isfinite(sal) or sal <= 0.0:
            sal = 1.0
    if not cfg.salience_enabled:
        return sal, 1.0
    lo = float(cfg.salience_min)
    hi = float(cfg.salience_max)
    if lo > hi:
        lo, hi = hi, lo
    mult = max(lo, min(hi, sal))
    return sal, mult


def score_candidate(
    row: Mapping[str, Any],
    *,
    mode: str,
    base_raw: float,
    base_norm: float,
    query_domain: str,
    lanes: Mapping[str, float] | None = None,
    now: datetime | float | int | str | None = None,
    config: ScoringConfig | None = None,
    cutoff_override: float | None = None,
) -> dict[str, Any]:
    """Compute final multiplicative score and explainable ``score_breakdown``.

    Relevance/governance/decay/domain are checked against ``cutoff`` *before*
    applying bounded ``salience`` so high salience cannot push irrelevant or
    heavily decayed entries across the recall gate.
    """
    cfg = config or ScoringConfig()
    tier = classify_decay_tier(row)
    decay_mult = read_time_decay(
        row,
        now=now,
        half_life_days=cfg.decay_half_life_days,
        floor=cfg.decay_floor,
        ephemeral_half_life_days=cfg.ephemeral_half_life_days,
    )
    review = str(row.get("review_decision") or "").strip()
    gov_mult = governance_multiplier(review, config=cfg)
    ep_dom = episode_domain(row)
    dom_mult = domain_multiplier(
        query_domain,
        ep_dom,
        mismatch_multiplier=cfg.domain_mismatch_multiplier,
        protected=(tier == "protected"),
    )
    effective_cutoff = float(cfg.cutoff if cutoff_override is None else cutoff_override)
    pre_salience_score = max(0.0, min(1.0, float(base_norm) * gov_mult * decay_mult * dom_mult))
    sal_val, sal_mult = salience_multiplier(row, config=cfg)
    passed_gate = pre_salience_score >= effective_cutoff
    final_unclamped = pre_salience_score * sal_mult
    final_score = max(0.0, min(1.0, final_unclamped))
    return {
        "mode": mode,
        "base_raw": round(float(base_raw), 6),
        "base_norm": round(float(base_norm), 6),
        "lanes": {str(k): round(float(v), 6) for k, v in (lanes or {}).items()},
        "decay_tier": tier,
        "decay_multiplier": round(float(decay_mult), 6),
        "governance_status": review or "unreviewed",
        "governance_multiplier": round(float(gov_mult), 6),
        "query_domain": query_domain,
        "episode_domain": ep_dom,
        "domain_multiplier": round(float(dom_mult), 6),
        "salience": round(float(sal_val), 6),
        "salience_multiplier": round(float(sal_mult), 6),
        "pre_salience_score": round(float(pre_salience_score), 6),
        "passed_gate": bool(passed_gate),
        "final_score": round(final_score, 6),
        "cutoff": round(effective_cutoff, 6),
    }
