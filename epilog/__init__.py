"""Epilog: governed, episode-native memory engine for Python."""
from __future__ import annotations

from .episode import Episode, RawEvent, Block, parse_anchors
from .episode_format import render_body, require_episode, check_episode
from .minimal.hybrid import hybrid_recall
from .minimal.recall import read_time_decay, recall
from .scoring import ScoringConfig, classify_decay_tier, detect_domain
from .session_buffer import (
    BufferedTurn,
    EpisodeDraft,
    FlushResult,
    SessionBuffer,
    SessionBufferConfig,
    estimate_tokens,
)
from .stance import Stance
from .store import Store
from .workspace import init_workspace

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "Block",
    "BufferedTurn",
    "Episode",
    "EpisodeDraft",
    "FlushResult",
    "RawEvent",
    "ScoringConfig",
    "SessionBuffer",
    "SessionBufferConfig",
    "Stance",
    "Store",
    "check_episode",
    "classify_decay_tier",
    "detect_domain",
    "estimate_tokens",
    "hybrid_recall",
    "init_workspace",
    "parse_anchors",
    "read_time_decay",
    "recall",
    "render_body",
    "require_episode",
]
