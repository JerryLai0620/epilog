"""Minimal closed-grammar query de-framing and CJK boundary segmentation.

Strictly uses a tiny, closed set of grammatical particles, prepositions, and
recall-question wrappers. Never encodes domain synonyms or open-ended slang tables.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Pure grammatical particles (possessive, aspect, modal, negation, dative)
# that never form multi-character content nouns in written or spoken Chinese.
CJK_PARTICLES: frozenset[str] = frozenset(
    "嘅咗喺佢哋冇嗰啲唔啦喇囉喎呀啊吧嘛嗎呢咩乜俾畀"
)

# Closed conversational backchannels/fillers that carry no retrievable topic alone.
CJK_FILLERS: frozenset[str] = frozenset(
    "嗯哦喔噢呃唉哎呵哈嘿嗨係好呀啊啦喇囉喎吧嘛嗎呢咩乜"
)

# Closed two-character grammatical prepositions and temporal deictics used
# as phrase boundaries so adjacent nouns do not fuse into fake boundary bigrams
# (e.g. preventing "關於自己" from emitting the spurious rare bigram "於自").
CJK_GRAMMAR_BOUNDARIES: tuple[str, ...] = (
    "關於",
    "有關",
    "對於",
    "之前",
    "之後",
    "上次",
    "嗰陣",
    "嗰時",
    "上個月",
    "上星期",
)

CJK_PREPOSITION_STOP: frozenset[str] = frozenset({"關於", "有關", "對於"})
CJK_FRAMING_STOP: frozenset[str] = frozenset(
    {"之前", "之後", "上次", "嗰陣", "嗰時", "上個月", "上星期", "記得", "記住"}
)

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_PARTICLE_SPLIT_RE = re.compile(f"[{''.join(CJK_PARTICLES)}]+")
_BOUNDARY_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(w) for w in CJK_GRAMMAR_BOUNDARIES) + ")"
)

# Closed grammatical recall-question wrappers at clause edges.
_LEADING_RECALL_RE = re.compile(
    r"^(?:請問)?(?:你|我)?(?:仲|還)?(?:記唔記得|記不記得|有冇印象|有無印象)\s*"
)
_LEADING_DEICTIC_RE = re.compile(
    r"^(?:我|你)(?:之前|上次|嗰陣|嗰時)\s*"
)
_TRAILING_RECALL_RE = re.compile(
    r"(?:[,，。；;\s]+|(?:俾|畀)(?:你|我)[,，\s]*)"
    r"(?:你|我)?(?:仲|還)?(?:記唔記得|記得嗎|記得冇|記得無|記不記得|有冇印象|有無印象|有印象嗎)"
    r"[呀啊啦喇囉喎嗎呢？?!！\s]*$"
)
_TRAILING_DATIVE_RE = re.compile(r"(?:俾|畀)(?:你|我)[呀啊啦喇囉喎？?!！\s]*$")


@dataclass(frozen=True)
class NormalizedQuery:
    """De-framed query preserving both raw text and stripped core phrase."""

    raw: str
    core: str
    has_deframed_core: bool


def normalize_query(text: str) -> NormalizedQuery:
    """Strip closed recall-question framing while preserving core content."""
    raw = " ".join(str(text or "").split()).strip()
    if not raw:
        return NormalizedQuery(raw="", core="", has_deframed_core=False)

    candidate = raw
    candidate = _TRAILING_RECALL_RE.sub("", candidate).strip(" ,，。；;？?!！")
    candidate = _LEADING_RECALL_RE.sub("", candidate).strip(" ,，。；;")
    candidate = _LEADING_DEICTIC_RE.sub("", candidate).strip(" ,，。；;")
    candidate = _TRAILING_DATIVE_RE.sub("", candidate).strip(" ,，。；;？?!！")
    candidate = " ".join(candidate.split()).strip()

    # Keep stripped core only when non-trivial content remains.
    non_punct = re.sub(r"[\W_]+", "", candidate)
    if len(non_punct) < 2 or candidate == raw:
        return NormalizedQuery(raw=raw, core=raw, has_deframed_core=False)
    return NormalizedQuery(raw=raw, core=candidate, has_deframed_core=True)


def is_trivial_query(text: str) -> bool:
    """Return True when a query is empty or only closed fillers/particles without content."""
    norm = normalize_query(text)
    core = norm.core.lower()
    if not core:
        return True
    if re.search(r"[a-z0-9_]{2,}", core):
        return False
    # Strip closed particles, fillers, and non-CJK punctuation.
    cjk_chars = [
        ch
        for run in _CJK_RUN_RE.findall(core)
        for ch in run
        if ch not in CJK_PARTICLES and ch not in CJK_FILLERS
    ]
    return len(cjk_chars) < 2


def cjk_segments(text: str, *, keep_boundaries: bool = True) -> list[str]:
    """Split CJK runs along closed grammatical particles and prepositions."""
    segments: list[str] = []
    for raw_run in _CJK_RUN_RE.findall(str(text or "")):
        for part in _PARTICLE_SPLIT_RE.split(raw_run):
            if not part:
                continue
            for piece in _BOUNDARY_SPLIT_RE.split(part):
                if not piece:
                    continue
                if piece in CJK_GRAMMAR_BOUNDARIES:
                    if (
                        keep_boundaries
                        and piece not in CJK_PREPOSITION_STOP
                        and not (piece in CJK_FRAMING_STOP and len(piece) >= 3)
                    ):
                        segments.append(piece)
                    continue
                # Strip leading clitic pronoun ("我"/"你") on >=3-char runs
                # (e.g. "我之前" -> "之前", "你記得" -> "記得") without touching
                # 2-char lexical compounds such as "自我".
                if len(piece) >= 3 and piece[0] in ("我", "你") and piece[1] != "們":
                    piece = piece[1:]
                if piece:
                    segments.append(piece)
    return segments
