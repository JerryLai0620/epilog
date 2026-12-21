"""Query-side lexical synonym expansion (never mutates stored Episodes)."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

SYNONYMS: tuple[tuple[str, ...], ...] = (
    ("電話", "手機", "phone"),
    ("看到", "睇到", "看見", "見到", "睇見", "see"),
    ("喜歡", "鍾意", "中意", "like"),
    ("記憶", "回憶", "記得", "記住", "memory"),
    ("錯誤", "出錯", "錯", "bug", "error"),
    ("車", "汽車", "car"),
    ("返工", "上班", "工作", "work"),
    ("收工", "下班", "放工"),
    ("食", "吃", "eat"),
    ("揀", "選擇", "choose"),
    ("試", "嘗試", "try"),
    ("幫", "幫忙", "協助", "help"),
    ("搞掂", "完成", "做完", "done"),
    ("邊個", "誰", "who"),
    ("今日", "今天", "today"),
    ("而家", "現在", "目前", "now"),
    ("聽日", "明天", "明日", "tomorrow"),
    ("尋日", "昨日", "昨天", "yesterday"),
    ("夜晚", "晚上", "night"),
    ("朝早", "早上", "morning"),
)

_LOOKUP = {term.lower(): group for group in SYNONYMS for term in group}
_GROUP_INDEX = {
    term.lower(): idx for idx, group in enumerate(SYNONYMS) for term in group
}
_ASCII_TERM = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class ConceptGroup:
    """One deduplicated query concept preventing synonym fan-out double counting."""

    key: str
    representative: str
    terms: frozenset[str]
    original_terms: frozenset[str]
    has_original_ascii: bool


def expand_concepts(terms: Iterable[str]) -> tuple[ConceptGroup, ...]:
    """Group query terms into deduplicated concept units.

    All synonyms belonging to the same ``SYNONYMS`` group collapse into a single
    concept unit, and ``has_original_ascii`` is True only when the caller's
    unexpanded input contained an ASCII term (len >= 3), never from synthetic
    English aliases added during expansion.
    """
    ordered_keys: list[str] = []
    orig_by_key: dict[str, list[str]] = {}
    all_by_key: dict[str, set[str]] = {}

    for raw in terms:
        clean = str(raw or "").strip().lower()
        if not clean:
            continue
        g_idx = _GROUP_INDEX.get(clean)
        if g_idx is not None:
            ckey = f"syn:{g_idx}"
            expanded = {item.lower() for item in SYNONYMS[g_idx]}
            expanded.add(clean)
        else:
            ckey = f"tok:{clean}"
            expanded = {clean}
        if ckey not in orig_by_key:
            ordered_keys.append(ckey)
            orig_by_key[ckey] = []
            all_by_key[ckey] = set()
        if clean not in orig_by_key[ckey]:
            orig_by_key[ckey].append(clean)
        all_by_key[ckey].update(expanded)

    out: list[ConceptGroup] = []
    for ckey in ordered_keys:
        orig_list = orig_by_key[ckey]
        orig_set = frozenset(orig_list)
        has_ascii = any(len(tok) >= 3 and tok.isascii() for tok in orig_list)
        out.append(
            ConceptGroup(
                key=ckey,
                representative=orig_list[0],
                terms=frozenset(all_by_key[ckey]),
                original_terms=orig_set,
                has_original_ascii=has_ascii,
            )
        )
    return tuple(out)


def contains(haystack: str, term: str) -> bool:
    """Substring match where ASCII aliases respect word boundaries."""
    term = term.lower()
    haystack = haystack.lower()
    if _ASCII_TERM.match(term):
        return re.search(
            rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", haystack
        ) is not None
    return term in haystack


def expand(term: str) -> list[str]:
    """Return the synonym group for ``term``, or ``[term]``."""
    key = term.strip().lower()
    group = _LOOKUP.get(key)
    return list(group) if group else [term.strip()]


def expand_set(terms: Iterable[str]) -> set[str]:
    """Expand tokenised query terms while keeping originals."""
    out: set[str] = set()
    for term in terms:
        term = term.strip()
        if not term:
            continue
        out.add(term)
        out.update(expand(term))
    return out


def expand_terms(text: str) -> list[str]:
    """Expand a free-text query by whole-group substring matches."""
    text = text.strip()
    if not text:
        return []
    low = text.lower()
    stripped = low.strip()
    out: list[str] = [text]
    for group in SYNONYMS:
        if any(
            (stripped == term.lower()) if len(term) == 1 else contains(low, term)
            for term in group
        ):
            out.extend(group)
    seen: set[str] = set()
    deduped: list[str] = []
    for term in out:
        key = term.lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(term)
    return deduped
