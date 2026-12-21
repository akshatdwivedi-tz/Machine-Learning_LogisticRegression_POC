"""Masking of personal data in free-text ticket fields.

For one text the order is: emails, URLs, phone numbers, long digit strings,
then names from a supplied list. HTML is stripped first with `strip_html`.

Limit that matters: a name that is NOT in the supplied list is not detected.
`residual_counts` reports what still looks like personal data afterwards.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

MIN_PHONE_DIGITS = 9

_BREAKS = re.compile(r"(?i)<\s*(?:br|/p|/div|/li|/tr)\s*/?>")
_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_SPACES = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"')]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d ().\-]{7,}\d(?!\w)")
_LONG_NUMBER = re.compile(r"\d{5,}")
_NAME_LIKE = re.compile(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b")


@dataclass(frozen=True)
class MaskResult:
    """Masked text and how many items of each kind were replaced."""

    text: str
    counts: Counter[str]


def strip_html(text: str | None) -> str:
    """Turn an HTML fragment into plain text with sensible line breaks."""
    if not text:
        return ""
    plain = _BREAKS.sub("\n", text)
    plain = _TAG.sub(" ", plain)
    plain = html.unescape(plain).replace("\xa0", " ")
    plain = _SPACES.sub(" ", plain)
    plain = re.sub(r" ?\n ?", "\n", plain)
    return _BLANK_LINES.sub("\n\n", plain).strip()


def _digit_count(value: str) -> int:
    return sum(ch.isdigit() for ch in value)


def _replace(pattern: re.Pattern[str], token: str, key: str, text: str, counts: Counter[str]) -> str:
    def repl(_match: re.Match[str]) -> str:
        counts[key] += 1
        return token

    return pattern.sub(repl, text)


def _mask_phones(text: str, counts: Counter[str]) -> str:
    def repl(match: re.Match[str]) -> str:
        if _digit_count(match.group(0)) >= MIN_PHONE_DIGITS:
            counts["phone"] += 1
            return "[PHONE]"
        return match.group(0)

    return _PHONE.sub(repl, text)


class Masker:
    """Replaces personal data with placeholders such as [EMAIL] and [PERSON_1]."""

    def __init__(self, names: Iterable[str]) -> None:
        cleaned = sorted(
            {name.strip().lower() for name in names if len(name.strip()) >= 3 and "@" not in name},
            key=len,
            reverse=True,
        )
        self.name_count = len(cleaned)
        self._names: re.Pattern[str] | None = None
        if cleaned:
            alternatives = "|".join(re.escape(name) for name in cleaned)
            self._names = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)

    def mask(self, text: str) -> MaskResult:
        """Mask one text. Person numbers restart for every text."""
        counts: Counter[str] = Counter()
        out = _replace(_EMAIL, "[EMAIL]", "email", text, counts)
        out = _replace(_URL, "[URL]", "url", out, counts)
        out = _mask_phones(out, counts)
        out = _replace(_LONG_NUMBER, "[NUMBER]", "number", out, counts)
        if self._names is not None:
            out = self._mask_names(out, counts)
        return MaskResult(out, counts)

    def _mask_names(self, text: str, counts: Counter[str]) -> str:
        assert self._names is not None
        seen: dict[str, int] = {}

        def repl(match: re.Match[str]) -> str:
            counts["name"] += 1
            index = seen.setdefault(match.group(0).lower(), len(seen) + 1)
            return f"[PERSON_{index}]"

        return self._names.sub(repl, text)


def build_name_list(
    raw_names: Iterable[str],
    texts: list[str],
    max_doc_freq: float,
) -> tuple[list[str], int]:
    """Build the names to mask from database values.

    Full names are always kept. Single words taken from multi-word names (and
    single-word names) are dropped when they appear in more than `max_doc_freq`
    of the texts, because common words such as "support" would destroy the
    signal the classifier needs. Returns (names, number of words skipped).
    """
    lowered = [text.lower() for text in texts]
    total = max(len(lowered), 1)
    skipped = 0

    def too_common(word: str) -> bool:
        pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")
        return sum(1 for text in lowered if pattern.search(text)) / total > max_doc_freq

    kept: set[str] = set()
    for raw in raw_names:
        name = raw.strip().lower()
        if len(name) < 3 or "@" in name:
            continue
        words = [word for word in re.split(r"\s+", name) if len(word) >= 3]
        if len(words) > 1:
            kept.add(name)
        for word in words:
            if too_common(word):
                skipped += 1
            else:
                kept.add(word)
    return sorted(kept), skipped


def residual_counts(text: str) -> Counter[str]:
    """Count items in `text` that still look like personal data.

    `name_like` is a rough heuristic (two capitalised words in a row) and
    includes false positives such as product names.
    """
    counts: Counter[str] = Counter()
    counts["email"] = len(_EMAIL.findall(text))
    counts["url"] = len(_URL.findall(text))
    counts["phone"] = sum(1 for m in _PHONE.finditer(text) if _digit_count(m.group(0)) >= MIN_PHONE_DIGITS)
    counts["number"] = len(_LONG_NUMBER.findall(text))
    counts["name_like"] = len(_NAME_LIKE.findall(text))
    return counts
