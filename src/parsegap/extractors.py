"""Answer extractors for multiple-choice LLM evaluations.

Each extractor reimplements one parsing idiom that appears in released
evaluation code. They are intentionally faithful to those idioms, including
their failure modes: the point of ``parsegap`` is to measure how much a score
depends on which idiom a harness happens to use.

Every extractor has the signature ``(response, labels, options) -> str | None``
where ``labels`` is the ordered tuple of valid option letters and ``options`` is
an optional list of option texts aligned with ``labels``.
"""

from __future__ import annotations

import difflib
import re
from typing import Callable, Optional, Sequence

Extractor = Callable[[str, Sequence[str], Optional[Sequence[str]]], Optional[str]]

# Phrases that introduce a committed answer. Ordered roughly by how explicit
# they are; all are matched case-insensitively.
_MARKER = (
    r"(?:final\s+answer|correct\s+answer|best\s+answer|answer|"
    r"i(?:'|’)?ll\s+go\s+with|i\s+will\s+go\s+with|going\s+with|i\s+choose|i\s+pick|"
    r"my\s+choice\s+is|the\s+choice\s+is)"
)
_MARKER_TAIL = r"(?:\s*(?:is|would\s+be|should\s+be|=)\s*|\s*:\s*|\s+)"
_SELF_CORRECTION = re.compile(
    r"\b(?:wait|actually|on\s+second\s+thought|correction|re-?check(?:ing)?|"
    r"let\s+me\s+reconsider|i\s+was\s+wrong|scratch\s+that)\b",
    re.IGNORECASE,
)


def _cls(labels: Sequence[str]) -> str:
    return "".join(re.escape(x) for x in labels)


def _letter_after_marker(labels: Sequence[str]) -> re.Pattern[str]:
    """Marker phrase followed by an option letter.

    The letter may be wrapped in ``(``, ``[``, ``*`` or ``**``. A lowercase
    letter is accepted only when it is clearly a label ("answer: b." or
    "answer is (c)"), so prose such as "the answer is a bit subtle" does not
    yield ``A``.
    """
    up = _cls([x.upper() for x in labels])
    low = _cls([x.lower() for x in labels])
    return re.compile(
        rf"(?i:{_MARKER}{_MARKER_TAIL}(?:option\s+)?)[\(\[\*]*\s*"
        rf"(?:([{up}])(?![A-Za-z0-9])|([{low}])(?=\s*[\)\]\.:,*]|\s*$))",
        re.MULTILINE,
    )


def _standalone(labels: Sequence[str]) -> re.Pattern[str]:
    """Any standalone uppercase option letter, optionally parenthesised."""
    up = _cls([x.upper() for x in labels])
    return re.compile(rf"(?<![A-Za-z0-9])\(?([{up}])\)?(?![A-Za-z0-9'’])")


def _pick(m: re.Match[str]) -> str:
    return next(g for g in m.groups() if g).upper()


# --------------------------------------------------------------------------
# Idiom extractors
# --------------------------------------------------------------------------


def strict(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """First line that is exactly ``Answer: X`` (strict-format harnesses)."""
    pat = re.compile(rf"^\s*Answer:\s*([{_cls(labels)}])\s*$", re.MULTILINE)
    m = pat.search(response)
    return m.group(1) if m else None


def answer_is_first(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """First "answer is X" / "answer: X" phrase anywhere in the response."""
    m = _letter_after_marker(labels).search(response)
    return _pick(m) if m else None


def answer_is_last(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """Last "answer is X" / "answer: X" phrase anywhere in the response."""
    ms = list(_letter_after_marker(labels).finditer(response))
    return _pick(ms[-1]) if ms else None


def first_letter(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """First standalone option letter in the whole response."""
    m = _standalone(labels).search(response)
    return m.group(1) if m else None


def last_letter(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """Last standalone option letter in the whole response."""
    ms = list(_standalone(labels).finditer(response))
    return ms[-1].group(1) if ms else None


def after_last_marker(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """First standalone letter after the last ``Answer`` marker.

    Mirrors harnesses that restrict parsing to the text following the final
    ``Answer:`` so that letters mentioned during reasoning are ignored.
    """
    marks = list(re.finditer(r"answer\s*(?:is|:)", response, re.IGNORECASE))
    if not marks:
        return None
    tail = response[marks[-1].end():]
    m = _standalone(labels).search(tail)
    return m.group(1) if m else None


def boxed(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    r"""Last ``\boxed{X}`` (also ``\boxed{\text{X}}`` and ``\boxed{(X)}``)."""
    pat = re.compile(
        rf"\\boxed\{{\s*(?:\\text(?:bf)?\{{)?\s*\(?([{_cls(labels)}])\)?\s*\}}?\s*\}}"
    )
    ms = list(pat.finditer(response))
    return ms[-1].group(1) if ms else None


def option_text(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """The option whose full text appears last in the response.

    Requires ``options``. Matching is case-insensitive on whitespace-normalised
    text; when one option text contains another, the longer one wins.
    """
    if not options:
        return None
    norm = re.sub(r"\s+", " ", response).lower()
    best: tuple[int, int, str] | None = None
    for lab, text in zip(labels, options):
        t = re.sub(r"\s+", " ", str(text)).strip().lower()
        if not t:
            continue
        # Short options ("8", "32") must stand alone, not sit inside "1832".
        hits = list(re.finditer(rf"(?<![\w.]){re.escape(t)}(?![\w])", norm))
        pos = hits[-1].start() if hits else -1
        if pos >= 0:
            key = (pos + len(t), len(t), lab)
            if best is None or key[:2] > best[:2]:
                best = key
    return best[2] if best else None


# --------------------------------------------------------------------------
# Recommended extractor
# --------------------------------------------------------------------------


def _article_free_letters(response: str, labels: Sequence[str]) -> list[str]:
    """Standalone letters, skipping English articles/pronouns used as words.

    ``A`` followed by a lowercase word ("A careful reading") and ``I``
    followed by a word ("I think") are prose, not option labels.
    """
    out = []
    for m in _standalone(labels).finditer(response):
        letter = m.group(1)
        raw = m.group(0)
        if letter in ("A", "I") and not raw.startswith("("):
            nxt = response[m.end(): m.end() + 2]
            if re.match(r"\s[a-z]", nxt) or re.match(r"\s(?:'|’)", nxt):
                continue
        out.append(letter)
    return out


def committed(response: str, labels: Sequence[str], options=None) -> Optional[str]:
    """Best estimate of the answer the model committed to, or ``None``.

    Precedence: last ``\\boxed{}``; last explicit commitment phrase ("answer
    is", "final answer:", "I'll go with"); a bare final line consisting of an
    option letter; the option text named in the final sentence; a single
    distinct option letter in the whole response. Anything else is treated as
    uncommitted and returned as ``None`` so it can be routed to review instead
    of being guessed.
    """
    for fn in (boxed, answer_is_last):
        got = fn(response, labels, options)
        if got:
            return got
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if lines:
        c = _cls(labels)
        m = re.fullmatch(rf"[\*\(\[]*\s*([{c}])\s*[\)\]\.\*:]*", lines[-1]) or re.fullmatch(
            rf"[\*\(\[]*([{c}])[\)\]\.:]\**\s+\S.*", lines[-1]
        )
        if m:
            return m.group(1)
        # A leading "X) option text" line, confirmed by the option text itself.
        m = re.fullmatch(rf"[\(\[]?([{c}])[\)\]\.:]\s+(.+?)\.?", lines[0])
        if m and options and m.group(1) in labels:
            want = str(options[list(labels).index(m.group(1))]).strip().lower()
            if m.group(2).strip().lower() == want:
                return m.group(1)
    if options:
        sentences = re.split(r"(?<=[.!?])\s+", response.strip())
        last = sentences[-1] if sentences else ""
        named = {lab for lab, opt in zip(labels, options) if option_text(last, [lab], [opt])}
        if len(named) == 1:
            return named.pop()
    letters = set(_article_free_letters(response, labels))
    if len(letters) == 1:
        return letters.pop()
    return None


# --------------------------------------------------------------------------
# Fallbacks applied when an extractor returns None
# --------------------------------------------------------------------------


def snap(response: str, labels: Sequence[str], options=None) -> str:
    """No-threshold nearest match (``difflib`` with cutoff 0).

    Compares the response with each ``"X. option text"`` candidate (or the bare
    labels when no option texts exist) and always returns *some* label.
    """
    cands = [f"{lab}. {opt}" for lab, opt in zip(labels, options)] if options else list(labels)
    best = difflib.get_close_matches(response.strip(), cands, n=1, cutoff=0.0)
    if not best:
        return labels[0]
    return labels[cands.index(best[0])]


def has_self_correction(response: str) -> bool:
    return bool(_SELF_CORRECTION.search(response))


def distinct_letters(response: str, labels: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for x in _article_free_letters(response, labels):
        if x not in seen:
            seen.append(x)
    return seen


EXTRACTORS: dict[str, Extractor] = {
    "strict": strict,
    "answer_is_first": answer_is_first,
    "answer_is_last": answer_is_last,
    "first_letter": first_letter,
    "last_letter": last_letter,
    "after_last_marker": after_last_marker,
    "boxed": boxed,
    "option_text": option_text,
    "committed": committed,
}

FALLBACKS = ("abstain", "random", "snap")
