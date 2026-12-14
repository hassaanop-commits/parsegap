"""Score-sensitivity audit for multiple-choice answer extraction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .extractors import (
    EXTRACTORS,
    FALLBACKS,
    committed,
    distinct_letters,
    has_self_correction,
    snap,
)

IDIOMS = [name for name in EXTRACTORS if name != "committed"]
# Idioms that are only fair when the prompt asked for that exact format
# ("Answer: X" on its own line, \boxed{}, or the option text instead of a letter).
FORMAT_SPECIFIC = ("strict", "boxed", "option_text")
GENERAL_IDIOMS = [name for name in IDIOMS if name not in FORMAT_SPECIFIC]
_MISSING = object()


@dataclass
class Item:
    id: str
    response: str
    gold: str
    labels: tuple[str, ...]
    options: Optional[list[str]] = None
    intended: Any = _MISSING  # str | None (uncommitted) | _MISSING (unlabelled)
    preds: dict[str, Optional[str]] = field(default_factory=dict)

    @property
    def has_intended(self) -> bool:
        return self.intended is not _MISSING


def _labels_for(rec: dict, default: Sequence[str]) -> tuple[str, ...]:
    if rec.get("labels"):
        return tuple(str(x).upper() for x in rec["labels"])
    if rec.get("options"):
        return tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(rec["options"])])
    return tuple(default)


def load_items(path: str | Path, default_labels: Sequence[str] = "ABCD") -> list[Item]:
    items: list[Item] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for key in ("response", "gold"):
                if key not in rec:
                    raise ValueError(f"{path}:{lineno}: missing required field '{key}'")
            intended = rec["intended"] if "intended" in rec else _MISSING
            if isinstance(intended, str):
                intended = intended.strip().upper() or None
            items.append(
                Item(
                    id=str(rec.get("id", lineno)),
                    response=str(rec["response"]),
                    gold=str(rec["gold"]).strip().upper(),
                    labels=_labels_for(rec, default_labels),
                    options=rec.get("options"),
                    intended=intended,
                )
            )
    return items


def run_extractors(items: Iterable[Item]) -> None:
    for it in items:
        for name, fn in EXTRACTORS.items():
            it.preds[name] = fn(it.response, it.labels, it.options)


def _credit(it: Item, pred: Optional[str], fallback: str) -> float:
    if pred is not None:
        return 1.0 if pred == it.gold else 0.0
    if fallback == "abstain":
        return 0.0
    if fallback == "random":
        return 1.0 / len(it.labels)
    if fallback == "snap":
        return 1.0 if snap(it.response, it.labels, it.options) == it.gold else 0.0
    raise ValueError(f"unknown fallback: {fallback}")


def wilson_halfwidth(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of the Wilson score interval, for scale comparison."""
    if n == 0:
        return float("nan")
    denom = 1 + z * z / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom


def score_table(items: Sequence[Item], fallbacks: Sequence[str] = FALLBACKS) -> dict:
    n = len(items)
    table: dict[str, dict[str, float]] = {}
    for name in EXTRACTORS:
        table[name] = {
            fb: sum(_credit(it, it.preds[name], fb) for it in items) / n for fb in fallbacks
        }
    return table


def _flags(it: Item) -> list[str]:
    flags = []
    answers = {p for name, p in it.preds.items() if name in IDIOMS and p is not None}
    if len(answers) > 1:
        flags.append("extractors_disagree")
    letters = distinct_letters(it.response, it.labels)
    if len(letters) > 1:
        flags.append("multiple_letters")
    if has_self_correction(it.response) and len(letters) > 1:
        flags.append("self_correction")
    if it.preds["committed"] is None:
        flags.append("uncommitted")
    return flags


def audit(
    items: list[Item], fallbacks: Sequence[str] = FALLBACKS, band: str = "general"
) -> dict:
    """Score ``items`` under every extractor and fallback.

    ``band`` selects which idioms define the reported score band: ``general``
    (letter parsers that work on any response) or ``all`` (also ``strict``,
    ``boxed`` and ``option_text``, which are only fair when the prompt demanded
    that format).
    """
    if band not in ("general", "all"):
        raise ValueError("band must be 'general' or 'all'")
    if not items:
        raise ValueError("no items to audit")
    run_extractors(items)
    n = len(items)
    table = score_table(items, fallbacks)
    coverage = {
        name: sum(it.preds[name] is not None for it in items) / n for name in EXTRACTORS
    }
    band_idioms = GENERAL_IDIOMS if band == "general" else IDIOMS
    cells = [(f"{e}+{fb}", table[e][fb]) for e in band_idioms for fb in fallbacks]
    # option_text without options always abstains; drop it from the band then.
    if band == "all" and not any(it.options for it in items):
        cells = [c for c in cells if not c[0].startswith("option_text+")]
    lo = min(cells, key=lambda c: c[1])
    hi = max(cells, key=lambda c: c[1])
    rec = table["committed"]["abstain"]

    review = []
    flag_counts: dict[str, int] = {}
    for it in items:
        fl = _flags(it)
        for f in fl:
            flag_counts[f] = flag_counts.get(f, 0) + 1
        if fl:
            review.append(
                {
                    "id": it.id,
                    "gold": it.gold,
                    "committed": it.preds["committed"],
                    "flags": fl,
                    "preds": {k: it.preds[k] for k in IDIOMS},
                }
            )

    report: dict[str, Any] = {
        "n": n,
        "fallbacks": list(fallbacks),
        "scores": table,
        "coverage": coverage,
        "band": {
            "idioms": band,
            "min": {"cell": lo[0], "score": lo[1]},
            "max": {"cell": hi[0], "score": hi[1]},
            "spread_pp": 100 * (hi[1] - lo[1]),
        },
        "committed": {
            "score": rec,
            "coverage": coverage["committed"],
            "wilson95_halfwidth_pp": 100 * wilson_halfwidth(rec, n),
        },
        "flags": flag_counts,
        "review": review,
    }

    labelled = [it for it in items if it.has_intended]
    if labelled:
        fid = {}
        for name in EXTRACTORS:
            agree = manufactured = misread = missed = 0
            for it in labelled:
                p = it.preds[name]
                if p == it.intended:
                    agree += 1
                elif it.intended is None:
                    manufactured += 1
                elif p is None:
                    missed += 1
                else:
                    misread += 1
            fid[name] = {
                "agreement": agree / len(labelled),
                "misread": misread,
                "missed": missed,
                "manufactured": manufactured,
            }
        true_score = sum(it.intended == it.gold for it in labelled) / len(labelled)
        report["fidelity"] = {"n": len(labelled), "intended_score": true_score, "by_extractor": fid}
    return report


def compare(
    a: list[Item], b: list[Item], fallbacks: Sequence[str] = FALLBACKS, band: str = "general"
) -> dict:
    """Does the A-vs-B ranking survive a change of extractor?

    Every extractor+fallback cell is reported; ``band`` selects which idioms
    count towards the ranking-flip verdict (see :func:`audit`).
    """
    if band not in ("general", "all"):
        raise ValueError("band must be 'general' or 'all'")
    ids_a = {it.id for it in a}
    ids_b = {it.id for it in b}
    shared = ids_a & ids_b
    if not shared:
        raise ValueError("the two files share no item ids")
    a = [it for it in a if it.id in shared]
    b = [it for it in b if it.id in shared]
    run_extractors(a)
    run_extractors(b)
    ta, tb = score_table(a, fallbacks), score_table(b, fallbacks)
    has_opts = any(it.options for it in a + b)
    diffs = {}
    for e in EXTRACTORS:
        if e == "option_text" and not has_opts:
            continue
        for fb in fallbacks:
            diffs[f"{e}+{fb}"] = ta[e][fb] - tb[e][fb]
    ref = diffs["committed+abstain"]
    band_idioms = GENERAL_IDIOMS if band == "general" else IDIOMS
    idiom_cells = {k: v for k, v in diffs.items() if k.split("+")[0] in band_idioms}
    a_wins = sorted(k for k, v in idiom_cells.items() if v > 0)
    b_wins = sorted(k for k, v in idiom_cells.items() if v < 0)
    ties = sorted(k for k, v in idiom_cells.items() if v == 0)
    return {
        "n_shared": len(shared),
        "diff_pp": {k: 100 * v for k, v in diffs.items()},
        "committed_diff_pp": 100 * ref,
        "a_ahead": a_wins,
        "b_ahead": b_wins,
        "tied": ties,
        "band": band,
        "ranking_flips": bool(a_wins and b_wins),
    }
