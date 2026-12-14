"""Command-line interface: ``parsegap audit | compare | extract``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from typing import Sequence

from . import __version__
from .audit import IDIOMS, audit, compare, load_items, run_extractors
from .extractors import EXTRACTORS, FALLBACKS


def _pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def _fallbacks(s: str) -> list[str]:
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in FALLBACKS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown fallback(s): {', '.join(bad)}")
    return out


def _print_audit(rep: dict, path: str) -> None:
    fbs = rep["fallbacks"]
    print(f"parsegap audit: {path}  (n={rep['n']})")
    print()
    head = f"  {'extractor':<18}{'coverage':>9}" + "".join(f"{fb:>9}" for fb in fbs)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for name in EXTRACTORS:
        row = f"  {name:<18}{_pct(rep['coverage'][name]):>9}"
        row += "".join(f"{_pct(rep['scores'][name][fb]):>9}" for fb in fbs)
        print(row)
    b = rep["band"]
    c = rep["committed"]
    print()
    print(
        f"  score band ({b['idioms']} idioms): {_pct(b['min']['score']).strip()} "
        f"({b['min']['cell']}) .. {_pct(b['max']['score']).strip()} ({b['max']['cell']})"
    )
    print(f"  parser spread: {b['spread_pp']:.1f} pp")
    print(
        f"  committed: {_pct(c['score']).strip()}  "
        f"(sampling 95% CI half-width {c['wilson95_halfwidth_pp']:.1f} pp)"
    )
    if rep["flags"]:
        flags = ", ".join(f"{k}={v}" for k, v in sorted(rep["flags"].items()))
        print(f"  flags: {flags}")
    if "fidelity" in rep:
        f = rep["fidelity"]
        print()
        print(
            f"  fidelity vs intended answers (n={f['n']}, "
            f"intended score {_pct(f['intended_score']).strip()})"
        )
        print(f"  {'extractor':<18}{'agree':>8}{'misread':>9}{'missed':>8}{'manufact.':>11}")
        for name in EXTRACTORS:
            d = f["by_extractor"][name]
            print(
                f"  {name:<18}{_pct(d['agreement']):>8}{d['misread']:>9}"
                f"{d['missed']:>8}{d['manufactured']:>11}"
            )


def _write_review(rep: dict, out: str) -> None:
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "gold", "committed", "flags", *IDIOMS])
        for r in rep["review"]:
            w.writerow(
                [r["id"], r["gold"], r["committed"] or "", ";".join(r["flags"])]
                + [r["preds"][k] or "" for k in IDIOMS]
            )


def cmd_audit(args: argparse.Namespace) -> int:
    items = load_items(args.file, args.labels)
    rep = audit(items, args.fallbacks, args.band)
    if args.review:
        _write_review(rep, args.review)
    if args.json:
        json.dump(rep, sys.stdout, indent=2)
        print()
    else:
        _print_audit(rep, args.file)
        if args.review:
            print(f"\n  review queue: {len(rep['review'])} items -> {args.review}")
    if args.max_spread is not None and rep["band"]["spread_pp"] > args.max_spread:
        print(
            f"FAIL: parser spread {rep['band']['spread_pp']:.1f} pp exceeds "
            f"--max-spread {args.max_spread}",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a = load_items(args.a, args.labels)
    b = load_items(args.b, args.labels)
    rep = compare(a, b, args.fallbacks, args.band)
    if args.json:
        json.dump(rep, sys.stdout, indent=2)
        print()
    else:
        print(f"parsegap compare: A={args.a}  B={args.b}  (shared items={rep['n_shared']})")
        print()
        for k, v in rep["diff_pp"].items():
            print(f"  {k:<28}{v:+7.1f} pp")
        print()
        print(f"  committed A-B: {rep['committed_diff_pp']:+.1f} pp")
        print(
            f"  {rep['band']} idiom cells with A ahead: {len(rep['a_ahead'])}, B ahead: "
            f"{len(rep['b_ahead'])}, tied: {len(rep['tied'])}"
        )
        print(f"  ranking flips with extractor choice: {'YES' if rep['ranking_flips'] else 'no'}")
    return 2 if rep["ranking_flips"] and args.fail_on_flip else 0


def cmd_extract(args: argparse.Namespace) -> int:
    items = load_items(args.file, args.labels)
    run_extractors(items)
    for it in items:
        print(
            json.dumps(
                {"id": it.id, "gold": it.gold, "extracted": it.preds[args.method]},
                ensure_ascii=False,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="parsegap",
        description="Measure how much a multiple-choice eval score depends on the answer parser.",
    )
    p.add_argument("--version", action="version", version=f"parsegap {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--labels", default="ABCD", help="option letters when a record has no options (default ABCD)"
        )
        sp.add_argument(
            "--fallbacks",
            type=_fallbacks,
            default=list(FALLBACKS),
            help="comma-separated: abstain,random,snap (default: all)",
        )
        sp.add_argument("--json", action="store_true", help="machine-readable output")

    a = sub.add_parser("audit", help="score one results file under every extractor")
    a.add_argument("file", help="JSONL with response, gold [, options, intended, id]")
    common(a)
    a.add_argument(
        "--band",
        choices=["general", "all"],
        default="general",
        help="idioms that define the band: general (default) or all, incl. strict/boxed/option_text",
    )
    a.add_argument("--review", metavar="CSV", help="write items that need human review")
    a.add_argument("--max-spread", type=float, metavar="PP", help="exit 1 if spread exceeds PP")
    a.set_defaults(func=cmd_audit)

    c = sub.add_parser("compare", help="check whether a model ranking survives extractor choice")
    c.add_argument("a")
    c.add_argument("b")
    common(c)
    c.add_argument(
        "--band",
        choices=["general", "all"],
        default="general",
        help="idioms that count towards the flip verdict (default: general)",
    )
    c.add_argument("--fail-on-flip", action="store_true", help="exit 2 if the ranking flips")
    c.set_defaults(func=cmd_compare)

    e = sub.add_parser("extract", help="emit one extractor's answers as JSONL")
    e.add_argument("file")
    e.add_argument("--labels", default="ABCD")
    e.add_argument("--method", default="committed", choices=list(EXTRACTORS))
    e.set_defaults(func=cmd_extract)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"parsegap: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
