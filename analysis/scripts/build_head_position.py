#!/usr/bin/env python
"""Freeze the position-control stimuli for the 027 addendum #2 (step 3, heads).

Two sweeps over the same antonym/hypernym cases:
  * ``dist``   - neutral aside inserted right after the cue, so the cue-answer
                 distance (and length) grows while words/order stay fixed;
  * ``prefix`` - neutral prefix, so length grows but the cue-answer distance is
                 constant (control separating distance from length/absolute pos).

Frame ``variant 0`` reproduces the exact 027 prompt.  The same manipulation is
applied to the copy prompt so copy/target heads can be classified too.

Protocol: ``../experiment-027-addendum2-2026-12-01-position-control.md``.

Run:
    uv run python scripts/build_head_position.py
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

COPY_FRAME = "When we say {x}, we mean"
DIST_ASIDES = ["", "really", "to be honest"]
PREFIXES = ["", "Well, ", "Well, okay, "]
COLUMNS = ["relation", "sweep", "variant", "dist", "compute_prompt",
           "copy_prompt", "cue", "marker", "target"]


def read_cases(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [
            {
                "target": row["target"].strip(),
                "relation": row["relation"].strip(),
                "compute_prompt": row["compute_prompt"].strip(),
                "cue": row["cue"].strip(),
                "marker": row["marker"].strip(),
            }
            for row in csv.DictReader(fh, delimiter="\t")
        ]


def insert_aside(prompt: str, word: str, aside: str) -> str:
    """Insert ``, aside,`` right after ``word`` (collapse existing comma/spaces)."""
    if not aside:
        return prompt
    m = re.search(rf"\b{re.escape(word)}\b", prompt)
    if not m:
        return prompt
    before, after = prompt[:m.end()], prompt[m.end():].lstrip()
    if after.startswith(","):
        after = after[1:].lstrip()
    return f"{before}, {aside}, {after}".rstrip()


def build(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        if case["relation"] not in {"antonym", "hypernym"}:
            continue
        copy_base = COPY_FRAME.format(x=case["target"])
        for aside_idx, aside in enumerate(DIST_ASIDES):
            rows.append({
                "relation": case["relation"], "sweep": "dist",
                "variant": aside_idx, "dist": aside_idx,
                "compute_prompt": insert_aside(case["compute_prompt"], case["cue"], aside),
                "copy_prompt": insert_aside(copy_base, case["target"], aside),
                "cue": case["cue"], "marker": case["marker"], "target": case["target"],
            })
        for pref_idx, prefix in enumerate(PREFIXES):
            rows.append({
                "relation": case["relation"], "sweep": "prefix",
                "variant": pref_idx, "dist": 0,
                "compute_prompt": prefix + case["compute_prompt"],
                "copy_prompt": prefix + copy_base,
                "cue": case["cue"], "marker": case["marker"], "target": case["target"],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    inp = Path(args.inp) if args.inp else root / "data" / "copy_vs_compute.tsv"
    out = Path(args.out) if args.out else root / "data" / "head_position.tsv"

    rows = build(read_cases(inp))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    counts = Counter((r["relation"], r["sweep"]) for r in rows)
    print(f"[rows] {len(rows)}")
    for (rel, sweep), n in sorted(counts.items()):
        print(f"  {rel:9s} sweep={sweep:6s} variants={n // len({r['target'] for r in rows if r['relation'] == rel})} rows={n}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
