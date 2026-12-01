#!/usr/bin/env python
"""Freeze the paraphrase-frame stimuli for the 027 addendum (step 1, heads).

Reads the pilot cases from ``data/copy_vs_compute.tsv`` and writes
``data/head_relations.tsv`` with one row per (case, frame).  Frame 0 reproduces
the exact 027 prompt; frames 1..K are paraphrases that keep the relation marker
word unchanged (so the ``opposite->story`` / ``kind->story`` / ``as->and``
control map stays valid).

Protocol: ``../experiment-027-addendum-2026-12-01-paraphrase-frames.md``.

Run:
    uv run python scripts/build_head_relations.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

FRAMES = {
    "antonym": [
        "The opposite of {cue} is",
        "The exact opposite of {cue} is",
        "{cue} \u2014 the opposite is",
        "Of {cue}, the opposite is",
    ],
    "hypernym": [
        "A {cue} is a kind of",
        "A {cue} is a certain kind of",
        "A {cue} is a particular kind of",
        "A {cue} is one kind of",
    ],
}

COLUMNS = ["relation", "frame", "compute_prompt", "cue", "marker", "target"]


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


def frames_for(case: dict) -> list[str]:
    rel = case["relation"]
    if rel in FRAMES:
        cue = case["cue"]
        return [tpl.format(cue=cue) for tpl in FRAMES[rel]]
    if rel == "analogy":
        base = case["compute_prompt"]
        return [base, base.replace(" as ", " just as ")]
    return [case["compute_prompt"]]


def build(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        if case["relation"] not in {"antonym", "hypernym", "analogy"}:
            continue
        for frame, prompt in enumerate(frames_for(case)):
            rows.append({
                "relation": case["relation"],
                "frame": frame,
                "compute_prompt": prompt,
                "cue": case["cue"],
                "marker": case["marker"],
                "target": case["target"],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    inp = Path(args.inp) if args.inp else root / "data" / "copy_vs_compute.tsv"
    out = Path(args.out) if args.out else root / "data" / "head_relations.tsv"

    cases = read_cases(inp)
    rows = build(cases)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    frames = Counter((r["relation"], r["frame"]) for r in rows)
    print(f"[cases] {len(cases)}  rows={len(rows)}")
    for rel in sorted({r["relation"] for r in rows}):
        n_cases = len({r["target"] for r in rows if r["relation"] == rel})
        n_frames = max(f for (r, f) in frames if r == rel) + 1
        print(f"  {rel:9s} cases={n_cases}  frames={n_frames}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
