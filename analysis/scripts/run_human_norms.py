#!/usr/bin/env python
"""Experiment 023, stage 1: does the WordNet proxy agree with human norms?

Model-free.  Reads the frozen HyperLex noun file, computes the first-synset
WordNet is-a relation for each ordered pair, and compares it with the human
graded lexical-entailment ratings.

Protocol: ``../experiment-023-2026-11-29-human-norms.md``.

Run:
    uv run python scripts/run_human_norms.py --stage wordnet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.human_norms import (
    add_zipf,
    annotate_with_wordnet,
    group_breakdown,
    load_hyperlex,
    resolved,
    summarize,
    verdict,
)


def normalize_hyperlex_type(name: str) -> str:
    if name.startswith("hyp-"):
        return "hyp"
    if name.startswith("r-hyp-"):
        return "r-hyp"
    if name in {"cohyp", "syn", "ant", "mero"}:
        return name
    return "no-rel"


def normalize_wn_class(name: str) -> str:
    if name.startswith("hyp-"):
        return "hyp"
    return name if name in {"cohyp", "syn", "no-rel"} else "no-rel"


def cross_tab(rows) -> dict:
    table: dict[str, dict[str, int]] = {}
    for row in resolved(rows):
        left = normalize_hyperlex_type(row["type"])
        right = normalize_wn_class(row["wn_class"])
        table.setdefault(left, {}).setdefault(right, 0)
        table[left][right] += 1
    return table


def run(rows, args) -> dict:
    rows = [r for r in rows if r["pos"] == "N"] if rows and "pos" in rows[0] else rows
    annotated = add_zipf(annotate_with_wordnet(rows))
    total = len(annotated)
    res = resolved(annotated)
    unresolved = total - len(res)
    zipf_rows = [r for r in res if r["min_zipf"] >= args.min_zipf]

    full = summarize(res, args.threshold, args.max_dist, args.n_boot, args.seed)
    zipf = summarize(zipf_rows, args.threshold, args.max_dist, args.n_boot, args.seed)
    result = {
        "stage": "wordnet",
        "data": str(args.data),
        "min_zipf": args.min_zipf,
        "n_pairs_total": total,
        "n_pairs_resolved": len(res),
        "n_pairs_unresolved": unresolved,
        "n_pairs_zipf": len(zipf_rows),
        "human_mean_by_hyperlex_type": group_breakdown(res, "type"),
        "human_mean_by_wn_class": group_breakdown(res, "wn_class"),
        "type_vs_wn_class": cross_tab(annotated),
        "metrics_all": full,
        "metrics_zipf": zipf,
        "verdict": verdict(full, zipf),
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="wordnet", choices=["wordnet"])
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-zipf", type=float, default=4.0)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--max-dist", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.data:
        args.data = Path(__file__).resolve().parents[1] / "data" / "hyperlex-nouns.txt"
    else:
        args.data = Path(args.data)

    rows = load_hyperlex(args.data)
    print(f"[data] {args.data}  n={len(rows)}")
    result = run(rows, args)

    print(f"[pairs] total={result['n_pairs_total']}  resolved={result['n_pairs_resolved']}"
          f"  unresolved={result['n_pairs_unresolved']}  zipf>={args.min_zipf}: "
          f"{result['n_pairs_zipf']}")
    for label, block in (("all", result["metrics_all"]), (f"zipf>={args.min_zipf}", result["metrics_zipf"])):
        c = block["confusion"]
        n = block["noise"]
        print(f"\n[{label}] n={block['n']}  threshold={args.threshold}")
        print(f"  AUC is-a={block['auc_is_a']:.3f}  inv-dist={block['auc_inv_dist']:.3f}"
              f"  wup={block['auc_wup']:.3f}")
        print(f"  Spearman inv-dist={block['spearman_inv_dist']['rho']:+.3f}"
              f"  wup={block['spearman_wup']['rho']:+.3f}")
        print(f"  confusion: precision={c['precision']:.3f}  recall={c['recall']:.3f}"
              f"  FPR={c['false_positive_rate']:.3f}  FNR={c['false_negative_rate']:.3f}")
        print(f"  noise: is-a={n['n_is_a']} false_is_a(<2)={n['false_is_a']:.3f}"
              f"  false_is_a(<3)={n['false_is_a_below_3']:.3f}"
              f"  missed_is_a(>=4)={n['missed_is_a']:.3f}")
        print(f"  mean human: is-a={n['mean_human_is_a']:+.3f}"
              f"  non-is-a={n['mean_human_non_is_a']:+.3f}")
    print(f"\n[verdict] {result['verdict']['label']}  {result['verdict']}")

    out = Path(args.out) if args.out else \
        Path(__file__).resolve().parents[1] / "results" / "human_norms_wordnet.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved -> {out}")


if __name__ == "__main__":
    try:
        main()
    except LookupError as exc:
        print(f"WordNet data missing: {exc}\nTry: python -m nltk.downloader wordnet")
        raise SystemExit(1)
