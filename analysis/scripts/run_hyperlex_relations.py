#!/usr/bin/env python
"""Experiment 025: HyperLex human entailment vs model pair distances.

Same readout as SimLex (024): both words separately in frame 0, last-position
hidden states and next-token distributions.  Here the human target is graded
lexical entailment, so the test is two-sided (entailment and symmetric
similarity need not align).  Full Zipf >= 4 subset.

Protocol: ``../experiment-025-2026-11-29-hyperlex-relations.md``.

Run:
    uv run python scripts/run_hyperlex_relations.py --model distilgpt2
    uv run python scripts/run_hyperlex_relations.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.human_norms import add_zipf, load_hyperlex
from tc.pair_readout import collect_pairs
from tc.simlex import (
    best_layer_permutation,
    layer_curve,
    output_block,
    select_layer_cv,
    verdict,
)
from tc.slot_relations import FRAMES


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def group_similarity(sim_layers, types) -> dict:
    """Mean model similarity per HyperLex TYPE at the given layer."""
    types = np.asarray(types)
    out = {}
    for name in sorted(set(types)):
        mask = types == name
        out[name] = {"n": int(mask.sum()),
                     "mean_similarity": float(np.mean(sim_layers[mask]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--min-zipf", type=float, default=4.0)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data) if args.data else \
        Path(__file__).resolve().parents[1] / "data" / "hyperlex-nouns.txt"
    rows = add_zipf(load_hyperlex(data))
    rows = [r for r in rows if r["pos"] == "N" and r["min_zipf"] >= args.min_zipf]
    if args.limit_pairs and args.limit_pairs < len(rows):
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(len(rows), size=args.limit_pairs, replace=False))
        rows = [rows[i] for i in idx]
    pairs = [{"word1": r["word1"], "word2": r["word2"],
              "score": r["score"], "type": r["type"]} for r in rows]
    frame = FRAMES[args.frame]
    print(f"[data] {data}  pairs={len(pairs)}  min_zipf={args.min_zipf}"
          f"  frame={frame!r}", flush=True)

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    print(f"[model] {args.model}  dtype={dtype}", flush=True)

    data_block = collect_pairs(model, tok, pairs, frame)
    sim_layers = data_block["sim_layers"]
    human = data_block["human"]
    controls = data_block["controls"]

    curve = layer_curve(sim_layers, human, controls)
    best = best_layer_permutation(sim_layers, human, controls, args.n_perm, args.seed,
                                  two_sided=True)
    cv = select_layer_cv(sim_layers, human, controls, args.n_folds, args.seed,
                         two_sided=True)
    out = output_block(data_block["sim_out"], human, controls, args.n_perm, args.seed,
                       two_sided=True)
    types = [p["type"] for p in pairs]
    result = {
        "model": args.model,
        "frame": frame,
        "n_pairs": len(pairs),
        "min_zipf": args.min_zipf,
        "d": data_block["hidden_dim"],
        "n_states": data_block["n_states"],
        "controls": ["zipf1", "zipf2", "nchars1", "nchars2", "ntok1", "ntok2"],
        "human_entailment": {
            "mean": float(human.mean()), "sd": float(human.std()),
            "min": float(human.min()), "max": float(human.max()),
        },
        "hidden_layer_curve": curve,
        "hidden_best_layer": best,
        "hidden_cv": cv,
        "output_hellinger": out,
        "similarity_by_type_at_best": group_similarity(sim_layers[:, best["best_layer"]], types),
        "verdict": verdict(cv, best, out, two_sided=True),
    }
    result["dtype"] = dtype

    print(f"\n[hidden] best L{best['best_layer']}  partial={best['partial']:+.3f}"
          f"  |r|={best['abs_partial']:.3f}  two-sided p={best['p']:.4f}", flush=True)
    print(f"[hidden] CV held-out={cv['heldout_mean']:+.3f} (|r|={cv['heldout_abs_mean']:.3f})"
          f"  selected={cv['selected_layers']}", flush=True)
    print(f"[output] partial={out['partial']:+.3f}  |r|={out['abs_partial']:.3f}"
          f"  two-sided p={out['p']:.4f}", flush=True)
    print(f"[verdict] {result['verdict']['label']}  {result['verdict']}", flush=True)

    out_path = Path(args.out) if args.out else \
        Path(__file__).resolve().parents[1] / "results" / \
        f"hyperlex_relations_{model_slug(args.model)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
