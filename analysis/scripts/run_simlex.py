#!/usr/bin/env python
"""Experiment 024: SimLex-999 human similarity vs model distances.

Both words of each pair go separately into frame 0; we read the last hidden
state at every layer and the full next-token distribution, then correlate model
similarity with the human rating (frequency and length partialled out).

Protocol: ``../experiment-024-2026-11-29-simlex.md``.

Run:
    uv run python scripts/run_simlex.py --model distilgpt2
    uv run python scripts/run_simlex.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from wordfreq import zipf_frequency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.pair_readout import encode, word_tokens
from tc.simlex import (
    best_layer_permutation,
    hellinger_similarity,
    hidden_similarities,
    layer_curve,
    load_simlex,
    output_block,
    select_layer_cv,
    verdict,
)
from tc.slot_relations import FRAMES

POS_CODES = {"noun": "N", "verb": "V", "adj": "A"}


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def run(model, tok, pairs, frame, args):
    sim_layers, sim_out = [], []
    zipf1, zipf2, chars1, chars2, toks1, toks2 = [], [], [], [], [], []
    hidden_dim = None

    for k, pair in enumerate(pairs):
        text1 = frame.format(x=pair["word1"])
        text2 = frame.format(x=pair["word2"])
        h1, p1 = encode(model, tok, text1)
        h2, p2 = encode(model, tok, text2)
        if hidden_dim is None:
            hidden_dim = int(h1.shape[1])
        sim_layers.append(hidden_similarities(h1, h2))
        sim_out.append(hellinger_similarity(p1, p2))
        zipf1.append(zipf_frequency(pair["word1"], "en"))
        zipf2.append(zipf_frequency(pair["word2"], "en"))
        chars1.append(len(pair["word1"]))
        chars2.append(len(pair["word2"]))
        toks1.append(word_tokens(tok, pair["word1"]))
        toks2.append(word_tokens(tok, pair["word2"]))
        if (k + 1) % 100 == 0:
            print(f"  [pairs] {k + 1}/{len(pairs)}", flush=True)

    sim_layers = np.stack(sim_layers)
    sim_out = np.asarray(sim_out, dtype=np.float64)
    human = np.asarray([p["score"] for p in pairs], dtype=np.float64)
    controls = [np.asarray(v, dtype=np.float64)
                for v in (zipf1, zipf2, chars1, chars2, toks1, toks2)]

    curve = layer_curve(sim_layers, human, controls)
    best = best_layer_permutation(sim_layers, human, controls, args.n_perm, args.seed)
    cv = select_layer_cv(sim_layers, human, controls, args.n_folds, args.seed)
    out = output_block(sim_out, human, controls, args.n_perm, args.seed)

    return {
        "model": args.model,
        "frame": frame,
        "n_pairs": len(pairs),
        "n_states": int(sim_layers.shape[1]),
        "d": hidden_dim,
        "controls": ["zipf1", "zipf2", "nchars1", "nchars2", "ntok1", "ntok2"],
        "human_similarity": {
            "mean": float(human.mean()), "sd": float(human.std()),
            "min": float(human.min()), "max": float(human.max()),
        },
        "hidden_layer_curve": curve,
        "hidden_best_layer": best,
        "hidden_cv": cv,
        "output_hellinger": out,
        "verdict": verdict(cv, best, out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--pos", default="all", choices=["all", "noun", "verb", "adj"])
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data) if args.data else \
        Path(__file__).resolve().parents[1] / "data" / "simlex-999.txt"
    pairs = load_simlex(data)
    if args.pos != "all":
        code = POS_CODES[args.pos]
        pairs = [p for p in pairs if p["pos"] == code]
    if args.limit_pairs and args.limit_pairs < len(pairs):
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(len(pairs), size=args.limit_pairs, replace=False))
        pairs = [pairs[i] for i in idx]
    frame = FRAMES[args.frame]
    print(f"[data] {data}  pairs={len(pairs)}  pos={args.pos}  frame={frame!r}", flush=True)

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    print(f"[model] {args.model}  dtype={dtype}", flush=True)

    result = run(model, tok, pairs, frame, args)
    result["dtype"] = dtype

    print(f"\n[hidden] best layer L{result['hidden_best_layer']['best_layer']}"
          f"  partial={result['hidden_best_layer']['partial']:+.3f}"
          f"  p={result['hidden_best_layer']['p']:.4f}")
    print(f"[hidden] CV held-out={result['hidden_cv']['heldout_mean']:+.3f}"
          f" ± {result['hidden_cv']['heldout_sd']:.3f}"
          f"  selected={result['hidden_cv']['selected_layers']}")
    print(f"[output] raw={result['output_hellinger']['raw']:+.3f}"
          f"  partial={result['output_hellinger']['partial']:+.3f}"
          f"  p={result['output_hellinger']['p']:.4f}")
    print(f"[verdict] {result['verdict']['label']}  {result['verdict']}", flush=True)

    out = Path(args.out) if args.out else \
        Path(__file__).resolve().parents[1] / "results" / \
        f"simlex_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
