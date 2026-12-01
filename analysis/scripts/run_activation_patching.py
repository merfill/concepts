#!/usr/bin/env python
"""Experiment 027, step 6: commit layer (logit lens) + activation patching.

1. Capture the residual after every block, logit-lens it with the final norm and
   find each antonym's commit layer (first layer with target in top-3).
2. At that layer, patch the answer-position residual from a counterfactual:
   * P1 neutral marker (same cue), forwards and backwards (recovery);
   * P2 another pair (same frame, different cue);
   * controls: random layer, non-last position.

Protocol: ``../experiment-027-addendum6-2026-12-01-commit-layer-patching.md``.

Run:
    uv run python scripts/run_activation_patching.py --model gpt2-medium
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.activation_patching import commit_layer, rank_of, recovery
from tc.head_attention import find_spans, positions_from_offsets
from tc.layerwise_readout import find_final_norm, lens_distributions
from tc.ov_analysis import word_token_id

MARKER_CONTROL = {"opposite": "story", "kind": "story", "as": "and"}


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def replace_words(text: str, mapping: dict) -> str:
    for old, new in mapping.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return text


def load_cases(path):
    with open(path, encoding="utf-8") as fh:
        return [{"target": row["target"].strip(), "relation": row["relation"].strip(),
                 "compute_prompt": row["compute_prompt"].strip(),
                 "cue": [w.strip() for w in row["cue"].split(",") if w.strip()],
                 "marker": [w.strip() for w in row["marker"].split(",") if w.strip()]}
                for row in csv.DictReader(fh, delimiter="\t")
                if row["relation"].strip() == "antonym"]


def blocks_of(model):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    return list(model.model.layers)


def get_out(output):
    return output[0] if isinstance(output, tuple) else output


def capture(model, blocks, enc):
    caps = [None] * len(blocks)
    handles = []
    for i, b in enumerate(blocks):
        def make(idx):
            def hook(module, inp, output):
                caps[idx] = get_out(output).detach().cpu().clone()
            return hook
        handles.append(b.register_forward_hook(make(i)))
    with torch.no_grad():
        out = model(**enc)
    for h in handles:
        h.remove()
    return caps, out.logits[0, -1].detach().cpu().numpy().astype(np.float64)


def patch(model, blocks, enc, layer, pos, vec):
    vec = vec.detach().clone()
    handle = None

    def hook(module, inp, output):
        if isinstance(output, tuple):
            lst = list(output)
            o = lst[0].clone()
            o[0, pos, :] = vec.to(o.dtype)
            lst[0] = o
            return tuple(lst)
        o = output.clone()
        o[0, pos, :] = vec.to(o.dtype)
        return o
    handle = blocks[layer].register_forward_hook(hook)
    with torch.no_grad():
        out = model(**enc)
    handle.remove()
    return out.logits[0, -1].detach().cpu().numpy().astype(np.float64)


def p_of(logits, tid):
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return float(e[tid] / e.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = Path(args.data) if args.data else root / "data" / "copy_vs_compute.tsv"
    cases = load_cases(data)
    print(f"[data] {data}  antonym cases={len(cases)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    blocks = blocks_of(model)
    norm = find_final_norm(model)
    weight = model.lm_head.weight
    bias = getattr(model.lm_head, "bias", None)
    n_layers = len(blocks)
    print(f"[model] {args.model} layers={n_layers}", flush=True)

    rng = np.random.default_rng(args.seed)
    rows = []
    for idx, case in enumerate(cases):
        enc = tok(case["compute_prompt"], return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
        del enc["offset_mapping"]
        T = enc["input_ids"].shape[1]
        cue_pos = positions_from_offsets(offsets, find_spans(case["compute_prompt"], case["cue"]))
        tgt_id = word_token_id(tok, case["target"])

        caps, base_logits = capture(model, blocks, enc)
        hidden = np.stack([caps[l][0, -1].numpy() for l in range(n_layers)])  # (L, d)
        probs = lens_distributions(hidden, norm, weight, bias)  # (L, V)
        p_profile = [float(probs[l, tgt_id]) for l in range(n_layers)]
        rank_profile = [rank_of(probs[l], tgt_id) for l in range(n_layers)]
        Lstar = commit_layer(rank_profile, threshold=3)
        if Lstar is None:
            Lstar = int(np.argmin(rank_profile))
        lrand = int(rng.choice([l for l in range(n_layers) if l != Lstar]))
        base_p = p_of(base_logits, tgt_id)

        # counterfactuals
        neutral_text = replace_words(case["compute_prompt"], MARKER_CONTROL)
        cf_neu = tok(neutral_text, return_tensors="pt")
        cf_neu_caps, cf_neu_logits = capture(model, blocks, cf_neu)
        cf_p = p_of(cf_neu_logits, tgt_id)

        other = cases[(idx + 1) % len(cases)]
        cf_pair = tok(other["compute_prompt"], return_tensors="pt")
        cf_pair_caps, _ = capture(model, blocks, cf_pair)

        # P1 neutral: clean<-cf and cf<-clean at Lstar, last pos
        cvec = cf_neu_caps[Lstar][0, -1, :]
        p_clean_patched = p_of(patch(model, blocks, enc, Lstar, T - 1, cvec), tgt_id)
        clean_vec = caps[Lstar][0, -1, :]
        p_cf_patched = p_of(patch(model, blocks, cf_neu, Lstar, T - 1, clean_vec), tgt_id)

        # controls
        p_rand_layer = p_of(patch(model, blocks, enc, lrand, T - 1,
                                  cf_neu_caps[lrand][0, -1, :]), tgt_id)
        pos = cue_pos[-1] if cue_pos and cue_pos[-1] != T - 1 else 0
        p_rand_pos = p_of(patch(model, blocks, enc, Lstar, pos,
                                cf_neu_caps[Lstar][0, pos, :]), tgt_id)

        # P2 other pair
        p_pair = p_of(patch(model, blocks, enc, Lstar, T - 1,
                            cf_pair_caps[Lstar][0, -1, :]), tgt_id)

        rows.append({
            "target": case["target"], "Lstar": Lstar, "lrand": lrand,
            "top3": bool(rank_profile[Lstar] <= 3),
            "base_p": base_p, "cf_p": cf_p,
            "p1_delta": p_clean_patched - base_p,
            "p1_recovery": recovery(base_p, cf_p, p_cf_patched),
            "ctrl_layer_delta": p_rand_layer - base_p,
            "ctrl_pos_delta": p_rand_pos - base_p,
            "p2_delta": p_pair - base_p,
            "rank_profile": rank_profile, "p_profile": p_profile,
        })
        if (idx + 1) % 4 == 0:
            print(f"    [cases] {idx + 1}/{len(cases)}", flush=True)

    lstars = [r["Lstar"] for r in rows]
    summary = {
        "n": len(rows),
        "n_top3": sum(r["top3"] for r in rows),
        "Lstar_mean": float(np.mean(lstars)),
        "Lstar_values": lstars,
        "base_p": float(np.mean([r["base_p"] for r in rows])),
        "cf_p": float(np.mean([r["cf_p"] for r in rows])),
        "p1_delta": float(np.mean([r["p1_delta"] for r in rows])),
        "p1_recovery": float(np.nanmean([r["p1_recovery"] for r in rows])),
        "ctrl_layer_delta": float(np.mean([r["ctrl_layer_delta"] for r in rows])),
        "ctrl_pos_delta": float(np.mean([r["ctrl_pos_delta"] for r in rows])),
        "p2_delta": float(np.mean([r["p2_delta"] for r in rows])),
    }
    result = {"model": args.model, "summary": summary, "cases": rows}

    print(f"\n[localization] n_top3={summary['n_top3']}/{summary['n']} "
          f"Lstar_mean={summary['Lstar_mean']:.1f} values={summary['Lstar_values']}")
    print(f"[patching] base_p={summary['base_p']:.3f} cf_p={summary['cf_p']:.3f}")
    print(f"  P1 neutral: dP={summary['p1_delta']:+.4f} "
          f"recovery={summary['p1_recovery']:+.2f} "
          f"| ctrl layer={summary['ctrl_layer_delta']:+.4f} "
          f"ctrl pos={summary['ctrl_pos_delta']:+.4f}")
    print(f"  P2 other pair: dP={summary['p2_delta']:+.4f}")

    out = Path(args.out) if args.out else \
        root / "results" / f"activation_patching_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
