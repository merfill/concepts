#!/usr/bin/env python
"""Experiment 026 control: copy vs compute of a concept.

The layerwise result on distilgpt2 shows the concept token appearing at the
attention output of block 4 when the word is literally in the prompt.  Is that
just lexical copy?  Here we compare, for the same target concept:

* ``copy``    -- ``When we say {target}, we mean`` (target in the prompt);
* ``compute`` -- a relation prompt where the target is *absent* (antonym,
  hypernym, analogy), so the model has to infer it.

The model must actually solve the compute prompt; only items whose target is
top-1 at the output enter the compute aggregate (competence filter, reported).
The copy aggregate is matched to the same concepts.

Protocol: ``../experiment-026-2026-11-30-layerwise-distribution-dynamics.md``.

Run:
    uv run python scripts/run_copy_vs_compute.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.layerwise_readout import (
    entropy,
    find_final_norm,
    js,
    lens_distributions,
    token_stats,
)

COPY_FRAME = "When we say {x}, we mean"
METRICS = ("p_target", "top1", "rank", "entropy", "js_final")


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def word_id(tok, word: str) -> int:
    ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    return int(ids[0]) if ids else -1


def find_blocks(model):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h), "attn", "mlp"
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers), "self_attn", "mlp"
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers), "attention", "mlp"
    raise AttributeError("transformer blocks not found")


def capture_sublayers(model, enc):
    """Residual states after attention and after MLP, plus the true final logits."""
    blocks, attn_name, mlp_name = find_blocks(model)
    caps = {"in": [], "attn": [], "mlp": []}
    hooks = []

    def pre_hook(module, args):
        caps["in"].append(args[0][0, -1].detach().float().cpu().numpy())

    def make_post(key):
        def post_hook(module, args, out):
            t = out[0] if isinstance(out, tuple) else out
            caps[key].append(t[0, -1].detach().float().cpu().numpy())
        return post_hook

    for block in blocks:
        hooks.append(block.register_forward_pre_hook(pre_hook))
        hooks.append(getattr(block, attn_name).register_forward_hook(make_post("attn")))
        hooks.append(getattr(block, mlp_name).register_forward_hook(make_post("mlp")))
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    for hook in hooks:
        hook.remove()

    names = ["emb"]
    states = [out.hidden_states[0][0, -1].float().cpu().numpy()]
    for b in range(len(blocks)):
        s_attn = caps["in"][b] + caps["attn"][b]
        s_mlp = s_attn + caps["mlp"][b]
        names += [f"L{b}_attn", f"L{b}_mlp"]
        states += [s_attn, s_mlp]
    return names, np.stack(states), out.logits[0, -1]


def load_cases(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rows.append({"target": row["target"].strip(),
                         "relation": row["relation"].strip(),
                         "compute_prompt": row["compute_prompt"].strip()})
    return rows


def aggregate(rows, names):
    out = {}
    for name in names:
        values = [r["states"][name] for r in rows]
        out[name] = {key: float(np.mean([v[key] for v in values]))
                     for key in METRICS}
    return out


def run(model, tok, cases, norm, weight, bias, label=""):
    names = None
    rows = []
    for i, case in enumerate(cases):
        target = word_id(tok, case["target"])
        prompts = [("copy", COPY_FRAME.format(x=case["target"])),
                   ("compute", case["compute_prompt"])]
        for cond, text in prompts:
            enc = tok(text, return_tensors="pt")
            present = target in set(int(x) for x in enc["input_ids"][0].tolist())
            state_names, states, final_logits = capture_sublayers(model, enc)
            names = state_names
            P = lens_distributions(states, norm, weight, bias)
            final_p = torch.softmax(final_logits.float(), -1).double().numpy()
            per_state = {}
            for k, name in enumerate(state_names):
                st = token_stats(P[k], target)
                per_state[name] = {
                    "p_target": st["p_own"],
                    "top1": float(st["top1_own"]),
                    "rank": st["rank_own"],
                    "entropy": entropy(P[k]),
                    "js_final": js(P[k], final_p),
                    "top1_token": tok.decode([int(P[k].argmax())]).strip(),
                }
            rows.append({
                "case_index": i,
                "target": case["target"],
                "relation": case["relation"],
                "condition": cond,
                "text": text,
                "target_id": target,
                "target_present": present,
                "final_top1_is_target": bool(int(P[-1].argmax()) == target),
                "states": per_state,
            })
        if label and (i + 1) % 10 == 0:
            print(f"    [{label}] {i + 1}/{len(cases)}", flush=True)

    valid = [r for r in rows if r["condition"] == "compute"
             and not r["target_present"] and r["final_top1_is_target"]]
    valid_cases = {r["case_index"] for r in valid}
    copy_matched = [r for r in rows if r["condition"] == "copy"
                    and r["case_index"] in valid_cases]
    compute_all = [r for r in rows if r["condition"] == "compute" and not r["target_present"]]
    result = {
        "summary": {
            "copy_matched": aggregate(copy_matched, names),
            "compute_valid": aggregate(valid, names),
            "compute_all": aggregate(compute_all, names),
        },
        "rows": rows,
        "n_cases": len(cases),
        "n_compute_valid": len(valid),
        "n_compute_checked": len(compute_all),
        "compute_top1_rate": (len(valid) / len(compute_all)) if compute_all else 0.0,
        "compute_present_leaks": [r["target"] for r in rows
                                  if r["condition"] == "compute" and r["target_present"]],
        "compute_failures": [r["target"] for r in compute_all
                             if r["target"] not in {v["target"] for v in valid}],
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--frame-copy", default=COPY_FRAME)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = Path(args.data) if args.data else root / "data" / "copy_vs_compute.tsv"
    cases = load_cases(data)
    print(f"[data] {data}  cases={len(cases)}", flush=True)

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    norm = find_final_norm(model)
    weight = model.lm_head.weight.detach()
    bias = getattr(model.lm_head, "bias", None)
    print(f"[model] {args.model}", flush=True)

    result = {"model": args.model, "frame_copy": args.frame_copy,
              "data": str(data)}
    result.update(run(model, tok, cases, norm, weight, bias, label="cv"))

    print(f"\ncompute: valid={result['n_compute_valid']}/{result['n_compute_checked']}"
          f"  (target top-1 at output); failures={result['compute_failures']}")
    if result["compute_present_leaks"]:
        print("compute leaks (target token present):", result["compute_present_leaks"])
    print(f"\n{'state':12s} | {'copy p_t':>9} {'copy top1':>10} | "
          f"{'comp p_t':>9} {'comp top1':>10} {'comp JS':>8}")
    for name in result["summary"]["copy_matched"]:
        c = result["summary"]["copy_matched"][name]
        m = result["summary"]["compute_valid"][name]
        print(f"{name:12s} | {c['p_target']:9.3f} {c['top1']:10.2f} | "
              f"{m['p_target']:9.3f} {m['top1']:10.2f} {m['js_final']:8.3f}")

    out = Path(args.out) if args.out else \
        root / "results" / f"copy_vs_compute_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
