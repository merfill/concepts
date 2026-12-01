#!/usr/bin/env python
"""Experiment 027, step 4: causal head ablation of OV writers.

Pipeline per case:
  1. baseline forward -> logits, target rank (case counts only if target top-10);
  2. pre-check: ``OV(cue->target)`` vs ``OV(cue->cue)`` to decide whether a
     negative head is an inhibitor or just a cue-copy head;
  3. ablate single heads / progressive sets by zeroing their block before W_O,
     measure dlogit(target), d rank, top-1 flip;
  4. random-head control (>=100 heads), bootstrap CI, BH, double dissociation.

Protocol: ``../experiment-027-addendum4-2026-12-01-causal-ablation.md``.

Run:
    uv run python scripts/run_head_ablation.py --model gpt2-medium
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.head_ablation import (
    benjamini_hochberg,
    bootstrap_ci,
    delta_metrics,
    rank_of,
)
from tc.head_attention import find_spans, positions_from_offsets
from tc.ov_analysis import source_contribution, word_token_id

MARKER_CONTROL = {"opposite": "story", "kind": "story", "as": "and"}
CONFIGS = {
    "gpt2_medium": [
        ("gpt2_ant_L14H8", "antonym", [(14, 8)]),
        ("gpt2_ant_L13H2", "antonym", [(13, 2)]),
        ("gpt2_ant_L19H1", "antonym", [(19, 1)]),
        ("gpt2_ant_set", "antonym", [(14, 8), (13, 2)]),
        ("gpt2_hyp_writer_L15H7", "hypernym", [(15, 7)]),
        ("gpt2_hyp_writer_L19H15", "hypernym", [(19, 15)]),
        ("gpt2_hyp_reader_L12H14", "hypernym", [(12, 14)]),
        ("gpt2_hyp_reader_L15H8", "hypernym", [(15, 8)]),
    ],
    "qwen": [
        ("qwen_ant_L20H4", "antonym", [(20, 4)]),
        ("qwen_ant_L20H2", "antonym", [(20, 2)]),
        ("qwen_ant_L20H3", "antonym", [(20, 3)]),
        ("qwen_ant_L22H8", "antonym", [(22, 8)]),
        ("qwen_ant_set2", "antonym", [(20, 4), (20, 2)]),
        ("qwen_ant_set3", "antonym", [(20, 4), (20, 2), (20, 3)]),
        ("qwen_ant_set4", "antonym", [(20, 4), (20, 2), (20, 3), (22, 8)]),
        ("qwen_hyp_L23H3", "hypernym", [(23, 3)]),
    ],
}
ABL = {}


def model_family(model) -> str:
    return "gpt2" if type(model).__name__.startswith("GPT2") else "qwen"


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def replace_words(text: str, mapping: dict) -> str:
    for old, new in mapping.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return text


def load_cases(path):
    with open(path, encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh, delimiter="\t"):
            rel = row["relation"].strip()
            if rel not in {"antonym", "hypernym"}:
                continue
            rows.append({
                "target": row["target"].strip(), "relation": rel,
                "compute_prompt": row["compute_prompt"].strip(),
                "cue": [w.strip() for w in row["cue"].split(",") if w.strip()],
            })
    return rows


class Adapter:
    def __init__(self, model):
        self.model = model
        self.family = model_family(model)
        if self.family == "gpt2":
            self.layers = [h.attn for h in model.transformer.h]
            self.n_heads = model.config.n_head
            self.d = model.config.n_embd
        else:
            self.layers = [l.self_attn for l in model.model.layers]
            self.n_heads = model.config.num_attention_heads
            self.d = model.config.hidden_size
        self.head_dim = self.d // self.n_heads
        self.n_kv = (self.n_heads if self.family == "gpt2"
                     else getattr(model.config, "num_key_value_heads", self.n_heads))
        self.group = self.n_heads // self.n_kv
        self.n_layers = len(self.layers)
        self.u = model.lm_head.weight.detach().cpu().numpy().astype(np.float64)
        self._cache = {}

    def _np(self, t):
        return t.detach().cpu().numpy().astype(np.float64)

    def o_proj_module(self, i):
        return self.layers[i].c_proj if self.family == "gpt2" else self.layers[i].o_proj

    def project_qkv(self, x, layer):
        key = ("qkv", layer)
        if key not in self._cache:
            a = self.layers[layer]
            if self.family == "gpt2":
                self._cache[key] = (self._np(a.c_attn.weight), self._np(a.c_attn.bias))
            else:
                self._cache[key] = tuple(self._np(t) for t in (
                    a.q_proj.weight, a.q_proj.bias, a.k_proj.weight, a.k_proj.bias,
                    a.v_proj.weight, a.v_proj.bias))
        T = x.shape[0]
        if self.family == "gpt2":
            W, b = self._cache[key]
            qkv = x @ W + b
            q, k, v = qkv[:, :self.d], qkv[:, self.d:2 * self.d], qkv[:, 2 * self.d:]
        else:
            Wq, bq, Wk, bk, Wv, bv = self._cache[key]
            q, k, v = x @ Wq.T + bq, x @ Wk.T + bk, x @ Wv.T + bv
        return (q.reshape(T, self.n_heads, self.head_dim),
                k.reshape(T, self.n_kv, self.head_dim),
                v.reshape(T, self.n_kv, self.head_dim))

    def o_block(self, layer, head):
        key = ("o", layer)
        if key not in self._cache:
            a = self.layers[layer]
            self._cache[key] = self._np(a.c_proj.weight if self.family == "gpt2"
                                        else a.o_proj.weight)
        W = self._cache[key]
        s, e = head * self.head_dim, (head + 1) * self.head_dim
        return W[s:e, :] if self.family == "gpt2" else W[:, s:e].T


def ablate_dict(heads):
    d = defaultdict(set)
    for layer, head in heads:
        d[layer].add(head)
    return dict(d)


def install_ablation_hooks(adapter, head_dim):
    handles = []
    for i in range(adapter.n_layers):
        def make(idx):
            def hook(module, args, kwargs):
                heads = ABL.get(idx)
                if not heads:
                    return None
                x = args[0] if args else kwargs.get("input")
                y = x.clone()
                for h in heads:
                    s, e = h * head_dim, (h + 1) * head_dim
                    y[..., s:e] = 0.0
                if args:
                    return (y,) + tuple(args[1:]), kwargs
                nk = dict(kwargs)
                nk["input"] = y
                return args, nk
            return hook
        handles.append(adapter.o_proj_module(i).register_forward_pre_hook(
            make(i), with_kwargs=True))
    return handles


def forward_logits(model, enc, ablate):
    ABL.clear()
    ABL.update(ablate)
    with torch.no_grad():
        out = model(**enc)
    return out.logits[0, -1].detach().cpu().numpy().astype(np.float64)


def forward_capture(model, adapter, enc, ablate):
    caps = {}
    handles = []
    for i in range(adapter.n_layers):
        def make(idx):
            def hook(module, args, kwargs):
                x = args[0] if args else kwargs.get("hidden_states")
                caps[idx] = x.detach().cpu().numpy().astype(np.float64)[0]
            return hook
        handles.append(adapter.layers[i].register_forward_pre_hook(
            make(i), with_kwargs=True))
    ABL.clear()
    ABL.update(ablate)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    for h in handles:
        h.remove()
    A = {i: a[0].detach().cpu().numpy() for i, a in enumerate(out.attentions)}
    return caps, A


def ov_contrib(adapter, caps, A, layer, head, src_pos, tgt_id):
    _, _, v = adapter.project_qkv(caps[layer], layer)
    g = head // adapter.group
    a_last = A[layer][head, -1, :]
    M = adapter.o_block(layer, head)
    return source_contribution(a_last, v[:, g, :], src_pos, M, adapter.u[tgt_id])


def summarize(effects, case_relations, random_effects, configs):
    out = {}
    for name, rel, heads in configs:
        per_case = effects[name]
        rel_idx = [i for i, r in enumerate(case_relations)
                   if r == rel and not np.isnan(per_case[i])]
        vals = [per_case[i] for i in rel_idx]
        if not vals:
            continue
        lo, hi = bootstrap_ci(vals, seed=1)
        # random baseline for this relation (mean dlogit per random head)
        rand_means = []
        for rname, rvals in random_effects.items():
            sub = [rvals[i] for i, r in enumerate(case_relations)
                   if r == rel and not np.isnan(rvals[i])]
            if sub:
                rand_means.append(float(np.mean(sub)))
        rand_abs = np.abs(np.asarray(rand_means))
        cand_abs = abs(float(np.mean(vals)))
        p_emp = (1 + int(np.sum(rand_abs >= cand_abs))) / (len(rand_abs) + 1)
        out[name] = {
            "relation": rel, "heads": heads, "n": len(vals),
            "mean_delta_logit": float(np.mean(vals)),
            "ci": [lo, hi],
            "p_emp": p_emp,
            "pct_vs_random": float(np.mean(rand_abs < cand_abs)),
        }
    return out


def relation_summary(effects, case_relations, name, rel):
    vals = [effects[name][i] for i, r in enumerate(case_relations)
            if r == rel and not np.isnan(effects[name][i])]
    return (float(np.mean(vals)), len(vals)) if vals else (float("nan"), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = Path(args.data) if args.data else root / "data" / "copy_vs_compute.tsv"
    cases = load_cases(data)
    print(f"[data] {data}  cases={len(cases)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    adapter = Adapter(model)
    slug = "qwen" if adapter.family == "qwen" else model_slug(args.model)
    configs = CONFIGS.get(slug, [])
    print(f"[model] {args.model} family={adapter.family} layers={adapter.n_layers} "
          f"heads={adapter.n_heads} d={adapter.d}", flush=True)

    handles = install_ablation_hooks(adapter, adapter.head_dim)

    # --- per-case baseline + pre-check OV(cue->target / cue->cue) ---
    case_info = []
    precheck = defaultdict(lambda: {"cue_to_target": [], "cue_to_cue": []})
    candidate_heads = {(l, h) for _, _, hs in configs for (l, h) in hs}
    for idx, case in enumerate(cases):
        enc = tok(case["compute_prompt"], return_offsets_mapping=True,
                  return_tensors="pt")
        offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
        del enc["offset_mapping"]
        cue_pos = positions_from_offsets(offsets, find_spans(case["compute_prompt"], case["cue"]))
        tgt_id = word_token_id(tok, case["target"])
        cue_id = word_token_id(tok, case["cue"][0])
        base = forward_logits(model, enc, {})
        solved = rank_of(base, tgt_id) <= 10
        caps, A = forward_capture(model, adapter, enc, {})
        for (l, h) in candidate_heads:
            if l >= adapter.n_layers:
                continue
            precheck[(l, h)]["cue_to_target"].append(
                ov_contrib(adapter, caps, A, l, h, cue_pos, tgt_id))
            precheck[(l, h)]["cue_to_cue"].append(
                ov_contrib(adapter, caps, A, l, h, cue_pos, cue_id))
        case_info.append({"enc": enc, "tgt_id": tgt_id, "base": base,
                          "solved": solved, "relation": case["relation"],
                          "target": case["target"], "cue_pos": cue_pos})
        if (idx + 1) % 5 == 0:
            print(f"    [cases] {idx + 1}/{len(cases)}", flush=True)

    # --- A2: reader -> writer chain (gpt2 hypernym L15H7) ---
    a2 = {}
    if slug == "gpt2_medium" and (15, 7) in precheck:
        base_w = [precheck[(15, 7)]["cue_to_target"][i]
                  for i, info in enumerate(case_info) if info["solved"]]
        reader_abl = ablate_dict([(12, 14), (15, 8)])
        abl_w = []
        for info in case_info:
            if not info["solved"]:
                continue
            caps, A = forward_capture(model, adapter, info["enc"], reader_abl)
            abl_w.append(ov_contrib(adapter, caps, A, 15, 7,
                                    info["cue_pos"], info["tgt_id"]))
        a2 = {"writer": [15, 7], "readers": [[12, 14], [15, 8]],
              "ov_baseline": float(np.nanmean(base_w)),
              "ov_after_reader_ablation": float(np.nanmean(abl_w))}

    # --- ablation effects for configs ---
    effects = defaultdict(lambda: [np.nan] * len(cases))
    rank_eff = defaultdict(lambda: [np.nan] * len(cases))
    flip_eff = defaultdict(lambda: [np.nan] * len(cases))
    for name, rel, heads in configs:
        abl = ablate_dict(heads)
        for i, info in enumerate(case_info):
            if not info["solved"]:
                continue
            logits = forward_logits(model, info["enc"], abl)
            m = delta_metrics(info["base"], logits, info["tgt_id"])
            effects[name][i] = m["delta_logit"]
            rank_eff[name][i] = m["delta_rank"]
            flip_eff[name][i] = float(m["top1_flip"])

    # --- random-head control ---
    all_heads = [(l, h) for l in range(adapter.n_layers)
                 for h in range(adapter.n_heads) if (l, h) not in candidate_heads]
    rng = np.random.default_rng(args.seed)
    picks = [all_heads[j] for j in rng.choice(len(all_heads),
                                              size=min(args.n_random, len(all_heads)),
                                              replace=False)]
    random_effects = {}
    for k, head in enumerate(picks):
        vals = [np.nan] * len(cases)
        abl = {head[0]: {head[1]}}
        for i, info in enumerate(case_info):
            if not info["solved"]:
                continue
            logits = forward_logits(model, info["enc"], abl)
            vals[i] = delta_metrics(info["base"], logits, info["tgt_id"])["delta_logit"]
        random_effects[str(head)] = vals
        if (k + 1) % 25 == 0:
            print(f"    [random] {k + 1}/{len(picks)}", flush=True)

    for h in handles:
        h.remove()

    case_relations = [c["relation"] for c in case_info]
    summary = summarize(effects, case_relations, random_effects, configs)
    # add rank/flip + BH
    names = list(summary)
    pvals = [summary[n]["p_emp"] for n in names]
    reject = benjamini_hochberg(pvals, q=0.1) if pvals else []
    for n, rej in zip(names, reject):
        rel = summary[n]["relation"]
        idxs = [i for i, r in enumerate(case_relations)
                if r == rel and not np.isnan(rank_eff[n][i])]
        summary[n]["mean_delta_rank"] = float(np.mean([rank_eff[n][i] for i in idxs])) if idxs else float("nan")
        summary[n]["top1_flip_rate"] = float(np.mean([flip_eff[n][i] for i in idxs])) if idxs else float("nan")
        summary[n]["bh_significant"] = bool(rej)

    # double dissociation: each config on both relations
    dissociation = {}
    for name, rel, heads in configs:
        own, n_own = relation_summary(effects, case_relations, name, rel)
        other_rel = "hypernym" if rel == "antonym" else "antonym"
        other, n_other = relation_summary(effects, case_relations, name, other_rel)
        dissociation[name] = {"own": own, "own_n": n_own,
                              "other": other, "other_n": n_other}

    # pre-check classification
    precheck_out = {}
    for (l, h), d in precheck.items():
        ctt = float(np.nanmean(d["cue_to_target"]))
        ctc = float(np.nanmean(d["cue_to_cue"]))
        precheck_out[str((l, h))] = {
            "cue_to_target": ctt, "cue_to_cue": ctc,
            "copy_of_cue": abs(ctc) > abs(ctt),
        }

    result = {"model": args.model, "family": adapter.family,
              "n_cases": len(cases), "n_solved": sum(c["solved"] for c in case_info),
              "summary": summary, "dissociation": dissociation,
              "precheck": precheck_out, "a2_reader_writer": a2}

    print(f"\n[precheck] cue->target vs cue->cue (negative + copy-of-cue => not inhibitor)")
    for head, d in precheck_out.items():
        print(f"  {head}: target={d['cue_to_target']:+.3f} cue={d['cue_to_cue']:+.3f}"
              f" copy_of_cue={d['copy_of_cue']}")
    print(f"\n[ablation] n_solved={result['n_solved']}")
    for name, s in summary.items():
        print(f"  {name:22s} {s['relation']:8s} n={s['n']:2d}"
              f"  dlogit={s['mean_delta_logit']:+.3f}"
              f"[{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}]"
              f"  drank={s['mean_delta_rank']:+.1f}"
              f"  flip={s['top1_flip_rate']:.2f}"
              f"  p={s['p_emp']:.3f} bh={'Y' if s['bh_significant'] else 'n'}")
    print("\n[dissociation] own vs other relation (mean dlogit)")
    for name, d in dissociation.items():
        print(f"  {name:22s} own={d['own']:+.3f} (n={d['own_n']})"
              f"  other={d['other']:+.3f} (n={d['other_n']})")
    if a2:
        print(f"\n[A2 reader->writer] L15H7 OV baseline={a2['ov_baseline']:+.3f}"
              f" after reader ablation={a2['ov_after_reader_ablation']:+.3f}")

    out = Path(args.out) if args.out else \
        root / "results" / f"head_ablation_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
