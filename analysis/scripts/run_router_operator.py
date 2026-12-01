#!/usr/bin/env python
"""Experiment 027, step 8: router vs operator for the antonym lift head.

For the lift head (gpt2 L13H2, Qwen L20H4) ask whether the "cold" direction is
already in the cue residual before the head (router) or is created by its W_O
(operator):
  * content(l) = mean_{cue} h_cue^l . (u_cold - u_hot)   (peers by layer)
  * ov         = mean_{cue} (v_cue W_O) . (u_cold - u_hot) (head's write)

Protocol: ``../experiment-027-addendum8-2026-12-01-router-vs-operator.md``.

Run:
    uv run python scripts/run_router_operator.py --model gpt2-medium
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.head_attention import find_spans, positions_from_offsets
from tc.ov_analysis import word_token_id

LIFT_HEAD = {"gpt2_medium": (13, 2), "qwen": (20, 4)}


def model_family(model) -> str:
    return "gpt2" if type(model).__name__.startswith("GPT2") else "qwen"


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def load_cases(path):
    with open(path, encoding="utf-8") as fh:
        return [{"target": row["target"].strip(),
                 "compute_prompt": row["compute_prompt"].strip(),
                 "cue": [w.strip() for w in row["cue"].split(",") if w.strip()]}
                for row in csv.DictReader(fh, delimiter="\t")
                if row["relation"].strip() == "antonym"]


class Adapter:
    def __init__(self, model):
        self.model = model
        self.family = model_family(model)
        if self.family == "gpt2":
            self.blocks = list(model.transformer.h)
            self.n_heads = model.config.n_head
            self.d = model.config.n_embd
        else:
            self.blocks = list(model.model.layers)
            self.n_heads = model.config.num_attention_heads
            self.d = model.config.hidden_size
        self.attn = [b.attn if self.family == "gpt2" else b.self_attn for b in self.blocks]
        self.head_dim = self.d // self.n_heads
        self.n_kv = (self.n_heads if self.family == "gpt2"
                     else getattr(model.config, "num_key_value_heads", self.n_heads))
        self.group = self.n_heads // self.n_kv
        self.n_layers = len(self.blocks)
        self.u = model.lm_head.weight.detach().cpu().numpy().astype(np.float64)
        self._cache = {}

    def _np(self, t):
        return t.detach().cpu().numpy().astype(np.float64)

    def project_qkv(self, x, layer):
        key = ("qkv", layer)
        if key not in self._cache:
            a = self.attn[layer]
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
            a = self.attn[layer]
            self._cache[key] = self._np(a.c_proj.weight if self.family == "gpt2"
                                        else a.o_proj.weight)
        W = self._cache[key]
        s, e = head * self.head_dim, (head + 1) * self.head_dim
        return W[s:e, :] if self.family == "gpt2" else W[:, s:e].T


def capture(model, adapter, enc):
    caps = [None] * adapter.n_layers
    handles = []
    for i in range(adapter.n_layers):
        def make(idx):
            def hook(module, args, kwargs):
                x = args[0] if args else kwargs.get("hidden_states")
                caps[idx] = x.detach().cpu().numpy().astype(np.float64)[0]
            return hook
        handles.append(adapter.attn[i].register_forward_pre_hook(make(i), with_kwargs=True))
    with torch.no_grad():
        out = model(**enc)
    for h in handles:
        h.remove()
    return caps, out.logits[0, -1].detach().cpu().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = Path(args.data) if args.data else root / "data" / "copy_vs_compute.tsv"
    cases = load_cases(data)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    adapter = Adapter(model)
    slug = "qwen" if adapter.family == "qwen" else model_slug(args.model)
    l_star, head = LIFT_HEAD.get(slug, (0, 0))
    print(f"[model] {args.model} family={adapter.family} lift=L{l_star}H{head}", flush=True)

    rng = np.random.default_rng(0)
    content_prof = np.zeros((len(cases), adapter.n_layers))
    content_ls = np.zeros(len(cases))
    ov = np.zeros(len(cases))
    content_ctrl = np.zeros(len(cases))
    for idx, case in enumerate(cases):
        enc = tok(case["compute_prompt"], return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
        del enc["offset_mapping"]
        cue_pos = positions_from_offsets(offsets, find_spans(case["compute_prompt"], case["cue"]))
        tgt = word_token_id(tok, case["target"])
        cue_id = word_token_id(tok, case["cue"][0])
        rand_id = int(rng.integers(0, adapter.u.shape[0]))
        diff = adapter.u[tgt] - adapter.u[cue_id]
        diff_r = adapter.u[tgt] - adapter.u[rand_id]

        caps, _ = capture(model, adapter, enc)
        for l in range(adapter.n_layers):
            content_prof[idx, l] = np.mean([caps[l][p] @ diff for p in cue_pos])
        content_ls[idx] = content_prof[idx, l_star]
        content_ctrl[idx] = np.mean([caps[l_star][p] @ diff_r for p in cue_pos])

        _, _, v = adapter.project_qkv(caps[l_star], l_star)
        g = head // adapter.group
        M = adapter.o_block(l_star, head)
        ov[idx] = np.mean([(v[p, g] @ M) @ diff for p in cue_pos])
        if (idx + 1) % 4 == 0:
            print(f"    [cases] {idx + 1}/{len(cases)}", flush=True)

    mean_profile = content_prof.mean(axis=0)
    mc = float(content_ls.mean()); mo = float(ov.mean()); mcr = float(content_ctrl.mean())
    if mc > 0 and abs(mc) >= 0.5 * abs(mo):
        verdict = "router"
    elif mc <= 0 and mo > 0:
        verdict = "operator"
    else:
        verdict = "mixed"
    flip = None
    for l in range(adapter.n_layers):
        if mean_profile[l] > 0:
            flip = l
            break

    result = {"model": args.model, "family": adapter.family, "lift": [l_star, head],
              "content_l_star": mc, "ov": mo, "content_control": mcr,
              "content_profile": mean_profile.tolist(), "first_cold_layer": flip,
              "verdict": verdict, "n": len(cases)}

    print(f"\n[router/operator] L{l_star}H{head}")
    print(f"  content(l*)={mc:+.4f}  ov={mo:+.4f}  control={mcr:+.4f}")
    print(f"  first layer with content>0 (cue cold-leaning): {flip}")
    print(f"  content profile: {[round(x, 2) for x in mean_profile]}")
    print(f"  verdict: {verdict}")

    out = Path(args.out) if args.out else \
        root / "results" / f"router_operator_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
