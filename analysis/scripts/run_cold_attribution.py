#!/usr/bin/env python
"""Experiment 027, step 7: what raises the antonym answer (" cold").

A. Per-layer sublayer ablation: zero the attention-sublayer output or the MLP
   output at one layer, measure dP(" cold").
B. At the best attention layer: per-head ablation (who lifts cold), plus
   attention-to-cue and OV(cue->cold) / OV(cue->cue) for the top heads.
C. Best MLP layer: MLP direct logit attribution to cold.

Protocol: ``../experiment-027-addendum7-2026-12-01-cold-lift-attribution.md``.

Run:
    uv run python scripts/run_cold_attribution.py --model gpt2-medium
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
from tc.cold_attribution import argmax_abs, p_of, softmax_full, specificity
from tc.head_attention import find_spans, positions_from_offsets
from tc.layerwise_readout import find_final_norm, js
from tc.ov_analysis import source_attention, source_contribution, word_token_id

ABL_ATTN = set()
ABL_MLP = set()
ABL_HEAD = {}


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
        self.mlp = [b.mlp for b in self.blocks]
        self.head_dim = self.d // self.n_heads
        self.n_kv = (self.n_heads if self.family == "gpt2"
                     else getattr(model.config, "num_key_value_heads", self.n_heads))
        self.group = self.n_heads // self.n_kv
        self.n_layers = len(self.blocks)
        self.final_norm = find_final_norm(model)
        self.u = model.lm_head.weight.detach().cpu().numpy().astype(np.float64)
        self._cache = {}

    def _np(self, t):
        return t.detach().cpu().numpy().astype(np.float64)

    def o_proj(self, i):
        return self.attn[i].c_proj if self.family == "gpt2" else self.attn[i].o_proj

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


def install_hooks(adapter, mlp_out):
    handles = []
    for i in range(adapter.n_layers):
        def make_sub(idx, is_mlp):
            def hook(module, inp, output):
                tensor = output[0] if isinstance(output, tuple) else output
                if is_mlp:
                    mlp_out[idx] = tensor.detach().cpu().numpy().astype(np.float64)[0, -1]
                active = (idx in ABL_MLP) if is_mlp else (idx in ABL_ATTN)
                if not active:
                    return None
                z = torch.zeros_like(tensor)
                if isinstance(output, tuple):
                    return (z,) + tuple(output[1:])
                return z
            return hook
        handles.append(adapter.mlp[i].register_forward_hook(make_sub(i, True)))
        handles.append(adapter.o_proj(i).register_forward_hook(make_sub(i, False)))

        def make_head(idx):
            def hook(module, args, kwargs):
                heads = ABL_HEAD.get(idx)
                if not heads:
                    return None
                x = args[0] if args else kwargs.get("input")
                y = x.clone()
                for h in heads:
                    s, e = h * adapter.head_dim, (h + 1) * adapter.head_dim
                    y[..., s:e] = 0.0
                if args:
                    return (y,) + tuple(args[1:]), kwargs
                nk = dict(kwargs); nk["input"] = y; return args, nk
            return hook
        handles.append(adapter.o_proj(i).register_forward_pre_hook(
            make_head(i), with_kwargs=True))
    return handles


def forward(model, enc, attn_layers=None, mlp_layers=None, head_abl=None,
            want_attn=False, attn_caps=None):
    ABL_ATTN.clear(); ABL_ATTN.update(attn_layers or set())
    ABL_MLP.clear(); ABL_MLP.update(mlp_layers or set())
    ABL_HEAD.clear(); ABL_HEAD.update(head_abl or {})
    tmp = []
    if attn_caps is not None:
        for i in range(len(model_blocks)):
            def make(idx):
                def hook(module, args, kwargs):
                    x = args[0] if args else kwargs.get("hidden_states")
                    attn_caps[idx] = x.detach().cpu().numpy().astype(np.float64)[0]
                return hook
            tmp.append(model_blocks[i].register_forward_pre_hook(make(i), with_kwargs=True))
    with torch.no_grad():
        out = model(**enc, output_attentions=want_attn)
    for h in tmp:
        h.remove()
    return out


def main():
    global model_blocks
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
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
    adapter = Adapter(model)
    model_blocks = adapter.blocks
    nL = adapter.n_layers
    print(f"[model] {args.model} family={adapter.family} layers={nL}", flush=True)

    mlp_out = {i: None for i in range(nL)}
    handles = install_hooks(adapter, mlp_out)

    # --- A: sublayer profile per layer (dP and global JS) ---
    attn_prof = np.zeros((len(cases), nL))
    mlp_prof = np.zeros((len(cases), nL))
    attn_js = np.zeros((len(cases), nL))
    mlp_js = np.zeros((len(cases), nL))
    encs, tgts, cues = [], [], []
    for idx, case in enumerate(cases):
        enc = tok(case["compute_prompt"], return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
        del enc["offset_mapping"]
        tgt = word_token_id(tok, case["target"])
        cue_pos = positions_from_offsets(offsets, find_spans(case["compute_prompt"], case["cue"]))
        base = forward(model, enc).logits[0, -1].detach().cpu().numpy().astype(np.float64)
        base_p = p_of(base, tgt)
        base_probs = softmax_full(base)
        for l in range(nL):
            la = forward(model, enc, attn_layers={l}).logits[0, -1].detach().cpu().numpy()
            lm = forward(model, enc, mlp_layers={l}).logits[0, -1].detach().cpu().numpy()
            attn_prof[idx, l] = p_of(la, tgt) - base_p
            mlp_prof[idx, l] = p_of(lm, tgt) - base_p
            attn_js[idx, l] = js(base_probs, softmax_full(la))
            mlp_js[idx, l] = js(base_probs, softmax_full(lm))
        encs.append(enc); tgts.append(tgt); cues.append((case, cue_pos))
        if (idx + 1) % 4 == 0:
            print(f"    [A] {idx + 1}/{len(cases)}", flush=True)

    mean_attn = attn_prof.mean(axis=0)
    mean_mlp = mlp_prof.mean(axis=0)
    spec_attn = np.array([np.nanmean([specificity(attn_prof[i, l], attn_js[i, l])
                                      for i in range(len(cases))]) for l in range(nL)])
    spec_mlp = np.array([np.nanmean([specificity(mlp_prof[i, l], mlp_js[i, l])
                                     for i in range(len(cases))]) for l in range(nL)])
    l_att = nL // 2 + argmax_abs(mean_attn[nL // 2:])
    l_mlp = nL // 2 + argmax_abs(mean_mlp[nL // 2:])

    # --- B: per-head at l_att; OV + attention; ---
    head_dp = np.zeros((len(cases), adapter.n_heads))
    head_attn_cue = np.zeros((len(cases), adapter.n_heads))
    head_ov_cold = np.zeros((len(cases), adapter.n_heads))
    head_ov_cue = np.zeros((len(cases), adapter.n_heads))
    mlp_dla = np.zeros(len(cases))
    for idx in range(len(cases)):
        enc, tgt = encs[idx], tgts[idx]
        case, cue_pos = cues[idx]
        base = forward(model, enc).logits[0, -1].detach().cpu().numpy().astype(np.float64)
        base_p = p_of(base, tgt)
        for h in range(adapter.n_heads):
            ph = p_of(forward(model, enc, head_abl={l_att: {h}}).logits[0, -1].numpy(), tgt)
            head_dp[idx, h] = ph - base_p
        # capture for OV
        attn_caps = {i: (None if i != l_att else None) for i in range(nL)}
        caps = {}
        out = forward(model, enc, want_attn=True, attn_caps=caps)
        A = out.attentions[l_att][0].detach().cpu().numpy()
        _, _, v = adapter.project_qkv(caps[l_att], l_att)
        u_cold = adapter.u[tgt]
        u_cue = adapter.u[word_token_id(tok, case["cue"][0])]
        for h in range(adapter.n_heads):
            g = h // adapter.group
            a_last = A[h, -1, :]
            M = adapter.o_block(l_att, h)
            head_attn_cue[idx, h] = source_attention(a_last, cue_pos)
            head_ov_cold[idx, h] = source_contribution(a_last, v[:, g, :], cue_pos, M, u_cold)
            head_ov_cue[idx, h] = source_contribution(a_last, v[:, g, :], cue_pos, M, u_cue)
        if mlp_out[l_mlp] is not None:
            mlp_dla[idx] = float(mlp_out[l_mlp] @ u_cold)
        if (idx + 1) % 4 == 0:
            print(f"    [B] {idx + 1}/{len(cases)}", flush=True)

    for h in handles:
        h.remove()

    mean_head_dp = head_dp.mean(axis=0)
    order = np.argsort(-np.abs(mean_head_dp))[:3]
    top_heads = [{"head": int(h), "dp": float(mean_head_dp[h]),
                  "attn_cue": float(head_attn_cue[:, h].mean()),
                  "ov_cold": float(head_ov_cold[:, h].mean()),
                  "ov_cue": float(head_ov_cue[:, h].mean())} for h in order]

    result = {
        "model": args.model, "family": adapter.family, "n": len(cases),
        "sublayers": {
            "attn_dp": mean_attn.tolist(), "mlp_dp": mean_mlp.tolist(),
            "attn_js": attn_js.mean(axis=0).tolist(), "mlp_js": mlp_js.mean(axis=0).tolist(),
            "spec_attn": spec_attn.tolist(), "spec_mlp": spec_mlp.tolist(),
            "l_att": int(l_att), "l_mlp": int(l_mlp),
            "attn_at_l_att": float(mean_attn[l_att]),
            "mlp_at_l_mlp": float(mean_mlp[l_mlp]),
        },
        "heads_at_l_att": {"layer": int(l_att), "top": top_heads,
                           "mean_dp_all": mean_head_dp.tolist()},
        "mlp_dla_at_l_mlp": float(mlp_dla.mean()),
    }

    print(f"\n[A] sublayers (choice by specificity dP/JS): l_att={l_att} "
          f"dP_attn={mean_attn[l_att]:+.3f} JS={attn_js[:, l_att].mean():.4f} "
          f"spec={spec_attn[l_att]:+.2f} | l_mlp={l_mlp} "
          f"dP_mlp={mean_mlp[l_mlp]:+.3f} JS={mlp_js[:, l_mlp].mean():.4f} "
          f"spec={spec_mlp[l_mlp]:+.2f}")
    print(f"  attn spec profile: {[round(x, 2) for x in spec_attn]}")
    print(f"  mlp  spec profile: {[round(x, 2) for x in spec_mlp]}")
    print(f"\n[B] heads at L{l_att} (top by |dP|):")
    for t in top_heads:
        print(f"  H{t['head']}: dP={t['dp']:+.3f} attn_cue={t['attn_cue']:.3f}"
              f" OV(cue->cold)={t['ov_cold']:+.3f} OV(cue->cue)={t['ov_cue']:+.3f}")
    print(f"\n[C] MLP L{l_mlp}: dP={mean_mlp[l_mlp]:+.3f} MLP-DLA(cold)={result['mlp_dla_at_l_mlp']:+.3f}")

    out = Path(args.out) if args.out else \
        root / "results" / f"cold_attribution_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
