#!/usr/bin/env python
"""Experiment 027, step 5: DLA diagnostics + head+MLP joint ablation.

A. Norm-aware DLA: compare raw head DLA (``r_h . u_t``) with a logit-lens
   counterfactual that adds ``r_h`` at the final site and applies the final
   norm before the unembedding; relate both to the actual ablation dlogit.
   Prediction (N1): LayerNorm (gpt2) shrinks much more than RMSNorm (Qwen).

B. MLP path: per-layer MLP direct logit attribution to the target, and a joint
   ablation of the top MLP layer plus the main writer (antonym only).

Protocol: ``../experiment-027-addendum5-2026-12-01-dla-diagnostics.md``.

Run:
    uv run python scripts/run_dla_diagnostics.py --model gpt2-medium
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
from tc.dla_diagnostics import mlp_dla, shrink_ratio, sign_agreement
from tc.head_attention import find_spans, positions_from_offsets
from tc.ov_analysis import source_contribution, word_token_id

MARKER_CONTROL = {"opposite": "story", "kind": "story", "as": "and"}
CANDIDATES = {
    "gpt2_medium": {"antonym": [(14, 8), (13, 2)], "hypernym": [(15, 7)]},
    "qwen": {"antonym": [(20, 4), (20, 2), (22, 8), (20, 3)], "hypernym": [(23, 3)]},
}
MAIN_WRITER = {"gpt2_medium": (14, 8), "qwen": (20, 4)}
ABL = {}
MLP_ABL = set()


def model_family(model) -> str:
    return "gpt2" if type(model).__name__.startswith("GPT2") else "qwen"


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def load_cases(path):
    with open(path, encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh, delimiter="\t"):
            rel = row["relation"].strip()
            if rel not in {"antonym", "hypernym"}:
                continue
            rows.append({"target": row["target"].strip(), "relation": rel,
                         "compute_prompt": row["compute_prompt"].strip(),
                         "cue": [w.strip() for w in row["cue"].split(",") if w.strip()]})
    return rows


class Adapter:
    def __init__(self, model):
        self.model = model
        self.family = model_family(model)
        if self.family == "gpt2":
            self.blocks = list(model.transformer.h)
            self.n_heads = model.config.n_head
            self.d = model.config.n_embd
            self.final_norm = model.transformer.ln_f
        else:
            self.blocks = list(model.model.layers)
            self.n_heads = model.config.num_attention_heads
            self.d = model.config.hidden_size
            self.final_norm = model.model.norm
        self.attn = [b.attn if self.family == "gpt2" else b.self_attn for b in self.blocks]
        self.mlp = [b.mlp for b in self.blocks]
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

    def o_proj_module(self, i):
        a = self.attn[i]
        return a.c_proj if self.family == "gpt2" else a.o_proj


def install_hooks(adapter, caps, mlp_out, hend):
    handles = []
    for i in range(adapter.n_layers):
        def make_attn(idx):
            def hook(module, args, kwargs):
                x = args[0] if args else kwargs.get("hidden_states")
                caps[idx] = x.detach().cpu().numpy().astype(np.float64)[0]
            return hook
        handles.append(adapter.attn[i].register_forward_pre_hook(
            make_attn(i), with_kwargs=True))

        def make_abl(idx):
            def hook(module, args, kwargs):
                heads = ABL.get(idx)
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
        handles.append(adapter.o_proj_module(i).register_forward_pre_hook(
            make_abl(i), with_kwargs=True))

        def make_mlp(idx):
            def hook(module, inputs, output):
                out = output[0] if isinstance(output, tuple) else output
                mlp_out[idx] = out.detach().cpu().numpy().astype(np.float64)[0, -1]
                if idx in MLP_ABL:
                    z = torch.zeros_like(out)
                    if isinstance(output, tuple):
                        return (z,) + tuple(output[1:])
                    return z
                return None
            return hook
        handles.append(adapter.mlp[i].register_forward_hook(make_mlp(i)))

    def make_norm(module, args, kwargs):
        x = args[0] if args else kwargs.get("hidden_states")
        hend["x"] = x.detach().clone()
    handles.append(adapter.final_norm.register_forward_pre_hook(make_norm, with_kwargs=True))
    return handles


def forward(model, enc, head_abl=None, mlp_abl=None, want_attn=False):
    ABL.clear()
    ABL.update(head_abl or {})
    MLP_ABL.clear()
    MLP_ABL.update(mlp_abl or set())
    with torch.no_grad():
        out = model(**enc, output_attentions=want_attn)
    return out


def head_r(adapter, caps, A, layer, head, x_cue_pos=None):
    T = caps[layer].shape[0]
    q, k, v = adapter.project_qkv(caps[layer], layer)
    g = head // adapter.group
    a_last = A[layer][head, -1, :]
    ctx = a_last @ v[:, g, :]
    return ctx @ adapter.o_block(layer, head)


def norm_aware_dla(norm_module, hend, r, u_t):
    h = hend["x"]
    dtype = h.dtype
    dev = h.device
    if h.dim() == 3:
        h_last = h[:, -1, :]
    else:
        h_last = h[-1:, :]
    r_t = torch.tensor(r, dtype=dtype, device=dev).reshape(h_last.shape)
    with torch.no_grad():
        base = norm_module(h_last).reshape(-1).cpu().numpy().astype(np.float64)
        with_r = norm_module(h_last + r_t).reshape(-1).cpu().numpy().astype(np.float64)
    return float((with_r - base) @ u_t)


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
    print(f"[data] {data}  cases={len(cases)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    adapter = Adapter(model)
    slug = "qwen" if adapter.family == "qwen" else model_slug(args.model)
    cands = CANDIDATES.get(slug, {})
    print(f"[model] {args.model} family={adapter.family} layers={adapter.n_layers} "
          f"heads={adapter.n_heads} d={adapter.d}", flush=True)

    caps = {i: None for i in range(adapter.n_layers)}
    mlp_out = {i: None for i in range(adapter.n_layers)}
    hend = {"x": None}
    handles = install_hooks(adapter, caps, mlp_out, hend)

    # --- per-case: baseline capture, candidates raw/norm-aware/ablation, MLP DLA ---
    per_case = []
    for idx, case in enumerate(cases):
        enc = tok(case["compute_prompt"], return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
        del enc["offset_mapping"]
        cue_pos = positions_from_offsets(offsets, find_spans(case["compute_prompt"], case["cue"]))
        tgt_id = word_token_id(tok, case["target"])
        base = forward(model, enc, want_attn=True)
        A = {i: a[0].detach().cpu().numpy() for i, a in enumerate(base.attentions)}
        base_logits = base.logits[0, -1].detach().cpu().numpy().astype(np.float64)
        mlp_dla_profile = {l: mlp_dla(mlp_out[l], adapter.u[tgt_id])
                           for l in range(adapter.n_layers)}
        cand_metrics = {}
        for (l, h) in cands.get(case["relation"], []):
            if l >= adapter.n_layers:
                continue
            r = head_r(adapter, caps, A, l, h)
            raw = float(r @ adapter.u[tgt_id])
            naware = norm_aware_dla(adapter.final_norm, hend, r, adapter.u[tgt_id])
            abl = forward(model, enc, head_abl={l: {h}})
            abl_logits = abl.logits[0, -1].detach().cpu().numpy().astype(np.float64)
            cand_metrics[(l, h)] = {"raw": raw, "norm_aware": naware,
                                    "ablation": float(abl_logits[tgt_id] - base_logits[tgt_id])}
        per_case.append({"relation": case["relation"], "target": case["target"],
                         "base": base_logits, "mlp_dla": mlp_dla_profile,
                         "cand": cand_metrics, "enc": enc, "tgt_id": tgt_id})
        if (idx + 1) % 5 == 0:
            print(f"    [cases] {idx + 1}/{len(cases)}", flush=True)

    # --- A: candidate summary ---
    summary_a = {}
    for rel in ("antonym", "hypernym"):
        for (l, h) in cands.get(rel, []):
            raws, naw, abl = [], [], []
            for c in per_case:
                if c["relation"] != rel or (l, h) not in c["cand"]:
                    continue
                m = c["cand"][(l, h)]
                raws.append(m["raw"]); naw.append(m["norm_aware"]); abl.append(m["ablation"])
            if not raws:
                continue
            summary_a[str((l, h))] = {
                "relation": rel, "n": len(raws),
                "raw": float(np.mean(raws)),
                "norm_aware": float(np.mean(naw)),
                "ablation": float(np.mean(abl)),
                "ratio": shrink_ratio(np.mean(raws), np.mean(naw)),
                "sign_raw_abl": sign_agreement(raws, abl),
                "sign_norm_abl": sign_agreement(naw, abl),
            }

    # --- B: MLP profile + joint ablation (antonym only) ---
    ant_cases = [i for i, c in enumerate(per_case) if c["relation"] == "antonym"]
    mlp_profile = []
    for l in range(adapter.n_layers):
        vals = [per_case[i]["mlp_dla"][l] for i in ant_cases]
        mlp_profile.append(float(np.mean(vals)))
    lstar = int(np.argmax(np.abs(mlp_profile)))
    writer = MAIN_WRITER.get(slug, (None, None))
    rng = np.random.default_rng(args.seed)
    other_layers = [l for l in range(adapter.n_layers) if l != lstar]
    lrand = int(rng.choice(other_layers)) if other_layers else lstar
    joint = {}
    for cfg_name, head_abl, mlp_set in [
        ("writer", {writer[0]: {writer[1]}} if writer[0] is not None else {}, set()),
        ("mlp_top", {}, {lstar}),
        ("mlp_rand", {}, {lrand}),
        ("writer+mlp_top", {writer[0]: {writer[1]}} if writer[0] is not None else {}, {lstar}),
        ("writer+mlp_rand", {writer[0]: {writer[1]}} if writer[0] is not None else {}, {lrand}),
    ]:
        vals = []
        for i in ant_cases:
            c = per_case[i]
            out = forward(model, c["enc"], head_abl=head_abl, mlp_abl=mlp_set)
            abl_logits = out.logits[0, -1].detach().cpu().numpy().astype(np.float64)
            vals.append(float(abl_logits[c["tgt_id"]] - c["base"][c["tgt_id"]]))
        joint[cfg_name] = {"mean_dlogit": float(np.mean(vals)) if vals else float("nan"),
                           "n": len(vals)}

    for h in handles:
        h.remove()

    result = {"model": args.model, "family": adapter.family,
              "n_cases": len(cases),
              "A_dla": summary_a,
              "B_mlp": {"mlp_profile": mlp_profile, "lstar": lstar,
                        "lrand": lrand, "writer": list(writer), "joint": joint}}

    print("\n[A] raw vs norm-aware vs ablation (per candidate head)")
    for head, s in summary_a.items():
        print(f"  {head:12s} {s['relation']:8s} raw={s['raw']:+.3f}"
              f" norm={s['norm_aware']:+.3f} ratio={s['ratio']:+.2f}"
              f" abl={s['ablation']:+.3f}"
              f" sign(raw,abl)={s['sign_raw_abl']:.2f}"
              f" sign(norm,abl)={s['sign_norm_abl']:.2f}")
    print(f"\n[B] MLP-DLA profile (antonym); lstar={lstar} lrand={lrand} writer={writer}")
    print(f"  per-layer MLP-DLA: {[round(x, 2) for x in mlp_profile]}")
    for name, d in joint.items():
        print(f"  {name:16s} dlogit={d['mean_dlogit']:+.3f} (n={d['n']})")

    out = Path(args.out) if args.out else \
        root / "results" / f"dla_diagnostics_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
