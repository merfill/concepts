#!/usr/bin/env python
"""Experiment 027, step 2: OV analysis of relation / copy heads.

For each case we run the compute prompt, a marker-control prompt (neutral
marker) and a copy prompt with ``output_attentions=True`` and a forward pre-hook
on every attention block to capture its *normalized input*.  From the input and
the OV weights we recompute per head:

  * ``DLA(t)``  - direct logit attribution of the head to the target token;
  * ``cue``     - logit contribution routed from the cue positions;
  * ``copy``    - same, from the target position to the target token (copy frame).

Then we compare candidate heads to the pool of all heads (percentile), to the
marker control, and correlate the OV write with the attention delta.

Protocol: ``../experiment-027-addendum3-2026-12-01-ov-analysis.md``.

Run:
    uv run python scripts/run_ov_analysis.py --model gpt2-medium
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
from tc.controls import spearman
from tc.head_attention import find_spans, positions_from_offsets
from tc.ov_analysis import (
    logit_contribution,
    percentile_rank,
    source_attention,
    source_contribution,
    word_token_id,
)

MARKER_CONTROL = {"opposite": "story", "kind": "story", "as": "and"}
CANDIDATES = {
    "qwen": {
        "antonym": [(20, 3), (20, 4), (20, 2), (22, 8)],
        "hypernym": [(23, 3), (16, 4), (8, 6)],
    },
    "gpt2_medium": {
        "antonym": [(14, 8), (13, 2), (19, 1)],
        "hypernym": [(12, 14), (15, 8), (14, 8)],
    },
}
COPY_CANDIDATES = {
    "qwen": [(16, 4), (10, 11)],
    "gpt2_medium": [(14, 8), (17, 12), (13, 5)],
}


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
                "target": row["target"].strip(),
                "relation": rel,
                "compute_prompt": row["compute_prompt"].strip(),
                "cue": [w.strip() for w in row["cue"].split(",") if w.strip()],
                "marker": [w.strip() for w in row["marker"].split(",") if w.strip()],
            })
    return rows


class HeadAdapter:
    """Architecture adapter: attention layers, per-head QKV and W_O blocks."""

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

    def _np(self, tensor):
        return tensor.detach().cpu().numpy().astype(np.float64)

    def project_qkv(self, x, layer):
        key = ("qkv", layer)
        if key not in self._cache:
            a = self.layers[layer]
            if self.family == "gpt2":
                self._cache[key] = (self._np(a.c_attn.weight), self._np(a.c_attn.bias))
            else:
                self._cache[key] = (
                    self._np(a.q_proj.weight), self._np(a.q_proj.bias),
                    self._np(a.k_proj.weight), self._np(a.k_proj.bias),
                    self._np(a.v_proj.weight), self._np(a.v_proj.bias),
                )
        T = x.shape[0]
        if self.family == "gpt2":
            W, b = self._cache[key]
            qkv = x @ W + b
            q, k, v = qkv[:, :self.d], qkv[:, self.d:2 * self.d], qkv[:, 2 * self.d:]
        else:
            Wq, bq, Wk, bk, Wv, bv = self._cache[key]
            q = x @ Wq.T + bq
            k = x @ Wk.T + bk
            v = x @ Wv.T + bv
        q = q.reshape(T, self.n_heads, self.head_dim)
        k = k.reshape(T, self.n_kv, self.head_dim)
        v = v.reshape(T, self.n_kv, self.head_dim)
        return q, k, v

    def o_block(self, layer, head):
        key = ("o", layer)
        if key not in self._cache:
            a = self.layers[layer]
            self._cache[key] = self._np(a.c_proj.weight if self.family == "gpt2"
                                        else a.o_proj.weight)
        W = self._cache[key]
        s, e = head * self.head_dim, (head + 1) * self.head_dim
        if self.family == "gpt2":
            return W[s:e, :]
        return W[:, s:e].T

    def o_proj_module(self, layer):
        a = self.layers[layer]
        return a.c_proj if self.family == "gpt2" else a.o_proj


def head_metrics(adapter, x, att_layer, cue_pos, tgt_pos):
    """Per (layer, head) contributions for one forward, last query position."""
    out = {}
    T = x.shape[0]
    q, k, v = adapter.project_qkv(x, adapter._current_layer)
    a = att_layer  # (n_heads, T, T)
    for h in range(adapter.n_heads):
        g = h // adapter.group
        a_last = a[h, -1, :]
        Vg = v[:, g, :]
        M = adapter.o_block(adapter._current_layer, h)
        ctx = a_last @ Vg
        dla = logit_contribution(ctx @ M, adapter.u[adapter._tgt_id])
        cue = source_contribution(a_last, Vg, cue_pos, M,
                                  adapter.u[adapter._tgt_id])
        cue_attn = source_attention(a_last, cue_pos)
        copy = (source_contribution(a_last, Vg, tgt_pos, M,
                                    adapter.u[adapter._tgt_id])
                if tgt_pos else float("nan"))
        out[(adapter._current_layer, h)] = {
            "dla": dla, "cue": cue, "cue_attn": cue_attn, "copy": copy}
    return out


def run_case(adapter, tok, model, text, cue_words, tgt_id, tgt_words,
             caps, ocaps, gate):
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
    cue_pos = positions_from_offsets(offsets, find_spans(text, cue_words))
    tgt_pos = positions_from_offsets(offsets, find_spans(text, tgt_words))
    for k in caps:
        caps[k] = None
        ocaps[k] = None
    adapter._tgt_id = tgt_id
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    A = out.attentions
    caps_now = {i: caps[i] for i in range(len(caps)) if caps[i] is not None}
    metrics = {}
    for i, x_t in caps_now.items():
        adapter._current_layer = i
        x = x_t[0].detach().cpu().numpy().astype(np.float64)
        if gate is not None and gate["done"] < 1 and ocaps[i] is not None:
            q, k, v = adapter.project_qkv(x, i)
            A_i = A[i][0].detach().cpu().numpy()
            actual = ocaps[i][0][-1].detach().cpu().numpy().astype(np.float64)
            dh = adapter.head_dim
            for h in range(adapter.n_heads):
                g = h // adapter.group
                ctx = A_i[h, -1, :] @ v[:, g, :]
                diff = float(np.max(np.abs(ctx - actual[h * dh:(h + 1) * dh])))
                gate["max_diff"] = max(gate["max_diff"], diff)
        metrics.update(head_metrics(adapter, x, A[i][0].detach().cpu().numpy(),
                                    cue_pos, tgt_pos))
    if gate is not None:
        gate["done"] += 1
    return metrics


def summarize(adapter, records, family, slug):
    rels = defaultdict(lambda: defaultdict(list))
    copy_rels = defaultdict(lambda: defaultdict(list))
    for rec in records:
        rel = rec["relation"]
        for head, m in rec["compute"].items():
            rels[rel][head].append(("compute", m))
        for head, m in rec["control"].items():
            rels[rel][head].append(("control", m))
        for head, m in rec["copy"].items():
            copy_rels[rel][head].append(m["copy"])

    def means(rel, field, cond):
        out = {}
        for head, vals in rels[rel].items():
            v = [m[field] for c, m in vals if c == cond]
            if v:
                out[head] = float(np.mean(v))
        return out

    result = {"relations": {}}
    for rel in rels:
        dla = means(rel, "dla", "compute")
        cue = means(rel, "cue", "compute")
        dla_ctrl = means(rel, "dla", "control")
        cue_ctrl = means(rel, "cue", "control")
        cue_attn = means(rel, "cue_attn", "compute")
        cue_attn_ctrl = means(rel, "cue_attn", "control")
        heads = list(dla)

        dla_pool = np.asarray([dla[h] for h in heads])
        cue_pool = np.asarray([cue[h] for h in heads])
        delta_attn = {h: cue_attn.get(h, np.nan) - cue_attn_ctrl.get(h, np.nan)
                      for h in heads}
        delta_vec = np.asarray([delta_attn[h] for h in heads])
        cue_vec = np.asarray([cue[h] for h in heads])
        delta_corr = spearman(delta_vec, cue_vec)

        def top(d, k=5):
            return [{"layer": h[0], "head": h[1], "value": float(d[h])}
                    for h in sorted(d, key=lambda z: -d[z])[:k]]

        cands = CANDIDATES.get(slug, {}).get(rel, [])
        cand_rows = []
        for head in cands:
            if head not in dla:
                continue
            cand_rows.append({
                "head": list(head),
                "dla": dla[head],
                "dla_percentile": percentile_rank(dla[head], dla_pool),
                "cue": cue[head],
                "cue_percentile": percentile_rank(cue[head], cue_pool),
                "dla_ctrl": dla_ctrl.get(head, float("nan")),
                "cue_ctrl": cue_ctrl.get(head, float("nan")),
                "delta_attn": delta_attn[head],
            })
        result["relations"][rel] = {
            "n_cases": sum(1 for rec in records if rec["relation"] == rel),
            "top_dla": top(dla),
            "top_cue": top(cue),
            "delta_vs_cue_spearman": delta_corr,
            "candidates": cand_rows,
        }

    copy_result = {}
    for rel in copy_rels:
        cp = {h: float(np.mean(v)) for h, v in copy_rels[rel].items()}
        pool = np.asarray(list(cp.values()))
        heads = COPY_CANDIDATES.get(slug, [])
        copy_result[rel] = {
            "top_copy": [{"layer": h[0], "head": h[1], "value": float(cp[h])}
                         for h in sorted(cp, key=lambda z: -cp[z])[:5]],
            "candidates": [{"head": list(h), "copy": cp[h],
                            "percentile": percentile_rank(cp[h], pool)}
                           for h in heads if h in cp],
        }
    result["copy"] = copy_result
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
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
    adapter = HeadAdapter(model)
    slug = "qwen" if adapter.family == "qwen" else model_slug(args.model)
    print(f"[model] {args.model}  family={adapter.family} "
          f"layers={adapter.n_layers} heads={adapter.n_heads} "
          f"kv={adapter.n_kv} d={adapter.d}", flush=True)

    caps = {i: None for i in range(adapter.n_layers)}
    ocaps = {i: None for i in range(adapter.n_layers)}
    handles = []
    for i, mod in enumerate(adapter.layers):
        def make(idx):
            def hook(module, args, kwargs):
                if args:
                    caps[idx] = args[0]
                else:
                    caps[idx] = kwargs.get("hidden_states")
            return hook
        handles.append(mod.register_forward_pre_hook(make(i), with_kwargs=True))

        def make_o(idx):
            def hook(module, args, kwargs):
                if args:
                    ocaps[idx] = args[0]
                else:
                    ocaps[idx] = kwargs.get("input")
            return hook
        handles.append(adapter.o_proj_module(i).register_forward_pre_hook(
            make_o(i), with_kwargs=True))

    gate = {"max_diff": 0.0, "done": 0}
    records = []
    for idx, case in enumerate(cases):
        control = replace_words(case["compute_prompt"], MARKER_CONTROL)
        tgt_id = word_token_id(tok, case["target"])
        copy_text = f"When we say {case['target']}, we mean"
        rec = {"relation": case["relation"], "target": case["target"]}
        try:
            rec["compute"] = run_case(adapter, tok, model, case["compute_prompt"],
                                      case["cue"], tgt_id, [case["target"]],
                                      caps, ocaps, gate if idx == 0 else None)
            rec["control"] = run_case(adapter, tok, model, control,
                                      case["cue"], tgt_id, [case["target"]],
                                      caps, ocaps, None)
            rec["copy"] = run_case(adapter, tok, model, copy_text,
                                   case["cue"], tgt_id, [case["target"]],
                                   caps, ocaps, None)
        except Exception as exc:  # pragma: no cover
            print(f"  [skip] {case['target']}: {exc}", flush=True)
            continue
        records.append(rec)
        if (idx + 1) % 5 == 0:
            print(f"    [cases] {idx + 1}/{len(cases)}", flush=True)

    for h in handles:
        h.remove()

    print(f"[gate] max |A_recomputed - A_model| = {gate['max_diff']:.2e}", flush=True)
    summary = summarize(adapter, records, adapter.family, slug)
    result = {"model": args.model, "family": adapter.family, "data": str(data),
              "gate_max_diff": gate["max_diff"], "summary": summary}

    print("\n[relations] top OV heads (compute, target logit)")
    for rel, s in summary["relations"].items():
        print(f"  {rel}: delta_vs_cue rho={s['delta_vs_cue_spearman']:+.2f}")
        print(f"    top cue-write: {s['top_cue']}")
        for c in s["candidates"]:
            print(f"    {c['head']}: cue={c['cue']:+.4f}"
                  f"(p{c['cue_percentile']:.2f})"
                  f" dla={c['dla']:+.4f}(p{c['dla_percentile']:.2f})"
                  f" ctrl cue={c['cue_ctrl']:+.4f} dla={c['dla_ctrl']:+.4f}")
    print("\n[copy] top copy-write heads")
    for rel, s in summary["copy"].items():
        print(f"  {rel}: {s['top_copy']}")
        for c in s["candidates"]:
            print(f"    {c['head']}: copy={c['copy']:+.4f}(p{c['percentile']:.2f})")

    out = Path(args.out) if args.out else \
        root / "results" / f"ov_analysis_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
