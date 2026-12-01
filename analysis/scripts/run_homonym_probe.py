#!/usr/bin/env python
"""Experiment 034: does context separate homonym senses beyond paraphrase?

For each homonym we have four sentences: sense 1 (A) and its paraphrase (A'), sense 2 (B) and its
paraphrase (B').  We take the residual state at the target word per layer and compare cosine
distances: sense change (A-B) vs same-sense paraphrase (A-A', B-B').

Protocol: ``../experiment-034-2026-12-01-homonym-context.md``.

Run:
    uv run python scripts/run_homonym_probe.py --model gpt2-medium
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
from tc.head_attention import find_spans, positions_from_offsets

HOMONYMS = {
    "bank": {
        "A": "He sat on the bank of the river.",
        "A2": "He sat on the bank beside the river.",
        "B": "He went to the bank to deposit his money.",
        "B2": "He went to the bank to deposit the money.",
    },
    "key": {
        "A": "She turned the key in the lock and opened the door.",
        "A2": "She turned the key in the lock and opened the gate.",
        "B": "The song was written in the key of C major.",
        "B2": "The tune was written in the key of C major.",
    },
    "bat": {
        "A": "The bat flew out of the cave at night.",
        "A2": "A bat flew out of the cave in the dark.",
        "B": "He swung the bat and hit the baseball.",
        "B2": "He swung the bat and hit the ball.",
    },
    "match": {
        "A": "He struck a match to light the candle.",
        "A2": "He lit a match to light the candle.",
        "B": "The tennis match lasted three hours.",
        "B2": "The tennis match went on for three hours.",
    },
    "ring": {
        "A": "She wore a gold ring on her finger.",
        "A2": "She had a gold ring on her finger.",
        "B": "The phone will ring when someone calls.",
        "B2": "The phone will ring when somebody calls.",
    },
    "spring": {
        "A": "The flowers bloom every spring.",
        "A2": "The flowers bloom in early spring.",
        "B": "The water flows from a spring in the hills.",
        "B2": "The water comes from a spring in the hills.",
    },
}


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def blocks_of(model):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    return list(model.model.layers)


def get_out(output):
    return output[0] if isinstance(output, tuple) else output


def state_at(model, blocks, tok, text, word):
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
    del enc["offset_mapping"]
    pos = positions_from_offsets(offsets, find_spans(text, [word]))
    if not pos:
        return None
    caps = [None] * len(blocks)
    handles = []
    for i, b in enumerate(blocks):
        def make(idx):
            def hook(module, inp, output):
                caps[idx] = get_out(output).detach().cpu().numpy().astype(np.float64)[0]
            return hook
        handles.append(b.register_forward_hook(make(i)))
    with torch.no_grad():
        model(**enc)
    for h in handles:
        h.remove()
    return [caps[l][pos, :].mean(axis=0) for l in range(len(blocks))]


def cos_dist(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return float("nan")
    return float(1.0 - np.dot(a, b) / denom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    blocks = blocks_of(model)
    nL = len(blocks)
    print(f"[model] {args.model} layers={nL}", flush=True)

    sense = np.full((len(HOMONYMS), nL), np.nan)
    para = np.full((len(HOMONYMS), nL), np.nan)
    names = list(HOMONYMS)
    for i, word in enumerate(names):
        s = HOMONYMS[word]
        st = {k: state_at(model, blocks, tok, s[k], word) for k in ("A", "A2", "B", "B2")}
        if any(v is None for v in st.values()):
            print(f"  [skip] {word}", flush=True)
            continue
        for l in range(nL):
            sense[i, l] = cos_dist(st["A"][l], st["B"][l])
            para[i, l] = 0.5 * (cos_dist(st["A"][l], st["A2"][l])
                                + cos_dist(st["B"][l], st["B2"][l]))
        print(f"  {word}: d_sense(final)={sense[i, -1]:+.3f}"
              f"  d_para(final)={para[i, -1]:+.3f}", flush=True)

    mean_sense = np.nanmean(sense, axis=0)
    mean_para = np.nanmean(para, axis=0)
    diff = mean_sense - mean_para
    half = nL // 2
    verdict = ("context_separates"
               if np.nanmean(diff[half:]) > 0 else "not_beyond_paraphrase")

    result = {
        "model": args.model, "n": int(np.sum(~np.isnan(sense[:, 0]))),
        "mean_sense": mean_sense.tolist(), "mean_para": mean_para.tolist(),
        "diff": diff.tolist(),
        "final_sense": float(mean_sense[-1]), "final_para": float(mean_para[-1]),
        "mid_plus_diff": float(np.nanmean(diff[half:])), "verdict": verdict,
        "per_homonym_final": {w: {"sense": float(sense[i, -1]), "para": float(para[i, -1])}
                              for i, w in enumerate(names)},
    }

    print(f"\n[final] d_sense={result['final_sense']:+.3f} "
          f"d_para={result['final_para']:+.3f}")
    print(f"[layers] mean(d_sense-d_para) over depth:")
    print("  " + " ".join(f"{x:+.2f}" for x in diff))
    print(f"[verdict] {verdict}")

    out = Path(args.out) if args.out else \
        Path(__file__).resolve().parents[1] / "results" / f"homonym_probe_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
