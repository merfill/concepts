#!/usr/bin/env python
"""Check experiment 022 for double-normalization of the last state.

Recent ``transformers`` versions return ``hidden_states[-1]`` *after* the final
norm.  Experiment 022 applied the final norm to ``H[:, -1, :]`` once more, so its
``rho_post_norm`` is a double-normalized value and its "last layer" is the
post-norm state.  Here we capture the true pre-norm residual (input to the final
norm), compare the three RDMs directly, and report the corrected numbers.

Run:
    uv run python scripts/check_022_norm.py --model distilgpt2
    uv run python scripts/check_022_norm.py --model Qwen/Qwen2.5-1.5B-Instruct --limit 200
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
from tc.layerwise_readout import find_final_norm
from tc.readout_geometry import rdm_corr
from tc.slot_relations import FRAMES, hellinger_rdm, pairwise_rdm, read_tsv, stimuli_text


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def run(model, tok, texts, norm, weight, bias):
    pre, post, probs = [], [], []
    post_is_normed = None
    for text in texts:
        enc = tok(text, return_tensors="pt")
        captured = []

        def hook(module, args):
            captured.append(args[0][0, -1].detach().float().cpu().numpy())

        handle = norm.register_forward_pre_hook(hook)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        handle.remove()
        pre.append(captured[0])
        h_last = out.hidden_states[-1][0, -1].float().cpu().numpy()
        post.append(h_last)
        probs.append(torch.softmax(out.logits[0, -1].float(), -1).numpy())
        if post_is_normed is None:
            with torch.no_grad():
                raw = torch.as_tensor(h_last) @ weight.T
                if bias is not None:
                    raw = raw + bias
                post_is_normed = bool(torch.allclose(
                    raw, out.logits[0, -1].float(), atol=1e-2))

    pre = np.asarray(pre)
    post = np.asarray(post)
    P = np.asarray(probs)
    D_out = hellinger_rdm(P)
    with torch.no_grad():
        double = norm(torch.as_tensor(post, dtype=torch.float32)).double().cpu().numpy()
        post_from_pre = norm(torch.as_tensor(pre, dtype=torch.float32)).double().cpu().numpy()
    return {
        "n_items": int(len(texts)),
        "hidden_states_last_is_post_norm": post_is_normed,
        "rho_post_from_pre": rdm_corr(pairwise_rdm(post_from_pre, "cosine"), D_out),
        "rho_hidden_last_raw": rdm_corr(pairwise_rdm(post, "cosine"), D_out),
        "rho_double_norm": rdm_corr(pairwise_rdm(double, "cosine"), D_out),
        "rho_pre_norm_true": rdm_corr(pairwise_rdm(pre, "cosine"), D_out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--pos", default="noun")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = Path(args.data) if args.data else root / "data" / "slot_relations.tsv"
    items = [it for it in read_tsv(data) if it["pos"] == args.pos]
    if args.limit:
        items = items[:args.limit]
    frame = FRAMES[args.frame]
    texts = stimuli_text(items, frame)
    print(f"[data] {data}  items={len(texts)}  pos={args.pos}  frame={frame!r}", flush=True)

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

    result = {"model": args.model, "frame": frame, "pos": args.pos, "data": str(data)}
    result.update(run(model, tok, texts, norm, weight, bias))
    print(json.dumps(result, indent=2), flush=True)

    out = Path(args.out) if args.out else \
        root / "results" / f"check_022_norm_{model_slug(args.model)}_{args.pos}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
