#!/usr/bin/env python
"""Experiment 026: layerwise token-distribution dynamics.

For every word we read the logit-lens distribution at each layer
``p_l = softmax(W_U N(h_l))`` and describe how it evolves toward the real
output ``p_L``: convergence, step changes, entropy/support, relation signal,
hidden/output equivalence, dominant tokens, and sublayer (attention vs MLP)
probes.  The last layer is the reference: only there the lens equals the true
output.

Protocol: ``../experiment-026-2026-11-30-layerwise-distribution-dynamics.md``.

Run:
    uv run python scripts/run_layerwise_dynamics.py --model distilgpt2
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
from wordfreq import zipf_frequency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tc.human_norms import add_zipf, load_hyperlex
from tc.layerwise_readout import (
    curve_mean,
    curve_spearman,
    entropy,
    equivalence_curve,
    find_final_norm,
    hidden_distance_layers,
    js,
    layer_norm_stats,
    lens_distributions,
    lens_sequence,
    pair_distance_layers,
    relation_analysis,
    standardize_layer,
    token_stats,
    topk_indices,
    topk_overlap,
)
from tc.pair_readout import word_tokens
from tc.simlex import load_simlex
from tc.slot_relations import FRAMES


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def unique_words(pairs) -> list[str]:
    seen, out = set(), []
    for pair in pairs:
        for word in (pair["word1"], pair["word2"]):
            if word not in seen:
                seen.add(word)
                out.append(word)
    return out


def word_id(tok, word: str) -> int:
    ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    return int(ids[0]) if ids else -1


def collect(model, tok, words, frame, norm, weight, bias, k, examples=(),
            want_sparse=True, want_hidden=True, want_steps=True,
            want_entropy=True, want_overlap=True, want_tokens=True, label=""):
    """Forward every word once; per-layer lensed distributions, curves and token stats."""
    n = len(words)
    convergence, steps, entropies, overlaps, hidden = [], [], [], [], []
    sparse, p_own, rank_own, top1_own, p_frame = [], [], [], [], []
    example_tops = {w: [] for w in examples}
    n_layers = None
    frame_id = None
    for i, word in enumerate(words):
        enc = tok(frame.format(x=word), return_tensors="pt")
        if frame_id is None:
            frame_id = int(enc["input_ids"][0, -1])
        own_id = word_id(tok, word)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        h = np.stack([s[0, -1, :].float().cpu().numpy() for s in out.hidden_states])
        if n_layers is None:
            n_layers = int(h.shape[0])
        if want_hidden:
            hidden.append(h)
        P = lens_sequence(h, out.logits[0, -1].float(), norm, weight, bias)
        final = P[-1]
        convergence.append([js(P[l], final) for l in range(n_layers)])
        if want_steps:
            steps.append([js(P[l], P[l + 1]) for l in range(n_layers - 1)])
        if want_entropy:
            entropies.append([entropy(P[l]) for l in range(n_layers)])
        if want_tokens:
            stats = [token_stats(P[l], own_id, frame_id) for l in range(n_layers)]
            p_own.append([s["p_own"] for s in stats])
            rank_own.append([s["rank_own"] for s in stats])
            top1_own.append([s["top1_own"] for s in stats])
            p_frame.append([s["p_frame"] for s in stats])
        if word in example_tops:
            rows = []
            for l in range(n_layers):
                top = np.argsort(-P[l])[:6]
                rows.append([(tok.decode([int(j)]).strip(), float(P[l][j]))
                             for j in top])
            example_tops[word] = rows
        if want_sparse or want_overlap:
            rows = []
            for l in range(n_layers):
                idx = topk_indices(P[l], k)
                rows.append((idx, P[l][idx].astype(np.float64)))
            if want_overlap:
                overlaps.append([topk_overlap(rows[l][0], rows[l + 1][0])
                                 for l in range(n_layers - 1)])
            if want_sparse:
                sparse.append(rows)
        del P
        if label and (i + 1) % 200 == 0:
            print(f"    [{label}] {i + 1}/{n}", flush=True)

    result = {
        "n_words": n,
        "n_layers": n_layers,
        "convergence": np.asarray(convergence, dtype=np.float64),
    }
    if want_hidden:
        result["hidden"] = np.stack(hidden)
    if want_steps:
        result["steps"] = np.asarray(steps, dtype=np.float64)
    if want_entropy:
        result["entropy"] = np.asarray(entropies, dtype=np.float64)
    if want_overlap:
        result["overlap"] = np.asarray(overlaps, dtype=np.float64)
    if want_tokens:
        result["tokens"] = {
            "p_own": np.asarray(p_own, dtype=np.float64),
            "rank_own": np.asarray(rank_own, dtype=np.float64),
            "top1_own": np.asarray(top1_own, dtype=np.float64),
            "p_frame": np.asarray(p_frame, dtype=np.float64),
        }
    if want_sparse:
        result["sparse"] = sparse
    if example_tops:
        result["examples"] = example_tops
    return result


def pair_indices(pairs, words):
    index = {w: i for i, w in enumerate(words)}
    return [(index[p["word1"]], index[p["word2"]]) for p in pairs]


def pair_controls(pairs, tok):
    return [np.asarray(v, dtype=np.float64) for v in (
        [zipf_frequency(p["word1"], "en") for p in pairs],
        [zipf_frequency(p["word2"], "en") for p in pairs],
        [len(p["word1"]) for p in pairs],
        [len(p["word2"]) for p in pairs],
        [word_tokens(tok, p["word1"]) for p in pairs],
        [word_tokens(tok, p["word2"]) for p in pairs],
    )]


def build_dist_layers(data, idx_pairs):
    sparse = data["sparse"]
    n_pairs, n_layers = len(idx_pairs), data["n_layers"]
    D = np.zeros((n_pairs, n_layers), dtype=np.float64)
    for r, (i, j) in enumerate(idx_pairs):
        D[r] = pair_distance_layers(sparse[i], sparse[j])
    return D


def build_hidden_dist(data, idx_pairs, metric):
    hidden = data.get("hidden")
    if hidden is None:
        return None
    if metric == "std_euclid":
        source = np.stack([standardize_layer(hidden[:, l, :])
                           for l in range(hidden.shape[1])], axis=1)
    else:
        source = hidden
    n_pairs, n_layers = len(idx_pairs), source.shape[1]
    D = np.zeros((n_pairs, n_layers), dtype=np.float64)
    for r, (i, j) in enumerate(idx_pairs):
        D[r] = hidden_distance_layers(source[i], source[j],
                                      "cosine" if metric == "cosine" else "euclid")
    return D


def signal_block(data, pairs, idx_pairs, tok, n_perm, seed, two_sided):
    human = np.asarray([p["score"] for p in pairs], dtype=np.float64)
    controls = pair_controls(pairs, tok)
    dist_lens = build_dist_layers(data, idx_pairs)
    out = {
        "distribution": relation_analysis(dist_lens, human, controls, n_perm,
                                          seed, two_sided),
        "equivalence": {},
    }
    for metric in ("cosine", "euclid", "std_euclid"):
        dist_h = build_hidden_dist(data, idx_pairs, metric)
        if dist_h is None:
            continue
        out[metric] = relation_analysis(dist_h, human, controls, n_perm,
                                        seed, two_sided)
        out["equivalence"][metric] = equivalence_curve(dist_h, dist_lens)
    return out, human


def token_dynamics(data):
    t = data["tokens"]
    return {
        "p_own": curve_mean(t["p_own"]),
        "rank_own": curve_mean(t["rank_own"]),
        "top1_own": curve_mean(t["top1_own"]),
        "p_frame": curve_mean(t["p_frame"]),
    }


def antonym_token_mass(model, tok, norm, weight, bias, slots_path, frame, limit=5):
    pairs = []
    with open(slots_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["pos"] == "adjective" and row["relation"] == "antonym":
                pairs.append((row["anchor"], row["word"]))
    pairs = sorted(pairs)[:limit]
    out = []
    for anchor, word in pairs:
        entry = {"anchor": anchor, "word": word}
        ids = {anchor: word_id(tok, word), word: word_id(tok, anchor)}
        for w in (anchor, word):
            enc = tok(frame.format(x=w), return_tensors="pt")
            with torch.no_grad():
                enc_out = model(**enc, output_hidden_states=True)
            h = np.stack([s[0, -1, :].float().cpu().numpy()
                          for s in enc_out.hidden_states])
            P = lens_sequence(h, enc_out.logits[0, -1].float(), norm, weight, bias)
            entry[f"mass_{w}_to_partner"] = [float(P[l, ids[w]])
                                             for l in range(P.shape[0])]
        out.append(entry)
    return out


def examples_block(model, tok, words, frame, norm, weight, bias, topk=6):
    """Top-k tokens per layer for a fixed list of example words (any word)."""
    out = {}
    for word in words:
        enc = tok(frame.format(x=word), return_tensors="pt")
        with torch.no_grad():
            res = model(**enc, output_hidden_states=True)
        h = np.stack([s[0, -1, :].float().cpu().numpy() for s in res.hidden_states])
        P = lens_sequence(h, res.logits[0, -1].float(), norm, weight, bias)
        out[word] = [[(tok.decode([int(j)]).strip(), float(P[l][j]))
                      for j in np.argsort(-P[l])[:topk]]
                     for l in range(P.shape[0])]
    return out


def summarize(data, pairs, idx_pairs, tok, n_perm, seed, two_sided, label):
    signal, human = signal_block(data, pairs, idx_pairs, tok, n_perm, seed, two_sided)
    block = {
        "n_pairs": len(pairs),
        "n_words": data["n_words"],
        "n_layers": data["n_layers"],
        "human": {"mean": float(human.mean()), "sd": float(human.std()),
                  "min": float(human.min()), "max": float(human.max())},
        "convergence": curve_mean(data["convergence"]),
        "step_change": curve_mean(data["steps"]) if "steps" in data else None,
        "entropy": curve_mean(data["entropy"]) if "entropy" in data else None,
        "topk_overlap": curve_mean(data["overlap"]) if "overlap" in data else None,
        "token_dynamics": token_dynamics(data) if "tokens" in data else None,
        "norms": layer_norm_stats(data["hidden"]) if "hidden" in data else None,
        "signal": signal,
    }
    dist = signal["distribution"]["best"]
    print(f"  [{label}] last-layer dist: partial={signal['distribution']['last_layer']['partial']:+.3f}"
          f"  p={signal['distribution']['last_layer']['p']:.4f};"
          f" best layer L{dist['best_layer']} (|r|={dist['abs_partial']:.3f})", flush=True)
    if "tokens" in data:
        td = block["token_dynamics"]
        print(f"  [{label}] token top1 rate: " +
              " ".join(f"L{i}={x:.2f}" for i, x in enumerate(td["top1_own"])), flush=True)
    return block


def find_blocks(model):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h), "attn", "mlp"
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers), "self_attn", "mlp"
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers), "attention", "mlp"
    raise AttributeError("transformer blocks not found")


def collect_sublayers(model, tok, words, frame, norm, weight, bias, label=""):
    blocks, attn_name, mlp_name = find_blocks(model)
    names = ["emb"]
    for b in range(len(blocks)):
        names += [f"L{b}_attn", f"L{b}_mlp"]
    ent = {s: [] for s in names}
    p_own = {s: [] for s in names}
    rank = {s: [] for s in names}
    top1 = {s: [] for s in names}
    jsf = {s: [] for s in names}
    for i, word in enumerate(words):
        enc = tok(frame.format(x=word), return_tensors="pt")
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
            attn_module = getattr(block, attn_name)
            mlp_module = getattr(block, mlp_name)
            hooks.append(block.register_forward_pre_hook(pre_hook))
            hooks.append(attn_module.register_forward_hook(make_post("attn")))
            hooks.append(mlp_module.register_forward_hook(make_post("mlp")))
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        for hook in hooks:
            hook.remove()

        emb = out.hidden_states[0][0, -1].float().cpu().numpy()
        final_p = torch.softmax(out.logits[0, -1].float(), -1).double().numpy()
        states = [emb]
        for b in range(len(blocks)):
            s_attn = caps["in"][b] + caps["attn"][b]
            s_mlp = s_attn + caps["mlp"][b]
            states += [s_attn, s_mlp]
        P = lens_distributions(np.stack(states), norm, weight, bias)
        own_id = word_id(tok, word)
        for k, name in enumerate(names):
            st = token_stats(P[k], own_id)
            ent[name].append(entropy(P[k]))
            p_own[name].append(st["p_own"])
            rank[name].append(st["rank_own"])
            top1[name].append(st["top1_own"])
            jsf[name].append(js(P[k], final_p))
        if label and (i + 1) % 100 == 0:
            print(f"    [{label}] {i + 1}/{len(words)}", flush=True)
    return {s: {"entropy": float(np.mean(ent[s])),
                "p_own": float(np.mean(p_own[s])),
                "rank_own": float(np.mean(rank[s])),
                "top1_rate": float(np.mean(top1[s])),
                "js_to_final": float(np.mean(jsf[s]))} for s in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--simlex", default="")
    ap.add_argument("--hyperlex", default="")
    ap.add_argument("--slots", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--sublayer-out", default="")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--stability-frame", type=int, default=2)
    ap.add_argument("--min-zipf", type=float, default=4.0)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-simlex", type=int, default=0)
    ap.add_argument("--limit-hyperlex", type=int, default=0)
    ap.add_argument("--sublayer-words", type=int, default=300)
    ap.add_argument("--examples", default="dog,car,red,hammer,happy,fast")
    ap.add_argument("--skip-hyperlex", action="store_true")
    ap.add_argument("--skip-antonym", action="store_true")
    ap.add_argument("--no-stability", action="store_true")
    ap.add_argument("--no-sublayers", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    simlex_path = Path(args.simlex) if args.simlex else root / "data" / "simlex-999.txt"
    hyperlex_path = Path(args.hyperlex) if args.hyperlex else root / "data" / "hyperlex-nouns.txt"
    slots_path = Path(args.slots) if args.slots else root / "data" / "slot_relations.tsv"

    examples = tuple(w.strip() for w in args.examples.split(",") if w.strip())
    simlex = load_simlex(simlex_path)
    if args.limit_simlex:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(len(simlex), size=args.limit_simlex, replace=False))
        simlex = [simlex[i] for i in idx]

    hyperlex = []
    if not args.skip_hyperlex:
        rows = add_zipf(load_hyperlex(hyperlex_path))
        rows = [r for r in rows if r["pos"] == "N" and r["min_zipf"] >= args.min_zipf]
        if args.limit_hyperlex:
            rng = np.random.default_rng(args.seed)
            idx = np.sort(rng.choice(len(rows), size=args.limit_hyperlex, replace=False))
            rows = [rows[i] for i in idx]
        hyperlex = [{"word1": r["word1"], "word2": r["word2"], "score": r["score"]}
                    for r in rows]

    frame = FRAMES[args.frame]
    stability_frame = FRAMES[args.stability_frame]
    print(f"[data] simlex={len(simlex)}  hyperlex={len(hyperlex)}  frame={frame!r}"
          f"  stability={stability_frame!r}", flush=True)

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    norm = find_final_norm(model)
    weight = model.lm_head.weight.detach()
    bias = getattr(model.lm_head, "bias", None)
    print(f"[model] {args.model}  dtype={dtype}", flush=True)

    result = {
        "model": args.model, "dtype": dtype, "frame": frame,
        "stability_frame": stability_frame, "k": args.k,
        "n_perm": args.n_perm, "seed": args.seed, "examples": list(examples),
    }

    words = unique_words(simlex)
    idx_pairs = pair_indices(simlex, words)
    print(f"[simlex] words={len(words)}", flush=True)
    data = collect(model, tok, words, frame, norm, weight, bias, args.k,
                   examples=examples, label="simlex")
    result["simlex"] = summarize(data, simlex, idx_pairs, tok, args.n_perm,
                                 args.seed, False, "simlex")

    if not args.no_stability:
        d2 = collect(model, tok, words, stability_frame, norm, weight, bias, args.k,
                     want_sparse=False, want_hidden=False, want_steps=False,
                     want_entropy=False, want_overlap=False, want_tokens=False,
                     label="simlex-stab")
        conv1 = curve_mean(data["convergence"])
        conv2 = curve_mean(d2["convergence"])
        result["simlex"]["stability"] = {
            "frame": stability_frame,
            "convergence": conv2,
            "convergence_spearman": curve_spearman(conv1, conv2),
        }
        print(f"  [stability] convergence rho={result['simlex']['stability']['convergence_spearman']:+.3f}",
              flush=True)

    if hyperlex:
        hwords = unique_words(hyperlex)
        hidx = pair_indices(hyperlex, hwords)
        print(f"[hyperlex] words={len(hwords)}", flush=True)
        hdata = collect(model, tok, hwords, frame, norm, weight, bias, args.k,
                        label="hyperlex")
        result["hyperlex"] = summarize(hdata, hyperlex, hidx, tok, args.n_perm,
                                       args.seed, True, "hyperlex")

    if not args.skip_antonym:
        result["antonym_token_mass"] = antonym_token_mass(
            model, tok, norm, weight, bias, slots_path, frame)

    result["examples"] = examples_block(model, tok, examples, frame, norm, weight, bias)

    out = Path(args.out) if args.out else \
        root / "results" / f"layerwise_dynamics_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved -> {out}", flush=True)

    if not args.no_sublayers and args.sublayer_words > 0:
        sub_words = words[:args.sublayer_words]
        print(f"[sublayers] words={len(sub_words)}", flush=True)
        sub = collect_sublayers(model, tok, sub_words, frame, norm, weight, bias,
                                label="sublayers")
        sub_result = {"model": args.model, "frame": frame, "dtype": dtype,
                      "n_words": len(sub_words), "metrics": sub}
        sub_out = Path(args.sublayer_out) if args.sublayer_out else \
            root / "results" / f"layerwise_sublayers_{model_slug(args.model)}.json"
        sub_out.parent.mkdir(parents=True, exist_ok=True)
        sub_out.write_text(json.dumps(sub_result, indent=2, ensure_ascii=False))
        print(f"saved -> {sub_out}", flush=True)


if __name__ == "__main__":
    main()
