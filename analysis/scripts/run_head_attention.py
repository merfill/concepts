#!/usr/bin/env python
"""Experiment 027: head-level attention to relation cues.

For relation prompts (target absent) and copy prompts (target present), read
the attention from the last position to the cue word, the relation marker and
the target, per layer and head.  Ask whether the head profile is reliable
within a relation type, differs between types, and whether copy has a distinct
"attend to the target token" head.

Protocol: ``../experiment-027-2026-11-30-head-attention-relations.md``.

Run:
    uv run python scripts/run_head_attention.py --model Qwen/Qwen2.5-1.5B-Instruct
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
from tc.head_attention import (
    attention_to_positions,
    find_spans,
    head_curve,
    interframe_agreement,
    permutation_difference,
    positions_from_offsets,
    split_half_reliability,
    top_heads,
)

COPY_FRAME = "When we say {x}, we mean"
STOPWORDS = {"the", "of", "is", "a", "an", "to", "as", "in", "kind"}
MARKER_CONTROL = {"opposite": "story", "kind": "story", "as": "and"}


def replace_words(text: str, mapping: dict) -> str:
    for old, new in mapping.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return text


def model_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def load_cases(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rows.append({
                "target": row["target"].strip(),
                "relation": row["relation"].strip(),
                "compute_prompt": row["compute_prompt"].strip(),
                "copy_prompt": (row.get("copy_prompt") or "").strip(),
                "cue": [w.strip() for w in row["cue"].split(",") if w.strip()],
                "marker": [w.strip() for w in row["marker"].split(",") if w.strip()],
                "frame": int(row.get("frame") or row.get("variant") or 0),
                "sweep": (row.get("sweep") or "default").strip(),
                "dist": int(row.get("dist") or 0),
            })
    return rows


def head_profiles(model, tok, text, cues, markers, target, seed):
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
    pos_cue = positions_from_offsets(offsets, find_spans(text, cues))
    pos_marker = positions_from_offsets(offsets, find_spans(text, markers))
    pos_target = positions_from_offsets(offsets, find_spans(text, [target]))

    used = set(pos_cue) | set(pos_marker) | set(pos_target)
    candidates = []
    for i, (s, e) in enumerate(offsets):
        if s == e or i in used:
            continue
        piece = text[s:e].strip().lower()
        if piece and any(ch.isalnum() for ch in piece):
            candidates.append(i)
    rng = np.random.default_rng(seed)
    pos_control = [int(rng.choice(candidates))] if candidates else []

    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    layers = len(out.attentions)
    n_heads = int(out.attentions[0].shape[1])
    cue = np.full((layers, n_heads), np.nan)
    marker = np.full((layers, n_heads), np.nan)
    tgt = np.full((layers, n_heads), np.nan)
    ctrl = np.full((layers, n_heads), np.nan)
    for l in range(layers):
        last = out.attentions[l][0, :, -1, :].float().cpu().numpy()
        cue[l] = attention_to_positions(last, pos_cue)
        marker[l] = attention_to_positions(last, pos_marker)
        tgt[l] = attention_to_positions(last, pos_target)
        ctrl[l] = attention_to_positions(last, pos_control)
    return {
        "cue": cue.reshape(-1),
        "marker": marker.reshape(-1),
        "target": tgt.reshape(-1),
        "control": ctrl.reshape(-1),
        "n_heads": n_heads,
        "n_layers": layers,
        "n_tokens": int(enc["input_ids"].shape[1]),
        "pos_cue": pos_cue,
        "pos_marker": pos_marker,
        "pos_target": pos_target,
    }


def summarize(records, n_heads):
    out = {"compute": {}, "copy": {}, "relation_difference": {}, "control": {}}
    compute = defaultdict(list)
    compute_control = defaultdict(list)
    copy = defaultdict(list)
    for r in records:
        if r["condition"] == "compute":
            compute[r["relation"]].append(r)
        elif r["condition"] == "compute_control":
            compute_control[r["relation"]].append(r)
        else:
            copy[r["relation"]].append(r)

    delta_groups = {}
    for rel, rows in compute.items():
        cue = np.stack([r["profiles"]["cue"] for r in rows])
        marker = np.stack([r["profiles"]["marker"] for r in rows])
        control = np.stack([r["profiles"]["control"] for r in rows])
        mean_cue = np.nanmean(cue, axis=0)
        mean_marker = np.nanmean(marker, axis=0)
        control_rel = compute_control.get(rel, [])
        ctrl_cue = np.stack([r["profiles"]["cue"] for r in control_rel]) \
            if control_rel else np.empty((0, cue.shape[1]))
        control_cue = float(np.nanmean(ctrl_cue)) if ctrl_cue.size else float("nan")
        ctrl_by = {r["target"]: r for r in control_rel}
        deltas = [r["profiles"]["cue"] - ctrl_by[r["target"]]["profiles"]["cue"]
                  for r in rows if r["target"] in ctrl_by]
        delta_profile = np.stack(deltas) if deltas else None
        out["compute"][rel] = {
            "n": len(rows),
            "cue_reliability": split_half_reliability(cue),
            "marker_reliability": split_half_reliability(marker),
            "top_cue_heads": top_heads(mean_cue, n_heads),
            "top_marker_heads": top_heads(mean_marker, n_heads),
            "mean_cue_attention": float(np.nanmean(cue)),
            "mean_control_attention": float(np.nanmean(control)),
            "marker_control_cue": control_cue,
            "delta_cue_vs_marker_control": float(np.nanmean(cue)) - control_cue,
        }
        if delta_profile is not None:
            delta_groups[rel] = delta_profile
            out["compute"][rel].update({
                "delta_reliability": split_half_reliability(delta_profile),
                "top_delta_heads": top_heads(np.nanmean(delta_profile, axis=0), n_heads),
                "mean_delta_by_head": float(np.nanmean(delta_profile)),
            })
    for rel, rows in copy.items():
        target = np.stack([r["profiles"]["target"] for r in rows])
        out["copy"][rel] = {
            "n": len(rows),
            "target_reliability": split_half_reliability(target),
            "top_target_heads": top_heads(np.nanmean(target, axis=0), n_heads),
            "mean_target_attention": float(np.nanmean(target)),
        }

    rels = [r for r in ("antonym", "hypernym") if r in compute]
    if len(rels) == 2:
        a = np.stack([r["profiles"]["cue"] for r in compute[rels[0]]])
        b = np.stack([r["profiles"]["cue"] for r in compute[rels[1]]])
        out["relation_difference"]["cue_" + "_vs_".join(rels)] = \
            permutation_difference(a, b)
        ma = np.stack([r["profiles"]["marker"] for r in compute[rels[0]]])
        mb = np.stack([r["profiles"]["marker"] for r in compute[rels[1]]])
        out["relation_difference"]["marker_" + "_vs_".join(rels)] = \
            permutation_difference(ma, mb)
        if all(r in delta_groups for r in rels):
            out["relation_difference"]["delta_cue_" + "_vs_".join(rels)] = \
                permutation_difference(delta_groups[rels[0]], delta_groups[rels[1]])
    return out


def summarize_templates(records, n_heads):
    """Per-frame delta profiles and their inter-frame agreement (step 1)."""
    bucket = defaultdict(lambda: defaultdict(
        lambda: {"compute": {}, "control": {}, "meta": {}}))
    for r in records:
        rel, frame = r["relation"], r.get("frame", 0)
        if r["condition"] == "compute":
            bucket[rel][frame]["compute"][r["target"]] = r["profiles"]["cue"]
            bucket[rel][frame]["meta"][r["target"]] = r
        elif r["condition"] == "compute_control":
            bucket[rel][frame]["control"][r["target"]] = r["profiles"]["cue"]

    out = {"relations": {}, "relation_difference": {}}
    rel_case_deltas = {}
    for rel, frames in bucket.items():
        frame_profiles = {}
        frame_meta = {}
        case_deltas = defaultdict(list)
        for frame, d in sorted(frames.items()):
            deltas = []
            dist, ntok = [], []
            for tgt in d["compute"]:
                if tgt not in d["control"]:
                    continue
                delta = d["compute"][tgt] - d["control"][tgt]
                deltas.append(delta)
                case_deltas[tgt].append(delta)
                meta = d["meta"][tgt]
                pos = meta["positions"]["pos_cue"]
                if pos and meta.get("n_tokens"):
                    ntok.append(meta["n_tokens"])
                    dist.append((meta["n_tokens"] - 1) - max(pos))
            if not deltas:
                continue
            D = np.stack(deltas)
            mean_delta = np.nanmean(D, axis=0)
            frame_profiles[frame] = mean_delta
            frame_meta[str(frame)] = {
                "n": int(D.shape[0]),
                "delta_reliability": split_half_reliability(D),
                "top_delta_heads": top_heads(mean_delta, n_heads),
                "mean_delta_by_head": float(np.nanmean(mean_delta)),
                "mean_n_tokens": float(np.mean(ntok)) if ntok else float("nan"),
                "mean_cue_dist_to_end": float(np.mean(dist)) if dist else float("nan"),
            }
        out["relations"][rel] = {
            "frames": frame_meta,
            "interframe": interframe_agreement(frame_profiles),
        }
        rel_case_deltas[rel] = {
            t: np.nanmean(np.stack(v), axis=0) for t, v in case_deltas.items()}

    rels = [r for r in ("antonym", "hypernym") if r in rel_case_deltas]
    if len(rels) == 2:
        a = np.stack(list(rel_case_deltas[rels[0]].values()))
        b = np.stack(list(rel_case_deltas[rels[1]].values()))
        out["relation_difference"]["delta_" + "_vs_".join(rels)] = \
            permutation_difference(a, b)
    return out


def summarize_position(records, n_heads):
    """Delta-profile curves over distance / prefix sweeps (step 3)."""
    blank = lambda: {"compute": defaultdict(dict), "control": defaultdict(dict),
                     "copy": defaultdict(dict), "meta": defaultdict(dict)}
    bucket = defaultdict(lambda: defaultdict(blank))
    for r in records:
        b = bucket[r["relation"]][r.get("sweep", "default")]
        var = r.get("frame", 0)
        if r["condition"] == "compute":
            b["compute"][var][r["target"]] = r["profiles"]["cue"]
            b["meta"][var][r["target"]] = r
        elif r["condition"] == "compute_control":
            b["control"][var][r["target"]] = r["profiles"]["cue"]
        elif r["condition"] == "copy":
            b["copy"][var][r["target"]] = r["profiles"]["target"]

    out = {"relations": {}}
    for rel, sweeps in bucket.items():
        out["relations"][rel] = {}
        for sweep, b in sweeps.items():
            variants = sorted(b["compute"])
            frame_profiles = {}
            var_meta = {}
            copy_profiles = {}
            for var in variants:
                deltas, dists, toks = [], [], []
                for tgt in b["compute"][var]:
                    if tgt not in b["control"][var]:
                        continue
                    deltas.append(b["compute"][var][tgt] - b["control"][var][tgt])
                    meta = b["meta"][var][tgt]
                    dists.append(meta.get("dist"))
                    toks.append(meta.get("n_tokens"))
                if not deltas:
                    continue
                D = np.stack(deltas)
                mean_delta = np.nanmean(D, axis=0)
                frame_profiles[var] = mean_delta
                var_meta[str(var)] = {
                    "n": int(D.shape[0]),
                    "dist": int(np.nanmedian(dists)) if dists else None,
                    "mean_n_tokens": float(np.nanmean(toks)) if toks else float("nan"),
                    "delta_reliability": split_half_reliability(D),
                    "mean_delta_by_head": float(np.nanmean(mean_delta)),
                    "top_delta_heads": top_heads(mean_delta, n_heads),
                }
            for var in sorted(b["copy"]):
                if b["copy"][var]:
                    copy_profiles[var] = np.nanmean(
                        np.stack(list(b["copy"][var].values())), axis=0)

            itf = interframe_agreement(frame_profiles)
            delta_head, delta_curve = None, {}
            first = min(frame_profiles) if frame_profiles else None
            if first is not None:
                th = top_heads(frame_profiles[first], n_heads)[0]
                delta_head = {"layer": th["layer"], "head": th["head"]}
                delta_curve = head_curve(frame_profiles, th["layer"], th["head"], n_heads)

            copy_head, copy_curve = None, {}
            first_copy = min(copy_profiles) if copy_profiles else None
            if first_copy is not None:
                cth = top_heads(copy_profiles[first_copy], n_heads)[0]
                copy_head = {"layer": cth["layer"], "head": cth["head"]}
                copy_curve = head_curve(copy_profiles, cth["layer"], cth["head"], n_heads)

            out["relations"][rel][sweep] = {
                "n_variants": len(variants),
                "interframe": itf,
                "variants": var_meta,
                "delta_head": delta_head,
                "delta_head_curve": delta_curve,
                "copy_head": copy_head,
                "copy_head_curve": copy_curve,
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--templates", action="store_true",
                    help="paraphrase-frame mode (step 1): group by frame, "
                         "compute inter-frame agreement of delta profiles")
    ap.add_argument("--position", action="store_true",
                    help="position-control mode (step 3): group by (relation, sweep) "
                         "and trace delta/copy curves over distance and prefix sweeps")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.position:
        default_data = "head_position.tsv"
    elif args.templates:
        default_data = "head_relations.tsv"
    else:
        default_data = "copy_vs_compute.tsv"
    data = Path(args.data) if args.data else root / "data" / default_data
    cases = load_cases(data)
    print(f"[data] {data}  cases={len(cases)}", flush=True)

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    print(f"[model] {args.model}", flush=True)

    records = []
    n_heads = None
    for i, case in enumerate(cases):
        control_text = replace_words(case["compute_prompt"], MARKER_CONTROL)
        control_markers = [MARKER_CONTROL.get(m, m) for m in case["marker"]]
        copy_text = case["copy_prompt"] or COPY_FRAME.format(x=case["target"])
        prompts = [("copy", copy_text, case["marker"]),
                   ("compute", case["compute_prompt"], case["marker"]),
                   ("compute_control", control_text, control_markers)]
        if args.templates:
            prompts = prompts[1:]
        for cond, text, markers in prompts:
            prof = head_profiles(model, tok, text, case["cue"], markers,
                                 case["target"], args.seed + 3 * i + (cond != "copy"))
            n_heads = prof["n_heads"]
            records.append({"relation": case["relation"], "condition": cond,
                            "frame": case["frame"], "target": case["target"],
                            "sweep": case["sweep"], "dist": case["dist"],
                            "text": text,
                            "profiles": {k: prof[k] for k in
                                         ("cue", "marker", "target", "control")},
                            "n_layers": prof["n_layers"], "n_heads": n_heads,
                            "n_tokens": prof["n_tokens"],
                            "positions": {k: prof[k] for k in
                                          ("pos_cue", "pos_marker", "pos_target")}})
        if (i + 1) % 5 == 0:
            print(f"    [cases] {i + 1}/{len(cases)}", flush=True)

    result = {"model": args.model, "data": str(data),
              "n_cases": len(cases), "n_layers": records[0]["n_layers"],
              "n_heads": n_heads}
    result["records"] = [{k: v for k, v in r.items() if k != "profiles"}
                         for r in records]

    if args.position:
        result["summary"] = summarize_position(records, n_heads)
        print("\n[position] per relation/sweep: inter-variant agreement of delta profiles")
        for rel, sweeps in result["summary"]["relations"].items():
            for sweep, s in sweeps.items():
                itf = s["interframe"]
                print(f"  {rel:9s} sweep={sweep:6s}"
                      f"  mean_rho={itf['mean_spearman']:+.2f}"
                      f"  min_rho={itf['min_spearman']:+.2f}"
                      f"  mean_jac={itf['mean_jaccard']:+.2f}")
                for var in itf["frames"]:
                    m = s["variants"][str(var)]
                    print(f"    var {var}: dist={m['dist']} n={m['n']}"
                          f"  tok={m['mean_n_tokens']:.1f}"
                          f"  delta_rho={m['delta_reliability']:+.2f}"
                          f"  delta={m['mean_delta_by_head']:+.3f}")
                    print(f"      top delta: {m['top_delta_heads'][:2]}")
                if s["delta_head"]:
                    print(f"    delta-head {s['delta_head']} curve:"
                          f" {s['delta_head_curve']}")
                if s["copy_head"]:
                    print(f"    copy-head {s['copy_head']} curve:"
                          f" {s['copy_head_curve']}")
    elif args.templates:
        result["summary"] = summarize_templates(records, n_heads)
        print("\n[templates] per relation: inter-frame agreement of delta profiles")
        for rel, s in result["summary"]["relations"].items():
            itf = s["interframe"]
            print(f"  {rel:9s} frames={itf['frames']}"
                  f"  mean_rho={itf['mean_spearman']:+.2f}"
                  f"  min_rho={itf['min_spearman']:+.2f}"
                  f"  mean_jac={itf['mean_jaccard']:+.2f}")
            for frame in itf["frames"]:
                m = s["frames"][str(frame)]
                print(f"    frame {frame}: n={m['n']}"
                      f"  delta_rho={m['delta_reliability']:+.2f}"
                      f"  tok={m['mean_n_tokens']:.1f}"
                      f"  cue_dist={m['mean_cue_dist_to_end']:.1f}")
                print(f"      top delta: {m['top_delta_heads'][:3]}")
        print("\n[relation difference, delta averaged over frames]")
        for name, d in result["summary"]["relation_difference"].items():
            print(f"  {name}: observed={d['observed']:.3f} p={d['p']:.4f}")
    else:
        result["summary"] = summarize(records, n_heads)
        print("\n[compute] relation, n, cue/marker reliability, mean cue vs control")
        for rel, s in result["summary"]["compute"].items():
            print(f"  {rel:9s} n={s['n']}  cue_rho={s['cue_reliability']:+.2f}"
                  f"  marker_rho={s['marker_reliability']:+.2f}"
                  f"  cue={s['mean_cue_attention']:.3f}"
                  f"  marker_ctrl={s['marker_control_cue']:.3f}"
                  f"  delta={s['delta_cue_vs_marker_control']:+.3f}")
            print(f"    top cue heads: {s['top_cue_heads'][:3]}")
            print(f"    top mark heads: {s['top_marker_heads'][:3]}")
            if "top_delta_heads" in s:
                print(f"    top DELTA heads: {s['top_delta_heads'][:3]}"
                      f"  (delta_rho={s['delta_reliability']:+.2f})")
        print("\n[copy] relation, n, target reliability, mean target attention")
        for rel, s in result["summary"]["copy"].items():
            print(f"  {rel:9s} n={s['n']}  rho={s['target_reliability']:+.2f}"
                  f"  target={s['mean_target_attention']:.3f}")
            print(f"    top target heads: {s['top_target_heads'][:3]}")
        print("\n[relation difference]")
        for name, d in result["summary"]["relation_difference"].items():
            print(f"  {name}: observed={d['observed']:.3f} p={d['p']:.4f}")

    if args.position:
        stem = "head_attention_position"
    elif args.templates:
        stem = "head_attention_paraphrases"
    else:
        stem = "head_attention"
    out = Path(args.out) if args.out else \
        root / "results" / f"{stem}_{model_slug(args.model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}", flush=True)


if __name__ == "__main__":
    main()
