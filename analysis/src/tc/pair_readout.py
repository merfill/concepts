"""Model readout for word pairs: last-position hidden states and next-token probs.

Shared by the SimLex (024) and HyperLex (025) runs.  Both words of a pair are
fed separately into one frame; we return the per-layer hidden similarity, the
output-distribution similarity, the human scores, and frequency/length controls.
"""

from __future__ import annotations

import numpy as np
import torch
from wordfreq import zipf_frequency

from .simlex import hellinger_similarity, hidden_similarities


def encode(model, tok, text):
    """Last-position hidden states (n_states, d) and next-token distribution."""
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    hidden = np.stack([h[0, -1, :].double().numpy() for h in out.hidden_states])
    probs = torch.softmax(out.logits[0, -1].float(), dim=-1).double().cpu().numpy()
    return hidden, probs


def word_tokens(tok, word: str) -> int:
    return len(tok(word, add_special_tokens=False)["input_ids"])


def collect_pairs(model, tok, pairs, frame: str, every: int = 100) -> dict:
    """Run both words of each pair and collect similarities and controls."""
    sim_layers, sim_out = [], []
    zipf1, zipf2, chars1, chars2, toks1, toks2 = [], [], [], [], [], []
    hidden_dim = None

    for k, pair in enumerate(pairs):
        h1, p1 = encode(model, tok, frame.format(x=pair["word1"]))
        h2, p2 = encode(model, tok, frame.format(x=pair["word2"]))
        if hidden_dim is None:
            hidden_dim = int(h1.shape[1])
        sim_layers.append(hidden_similarities(h1, h2))
        sim_out.append(hellinger_similarity(p1, p2))
        zipf1.append(zipf_frequency(pair["word1"], "en"))
        zipf2.append(zipf_frequency(pair["word2"], "en"))
        chars1.append(len(pair["word1"]))
        chars2.append(len(pair["word2"]))
        toks1.append(word_tokens(tok, pair["word1"]))
        toks2.append(word_tokens(tok, pair["word2"]))
        if every and (k + 1) % every == 0:
            print(f"  [pairs] {k + 1}/{len(pairs)}", flush=True)

    return {
        "sim_layers": np.stack(sim_layers),
        "sim_out": np.asarray(sim_out, dtype=np.float64),
        "human": np.asarray([p["score"] for p in pairs], dtype=np.float64),
        "controls": [np.asarray(v, dtype=np.float64)
                     for v in (zipf1, zipf2, chars1, chars2, toks1, toks2)],
        "hidden_dim": hidden_dim,
        "n_states": int(sim_layers[0].shape[0]),
    }
