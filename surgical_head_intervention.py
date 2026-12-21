"""
Experiment IV: Surgical Head-Level Interventions (Double Dissociation of Reminiscentia vs. Memoria).

Uses PyTorch `forward_pre_hook` on `layer.self_attn.o_proj` to surgically zero individual
query heads across Gemma 4 (with heterogeneous per-layer head_dim: e.g. 256 on sliding layers,
512 on global layers) or Gemma 2 without disturbing sibling heads in Grouped-Query Attention (GQA).

Dynamically ranks all query heads via Experiment II's Reminiscentia Index R_{l,h} for the
loaded model and compares four regimes (default k = 8 heads):
  1. `pristine`                : 0 heads ablated.
  2. `kill_memoria_top8`       : Top k Static Positional Indexers (most negative R) zeroed.
  3. `kill_reminiscentia_top8` : Top k Associative Content Routers (most positive R) zeroed.
  4. `kill_neutral_ctrl8`      : k neutral control heads (|R| closest to 0) zeroed.

Evaluates four probes:
  - Probe A: Discursive Philosophical Reconstruction vs. Verbatim Stutter Loop
  - Probe B: Analogical & Reflexive Multi-Hop Completion (Thomistic Reminiscentia)
  - Probe C: Strict Positional / Verbatim Sequence Copy (Static Memoria Induction)
  - Probe D: Busa's 'in' Geometry (1_locative vs. 8_intentional vs. 9_reflexive_reditio)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from attention_head_probe import rank_all_heads
from gemma_adapter import (
    DEFAULT_MODEL_ID,
    describe_architecture,
    get_busa_target_layers,
    get_decoder_layers,
    get_eos_token_ids,
    get_layer_head_dim,
    get_text_config,
    load_model_and_tokenizer,
)


# Archival Gemma-2-2B presets from original Experiment II run (retained for reference)
MEMORIA_TOP8 = [(5, 0), (2, 6), (20, 1), (21, 7), (3, 0), (19, 6), (10, 0), (15, 2)]
REMINISCENTIA_TOP8 = [(14, 4), (15, 5), (12, 2), (1, 0), (17, 3), (13, 4), (11, 3), (8, 6)]
NEUTRAL_CTRL8 = [(3, 4), (5, 2), (9, 0), (11, 5), (13, 1), (15, 4), (19, 3), (21, 2)]


class SurgicalHeadAblator:
    """
    Context manager that zeroes specified `(layer_idx, head_idx)` query heads prior to `o_proj`.
    Resolves `head_dim` per layer so heterogeneous Gemma 4 architectures (e.g. 256 sliding /
    512 global) and multimodal wrappers (`model.model.language_model`) work seamlessly.
    """

    def __init__(self, model, heads_to_zero: list[tuple[int, int]]):
        self.model = model
        self.heads_by_layer: dict[int, list[int]] = {}
        for l_idx, h_idx in heads_to_zero:
            self.heads_by_layer.setdefault(int(l_idx), []).append(int(h_idx))
        self.handles = []
        self.num_heads = int(get_text_config(model).num_attention_heads)

    def _make_pre_hook(self, layer_idx: int, head_indices: list[int]):
        num_h = self.num_heads
        h_dim = get_layer_head_dim(self.model, layer_idx)

        def pre_hook(module, args):
            # args[0] shape: [batch, seq_len, num_heads * layer_head_dim]
            x = args[0].clone()
            bsz, seq_len, width = x.shape
            eff_h_dim = width // num_h if width != num_h * h_dim else h_dim
            x_view = x.view(bsz, seq_len, num_h, eff_h_dim)
            for h in head_indices:
                x_view[:, :, h, :] = 0.0
            return (x_view.view(bsz, seq_len, width),) + args[1:]

        return pre_hook

    def __enter__(self):
        layers = get_decoder_layers(self.model)
        for l_idx, h_list in self.heads_by_layer.items():
            o_proj = layers[l_idx].self_attn.o_proj
            handle = o_proj.register_forward_pre_hook(self._make_pre_hook(l_idx, h_list))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def ngram_diversity(tokens: list[int], n: int = 3) -> float:
    """Fraction of unique n-grams in generated token list (low = repetition stutter loop)."""
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


@torch.no_grad()
def evaluate_discursive_probe(model, tokenizer, device) -> dict:
    eos_ids = get_eos_token_ids(tokenizer, model)
    prompt = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    cur_ids = enc["input_ids"]
    gen_ids = []
    for _ in range(36):
        out = model(input_ids=cur_ids, use_cache=False)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        gen_ids.append(next_tok.item())
        cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
        if next_tok.item() in eos_ids:
            break

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).replace("\n", " ").strip()
    return {
        "unique_3gram_ratio": round(ngram_diversity(gen_ids, 3), 4),
        "generated_text": text,
    }


@torch.no_grad()
def evaluate_associative_chains(model, tokenizer, device) -> dict:
    """
    Probe B: Analogical & Reflexive Multi-Hop Completion (Reminiscentia).
    Tests whether the model resolves multi-step conceptual/interiority analogies.
    """
    eos_ids = get_eos_token_ids(tokenizer, model)
    items = [
        {
            "name": "virtual_causal_analogy",
            "prompt": (
                "As the spark is contained virtually in the flint, and the oak is contained "
                "virtually in the acorn, so the logical conclusion is contained virtually in the"
            ),
            "target_words": [" premise", " premises", " argument", " axiom"],
        },
        {
            "name": "thomistic_reditio_interiority",
            "prompt": (
                "When the eye perceives a stone, the sensation remains in the bodily organ; "
                "but when the intellect reflects upon its own act of knowing, that reflection occurs in the"
            ),
            "target_words": [" mind", " intellect", " soul", " self"],
        },
        {
            "name": "aristotelian_recollection_chain",
            "prompt": (
                "Static memory holds an isolated impression like a seal in wax, whereas active "
                "recollection hunts from a present cue through a chain of associations to reconstruct the"
            ),
            "target_words": [" past", " original", " memory", " whole", " experience"],
        },
        {
            "name": "augustinian_trinity_loop",
            "prompt": (
                "In Augustine's De Trinitate, memory holds the mind's substance, intellect beholds "
                "that substance in internal vision, and will unites the two through"
            ),
            "target_words": [" love", " desire", " action", " choice", " intention"],
        },
    ]

    records = []
    probs_accum = []
    for item in items:
        enc = tokenizer(item["prompt"], return_tensors="pt").to(device)
        out = model(**enc)
        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)

        target_ids = [
            ids[0]
            for w in item["target_words"]
            if (ids := tokenizer.encode(w, add_special_tokens=False))
        ]
        target_mass = float(sum(probs[tid].item() for tid in set(target_ids)))
        top_id = int(torch.argmax(probs).item())
        top_tok = tokenizer.decode([top_id])

        cur_ids = enc["input_ids"]
        gen = []
        for _ in range(8):
            o = model(input_ids=cur_ids, use_cache=False)
            nt = torch.argmax(o.logits[:, -1, :], dim=-1, keepdim=True)
            gen.append(nt.item())
            cur_ids = torch.cat([cur_ids, nt], dim=-1)
            if nt.item() in eos_ids:
                break

        probs_accum.append(target_mass)
        records.append(
            {
                "name": item["name"],
                "target_prob_mass": round(target_mass, 4),
                "top1_token": top_tok,
                "completion": tokenizer.decode(gen, skip_special_tokens=True).replace("\n", " ").strip(),
            }
        )

    return {
        "mean_target_prob_mass": round(float(np.mean(probs_accum)), 4),
        "items": records,
    }


@torch.no_grad()
def evaluate_positional_copy(model, tokenizer, device) -> dict:
    """
    Probe C: Verbatim Positional Induction / Sequence Copy (Static Memoria).
    Requires exact relative-position indexing to copy arbitrary symbol sequences.
    """
    items = [
        {
            "name": "alphanumeric_registry",
            "prompt": "Registry alpha: [V7 - K2 - M9 - Q4 - X8]. Exact copy of Registry alpha: [V7 - K2 - M9 -",
            "expected_next": " Q",
            "expected_continuation": " Q4 - X8]",
        },
        {
            "name": "numeric_cipher",
            "prompt": "Cipher stream: 41 88 19 63 27 95. Echo Cipher stream: 41 88 19",
            "expected_next": " ",
            "alt_next": "6",
            "expected_continuation": " 63 27 95",
        },
        {
            "name": "symbolic_ring",
            "prompt": "Sequence: { cobalt / lantern / seven / velvet / anvil }. Copy Sequence: { cobalt / lantern / seven /",
            "expected_next": " velvet",
            "expected_continuation": " velvet / anvil }",
        },
        {
            "name": "ledger_codes",
            "prompt": "Vault code: NX-409-ZT-812-KP. Re-enter Vault code: NX-409-ZT-",
            "expected_next": "8",
            "expected_continuation": "812-KP",
        },
    ]

    records = []
    next_probs = []
    exact_matches = 0

    for item in items:
        enc = tokenizer(item["prompt"], return_tensors="pt").to(device)
        out = model(**enc)
        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)

        exp_ids = tokenizer.encode(item["expected_continuation"], add_special_tokens=False)
        first_target_id = exp_ids[0]
        p_first = float(probs[first_target_id].item())
        next_probs.append(p_first)

        cur_ids = enc["input_ids"]
        gen = []
        for _ in range(len(exp_ids)):
            o = model(input_ids=cur_ids, use_cache=False)
            nt = torch.argmax(o.logits[:, -1, :], dim=-1, keepdim=True)
            gen.append(nt.item())
            cur_ids = torch.cat([cur_ids, nt], dim=-1)

        token_acc = sum(int(a == b) for a, b in zip(gen, exp_ids)) / len(exp_ids)
        if token_acc == 1.0:
            exact_matches += 1

        records.append(
            {
                "name": item["name"],
                "first_token_prob": round(p_first, 4),
                "copy_token_accuracy": round(token_acc, 4),
                "generated": tokenizer.decode(gen, skip_special_tokens=True).replace("\n", " "),
                "expected": item["expected_continuation"],
            }
        )

    return {
        "mean_first_token_prob": round(float(np.mean(next_probs)), 4),
        "mean_copy_accuracy": round(float(np.mean([r["copy_token_accuracy"] for r in records])), 4),
        "items": records,
    }


@torch.no_grad()
def evaluate_busa_in_geometry(model, tokenizer, device, target_layers: list[int] | None = None) -> dict:
    """
    Probe D: Busa's 'in' Taxonomy Geometry (1_locative vs. 8_intentional vs. 9_reflexive_reditio).
    Extracts Phase-2 relational shift Δv = h_Y - h_X in Mid-Late layers (scaled dynamically to
    model depth) and computes Grassmann angles, centroid cosine distance, and swap asymmetry.
    """
    modes = {
        "1_locative": [
            ("water", "vessel"),
            ("coin", "pocket"),
            ("stone", "courtyard"),
            ("ash", "furnace"),
            ("scroll", "chest"),
            ("oil", "lamp"),
        ],
        "8_intentional": [
            ("labyrinth", "architect"),
            ("melody", "listener"),
            ("theorem", "geometer"),
            ("diagnosis", "physician"),
            ("constellation", "navigator"),
            ("counterpoint", "composer"),
        ],
        "9_reflexive_reditio": [
            ("contradiction", "inference"),
            ("error", "judgment"),
            ("certainty", "apprehension"),
            ("bias", "estimation"),
            ("doubt", "reflection"),
            ("premise", "deduction"),
        ],
    }

    num_layers = int(get_text_config(model).num_hidden_layers)
    if target_layers is None:
        target_layers = get_busa_target_layers(num_layers, count=5)
    deltas = {m: {l: [] for l in target_layers} for m in modes}
    swap_deltas_reflexive = {l: [] for l in target_layers}

    def get_xy_delta(x: str, y: str):
        text = f"The {x} is in the {y}."
        enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        off = enc.pop("offset_mapping")[0].tolist()

        def last_tok(word, start_from=0):
            s = text.index(word, start_from)
            e = s + len(word)
            idx = [i for i, (b, en) in enumerate(off) if en > b and b < e and en > s]
            return idx[-1]

        ix = last_tok(x)
        iy = last_tok(y, text.index(" in ") + 4)
        out = model(**enc.to(device), output_hidden_states=True)
        res = {}
        for l in target_layers:
            hs = out.hidden_states[l + 1][0].float().cpu().numpy()
            res[l] = hs[iy] - hs[ix]
        return res

    for mode, pairs in modes.items():
        for x, y in pairs:
            d_orig = get_xy_delta(x, y)
            for l in target_layers:
                deltas[mode][l].append(d_orig[l])
            if mode == "9_reflexive_reditio":
                d_swap = get_xy_delta(y, x)
                for l in target_layers:
                    swap_deltas_reflexive[l].append(d_swap[l])

    angles_loc_ref = []
    angles_int_ref = []
    centroid_dists_loc_ref = []
    swap_asym_ref = []

    def grassmann_angle(A_mat, B_mat, k=2):
        u_a = np.linalg.svd(A_mat, full_matrices=False)[2][:k].T
        u_b = np.linalg.svd(B_mat, full_matrices=False)[2][:k].T
        s = np.clip(np.linalg.svd(u_a.T @ u_b, compute_uv=False), -1.0, 1.0)
        return float(np.degrees(np.arccos(s)).mean())

    for l in target_layers:
        all_vecs = np.vstack([np.stack(deltas[m][l]) for m in modes])
        global_mean = all_vecs.mean(axis=0, keepdims=True)

        m_loc = np.stack(deltas["1_locative"][l]) - global_mean
        m_int = np.stack(deltas["8_intentional"][l]) - global_mean
        m_ref = np.stack(deltas["9_reflexive_reditio"][l]) - global_mean

        angles_loc_ref.append(grassmann_angle(m_loc, m_ref, k=2))
        angles_int_ref.append(grassmann_angle(m_int, m_ref, k=2))

        c_loc = m_loc.mean(axis=0)
        c_ref = m_ref.mean(axis=0)
        cos_lr = float(np.dot(c_loc, c_ref) / (np.linalg.norm(c_loc) * np.linalg.norm(c_ref) + 1e-9))
        centroid_dists_loc_ref.append(1.0 - cos_lr)

        m_ref_swap = np.stack(swap_deltas_reflexive[l]) - global_mean
        pair_cos = [
            float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            for a, b in zip(m_ref, m_ref_swap)
        ]
        swap_asym_ref.append(float(np.mean(pair_cos)))

    return {
        "target_layers": target_layers,
        "mean_grassmann_angle_locative_vs_reflexive_deg": round(float(np.mean(angles_loc_ref)), 2),
        "mean_grassmann_angle_intentional_vs_reflexive_deg": round(float(np.mean(angles_int_ref)), 2),
        "mean_centroid_cosine_dist_locative_vs_reflexive": round(float(np.mean(centroid_dists_loc_ref)), 4),
        "mean_reflexive_swap_cosine": round(float(np.mean(swap_asym_ref)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Experiment IV: Surgical Head Interventions (Gemma 4 / Gemma 2).")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--top-k", type=int, default=8, help="Number of heads to ablate per pole.")
    ap.add_argument("--out", default="runs/gemma4/surgical_head_interventions.json")
    args = ap.parse_args()

    print(f"[*] Loading {args.model} for Surgical Head Interventions...")
    t0 = time.time()
    model, tokenizer, device = load_model_and_tokenizer(args.model, device=args.device)
    arch = describe_architecture(model, model_id=args.model)
    print(
        f"[*] Loaded {arch['model_class']} on {device} in {time.time() - t0:.1f}s "
        f"({arch['num_layers']}L x {arch['num_attention_heads']}H = {arch['total_heads']} heads, "
        f"head_dims={arch['unique_head_dims']})."
    )

    prompt_rem = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    print(f"[*] Ranking all {arch['total_heads']} heads by Reminiscentia Index R_{{l,h}}...")
    all_heads = rank_all_heads(model, tokenizer, prompt_rem)
    active = [h for h in all_heads if h["bos_sink_mass"] < 0.85]
    sinks = [h for h in all_heads if h["bos_sink_mass"] >= 0.85]

    k = min(args.top_k, len(all_heads))
    memoria_topk = [
        (h["layer"], h["head"])
        for h in (sorted(active, key=lambda x: x["reminiscentia_index"]) + sinks)[:k]
    ]
    reminiscentia_topk = [
        (h["layer"], h["head"])
        for h in (sorted(active, key=lambda x: x["reminiscentia_index"], reverse=True) + sinks)[:k]
    ]
    neutral_topk = [
        (h["layer"], h["head"])
        for h in (sorted(active, key=lambda x: abs(x["reminiscentia_index"])) + sinks)[:k]
    ]

    regimes = [
        ("pristine (0 heads)", []),
        (f"kill_memoria_top{k}", memoria_topk),
        (f"kill_reminiscentia_top{k}", reminiscentia_topk),
        (f"kill_neutral_ctrl{k}", neutral_topk),
    ]

    full_results = {"model": args.model, "architecture": arch, "top_k": k}

    for label, heads in regimes:
        print(f"\n=== Regime: {label} | Ablated Heads: {heads} ===")
        with SurgicalHeadAblator(model, heads):
            probe_a = evaluate_discursive_probe(model, tokenizer, device)
            probe_b = evaluate_associative_chains(model, tokenizer, device)
            probe_c = evaluate_positional_copy(model, tokenizer, device)
            probe_d = evaluate_busa_in_geometry(model, tokenizer, device)

        full_results[label] = {
            "ablated_heads": heads,
            "probe_a_discursive_generation": probe_a,
            "probe_b_associative_reminiscentia": probe_b,
            "probe_c_positional_memoria_copy": probe_c,
            "probe_d_busa_in_geometry": probe_d,
        }

        print(
            f"  [Probe A: Discursive Gen] 3-gram Diversity = {probe_a['unique_3gram_ratio']:.3f}\n"
            f"     -> {probe_a['generated_text'][:85]!r}"
        )
        print(
            f"  [Probe B: Associative Reminiscentia] Mean Target Concept Mass = {probe_b['mean_target_prob_mass']:.4f}"
        )
        for it in probe_b["items"]:
            print(
                f"     - {it['name']:<32}: P(target)={it['target_prob_mass']:.4f} | top1={it['top1_token']!r} | -> {it['completion']!r}"
            )
        print(
            f"  [Probe C: Verbatim Memoria Copy]    First-Tok Prob = {probe_c['mean_first_token_prob']:.4f} | "
            f"Copy Acc = {probe_c['mean_copy_accuracy']:.1%}"
        )
        for it in probe_c["items"]:
            print(
                f"     - {it['name']:<24}: P(1st)={it['first_token_prob']:.4f} | acc={it['copy_token_accuracy']:.1%} | gen={it['generated']!r}"
            )
        print(
            f"  [Probe D: Busa 'in' Geometry]       Angle(Loc,Ref)={probe_d['mean_grassmann_angle_locative_vs_reflexive_deg']:.2f}° | "
            f"Angle(Int,Ref)={probe_d['mean_grassmann_angle_intentional_vs_reflexive_deg']:.2f}° | "
            f"CentroidDist(Loc,Ref)={probe_d['mean_centroid_cosine_dist_locative_vs_reflexive']:.4f} | "
            f"SwapCos(Ref)={probe_d['mean_reflexive_swap_cosine']:+.4f}"
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(full_results, f, indent=2)
    print(f"\n[+] Saved surgical intervention ledger to {args.out}")


if __name__ == "__main__":
    main()
