"""
Experiment V: Dose-Response Ablation Curve (k = 0, 4, 8, 16, 32, 48 Heads)
across Busa's 'in' Geometry (150 sentences from corpus.py)
and the Reminiscentia / Memoria Cognitive Battery.

Ranks all 208 query heads (26 layers x 8 heads) in `google/gemma-2-2b` by their
Reminiscentia Index R_{l,h} in [-1, +1], then sweeps k in {0, 4, 8, 16, 32, 48}
(up to 23.1% of all attention heads in the model) under three families:
  1. `kill_memoria`       : k heads with most negative R (Static Positional Indexers)
  2. `kill_reminiscentia` : k heads with most positive R (Associative Content Routers)
  3. `kill_neutral_ctrl`  : k heads with |R| closest to 0 (Neutral Control)
"""

import json
import os
import sys
import time
from collections import defaultdict
import numpy as np
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from reminiscentia_probe import ablate_cache
from attention_head_probe import js_divergence
from surgical_head_intervention import (
    SurgicalHeadAblator,
    evaluate_discursive_probe,
    evaluate_associative_chains,
    evaluate_positional_copy,
)

# Import full 30-pair-per-mode Busa corpus
from corpus import CORPUS


@torch.no_grad()
def rank_all_208_heads(model, tokenizer, prompt: str) -> list[dict]:
    """Computes R_{l,h} for all 26 x 8 = 208 heads and returns full list of head records."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]

    full_out = model(input_ids=input_ids, output_attentions=True, use_cache=True)
    num_layers = len(full_out.attentions)
    num_heads = full_out.attentions[0].shape[1]

    prefix_ids = input_ids[:, :-1]
    query_id = input_ids[:, -1:]
    prefill_out = model(input_ids=prefix_ids, use_cache=True)
    pristine_cache = prefill_out.past_key_values

    base_step = model(
        input_ids=query_id,
        past_key_values=ablate_cache(model, pristine_cache, "none", [])[0],
        output_attentions=True,
        use_cache=True,
    )

    all_heads = []
    for l_idx in range(num_layers):
        attn_full = full_out.attentions[l_idx][0].float().cpu()
        bos_sink = attn_full[:, 4:, 0].mean(dim=-1)

        perm_cache, perm = ablate_cache(
            model, pristine_cache, "permute_rerotate", [l_idx], seed=107
        )
        perm_step = model(
            input_ids=query_id,
            past_key_values=perm_cache,
            output_attentions=True,
            use_cache=True,
        )

        a_base = base_step.attentions[l_idx][0, :, 0, :].float().cpu()
        a_perm = perm_step.attentions[l_idx][0, :, 0, :].float().cpu()
        perm_cpu = perm.cpu()

        content_base = a_base[:, 1:-1]
        content_perm = a_perm[:, 1:-1]
        content_relocated = a_base[:, perm_cpu[1:]]

        d_pos = js_divergence(content_perm, content_base)
        d_sem = js_divergence(content_perm, content_relocated)
        rem_index = ((d_pos - d_sem) / (d_pos + d_sem + 1e-9)).numpy()

        for h_idx in range(num_heads):
            all_heads.append(
                {
                    "layer": int(l_idx),
                    "head": int(h_idx),
                    "bos_sink_mass": float(bos_sink[h_idx]),
                    "reminiscentia_index": float(rem_index[h_idx]),
                }
            )

    return all_heads


def prepare_busa_batches(tokenizer, target_modes: list[str]):
    """
    Pre-tokenizes the 30 pairs per mode from busa-in-geometry/corpus.py (plus swap pairs
    for 9_reflexive_reditio and 1_locative) and groups them by exact token length T
    for zero-padding batched execution on MPS.
    """
    entries = []
    for mode in target_modes:
        pairs = CORPUS[mode]
        for pair_idx, (x, y) in enumerate(pairs):
            for is_swap, (sx, sy) in [(False, (x, y)), (True, (y, x))]:
                if is_swap and mode not in ("1_locative", "9_reflexive_reditio"):
                    continue
                text = f"The {sx} is in the {sy}."
                enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
                off = enc.pop("offset_mapping")[0].tolist()

                def last_tok(word, start_from=0):
                    s = text.index(word, start_from)
                    e = s + len(word)
                    idx = [i for i, (b, en) in enumerate(off) if en > b and b < e and en > s]
                    return idx[-1]

                ix = last_tok(sx)
                i_in = last_tok("in", text.index(" is ") + 4)
                iy = last_tok(sy, text.index(" in ") + 4)

                entries.append(
                    {
                        "mode": mode if not is_swap else f"{mode}__swap",
                        "pair_idx": pair_idx,
                        "input_ids": enc["input_ids"][0],
                        "ix": ix,
                        "i_in": i_in,
                        "iy": iy,
                    }
                )

    by_len = defaultdict(list)
    for idx, e in enumerate(entries):
        by_len[int(e["input_ids"].shape[0])].append((idx, e))

    return entries, by_len


@torch.no_grad()
def evaluate_busa_full_corpus(model, entries, by_len, device, target_layers=(14, 16, 18, 20, 22, 24)):
    """
    Runs all 180 sentences grouped by exact sequence length in ~5 batched forward passes,
    then computes:
      - Grassmann 2D Subspace Angles (1_locative vs 9_reflexive_reditio, 8_intentional vs 9_reflexive_reditio,
        6_virtual_causal vs 9_reflexive_reditio)
      - Fisher Discriminant Ratio J_Fisher(1_locative, 9_reflexive_reditio) on Δv = h_Y - h_X
      - Centroid Cosine Distance 1 - cos(μ_loc, μ_ref)
      - Participation Ratio (effective dimensionality) of 9_reflexive_reditio
      - Reflexive Swap Asymmetry cos(Δv(X in Y), Δv(Y in X))
    """
    n_total = len(entries)
    deltas_by_layer = {l: np.zeros((n_total, model.config.hidden_size), dtype=np.float32) for l in target_layers}
    in_vecs_by_layer = {l: np.zeros((n_total, model.config.hidden_size), dtype=np.float32) for l in target_layers}

    for seq_len, batch_items in by_len.items():
        idxs = [item[0] for item in batch_items]
        batch_ids = torch.stack([item[1]["input_ids"] for item in batch_items], dim=0).to(device)
        out = model(input_ids=batch_ids, output_hidden_states=True)

        for l in target_layers:
            hs = out.hidden_states[l + 1].float().cpu().numpy()  # [B, T, d]
            for b_i, (orig_idx, e) in enumerate(batch_items):
                deltas_by_layer[l][orig_idx] = hs[b_i, e["iy"]] - hs[b_i, e["ix"]]
                in_vecs_by_layer[l][orig_idx] = hs[b_i, e["i_in"]]

    main_modes = ["1_locative", "6_virtual_causal", "8_intentional", "9_reflexive_reditio"]
    mode_indices = {
        m: [i for i, e in enumerate(entries) if e["mode"] == m]
        for m in main_modes
    }
    ref_swap_indices = [i for i, e in enumerate(entries) if e["mode"] == "9_reflexive_reditio__swap"]

    def grassmann_angle(A_mat, B_mat, k=2):
        # Location subspace (uncentered per-mode SVD after global centering, matching busa-in-geometry/analyze.py)
        u_a = np.linalg.svd(A_mat, full_matrices=False)[2][:k].T
        u_b = np.linalg.svd(B_mat, full_matrices=False)[2][:k].T
        s = np.clip(np.linalg.svd(u_a.T @ u_b, compute_uv=False), -1.0, 1.0)
        return float(np.degrees(np.arccos(s)).mean())

    def participation_ratio(X):
        s2 = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
        return float((s2.sum() ** 2) / ((s2 ** 2).sum() + 1e-12))

    ang_loc_ref, ang_int_ref, ang_vc_ref = [], [], []
    in_ang_loc_ref = []
    fisher_loc_ref = []
    centroid_dist_loc_ref = []
    pr_ref = []
    swap_cos_ref = []

    all_main_idx = [i for m in main_modes for i in mode_indices[m]]

    for l in target_layers:
        dv_all = deltas_by_layer[l]
        global_mean = dv_all[all_main_idx].mean(axis=0, keepdims=True)
        dv_c = dv_all - global_mean

        in_all = in_vecs_by_layer[l]
        in_mean = in_all[all_main_idx].mean(axis=0, keepdims=True)
        in_c = in_all - in_mean

        m_loc = dv_c[mode_indices["1_locative"]]
        m_vc = dv_c[mode_indices["6_virtual_causal"]]
        m_int = dv_c[mode_indices["8_intentional"]]
        m_ref = dv_c[mode_indices["9_reflexive_reditio"]]
        m_ref_sw = dv_c[ref_swap_indices]

        ang_loc_ref.append(grassmann_angle(m_loc, m_ref, k=2))
        ang_int_ref.append(grassmann_angle(m_int, m_ref, k=2))
        ang_vc_ref.append(grassmann_angle(m_vc, m_ref, k=2))

        in_ang_loc_ref.append(
            grassmann_angle(in_c[mode_indices["1_locative"]], in_c[mode_indices["9_reflexive_reditio"]], k=2)
        )

        # Fisher discriminant ratio: ||mu_1 - mu_2||^2 / (Var_1 + Var_2)
        mu_loc = m_loc.mean(axis=0)
        mu_ref = m_ref.mean(axis=0)
        between_sq = float(np.sum((mu_loc - mu_ref) ** 2))
        within_var = float(np.mean(np.sum((m_loc - mu_loc) ** 2, axis=-1)) + np.mean(np.sum((m_ref - mu_ref) ** 2, axis=-1)))
        fisher_loc_ref.append(between_sq / (within_var + 1e-9))

        cos_lr = float(np.dot(mu_loc, mu_ref) / (np.linalg.norm(mu_loc) * np.linalg.norm(mu_ref) + 1e-9))
        centroid_dist_loc_ref.append(1.0 - cos_lr)

        pr_ref.append(participation_ratio(m_ref))

        pair_cos = [
            float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            for a, b in zip(m_ref, m_ref_sw)
        ]
        swap_cos_ref.append(float(np.mean(pair_cos)))

    return {
        "phase2_angle_locative_vs_reflexive_deg": round(float(np.mean(ang_loc_ref)), 2),
        "phase2_angle_intentional_vs_reflexive_deg": round(float(np.mean(ang_int_ref)), 2),
        "phase2_angle_virtual_causal_vs_reflexive_deg": round(float(np.mean(ang_vc_ref)), 2),
        "phase1_in_angle_locative_vs_reflexive_deg": round(float(np.mean(in_ang_loc_ref)), 2),
        "fisher_discriminant_locative_vs_reflexive": round(float(np.mean(fisher_loc_ref)), 4),
        "centroid_cosine_dist_locative_vs_reflexive": round(float(np.mean(centroid_dist_loc_ref)), 4),
        "reflexive_participation_ratio": round(float(np.mean(pr_ref)), 3),
        "reflexive_swap_asymmetry_cosine": round(float(np.mean(swap_cos_ref)), 4),
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/gemma-2-2b"
    print(f"[*] Loading {model_id} on {device} for Dose-Response Curve...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    print(f"[*] Loaded in {time.time() - t0:.1f}s.")

    prompt_rem = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    print("[*] Ranking all 208 attention heads by Reminiscentia Index R_{l,h}...")
    all_heads = rank_all_208_heads(model, tokenizer, prompt_rem)

    # Sort poles (filtering out near-pure BOS sinks > 0.85 so we ablate active routing heads first,
    # then appending remaining heads if needed)
    active = [h for h in all_heads if h["bos_sink_mass"] < 0.85]
    sinks = [h for h in all_heads if h["bos_sink_mass"] >= 0.85]

    memoria_ranked = (
        sorted(active, key=lambda x: x["reminiscentia_index"])
        + sorted(sinks, key=lambda x: x["reminiscentia_index"])
    )
    reminiscentia_ranked = (
        sorted(active, key=lambda x: x["reminiscentia_index"], reverse=True)
        + sorted(sinks, key=lambda x: x["reminiscentia_index"], reverse=True)
    )
    neutral_ranked = (
        sorted(active, key=lambda x: abs(x["reminiscentia_index"]))
        + sorted(sinks, key=lambda x: abs(x["reminiscentia_index"]))
    )

    print(f"[*] Preparing 180-sentence Busa corpus batches (`1_locative`, `6_virtual_causal`, `8_intentional`, `9_reflexive_reditio`)...")
    target_modes = ["1_locative", "6_virtual_causal", "8_intentional", "9_reflexive_reditio"]
    entries, by_len = prepare_busa_batches(tokenizer, target_modes)
    print(f"[*] Prepared {len(entries)} sentences across {len(by_len)} exact-length batches.\n")

    doses = [0, 4, 8, 16, 32, 48]
    families = [
        ("kill_memoria", memoria_ranked),
        ("kill_reminiscentia", reminiscentia_ranked),
        ("kill_neutral_ctrl", neutral_ranked),
    ]

    curve_results = {
        "model": model_id,
        "total_heads": 208,
        "doses": doses,
        "baseline_k0": None,
        "families": {fam: [] for fam, _ in families},
    }

    # Evaluate k = 0 once
    print("=== Evaluating Baseline (k = 0 / 208 heads, 0.0%) ===")
    with SurgicalHeadAblator(model, []):
        base_a = evaluate_discursive_probe(model, tokenizer, device)
        base_b = evaluate_associative_chains(model, tokenizer, device)
        base_c = evaluate_positional_copy(model, tokenizer, device)
        base_d = evaluate_busa_full_corpus(model, entries, by_len, device)

    base_rec = {
        "k": 0,
        "pct_heads": 0.0,
        "discursive_3gram_div": base_a["unique_3gram_ratio"],
        "discursive_sample": base_a["generated_text"][:75],
        "associative_target_mass": base_b["mean_target_prob_mass"],
        "reditio_mind_prob": base_b["items"][1]["target_prob_mass"],
        "verbatim_first_tok_prob": base_c["mean_first_token_prob"],
        "verbatim_copy_acc": base_c["mean_copy_accuracy"],
        "symbolic_ring_prob": base_c["items"][2]["first_token_prob"],
        "busa_geometry": base_d,
    }
    curve_results["baseline_k0"] = base_rec
    print(
        f"  [k=00] AssocMass={base_Rec['associative_target_mass']:.4f} (Reditio={base_rec['reditio_mind_prob']:.4f}) | "
        f"CopyProb={base_rec['verbatim_first_token_prob']:.4f} (Acc={base_rec['verbatim_copy_acc']:.1%}) | "
        f"Busa Angle(Loc,Ref)={base_d['phase2_angle_locative_vs_reflexive_deg']:.2f}° | "
        f"Fisher={base_d['fisher_discriminant_locative_vs_reflexive']:.4f} | "
        f"SwapCos={base_d['reflexive_swap_asymmetry_cosine']:+.4f}\n"
        if False else
        f"  [k=00] AssocMass={base_rec['associative_target_mass']:.4f} (Reditio={base_rec['reditio_mind_prob']:.4f}) | "
        f"CopyProb={base_rec['verbatim_first_tok_prob']:.4f} (Acc={base_rec['verbatim_copy_acc']:.1%}) | "
        f"Busa Angle(Loc,Ref)={base_d['phase2_angle_locative_vs_reflexive_deg']:.2f}° | "
        f"Fisher={base_d['fisher_discriminant_locative_vs_reflexive']:.4f} | "
        f"SwapCos={base_d['reflexive_swap_asymmetry_cosine']:+.4f}\n"
    )

    for fam_name, ranked_list in families:
        print(f"=== Sweeping Family: {fam_name} ===")
        curve_results["families"][fam_name].append(base_rec)
        for k in doses[1:]:
            heads = [(h["layer"], h["head"]) for h in ranked_list[:k]]
            mean_r = float(np.mean([h["reminiscentia_index"] for h in ranked_list[:k]]))
            with SurgicalHeadAblator(model, heads):
                pa = evaluate_discursive_probe(model, tokenizer, device)
                pb = evaluate_associative_chains(model, tokenizer, device)
                pc = evaluate_positional_copy(model, tokenizer, device)
                pd = evaluate_busa_full_corpus(model, entries, by_len, device)

            rec = {
                "k": k,
                "pct_heads": round(100.0 * k / 208.0, 2),
                "mean_ablated_R": round(mean_r, 4),
                "discursive_3gram_div": pa["unique_3gram_ratio"],
                "discursive_sample": pa["generated_text"][:75],
                "associative_target_mass": pb["mean_target_prob_mass"],
                "reditio_mind_prob": pb["items"][1]["target_prob_mass"],
                "verbatim_first_tok_prob": pc["mean_first_token_prob"],
                "verbatim_copy_acc": pc["mean_copy_accuracy"],
                "symbolic_ring_prob": pc["items"][2]["first_token_prob"],
                "busa_geometry": pd,
            }
            curve_results["families"][fam_name].append(rec)
            print(
                f"  [k={k:02d} ({rec['pct_heads']:>5.1f}%, R̄={mean_r:+.2f})] "
                f"Assoc={rec['associative_target_mass']:.4f} (Reditio={rec['reditio_mind_prob']:.4f}) | "
                f"CopyP={rec['verbatim_first_tok_prob']:.4f} (Acc={rec['verbatim_copy_acc']:.1%}, SymRing={rec['symbolic_ring_prob']:.3f}) | "
                f"Angle(Loc,Ref)={pd['phase2_angle_locative_vs_reflexive_deg']:.2f}° | "
                f"Fisher={pd['fisher_discriminant_locative_vs_reflexive']:.4f} | "
                f"SwapCos={pd['reflexive_swap_asymmetry_cosine']:+.4f}"
            )
        print()

    out_path = "runs/dose_response_curve.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(curve_results, f, indent=2)
    print(f"[+] Saved complete dose-response ledger to {out_path}")


if __name__ == "__main__":
    main()
