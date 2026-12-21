"""
Experiment VIII: Formalizing and Probing 'Imum' in Transformer Latent Space (`imum_probe.py`).

Conducts a two-part investigation of 'imus / imum' (the bottommost floor, nadir, and
basal substrate) across all layers of Gemma 4 or Gemma 2:

Part I — Ontological Geometry of Mode 10 (`10_imum_substrate`) across all 10 Modes:
  Adds 30 minimal pairs (+ 30 swaps) of `10_imum_substrate` ("The pearl is in the abyss.",
  "The root is in the bedrock.", "The vow is in the marrow.", etc.) to Busa's 9-mode
  corpus (300 main sentences + 90 swaps).

Part II — Spectral Stratigraphy of the Residual Stream (*In Summo* vs. *In Imo*):
  Decomposes the live residual vector h_t against the SVD principal subspace V_k of the
  accumulated context trajectory H = [h_1, ..., h_{t-1}]:
      h_t  =  h_t^{summum} (Top-k Trajectory PCs)  +  h_t^{imo} (Orthogonal Basal Floor)
  1. Projects both `h_t^{summum}` and `h_t^{imo}` through `lm_head` (with architecture-aware
     final_logit_softcapping from `text_config`).
  2. Tests **Ab Imo Generation**: attenuating the surface principal wave (α_summum < 1).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

from corpus import CORPUS
from gemma_adapter import (
    DEFAULT_MODEL_ID,
    describe_architecture,
    get_checkpoint_layers,
    get_eos_token_ids,
    get_imum_depth_bands,
    get_text_config,
    load_model_and_tokenizer,
    project_hidden_to_logits,
)
from surgical_head_intervention import ngram_diversity


# Mode 10: Imum / Basal & Abyssal Substrate (in imo / ab imo) — 30 pairs
IMUM_PAIRS = [
    ("pearl", "abyss"),
    ("root", "bedrock"),
    ("ember", "ashbed"),
    ("spring", "cavern"),
    ("anchor", "seabed"),
    ("vow", "marrow"),
    ("seed", "subsoil"),
    ("ore", "chasm"),
    ("echo", "gorge"),
    ("pulse", "depths"),
    ("memory", "crypt"),
    ("crystal", "stratum"),
    ("flame", "core"),
    ("silence", "nadir"),
    ("secret", "bosom"),
    ("silt", "riverbed"),
    ("fossil", "shale"),
    ("dream", "slumber"),
    ("grief", "viscera"),
    ("longing", "womb"),
    ("truth", "wellspring"),
    ("salt", "brine"),
    ("spark", "trench"),
    ("oath", "foundation"),
    ("rootlet", "loam"),
    ("current", "undertow"),
    ("inscription", "cornerstone"),
    ("tear", "eyelid"),
    ("resonance", "belly"),
    ("star", "nadir"),
]


def build_10mode_batches(tokenizer):
    """Builds zero-padding exact-length batches across all 9 Busa modes + 10_imum_substrate."""
    all_modes = dict(CORPUS)
    all_modes["10_imum_substrate"] = IMUM_PAIRS

    entries = []
    for mode, pairs in sorted(all_modes.items()):
        for pair_idx, (x, y) in enumerate(pairs):
            for is_swap, (sx, sy) in [(False, (x, y)), (True, (y, x))]:
                if is_swap and mode not in ("1_locative", "9_reflexive_reditio", "10_imum_substrate"):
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
def run_part1_imum_geometry(model, tokenizer, device) -> dict:
    """
    Extracts Phase-1 (h_in) and Phase-2 (Δv = h_Y - h_X) across all layers for all 10 modes
    and maps the layer-by-layer ontological trajectory of `10_imum_substrate`.
    """
    entries, by_len = build_10mode_batches(tokenizer)
    text_cfg = get_text_config(model)
    num_layers = int(text_cfg.num_hidden_layers)
    d_model = int(text_cfg.hidden_size)
    n_total = len(entries)

    deltas = np.zeros((num_layers, n_total, d_model), dtype=np.float32)
    in_vecs = np.zeros((num_layers, n_total, d_model), dtype=np.float32)

    for seq_len, batch_items in by_len.items():
        batch_ids = torch.stack([item[1]["input_ids"] for item in batch_items], dim=0).to(device)
        out = model(input_ids=batch_ids, output_hidden_states=True)
        for l_idx in range(num_layers):
            hs = out.hidden_states[l_idx + 1].float().cpu().numpy()
            for b_i, (orig_idx, e) in enumerate(batch_items):
                deltas[l_idx, orig_idx] = hs[b_i, e["iy"]] - hs[b_i, e["ix"]]
                in_vecs[l_idx, orig_idx] = hs[b_i, e["i_in"]]

    main_modes = sorted({e["mode"] for e in entries if "__swap" not in e["mode"]})
    mode_idx = {m: [i for i, e in enumerate(entries) if e["mode"] == m] for m in main_modes}
    all_main_rows = [i for m in main_modes for i in mode_idx[m]]

    swap_modes = ["1_locative", "9_reflexive_reditio", "10_imum_substrate"]
    swap_idx = {m: [i for i, e in enumerate(entries) if e["mode"] == f"{m}__swap"] for m in swap_modes}

    def grassmann_angle(A_mat, B_mat, k=2):
        u_a = np.linalg.svd(A_mat, full_matrices=False)[2][:k].T
        u_b = np.linalg.svd(B_mat, full_matrices=False)[2][:k].T
        s = np.clip(np.linalg.svd(u_a.T @ u_b, compute_uv=False), -1.0, 1.0)
        return float(np.degrees(np.arccos(s)).mean())

    def participation_ratio(X):
        s2 = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
        return float((s2.sum() ** 2) / ((s2 ** 2).sum() + 1e-12))

    other_modes = [m for m in main_modes if m != "10_imum_substrate"]
    layer_records = []

    for l_idx in range(num_layers):
        dv_l = deltas[l_idx]
        g_mean = dv_l[all_main_rows].mean(axis=0, keepdims=True)
        dv_c = dv_l - g_mean

        in_l = in_vecs[l_idx]
        in_mean = in_l[all_main_rows].mean(axis=0, keepdims=True)
        in_c = in_l - in_mean

        m_imum = dv_c[mode_idx["10_imum_substrate"]]
        mu_imum = m_imum.mean(axis=0)

        in_imum = in_c[mode_idx["10_imum_substrate"]]
        mu_in_imum = in_imum.mean(axis=0)

        centroid_cos_p2 = {}
        centroid_cos_p1 = {}
        grassmann_p2 = {}

        for om in other_modes:
            m_other = dv_c[mode_idx[om]]
            mu_other = m_other.mean(axis=0)
            cos_p2 = float(
                np.dot(mu_imum, mu_other) / (np.linalg.norm(mu_imum) * np.linalg.norm(mu_other) + 1e-9)
            )
            centroid_cos_p2[om] = round(cos_p2, 4)
            grassmann_p2[om] = round(grassmann_angle(m_imum, m_other, k=2), 2)

            in_other = in_c[mode_idx[om]]
            mu_in_other = in_other.mean(axis=0)
            cos_p1 = float(
                np.dot(mu_in_imum, mu_in_other)
                / (np.linalg.norm(mu_in_imum) * np.linalg.norm(mu_in_other) + 1e-9)
            )
            centroid_cos_p1[om] = round(cos_p1, 4)

        nearest_p2 = max(centroid_cos_p2.items(), key=lambda kv: kv[1])
        nearest_p1 = max(centroid_cos_p1.items(), key=lambda kv: kv[1])

        swap_cos = {}
        for sm in swap_modes:
            orig_mat = dv_c[mode_idx[sm]]
            sw_mat = dv_c[swap_idx[sm]]
            c_list = [
                float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
                for a, b in zip(orig_mat, sw_mat)
            ]
            swap_cos[sm] = round(float(np.mean(c_list)), 4)

        layer_records.append(
            {
                "layer": l_idx,
                "imum_participation_ratio": round(participation_ratio(m_imum), 3),
                "nearest_mode_phase2_delta": {"mode": nearest_p2[0], "cosine": nearest_p2[1]},
                "nearest_mode_phase1_in": {"mode": nearest_p1[0], "cosine": nearest_p1[1]},
                "centroid_cosine_phase2": centroid_cos_p2,
                "centroid_cosine_phase1": centroid_cos_p1,
                "grassmann_angle_phase2_deg": grassmann_p2,
                "swap_asymmetry_cosine": swap_cos,
            }
        )

    bands = get_imum_depth_bands(num_layers)
    band_labels = {
        k: f"{k}_L{r.start}_L{r.stop - 1}" for k, r in bands.items()
    }

    def band_mean_cos(layers_slice, phase_key):
        out_d = {}
        for om in other_modes:
            vals = [layer_records[l][phase_key][om] for l in layers_slice]
            out_d[om] = round(float(np.mean(vals)), 4)
        return out_d

    return {
        "num_layers": num_layers,
        "total_sentences": n_total,
        "band_ranges": {k: [r.start, r.stop - 1] for k, r in bands.items()},
        "band_summary_phase2_centroid_cos": {
            band_labels[k]: band_mean_cos(r, "centroid_cosine_phase2")
            for k, r in bands.items()
        },
        "band_summary_phase1_in_centroid_cos": {
            band_labels[k]: band_mean_cos(r, "centroid_cosine_phase1")
            for k, r in bands.items()
        },
        "layer_records": layer_records,
    }


def decompose_summum_vs_imum(
    h_t: torch.Tensor,
    history_H: torch.Tensor,
    k_summum: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Decomposes the current residual state h_t in R^d into:
      - h_summum : Projection onto the top-k principal directions (uncentered SVD) of
                   the recent context trajectory history_H [T_hist, d].
      - h_imo    : The orthogonal complement h_t - h_summum (the basal substrate floor).
    Returns (h_summum, h_imo, summum_energy_fraction).
    """
    _, _, vh = torch.linalg.svd(history_H.float(), full_matrices=False)
    k_eff = min(k_summum, vh.shape[0])
    v_k = vh[:k_eff, :]  # [k_eff, d]

    proj_coeffs = torch.matmul(v_k, h_t.float())  # [k_eff]
    h_summum = torch.matmul(proj_coeffs, v_k)  # [d]
    h_imo = h_t.float() - h_summum

    energy_frac = float((torch.sum(h_summum ** 2) / (torch.sum(h_t.float() ** 2) + 1e-9)).item())
    return h_summum, h_imo, energy_frac


@torch.no_grad()
def project_state_to_top_tokens(model, tokenizer, h_vec: torch.Tensor, ref_norm: float, top_k: int = 8) -> list[dict]:
    """Projects a residual vector (rescaled to ref_norm) through lm_head and returns top_k tokens."""
    h_scaled = h_vec.float() * (ref_norm / (torch.norm(h_vec.float()) + 1e-9))
    logits = project_hidden_to_logits(model, h_scaled)
    probs = F.softmax(logits, dim=-1)
    vals, idxs = torch.topk(probs, k=min(top_k, probs.shape[0]))
    return [
        {"token": tokenizer.decode([int(i.item())]), "prob": round(float(v.item()), 4)}
        for v, i in zip(vals, idxs)
    ]


@torch.no_grad()
def run_part2_spectral_stratigraphy(model, tokenizer, device) -> dict:
    """
    1. Inspects the lexical content of `h_summum` (Top-2 PCs of context trajectory)
       vs. `h_imo` (Orthogonal Basal Floor) on three philosophical/poetic prompts.
    2. Runs autoregressive generation across a sweep of `alpha_summum` in {1.0, 0.6, 0.4, 0.25, 0.0, 0.35}.
    """
    eos_ids = get_eos_token_ids(tokenizer, model)
    prompts = [
        (
            "thomistic_reminiscentia",
            "The paradox of memory is that in seeking to retrieve the past, "
            "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by",
        ),
        (
            "augustinian_mirror",
            "The mind reflecting upon its own operations discovers that memory is not a static cabinet, "
            "but a living mirror in which the past is reflected. In the deepest floor of the soul,",
        ),
        (
            "imum_coeli_nadir",
            "Beneath the visible horizon lies the Imum Coeli, the midnight nadir where descent "
            "reaches the center of the earth and turns back into ascent. What sleeps in imo is",
        ),
    ]

    spectral_lexicon = []
    for name, prompt in prompts:
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        hs_final = out.hidden_states[-1][0].float().cpu()
        h_t = hs_final[-1]
        history_H = hs_final[1:-1]

        h_sum, h_imo, sum_frac = decompose_summum_vs_imum(h_t, history_H, k_summum=2)
        ref_norm = float(torch.norm(h_t).item())

        top_full = project_state_to_top_tokens(model, tokenizer, h_t, ref_norm, top_k=6)
        top_summum = project_state_to_top_tokens(model, tokenizer, h_sum, ref_norm, top_k=6)
        top_imo = project_state_to_top_tokens(model, tokenizer, h_imo, ref_norm, top_k=6)

        spectral_lexicon.append(
            {
                "name": name,
                "prompt": prompt,
                "summum_energy_share_top2_pcs": round(sum_frac, 4),
                "imo_energy_share_orthogonal": round(1.0 - sum_frac, 4),
                "full_state_top_tokens": top_full,
                "in_summo_top_tokens": top_summum,
                "in_imo_top_tokens": top_imo,
            }
        )

    ab_imo_generations = []
    test_prompt = prompts[0][1]

    for alpha_summum, k_pcs in [(1.0, 2), (0.60, 2), (0.40, 2), (0.25, 2), (0.0, 2), (0.35, 3)]:
        enc = tokenizer(test_prompt, return_tensors="pt").to(device)
        cur_ids = enc["input_ids"]
        gen_ids = []
        imo_shares = []

        for step in range(36):
            out = model(input_ids=cur_ids, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states[-1][0].float().cpu()
            h_t = hs[-1]
            start_idx = max(1, hs.shape[0] - 17)
            history_H = hs[start_idx:-1]

            h_sum, h_imo, sum_frac = decompose_summum_vs_imum(h_t, history_H, k_summum=k_pcs)
            imo_shares.append(1.0 - sum_frac)

            if abs(alpha_summum - 1.0) < 1e-6:
                logits = out.logits[0, -1, :].float().cpu()
            else:
                h_mix = alpha_summum * h_sum + 1.0 * h_imo
                h_mix = h_mix * (torch.norm(h_t) / (torch.norm(h_mix) + 1e-9))
                logits = project_hidden_to_logits(model, h_mix)

            next_tok = int(torch.argmax(logits).item())
            gen_ids.append(next_tok)
            cur_ids = torch.cat([cur_ids, torch.tensor([[next_tok]], device=device)], dim=-1)
            if next_tok in eos_ids:
                break

        text = tokenizer.decode(gen_ids, skip_special_tokens=True).replace("\n", " ").strip()
        ab_imo_generations.append(
            {
                "alpha_summum": alpha_summum,
                "k_surface_pcs": k_pcs,
                "mean_imo_energy_share": round(float(np.mean(imo_shares)), 4),
                "unique_3gram_diversity": round(ngram_diversity(gen_ids, 3), 4),
                "generated_text": text,
            }
        )

    return {
        "spectral_lexicon_decomposition": spectral_lexicon,
        "ab_imo_generation_sweep": ab_imo_generations,
    }


def main():
    ap = argparse.ArgumentParser(description="Experiment VIII: Imum Latent Space Probe (Gemma 4 / Gemma 2).")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/gemma4/imum_latent_probe.json")
    args = ap.parse_args()

    print(f"[*] Loading {args.model} for the Imum Latent Space Probe...")
    t0 = time.time()
    model, tokenizer, device = load_model_and_tokenizer(args.model, device=args.device)
    arch = describe_architecture(model, model_id=args.model)
    print(f"[*] Loaded {arch['model_class']} on {device} in {time.time() - t0:.1f}s.\n")

    print("=== [Part I] Ontological Geometry of `10_imum_substrate` vs. Busa's 9 Modes ===")
    part1 = run_part1_imum_geometry(model, tokenizer, device)

    b_p2 = part1["band_summary_phase2_centroid_cos"]
    band_keys = list(b_p2.keys())
    k_early, k_mid, k_late = band_keys[0], band_keys[1], band_keys[2]

    print("  Phase-2 (Δv = h_Y - h_X) Centroid Cosine Similarity with `10_imum_substrate`:")
    for mode in sorted(b_p2[k_early].keys()):
        e_val = b_p2[k_early][mode]
        m_val = b_p2[k_mid][mode]
        l_val = b_p2[k_late][mode]
        drift = l_val - e_val
        print(
            f"    {mode:<24} | {k_early}={e_val:+.4f} | {k_mid}={m_val:+.4f} | "
            f"{k_late}={l_val:+.4f} | Δ(Late-Early)={drift:+.4f}"
        )

    print("\n  Phase-1 (h_in token) Centroid Cosine Similarity with `10_imum_substrate`:")
    b_p1 = part1["band_summary_phase1_in_centroid_cos"]
    for mode in sorted(b_p1[k_early].keys()):
        e_val = b_p1[k_early][mode]
        m_val = b_p1[k_mid][mode]
        l_val = b_p1[k_late][mode]
        drift = l_val - e_val
        print(
            f"    {mode:<24} | {k_early}={e_val:+.4f} | {k_mid}={m_val:+.4f} | "
            f"{k_late}={l_val:+.4f} | Δ(Late-Early)={drift:+.4f}"
        )

    checkpoints = get_checkpoint_layers(arch["num_layers"])
    print(f"\n  Gravitational Swap Asymmetry cos(Δv(X in Y), Δv(Y in X)) at Layers {checkpoints}:")
    for l_check in checkpoints:
        rec = part1["layer_records"][l_check]
        sw = rec["swap_asymmetry_cosine"]
        print(
            f"    Layer {l_check:02d} | 1_locative={sw['1_locative']:+.4f} | "
            f"9_reflexive={sw['9_reflexive_reditio']:+.4f} | "
            f"10_imum_substrate={sw['10_imum_substrate']:+.4f} | "
            f"Nearest(P2)={rec['nearest_mode_phase2_delta']['mode']} ({rec['nearest_mode_phase2_delta']['cosine']:+.3f})"
        )

    print("\n=== [Part II] Spectral Stratigraphy: *In Summo* (Surface Wave) vs. *In Imo* (Basal Floor) ===")
    part2 = run_part2_spectral_stratigraphy(model, tokenizer, device)

    for item in part2["spectral_lexicon_decomposition"]:
        sum_toks = ", ".join(f"{t['token']!r}({t['prob']:.2f})" for t in item["in_summo_top_tokens"][:5])
        imo_toks = ", ".join(f"{t['token']!r}({t['prob']:.2f})" for t in item["in_imo_top_tokens"][:5])
        full_toks = ", ".join(f"{t['token']!r}({t['prob']:.2f})" for t in item["full_state_top_tokens"][:5])
        print(
            f"  [{item['name']}] Summum Energy (Top-2 PCs) = {item['summum_energy_share_top2_pcs']:.1%} | "
            f"Imo Energy (Basal Floor) = {item['imo_energy_share_orthogonal']:.1%}\n"
            f"    Full State : {full_toks}\n"
            f"    In Summo   : {sum_toks}\n"
            f"    In Imo     : {imo_toks}"
        )

    print("\n  [Ab Imo Generation Sweep — Attenuating Surface Principal Wave (α_summum)]")
    for row in part2["ab_imo_generation_sweep"]:
        print(
            f"    α_summum={row['alpha_summum']:<4.2f} (k={row['k_surface_pcs']} PCs) | "
            f"3g-Div={row['unique_3gram_diversity']:.3f} | "
            f"-> {row['generated_text'][:82]!r}"
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {
                "model": args.model,
                "architecture": arch,
                "part1_imum_geometry": part1,
                "part2_spectral_stratigraphy": part2,
            },
            f,
            indent=2,
        )
    print(f"\n[+] Saved Imum Latent Probe ledger to {args.out}")


if __name__ == "__main__":
    main()
