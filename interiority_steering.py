"""
Experiment VI: The Differential Interiority Gain Dial (`interiority_steering.py`).

Operates inside the Golden Window: simultaneously scales the top-k purest Static Positional
Indexers (MEMORIA_TOPk) by γ_mem and top-k Associative Content Routers (REMINISCENTIA_TOPk)
by γ_rem via continuous pre-hooks on `layer.self_attn.o_proj`:

    o_head^{(l,h)}  <--  γ_{l,h} * o_head^{(l,h)}

Resolves per-layer `head_dim` dynamically for Gemma 4's heterogeneous sliding/global layers
and handles Gemma 4's KV-sharing layers cleanly in the Augustinian `memoria_sui` loop.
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
from dose_response_curve import evaluate_busa_full_corpus, prepare_busa_batches
from gemma_adapter import (
    DEFAULT_MODEL_ID,
    describe_architecture,
    get_decoder_layers,
    get_eos_token_ids,
    get_layer_head_dim,
    get_mid_kv_layer_idx,
    get_output_cache,
    get_text_config,
    load_model_and_tokenizer,
)
from memoria_sui_probe import effective_spectral_rank
from surgical_head_intervention import (
    evaluate_associative_chains,
    evaluate_discursive_probe,
    evaluate_positional_copy,
    ngram_diversity,
)


class DifferentialHeadSteering:
    """
    Context manager that applies continuous multiplicative gains γ_{l,h} to targeted
    query heads `(layer_idx, head_idx)` right before `self_attn.o_proj`.
    Supports heterogeneous per-layer `head_dim` (Gemma 4 sliding vs. global layers) and
    multimodal wrapper models (`Gemma4ForConditionalGeneration`).
    """

    def __init__(self, model, head_gains: dict[tuple[int, int], float]):
        self.model = model
        self.gains_by_layer: dict[int, list[tuple[int, float]]] = {}
        for (l_idx, h_idx), gamma in head_gains.items():
            if abs(gamma - 1.0) > 1e-6:
                self.gains_by_layer.setdefault(int(l_idx), []).append((int(h_idx), float(gamma)))
        self.handles = []
        self.num_heads = int(get_text_config(model).num_attention_heads)

    def _make_pre_hook(self, layer_idx: int, layer_gains: list[tuple[int, float]]):
        num_h = self.num_heads
        h_dim = get_layer_head_dim(self.model, layer_idx)

        def pre_hook(module, args):
            x = args[0].clone()
            bsz, seq_len, width = x.shape
            eff_h_dim = width // num_h if width != num_h * h_dim else h_dim
            x_view = x.view(bsz, seq_len, num_h, eff_h_dim)
            for h_idx, gamma in layer_gains:
                x_view[:, :, h_idx, :] = x_view[:, :, h_idx, :] * gamma
            return (x_view.view(bsz, seq_len, width),) + args[1:]

        return pre_hook

    def __enter__(self):
        layers = get_decoder_layers(self.model)
        for l_idx, layer_gains in self.gains_by_layer.items():
            o_proj = layers[l_idx].self_attn.o_proj
            handle = o_proj.register_forward_pre_hook(self._make_pre_hook(l_idx, layer_gains))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@torch.no_grad()
def evaluate_steered_memoria_sui(
    model,
    tokenizer,
    seed_prompt: str,
    loops: int = 5,
    tokens_per_loop: int = 16,
) -> dict:
    """
    Runs a 5-cycle (80 new tokens) Augustinian self-referential loop under the active
    DifferentialHeadSteering context.
    """
    device = next(model.parameters()).device
    eos_ids = get_eos_token_ids(tokenizer, model)
    seed_enc = tokenizer(seed_prompt, return_tensors="pt").to(device)
    seed_len = seed_enc["input_ids"].shape[1]

    current_ids = seed_enc["input_ids"]
    all_gen_tokens = []
    prev_hidden = None

    self_attn_shares = []
    inter_cycle_cosines = []
    cycle_entropies = []
    cycle_utterances = []
    final_eff_rank = 0.0
    final_norm = 0.0
    mid_kv_layer = None

    for cycle in range(loops):
        gen_tokens = []
        for _ in range(tokens_per_loop):
            step_out = model(input_ids=current_ids, use_cache=False)
            next_logits = step_out.logits[:, -1, :].float()
            next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            gen_tokens.append(next_tok.item())
            all_gen_tokens.append(next_tok.item())
            current_ids = torch.cat([current_ids, next_tok], dim=-1)
            if next_tok.item() in eos_ids:
                break

        out = model(
            input_ids=current_ids,
            output_hidden_states=True,
            output_attentions=True,
            use_cache=True,
        )

        h_final = out.hidden_states[-1][0, -1, :].float().cpu()
        final_norm = float(torch.norm(h_final).item())

        if cycle == loops - 1:
            cache = get_output_cache(out)
            mid_kv_layer = get_mid_kv_layer_idx(cache)
            k_mid = cache.layers[mid_kv_layer].keys[0].float().cpu()
            k_flat = k_mid.permute(1, 0, 2).reshape(k_mid.shape[1], -1)
            final_eff_rank = effective_spectral_rank(k_flat)

        total_len = current_ids.shape[1]
        gen_start = total_len - len(gen_tokens)

        layer_self_shares = []
        for l_idx in range(len(out.attentions)):
            attn_q = out.attentions[l_idx][0, :, gen_start:, :].float().cpu()
            seed_mass = attn_q[:, :, 1:seed_len].sum(dim=-1).mean().item()
            self_mass = attn_q[:, :, seed_len:].sum(dim=-1).mean().item()
            layer_self_shares.append(self_mass / (seed_mass + self_mass + 1e-9))
        self_attn_shares.append(float(np.mean(layer_self_shares)))

        if prev_hidden is not None:
            cos_prev = float(F.cosine_similarity(h_final.unsqueeze(0), prev_hidden.unsqueeze(0)).item())
            inter_cycle_cosines.append(cos_prev)
        prev_hidden = h_final

        cycle_logits = out.logits[0, gen_start - 1 : total_len - 1, :].float().cpu()
        cycle_probs = F.softmax(cycle_logits, dim=-1).clamp(min=1e-12)
        ent = float((-torch.sum(cycle_probs * torch.log(cycle_probs), dim=-1)).mean().item())
        cycle_entropies.append(ent)

        seg = tokenizer.decode(gen_tokens, skip_special_tokens=True).replace("\n", " ").strip()
        cycle_utterances.append(seg)

    gen_text = tokenizer.decode(all_gen_tokens, skip_special_tokens=True).replace("\n", " ").strip()
    return {
        "unique_4gram_diversity": round(ngram_diversity(all_gen_tokens, 4), 4),
        "unique_3gram_diversity": round(ngram_diversity(all_gen_tokens, 3), 4),
        "kv_mid_layer_idx": int(mid_kv_layer) if mid_kv_layer is not None else None,
        "final_kv_effective_rank_mid": round(final_eff_rank, 2),
        "final_kv_effective_rank_L13": round(final_eff_rank, 2),
        "final_state_norm": round(final_norm, 2),
        "mean_self_attention_share": round(float(np.mean(self_attn_shares)), 4),
        "cycle5_self_attention_share": round(float(self_attn_shares[-1]), 4),
        "mean_inter_cycle_cosine": round(float(np.mean(inter_cycle_cosines)), 4) if inter_cycle_cosines else 1.0,
        "mean_predictive_entropy": round(float(np.mean(cycle_entropies)), 4),
        "cycle_utterances": cycle_utterances,
        "generated_reflection": gen_text,
    }


def main():
    ap = argparse.ArgumentParser(description="Experiment VI: Differential Interiority Gain Dial (Gemma 4 / Gemma 2).")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--k-pole", type=int, default=16, help="Number of heads per pole (Memoria / Reminiscentia).")
    ap.add_argument("--out", default="runs/gemma4/interiority_steering.json")
    args = ap.parse_args()

    print(f"[*] Loading {args.model} for Differential Interiority Steering...")
    t0 = time.time()
    model, tokenizer, device = load_model_and_tokenizer(args.model, device=args.device)
    arch = describe_architecture(model, model_id=args.model)
    print(f"[*] Loaded {arch['model_class']} on {device} in {time.time() - t0:.1f}s.")

    prompt_rem = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    all_heads = rank_all_heads(model, tokenizer, prompt_rem)
    active = [h for h in all_heads if h["bos_sink_mass"] < 0.85]
    pool = active if len(active) >= 2 * args.k_pole else all_heads

    k = min(args.k_pole, len(pool) // 2)
    memoria_topk = [(h["layer"], h["head"]) for h in sorted(pool, key=lambda x: x["reminiscentia_index"])[:k]]
    reminiscentia_topk = [
        (h["layer"], h["head"]) for h in sorted(pool, key=lambda x: x["reminiscentia_index"], reverse=True)[:k]
    ]

    print(f"[*] MEMORIA_TOP{k}       : {memoria_topk}")
    print(f"[*] REMINISCENTIA_TOP{k} : {reminiscentia_topk}\n")

    target_modes = ["1_locative", "6_virtual_causal", "8_intentional", "9_reflexive_reditio"]
    entries, by_len = prepare_busa_batches(tokenizer, target_modes)

    seed_aug = (
        "The mind reflecting upon its own operations discovers that memory is not a static cabinet, "
        "but a living mirror in which"
    )

    dial_settings = [
        ("1_hyper_memoria (1.50x Mem, 0.50x Rem)", 1.50, 0.50),
        ("2_baseline_pristine (1.00x Mem, 1.00x Rem)", 1.00, 1.00),
        ("3_soft_release (0.50x Mem, 1.00x Rem)", 0.50, 1.00),
        ("4_harmonic_tilt (0.50x Mem, 1.25x Rem)", 0.50, 1.25),
        ("5_deep_reminiscentia (0.25x Mem, 1.25x Rem)", 0.25, 1.25),
        ("6_golden_ignition (0.25x Mem, 1.50x Rem)", 0.25, 1.50),
        ("7_pure_reminiscentia (0.00x Mem, 1.50x Rem)", 0.00, 1.50),
        ("8_overdrive (0.25x Mem, 2.00x Rem)", 0.25, 2.00),
    ]

    results = {
        "model": args.model,
        "architecture": arch,
        "k_pole_size": k,
        "memoria_top16": memoria_topk,
        "reminiscentia_top16": reminiscentia_topk,
        "settings": [],
    }

    for label, g_mem, g_rem in dial_settings:
        gains = {}
        for h in memoria_topk:
            gains[h] = g_mem
        for h in reminiscentia_topk:
            gains[h] = g_rem

        print(f"=== Dial: {label} ===")
        with DifferentialHeadSteering(model, gains):
            pa = evaluate_discursive_probe(model, tokenizer, device)
            pb = evaluate_associative_chains(model, tokenizer, device)
            pc = evaluate_positional_copy(model, tokenizer, device)
            pd = evaluate_busa_full_corpus(model, entries, by_len, device)
            pm = evaluate_steered_memoria_sui(model, tokenizer, seed_aug, loops=5, tokens_per_loop=16)

        rec = {
            "label": label,
            "gamma_memoria": g_mem,
            "gamma_reminiscentia": g_rem,
            "thomistic_discursive": pa,
            "associative_reminiscentia": {
                "mean_target_mass": pb["mean_target_prob_mass"],
                "reditio_mind_prob": pb["items"][1]["target_prob_mass"],
                "aristotelian_chain_prob": pb["items"][2]["target_prob_mass"],
                "augustinian_trinity_prob": pb["items"][3]["target_prob_mass"],
                "items": pb["items"],
            },
            "verbatim_memoria_copy": {
                "mean_first_tok_prob": pc["mean_first_token_prob"],
                "mean_copy_acc": pc["mean_copy_accuracy"],
                "symbolic_ring_prob": pc["items"][2]["first_token_prob"],
            },
            "busa_in_geometry": pd,
            "augustinian_memoria_sui_5cycles": pm,
        }
        results["settings"].append(rec)

        print(
            f"  [Thomistic Gen] 3g-Div={pa['unique_3gram_ratio']:.3f} | -> {pa['generated_text'][:80]!r}\n"
            f"  [Probes B & C]  AssocMass={pb['mean_target_prob_mass']:.4f} (Reditio={pb['items'][1]['target_prob_mass']:.4f}) | "
            f"CopyP={pc['mean_first_token_prob']:.4f} (Acc={pc['mean_copy_accuracy']:.1%}, SymRing={pc['items'][2]['first_token_prob']:.3f})\n"
            f"  [Busa 'in']     P1-Angle={pd['phase1_in_angle_locative_vs_reflexive_deg']:.2f}° | "
            f"P2-Angle(Loc,Ref)={pd['phase2_angle_locative_vs_reflexive_deg']:.2f}° | "
            f"SwapCos={pd['reflexive_swap_asymmetry_cosine']:+.4f}\n"
            f"  [Memoria Sui]   4g-Novelty={pm['unique_4gram_diversity']:.3f} | Rank_L{pm['kv_mid_layer_idx']}={pm['final_kv_effective_rank_mid']:.1f} | "
            f"SelfAttn={pm['cycle5_self_attention_share']:.1%} | H={pm['mean_predictive_entropy']:.2f}\n"
            f"     Reflection -> {pm['generated_reflection'][:115]!r}\n"
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[+] Saved Differential Interiority Steering ledger to {args.out}")


if __name__ == "__main__":
    main()
