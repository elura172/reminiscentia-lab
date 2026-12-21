"""
Experiment II: Attention Head Phenotype Probe (Reminiscentia Routers vs. Memoria Indexers).

Measures two complementary properties across all 26 layers x 8 heads of Gemma-2-2B:
  1. Shannon Entropy & BOS-Sink Mass of full-sequence attention distributions.
  2. The Reminiscentia Index R_{l,h} in [-1, +1] under surgical single-layer RoPE-relocated
     cache permutation:
       - If a head tracks the relocated semantic token (A_perm[j] ≈ A_base[perm[j]]),
         D_sem < D_pos  =>  R_{l,h} > 0  (Associative Router / Reminiscentia).
       - If a head locks onto fixed positional coordinates (A_perm[j] ≈ A_base[j]),
         D_pos < D_sem  =>  R_{l,h} < 0  (Static Indexer / Memoria).
"""

import torch
import numpy as np
from reminiscentia_probe import ablate_cache


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Jensen-Shannon divergence along the last dimension (in nats, bounded in [0, ln 2])."""
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = torch.sum(p * (torch.log(p) - torch.log(m)), dim=-1)
    kl_qm = torch.sum(q * (torch.log(q) - torch.log(m)), dim=-1)
    return 0.5 * (kl_pm + kl_qm)


@torch.no_grad()
def run_attention_head_probe(model, tokenizer, prompt: str):
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]

    # 1. Full sequence forward pass to measure pristine Shannon entropy per head
    full_out = model(input_ids=input_ids, output_attentions=True, use_cache=True)
    num_layers = len(full_out.attentions)
    num_heads = full_out.attentions[0].shape[1]

    # 2. Prefill prefix [0 .. N-2] so we can probe single-layer cache permutation at query token N-1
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

    layer_Summaries = []
    all_heads = []

    for l_idx in range(num_layers):
        # Full-pass attention weights: [1, H, T, T]
        attn_full = full_out.attentions[l_idx][0].float().cpu()  # [H, T, T]
        eps = 1e-9
        p_full = attn_full.clamp(min=eps)
        # Average entropy over query positions t >= 4 (where context window is non-trivial)
        ent_per_q = -torch.sum(p_full * torch.log(p_full), dim=-1)  # [H, T]
        mean_entropy = ent_per_q[:, 4:].mean(dim=-1)  # [H]
        bos_sink = attn_full[:, 4:, 0].mean(dim=-1)  # [H]

        # Single-layer RoPE-relocated cache permutation at layer l_idx
        perm_cache, perm = ablate_cache(
            model, pristine_cache, "permute_rerotate", [l_idx], seed=107
        )
        perm_step = model(
            input_ids=query_id,
            past_key_values=perm_cache,
            output_attentions=True,
            use_cache=True,
        )

        # Query attention at step N-1 over keys [0 .. N-1]: shape [H, N]
        a_base = base_step.attentions[l_idx][0, :, 0, :].float().cpu()
        a_perm = perm_step.attentions[l_idx][0, :, 0, :].float().cpu()
        perm_cpu = perm.cpu()

        # Restrict to cached content tokens [1 .. N-2] (excluding BOS=0 and self=N-1)
        content_base = a_base[:, 1:-1]  # [H, N-2]
        content_perm = a_perm[:, 1:-1]  # [H, N-2]
        # Under permute_rerotate, slot j (1-indexed) holds original token perm[j]
        content_relocated_target = a_base[:, perm_cpu[1:]]  # [H, N-2]

        # D_pos: JSD between A_perm and static coordinate distribution A_base
        d_pos = js_divergence(content_perm, content_base)  # [H]
        # D_sem: JSD between A_perm and relocated semantic token distribution A_base[perm]
        d_sem = js_divergence(content_perm, content_relocated_target)  # [H]

        # Reminiscentia Index R in [-1, +1]: >0 = tracks semantic token; <0 = locks to static position
        rem_index = ((d_pos - d_sem) / (d_pos + d_sem + 1e-9)).numpy()

        for h_idx in range(num_heads):
            head_rec = {
                "layer": l_idx,
                "head": h_idx,
                "entropy": round(float(mean_entropy[h_idx]), 4),
                "bos_sink_mass": round(float(bos_sink[h_idx]), 4),
                "jsd_positional": round(float(d_pos[h_idx]), 4),
                "jsd_semantic": round(float(d_sem[h_idx]), 4),
                "reminiscentia_index": round(float(rem_index[h_idx]), 4),
            }
            all_heads.append(head_rec)

        min_h = int(torch.argmin(mean_entropy).item())
        max_h = int(torch.argmax(mean_entropy).item())
        best_rem_h = int(np.argmax(rem_index))
        best_mem_h = int(np.argmin(rem_index))

        layer_Summaries.append(
            {
                "layer": l_idx,
                "attn_type": "sliding_window" if (l_idx % 2 == 0) else "global_full",
                "mean_entropy": round(float(mean_entropy.mean()), 4),
                "mean_reminiscentia_index": round(float(rem_index.mean()), 4),
                "min_entropy_head": {"head": min_h, "entropy": round(float(mean_entropy[min_h]), 3)},
                "max_entropy_head": {"head": max_h, "entropy": round(float(mean_entropy[max_h]), 3)},
                "strongest_reminiscentia_head": {
                    "head": best_rem_h,
                    "R_index": round(float(rem_index[best_rem_h]), 3),
                },
                "strongest_memoria_head": {
                    "head": best_mem_h,
                    "R_index": round(float(rem_index[best_mem_h]), 3),
                },
            }
        )

    # Rank top 5 purest Reminiscentia heads (R -> +1, low BOS sink) and top 5 purest Memoria heads (R -> -1)
    active_heads = [h for h in all_heads if h["bos_sink_mass"] < 0.75]
    top_reminiscentia = sorted(active_heads, key=lambda x: x["reminiscentia_index"], reverse=True)[:6]
    top_memoria = sorted(active_heads, key=lambda x: x["reminiscentia_index"])[:6]

    return {
        "prompt": prompt,
        "num_layers": num_layers,
        "num_heads_per_layer": num_heads,
        "top_reminiscentia_heads": top_reminiscentia,
        "top_memoria_heads": top_memoria,
        "layer_summaries": layer_Summaries,
    }
