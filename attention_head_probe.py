"""
Experiment II: Attention Head Phenotype Probe (Reminiscentia Routers vs. Memoria Indexers).

Measures two complementary properties across ALL layers x heads of Gemma 4 (including
heterogeneous sliding/full attention layers and KV-shared consumer layers) or Gemma 2:
  1. Shannon Entropy & BOS-Sink Mass of full-sequence attention distributions.
  2. The Reminiscentia Index R_{l,h} in [-1, +1] under surgical single-layer RoPE-relocated
     cache permutation:
       - If a head tracks the relocated semantic token (A_perm[j] ≈ A_base[perm[j]]),
         D_sem < D_pos  =>  R_{l,h} > 0  (Associative Router / Reminiscentia).
       - If a head locks onto fixed positional coordinates (A_perm[j] ≈ A_base[j]),
         D_pos < D_sem  =>  R_{l,h} < 0  (Static Indexer / Memoria).

For Gemma 4 KV-shared layers (`kv_sharing_mode == "reuse"`), `KVAblationContext` surgically
permutes only that target layer's view of `shared_kv_states[layer_type]` without disturbing
the producer layer or sibling shared layers.
"""

from __future__ import annotations

import numpy as np
import torch

from gemma_adapter import (
    KVAblationContext,
    cache_kwarg,
    describe_architecture,
    get_kv_sharing_modes,
    get_layer_head_dim,
    get_layer_types,
    get_output_cache,
)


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
def rank_all_heads(model, tokenizer, prompt: str) -> list[dict]:
    """
    Computes entropy, BOS-sink mass, and Reminiscentia Index R_{l,h} for every query head
    across all layers of the model (works on Gemma 4 with KV sharing and heterogeneous head_dim
    as well as Gemma 2).
    """
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]

    full_out = model(input_ids=input_ids, output_attentions=True, use_cache=True)
    num_layers = len(full_out.attentions)
    num_heads = int(full_out.attentions[0].shape[1])
    layer_types = get_layer_types(model)
    kv_modes = get_kv_sharing_modes(model)

    prefix_ids = input_ids[:, :-1]
    query_id = input_ids[:, -1:]
    prefill_out = model(input_ids=prefix_ids, use_cache=True)
    pristine_cache = get_output_cache(prefill_out)

    with KVAblationContext(model, pristine_cache, "none", []) as base_ctx:
        base_step = model(
            input_ids=query_id,
            **cache_kwarg(model, base_ctx.cache),
            output_attentions=True,
            use_cache=True,
        )

    all_heads = []
    for l_idx in range(num_layers):
        attn_full = full_out.attentions[l_idx][0].float().cpu()  # [H, T, T]
        eps = 1e-9
        p_full = attn_full.clamp(min=eps)
        q_start = min(4, max(0, attn_full.shape[1] - 1))
        ent_per_q = -torch.sum(p_full * torch.log(p_full), dim=-1)  # [H, T]
        mean_entropy = ent_per_q[:, q_start:].mean(dim=-1)  # [H]
        bos_sink = attn_full[:, q_start:, 0].mean(dim=-1)  # [H]

        with KVAblationContext(model, pristine_cache, "permute_rerotate", [l_idx], seed=107) as perm_ctx:
            perm_step = model(
                input_ids=query_id,
                **cache_kwarg(model, perm_ctx.cache),
                output_attentions=True,
                use_cache=True,
            )
            perm_cpu = perm_ctx.perm.cpu()

        a_base = base_step.attentions[l_idx][0, :, 0, :].float().cpu()
        a_perm = perm_step.attentions[l_idx][0, :, 0, :].float().cpu()

        content_base = a_base[:, 1:-1]
        content_perm = a_perm[:, 1:-1]
        content_relocated = a_base[:, perm_cpu[1:]]

        d_pos = js_divergence(content_perm, content_base)
        d_sem = js_divergence(content_perm, content_relocated)
        rem_index = ((d_pos - d_sem) / (d_pos + d_sem + 1e-9)).numpy()

        lt = layer_types[l_idx]
        kv_mode = kv_modes[l_idx] or "independent"
        h_dim = get_layer_head_dim(model, l_idx)

        for h_idx in range(num_heads):
            all_heads.append(
                {
                    "layer": int(l_idx),
                    "head": int(h_idx),
                    "layer_type": lt,
                    "kv_sharing_mode": kv_mode,
                    "head_dim": h_dim,
                    "entropy": round(float(mean_entropy[h_idx]), 4),
                    "bos_sink_mass": round(float(bos_sink[h_idx]), 4),
                    "jsd_positional": round(float(d_pos[h_idx]), 4),
                    "jsd_semantic": round(float(d_sem[h_idx]), 4),
                    "reminiscentia_index": round(float(rem_index[h_idx]), 4),
                }
            )

    return all_heads


@torch.no_grad()
def run_attention_head_probe(model, tokenizer, prompt: str):
    arch = describe_architecture(model)
    all_heads = rank_all_heads(model, tokenizer, prompt)
    num_layers = arch["num_layers"]
    num_heads = arch["num_attention_heads"]
    layer_types = get_layer_types(model)
    kv_modes = get_kv_sharing_modes(model)

    layer_summaries = []
    for l_idx in range(num_layers):
        l_heads = [h for h in all_heads if h["layer"] == l_idx]
        entropies = np.array([h["entropy"] for h in l_heads], dtype=np.float64)
        rem_indices = np.array([h["reminiscentia_index"] for h in l_heads], dtype=np.float64)

        min_h = int(np.argmin(entropies))
        max_h = int(np.argmax(entropies))
        best_rem_h = int(np.argmax(rem_indices))
        best_mem_h = int(np.argmin(rem_indices))

        lt = layer_types[l_idx]
        attn_label = "sliding_window" if lt == "sliding_attention" else "global_full"
        layer_summaries.append(
            {
                "layer": l_idx,
                "attn_type": attn_label,
                "layer_type": lt,
                "kv_sharing_mode": kv_modes[l_idx] or "independent",
                "head_dim": get_layer_head_dim(model, l_idx),
                "mean_entropy": round(float(entropies.mean()), 4),
                "mean_reminiscentia_index": round(float(rem_indices.mean()), 4),
                "min_entropy_head": {"head": min_h, "entropy": round(float(entropies[min_h]), 3)},
                "max_entropy_head": {"head": max_h, "entropy": round(float(entropies[max_h]), 3)},
                "strongest_reminiscentia_head": {
                    "head": best_rem_h,
                    "R_index": round(float(rem_indices[best_rem_h]), 3),
                },
                "strongest_memoria_head": {
                    "head": best_mem_h,
                    "R_index": round(float(rem_indices[best_mem_h]), 3),
                },
            }
        )

    # Architectural group summaries (sliding vs. full, KV-owning vs. KV-shared)
    sliding_r = [s["mean_reminiscentia_index"] for s in layer_summaries if s["layer_type"] == "sliding_attention"]
    full_r = [s["mean_reminiscentia_index"] for s in layer_summaries if s["layer_type"] == "full_attention"]
    owning_r = [s["mean_reminiscentia_index"] for s in layer_summaries if s["kv_sharing_mode"] != "reuse"]
    shared_r = [s["mean_reminiscentia_index"] for s in layer_summaries if s["kv_sharing_mode"] == "reuse"]

    active_heads = [h for h in all_heads if h["bos_sink_mass"] < 0.75]
    pool = active_heads if len(active_heads) >= 6 else all_heads
    top_reminiscentia = sorted(pool, key=lambda x: x["reminiscentia_index"], reverse=True)[:6]
    top_memoria = sorted(pool, key=lambda x: x["reminiscentia_index"])[:6]

    return {
        "prompt": prompt,
        "architecture": arch,
        "num_layers": num_layers,
        "num_heads_per_layer": num_heads,
        "group_means": {
            "sliding_attention_mean_R": round(float(np.mean(sliding_r)), 4) if sliding_r else None,
            "full_attention_mean_R": round(float(np.mean(full_r)), 4) if full_r else None,
            "kv_owning_mean_R": round(float(np.mean(owning_r)), 4) if owning_r else None,
            "kv_shared_mean_R": round(float(np.mean(shared_r)), 4) if shared_r else None,
        },
        "top_reminiscentia_heads": top_reminiscentia,
        "top_memoria_heads": top_memoria,
        "layer_summaries": layer_summaries,
    }
