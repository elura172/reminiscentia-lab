"""
Experiment III: Augustinian Memoria Sui — The Triad of Memoria, Intelligentia, and Voluntas
in Self-Referential Token Loops.

Tracks a multi-cycle recursive reflection loop where the model continuously reads and extends
its own generated stream, measuring the three Augustinian faculties at each cycle:
  1. MEMORIA (Substance):
     - Effective Spectral Rank (Roy-Vetterli exp-entropy of singular values) of the mid-depth
       KV-owning layer's Key manifold, plus final residual state norm ||h_t||_2.
  2. INTELLIGENTIA (Internal Vision / Self-Presence):
     - Self-Attention Ratio: fraction of non-BOS attention mass directed toward the model's
       *own* previously generated tokens vs. the external seed prompt.
     - Interior State Convergence: cosine similarity cos(h_t, h_{t-1}) between successive
       self-reflective state vectors.
  3. VOLUNTAS (Will / Selective Collapse):
     - Predictive Logit Entropy H(P(y)) and Top-1 token commitment probability.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gemma_adapter import (
    describe_architecture,
    get_eos_token_ids,
    get_mid_kv_layer_idx,
    get_output_cache,
)


def effective_spectral_rank(matrix: torch.Tensor) -> float:
    """
    Computes Roy & Vetterli (2007) effective rank: exp(ShannonEntropy(singular_values))
    for a 2D tensor [seq_len, dim]. Measures the intrinsic dimensionality of the memory manifold.
    """
    if matrix.shape[0] < 2:
        return 1.0
    s = torch.linalg.svdvals(matrix.float())
    s_norm = s / (s.sum() + 1e-12)
    s_norm = s_norm.clamp(min=1e-12)
    entropy = -torch.sum(s_norm * torch.log(s_norm))
    return float(torch.exp(entropy).item())


@torch.no_grad()
def run_memoria_sui_probe(
    model,
    tokenizer,
    seed_prompt: str,
    loops: int = 5,
    tokens_per_loop: int = 16,
):
    device = next(model.parameters()).device
    eos_ids = get_eos_token_ids(tokenizer, model)
    seed_enc = tokenizer(seed_prompt, return_tensors="pt").to(device)
    seed_len = seed_enc["input_ids"].shape[1]

    current_ids = seed_enc["input_ids"]
    prev_hidden = None
    loop_records = []
    mid_layer_idx = None

    for cycle in range(loops):
        # Greedy continuation for this reflection step
        gen_tokens = []
        for _ in range(tokens_per_loop):
            step_out = model(input_ids=current_ids, use_cache=False)
            next_logits = step_out.logits[:, -1, :].float()
            next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            gen_tokens.append(next_tok.item())
            current_ids = torch.cat([current_ids, next_tok], dim=-1)
            if next_tok.item() in eos_ids:
                break

        # Full inspection pass over the accumulated self-referential sequence
        out = model(
            input_ids=current_ids,
            output_hidden_states=True,
            output_attentions=True,
            use_cache=True,
        )

        # 1. MEMORIA: Final hidden state norm & mid KV-owning layer Key manifold effective rank
        h_final = out.hidden_states[-1][0, -1, :].float().cpu()
        h_norm = float(torch.norm(h_final).item())

        cache = get_output_cache(out)
        mid_layer_idx = get_mid_kv_layer_idx(cache)
        k_mid = cache.layers[mid_layer_idx].keys[0].float().cpu()
        k_flat = k_mid.permute(1, 0, 2).reshape(k_mid.shape[1], -1)  # [seq_len, kv_heads * head_dim]
        mem_eff_rank = effective_spectral_rank(k_flat)

        # 2. INTELLIGENTIA: Self-Attention Ratio (attention to self-generated tokens vs. seed tokens)
        total_len = current_ids.shape[1]
        gen_start = total_len - len(gen_tokens)
        self_attn_ratios = []
        bos_masses = []
        for l_idx in range(len(out.attentions)):
            attn_q = out.attentions[l_idx][0, :, gen_start:, :].float().cpu()  # [H, L_cycle, T]
            bos_mass = attn_q[:, :, 0].mean().item()
            seed_mass = attn_q[:, :, 1:seed_len].sum(dim=-1).mean().item()
            self_mass = attn_q[:, :, seed_len:].sum(dim=-1).mean().item()
            non_bos = seed_mass + self_mass + 1e-9
            self_attn_ratios.append(self_mass / non_bos)
            bos_masses.append(bos_mass)

        mean_self_attn_ratio = float(sum(self_attn_ratios) / len(self_attn_ratios))
        mean_bos_sink = float(sum(bos_masses) / len(bos_masses))

        if prev_hidden is not None:
            state_cos = float(F.cosine_similarity(h_final.unsqueeze(0), prev_hidden.unsqueeze(0)).item())
            state_drift_l2 = float(torch.norm(h_final - prev_hidden).item())
        else:
            state_cos = 1.0
            state_drift_l2 = 0.0
        prev_hidden = h_final

        # 3. VOLUNTAS: Predictive distribution entropy & top-1 commitment across the cycle's steps
        cycle_logits = out.logits[0, gen_start - 1 : total_len - 1, :].float().cpu()
        cycle_probs = F.softmax(cycle_logits, dim=-1).clamp(min=1e-12)
        pred_entropy = float((-torch.sum(cycle_probs * torch.log(cycle_probs), dim=-1)).mean().item())
        top1_prob = float(cycle_probs.max(dim=-1).values.mean().item())

        new_segment = tokenizer.decode(gen_tokens, skip_special_tokens=True).replace("\n", " ")

        loop_records.append(
            {
                "cycle": cycle + 1,
                "total_seq_len": int(total_len),
                "memoria": {
                    "state_vector_norm": round(h_norm, 3),
                    "kv_mid_layer_idx": int(mid_layer_idx),
                    "kv_effective_rank_mid": round(mem_eff_rank, 3),
                    "kv_effective_rank_L13": round(mem_eff_rank, 3),
                },
                "intelligentia": {
                    "self_generated_attention_share": round(mean_self_attn_ratio, 4),
                    "bos_sink_share": round(mean_bos_sink, 4),
                    "interior_state_cosine_prev": round(state_cos, 4),
                    "interior_state_drift_l2": round(state_drift_l2, 3),
                },
                "voluntas": {
                    "predictive_entropy_nats": round(pred_entropy, 4),
                    "mean_top1_confidence": round(top1_prob, 4),
                },
                "cycle_utterance": new_segment.strip(),
            }
        )

    return {
        "seed_prompt": seed_prompt,
        "seed_tokens": int(seed_len),
        "kv_mid_layer_idx": int(mid_layer_idx) if mid_layer_idx is not None else None,
        "architecture": describe_architecture(model),
        "loops": loop_records,
        "full_text": tokenizer.decode(current_ids[0], skip_special_tokens=True),
    }
