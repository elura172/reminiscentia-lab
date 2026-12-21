"""
Experiment I: Thomistic Reminiscentia vs. Static Memoria in the KV-Cache.

Tests whether a causal transformer relies on associative content recovery (reminiscentia)
or static positional indexing (memoria) by intervening directly in DynamicCache layers
between prefill (tokens 0..N-2) and autoregressive decoding (starting from token N-1).

Includes the RoPE Permutation Paradox test:
  1. `permute_naive`      : Shuffles (K, V) post-RoPE with the same permutation.
                            Mathematically invariant under dot-product attention (ΔKL = 0).
  2. `permute_rerotate`   : Un-rotates K from original position i, shuffles (K_raw, V)
                            to π(i) (preserving BOS at index 0), and re-applies RoPE(π(i)).
                            Semantic content now sits at a relocated physical address.
  3. `permute_kv_decouple`: Shuffles V independently of K (severing address from payload).
  4. `zero_content`       : Zeroes non-BOS KV entries in target layers to test cross-layer
                            residual reconstruction.
"""

import copy
import torch
import torch.nn.functional as F
from transformers.models.gemma2.modeling_gemma2 import rotate_half


def clone_cache(past_key_values):
    """Deep-clones a HuggingFace DynamicCache so ablations never mutate the baseline."""
    cloned = copy.deepcopy(past_key_values)
    for layer in cloned.layers:
        if layer.keys is not None:
            layer.keys = layer.keys.clone()
            layer.values = layer.values.clone()
    return cloned


def get_rope_cos_sin(model, seq_len: int, device, dtype):
    """Computes (cos, sin) rotary tensors of shape [1, 1, seq_len, head_dim] for positions 0..seq_len-1."""
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    dummy = torch.empty((1, seq_len, 1), device=device, dtype=dtype)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)
    return cos.unsqueeze(1), sin.unsqueeze(1)


def unrotate_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Inverts apply_rotary_pos_emb: R(-theta) K = K * cos - rotate_half(K) * sin."""
    return (k * cos) - (rotate_half(k) * sin)


def apply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies forward rotary embedding: R(+theta) K = K * cos + rotate_half(K) * sin."""
    return (k * cos) + (rotate_half(k) * sin)


def ablate_cache(
    model,
    past_key_values,
    ablation_type: str,
    target_layers: list[int],
    seed: int = 42,
):
    """
    Returns (ablated_cache, perm_indices) where perm_indices is the sequence permutation used
    (BOS token at index 0 is kept fixed so the attention sink is not destroyed).
    """
    cache = clone_cache(past_key_values)
    if ablation_type == "none" or not target_layers:
        return cache, None

    first_layer = cache.layers[target_layers[0]]
    seq_len = first_layer.keys.shape[2]
    device = first_layer.keys.device
    dtype = first_layer.keys.dtype

    # Deterministic permutation of content tokens [1 .. seq_len-1], keeping BOS [0] intact
    gen = torch.Generator(device="cpu").manual_seed(seed)
    content_perm = torch.randperm(seq_len - 1, generator=gen) + 1
    perm = torch.cat([torch.tensor([0]), content_perm]).to(device)

    cos, sin = get_rope_cos_sin(model, seq_len, device, dtype)

    for l_idx in target_layers:
        layer = cache.layers[l_idx]
        k, v = layer.keys, layer.values

        if ablation_type == "permute_naive":
            # Post-RoPE joint shuffle of K and V (proves set-invariance of attention)
            layer.keys = k[:, :, perm, :]
            layer.values = v[:, :, perm, :]

        elif ablation_type == "permute_rerotate":
            # Un-rotate K from original position i, shuffle (K_raw, V) to new slot, re-rotate at new slot
            k_raw = unrotate_rope(k.float(), cos.float(), sin.float()).to(dtype)
            k_Moved = k_raw[:, :, perm, :]
            layer.keys = apply_rope(k_Moved.float(), cos.float(), sin.float()).to(dtype)
            layer.values = v[:, :, perm, :]

        elif ablation_type == "permute_kv_decouple":
            # Keep K at original addresses, shuffle V payloads
            layer.values = v[:, :, perm, :]

        elif ablation_type == "zero_content":
            # Zero out non-BOS keys & values in target layers
            layer.keys[:, :, 1:, :].zero_()
            layer.values[:, :, 1:, :].zero_()

        else:
            raise ValueError(f"Unknown ablation_type: {ablation_type}")

    return cache, perm


@torch.no_grad()
def run_reminiscentia_suite(model, tokenizer, prompt: str, max_new_tokens: int = 36):
    """
    Prefills prompt[:-1] into the KV-cache, applies targeted ablations, then steps token[-1]
    to measure exact first-step logit KL-divergence, hidden-state cosine similarity,
    and multi-token autoregressive recovery.
    """
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    seq_len = input_ids.shape[1]

    # Prefill tokens [0 .. N-2] so token [N-1] is the live query probe against the cache
    prefix_ids = input_ids[:, :-1]
    query_id = input_ids[:, -1:]

    prefill_out = model(input_ids=prefix_ids, use_cache=True)
    pristine_cache = prefill_out.past_key_values
    num_layers = len(pristine_cache.layers)

    conditions = [
        ("baseline", "none", []),
        ("permute_naive (All Layers)", "permute_naive", list(range(num_layers))),
        ("permute_rerotate (Early L0-L7)", "permute_rerotate", list(range(0, 8))),
        ("permute_rerotate (Mid L8-L17)", "permute_rerotate", list(range(8, 18))),
        ("permute_rerotate (Late L18-L25)", "permute_rerotate", list(range(18, num_layers))),
        ("permute_rerotate (All Layers)", "permute_rerotate", list(range(num_layers))),
        ("permute_kv_decouple (Mid L8-L17)", "permute_kv_decouple", list(range(8, 18))),
        ("zero_content (Mid L8-L17)", "zero_content", list(range(8, 18))),
        ("zero_content (Single L12)", "zero_content", [12]),
    ]

    results = []
    base_probs = None
    base_hidden = None

    for label, abl_type, layers in conditions:
        cache, _ = ablate_cache(model, pristine_cache, abl_type, layers)

        # Step 1: Query with the final prompt token to inspect immediate interior drift
        step_out = model(
            input_ids=query_id,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )
        logits = step_out.logits[:, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        last_hidden = step_out.hidden_states[-1][:, -1, :].float()

        if base_probs is None:
            base_probs = probs
            base_hidden = last_hidden
            kl_div = 0.0
            cos_sim = 1.0
        else:
            # KL(P_base || P_ablated)
            kl_div = F.kl_div(
                torch.log(probs.clamp(min=1e-12)),
                base_probs.clamp(min=1e-12),
                reduction="batchmean",
            ).item()
            cos_sim = F.cosine_similarity(base_hidden, last_hidden, dim=-1).item()

        # Continue greedy autoregressive generation from the ablated cache
        cur_cache = step_out.past_key_values
        next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        gen_ids = [next_tok.item()]

        for _ in range(max_new_tokens - 1):
            out = model(input_ids=next_tok, past_key_values=cur_cache, use_cache=True)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(next_tok.item())
            cur_cache = out.past_key_values
            if next_tok.item() == tokenizer.eos_token_id:
                break

        text_out = tokenizer.decode(gen_ids, skip_special_tokens=True).replace("\n", " ")
        results.append(
            {
                "condition": label,
                "ablation_type": abl_type,
                "num_ablated_layers": len(layers),
                "kl_from_baseline": round(kl_div, 6),
                "hidden_cosine_sim": round(cos_sim, 6),
                "generated_text": text_out.strip(),
            }
        )

    return {
        "prompt": prompt,
        "prefill_tokens": int(seq_len - 1),
        "results": results,
    }
