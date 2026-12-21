"""
Experiment I: Thomistic Reminiscentia vs. Static Memoria in the KV-Cache.

Tests whether a causal transformer relies on associative content recovery (reminiscentia)
or static positional indexing (memoria) by intervening directly in DynamicCache layers
(and Gemma 4's shared KV states for KV-sharing consumer layers) between prefill
(tokens 0..N-2) and autoregressive decoding (starting from token N-1).

Includes the RoPE Permutation Paradox test across both full RoPE (sliding-window layers)
and Gemma 4's proportional partial RoPE (global full-attention layers):
  1. `permute_naive`      : Shuffles (K, V) post-RoPE with the same permutation.
                            Mathematically invariant under dot-product attention (ΔKL = 0).
  2. `permute_rerotate`   : Un-rotates K from original position i using the layer's exact
                            RoPE basis, shuffles (K_raw, V) to π(i) (preserving BOS at 0),
                            and re-applies RoPE(π(i)). Semantic content now sits at a
                            relocated physical address.
  3. `permute_kv_decouple`: Shuffles V independently of K (severing address from payload).
  4. `zero_content`       : Zeroes non-BOS KV entries in target layers to test cross-layer
                            residual reconstruction.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gemma_adapter import (
    KVAblationContext,
    apply_rope,
    cache_kwarg,
    clone_cache,
    describe_architecture,
    get_eos_token_ids,
    get_kv_sharing_modes,
    get_output_cache,
    get_rope_cos_sin,
    rotate_half,
    unrotate_rope,
)


def ablate_cache(
    model,
    past_key_values,
    ablation_type: str,
    target_layers: list[int],
    seed: int = 42,
):
    """
    Backwards-compatible helper returning `(ablated_cache, perm_indices)` for KV-owning layers.
    For models with Gemma 4 cross-layer KV sharing, use `KVAblationContext` directly so both
    KV-owning and KV-shared consumer layers are ablated with exact isolation.
    """
    ctx = KVAblationContext(model, past_key_values, ablation_type, target_layers, seed=seed)
    return ctx.cache, ctx.perm


def _build_ablation_conditions(model, num_layers: int) -> list[tuple[str, str, list[int]]]:
    """Builds depth- and KV-sharing-aware ablation conditions for Gemma 4 or Gemma 2."""
    kv_modes = get_kv_sharing_modes(model)
    num_shared = sum(1 for m in kv_modes if m == "reuse")
    all_layers = list(range(num_layers))

    if num_shared > 0:
        first_shared = num_layers - num_shared
        split_kv = max(1, first_shared // 2)
        kv_early = list(range(0, split_kv))
        kv_late = list(range(split_kv, first_shared))
        kv_all = list(range(0, first_shared))
        shared_all = list(range(first_shared, num_layers))
        mid_kv = first_shared // 2
        mid_shared = first_shared + num_shared // 2

        return [
            ("baseline", "none", []),
            ("permute_naive (All Layers)", "permute_naive", all_layers),
            (f"permute_rerotate (Early KV L0-L{split_kv - 1})", "permute_rerotate", kv_early),
            (f"permute_rerotate (Late KV L{split_kv}-L{first_shared - 1})", "permute_rerotate", kv_late),
            (f"permute_rerotate (All KV-Owning L0-L{first_shared - 1})", "permute_rerotate", kv_all),
            (f"permute_rerotate (KV-Shared L{first_shared}-L{num_layers - 1})", "permute_rerotate", shared_all),
            ("permute_rerotate (All Layers)", "permute_rerotate", all_layers),
            (f"permute_kv_decouple (All KV-Owning L0-L{first_shared - 1})", "permute_kv_decouple", kv_all),
            (f"zero_content (All KV-Owning L0-L{first_shared - 1})", "zero_content", kv_all),
            (f"zero_content (KV-Shared L{first_shared}-L{num_layers - 1})", "zero_content", shared_all),
            (f"zero_content (Single KV L{mid_kv})", "zero_content", [mid_kv]),
            (f"zero_content (Single Shared L{mid_shared})", "zero_content", [mid_shared]),
        ]

    # Non-KV-shared architectures (Gemma 2, Gemma 4 26B-A4B / 31B, etc.)
    if num_layers == 26:
        early = list(range(0, 8))
        mid = list(range(8, 18))
        late = list(range(18, 26))
        single = [12]
    else:
        e_end = max(1, int(round(0.30 * num_layers)))
        m_end = max(e_end + 1, int(round(0.70 * num_layers)))
        early = list(range(0, e_end))
        mid = list(range(e_end, m_end))
        late = list(range(m_end, num_layers))
        single = [num_layers // 2]

    return [
        ("baseline", "none", []),
        ("permute_naive (All Layers)", "permute_naive", all_layers),
        (f"permute_rerotate (Early L0-L{early[-1]})", "permute_rerotate", early),
        (f"permute_rerotate (Mid L{mid[0]}-L{mid[-1]})", "permute_rerotate", mid),
        (f"permute_rerotate (Late L{late[0]}-L{late[-1]})", "permute_rerotate", late),
        ("permute_rerotate (All Layers)", "permute_rerotate", all_layers),
        (f"permute_kv_decouple (Mid L{mid[0]}-L{mid[-1]})", "permute_kv_decouple", mid),
        (f"zero_content (Mid L{mid[0]}-L{mid[-1]})", "zero_content", mid),
        (f"zero_content (Single L{single[0]})", "zero_content", single),
    ]


@torch.no_grad()
def run_reminiscentia_suite(model, tokenizer, prompt: str, max_new_tokens: int = 36):
    """
    Prefills prompt[:-1] into the KV-cache, applies targeted ablations (across both KV-owning
    and KV-shared layers), then steps token[-1] to measure exact first-step logit KL-divergence,
    hidden-state cosine similarity, and multi-token autoregressive recovery.
    """
    device = next(model.parameters()).device
    eos_ids = get_eos_token_ids(tokenizer, model)
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    seq_len = input_ids.shape[1]

    # Prefill tokens [0 .. N-2] so token [N-1] is the live query probe against the cache
    prefix_ids = input_ids[:, :-1]
    query_id = input_ids[:, -1:]

    prefill_out = model(input_ids=prefix_ids, use_cache=True)
    pristine_cache = get_output_cache(prefill_out)
    arch = describe_architecture(model)
    num_layers = arch["num_layers"]
    conditions = _build_ablation_conditions(model, num_layers)

    results = []
    base_probs = None
    base_hidden = None

    for label, abl_type, layers in conditions:
        with KVAblationContext(model, pristine_cache, abl_type, layers) as ctx:
            # Step 1: Query with the final prompt token to inspect immediate interior drift
            step_out = model(
                input_ids=query_id,
                **cache_kwarg(model, ctx.cache),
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
                kl_div = max(
                    0.0,
                    F.kl_div(
                        torch.log(probs.clamp(min=1e-12)),
                        base_probs.clamp(min=1e-12),
                        reduction="batchmean",
                    ).item(),
                )
                cos_sim = F.cosine_similarity(base_hidden, last_hidden, dim=-1).item()

            # Continue greedy autoregressive generation from the ablated cache
            cur_cache = get_output_cache(step_out)
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            gen_ids = [next_tok.item()]

            for _ in range(max_new_tokens - 1):
                if next_tok.item() in eos_ids:
                    break
                out = model(
                    input_ids=next_tok,
                    **cache_kwarg(model, cur_cache),
                    use_cache=True,
                )
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                gen_ids.append(next_tok.item())
                cur_cache = get_output_cache(out)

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
        "architecture": arch,
        "results": results,
    }


__all__ = [
    "KVAblationContext",
    "ablate_cache",
    "apply_rope",
    "clone_cache",
    "get_rope_cos_sin",
    "rotate_half",
    "run_reminiscentia_suite",
    "unrotate_rope",
]
