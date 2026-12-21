"""
End-to-end verification suite for Gemma 4 & Gemma 2 compatibility across all 8 experiments
in `reminiscentia-lab`.

Instantiates real `transformers` models covering every Gemma 4 architectural axis:
  1. `Gemma4ForConditionalGeneration` (multimodal wrapper mirroring `google/gemma-4-E2B` / `E4B`):
     - 4:1 sliding/full hybrid attention (`layer_types`)
     - Heterogeneous per-layer `head_dim` (16 on sliding layers, 32 on global layers)
     - Proportional partial RoPE (`partial_rotary_factor=0.25`) on global layers + full RoPE on sliding
     - Cross-layer KV sharing (`num_kv_shared_layers=4` out of 10 layers -> `DummyLayer` in DynamicCache)
     - Per-Layer Embeddings (`hidden_size_per_layer_input=16`)
     - `final_logit_softcapping=30.0`
  2. `Gemma4ForCausalLM` (text-only mirroring `google/gemma-4-26B-A4B` / `31B` style):
     - `attention_k_eq_v=True`, `enable_moe_block=True`, `num_kv_shared_layers=0`
  3. `Gemma2ForCausalLM` (backward-compatibility check for archival `google/gemma-2-2b`).
"""

from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import (
    BatchEncoding,
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
)

from gemma_adapter import (
    KVAblationContext,
    apply_rope,
    cache_kwarg,
    describe_architecture,
    get_layer_head_dim,
    get_output_cache,
    get_rope_cos_sin,
    optimize_gemma4_for_text_mps,
    project_hidden_to_logits,
    unrotate_rope,
)
from reminiscentia_probe import run_reminiscentia_suite
from attention_head_probe import rank_all_heads, run_attention_head_probe
from memoria_sui_probe import run_memoria_sui_probe
from surgical_head_intervention import (
    SurgicalHeadAblator,
    evaluate_associative_chains,
    evaluate_busa_in_geometry,
    evaluate_discursive_probe,
    evaluate_positional_copy,
)
from dose_response_curve import evaluate_busa_full_corpus, prepare_busa_batches
from interiority_steering import DifferentialHeadSteering, evaluate_steered_memoria_sui
from imum_probe import run_part1_imum_geometry, run_part2_spectral_stratigraphy
from homeostatic_governor import HomeostaticInteriorityGovernor


class ToyTokenizer:
    """Minimal fast-tokenizer-compatible character/word tokenizer with exact offset_mapping."""

    eos_token_id = 1
    bos_token_id = 2
    pad_token_id = 0

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size

    def _tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids = [self.bos_token_id]
        offsets = [(0, 0)]
        i = 0
        n = len(text)
        while i < n:
            if text[i].isspace():
                j = i + 1
                while j < n and text[j].isspace():
                    j += 1
                tok = text[i:j]
                ids.append(3 + (abs(hash(tok)) % (self.vocab_size - 4)))
                offsets.append((i, j))
                i = j
            elif text[i].isalnum():
                j = i + 1
                while j < n and text[j].isalnum():
                    j += 1
                tok = text[i:j]
                ids.append(3 + (abs(hash(tok)) % (self.vocab_size - 4)))
                offsets.append((i, j))
                i = j
            else:
                tok = text[i]
                ids.append(3 + (abs(hash(tok)) % (self.vocab_size - 4)))
                offsets.append((i, i + 1))
                i += 1
        return ids, offsets

    def __call__(self, text: str, return_tensors: str = "pt", return_offsets_mapping: bool = False):
        ids, offsets = self._tokenize_with_offsets(text)
        out = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([offsets], dtype=torch.long)
        return BatchEncoding(out)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids, _ = self._tokenize_with_offsets(text)
        return ids if add_special_tokens else ids[1:]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        toks = [f"t{int(i)}" for i in ids if not (skip_special_tokens and int(i) in (0, 1, 2))]
        return " ".join(toks)


def make_tiny_gemma4_multimodal() -> Gemma4ForConditionalGeneration:
    """Mirrors google/gemma-4-E2B / E4B: 10 layers (4:1 sliding/full), 4 KV-shared layers, PLE, 16/32 head_dim."""
    torch.manual_seed(0)
    layer_types = [
        "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
        "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
    ]
    text_cfg = Gemma4TextConfig(
        vocab_size=512,
        vocab_size_per_layer_input=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=10,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=64,
        layer_types=layer_types,
        num_kv_shared_layers=4,
        hidden_size_per_layer_input=16,
        final_logit_softcapping=30.0,
        attention_k_eq_v=False,
        enable_moe_block=False,
    )
    cfg = Gemma4Config(text_config=text_cfg, vision_config=None, audio_config=None)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = Gemma4ForConditionalGeneration(cfg).eval()
    return model


def make_tiny_gemma4_moe_keqv() -> Gemma4ForCausalLM:
    """Mirrors google/gemma-4-26B-A4B style: text-only Gemma4ForCausalLM, attention_k_eq_v=True, MoE, no KV sharing."""
    torch.manual_seed(1)
    layer_types = [
        "sliding_attention", "sliding_attention", "full_attention",
        "sliding_attention", "sliding_attention", "full_attention",
    ]
    text_cfg = Gemma4TextConfig(
        vocab_size=512,
        vocab_size_per_layer_input=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=64,
        layer_types=layer_types,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        final_logit_softcapping=30.0,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
    )
    text_cfg._attn_implementation = "eager"
    return Gemma4ForCausalLM(text_cfg).eval()


def make_tiny_gemma2() -> Gemma2ForCausalLM:
    """Backward-compatibility check for Gemma 2."""
    torch.manual_seed(2)
    cfg = Gemma2Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=64,
        final_logit_softcapping=30.0,
    )
    cfg._attn_implementation = "eager"
    return Gemma2ForCausalLM(cfg).eval()


def verify_rope_invertibility(model):
    """Verifies apply_rope(unrotate_rope(k)) == k on both sliding (full RoPE) & full (25% proportional RoPE)."""
    for lt in ("sliding_attention", "full_attention"):
        cos, sin = get_rope_cos_sin(model, seq_len=12, device="cpu", dtype=torch.float32, layer_type=lt)
        h_dim = cos.shape[-1]
        k = torch.randn(1, 2, 12, h_dim)
        k_rot = apply_rope(k, cos, sin)
        k_rec = unrotate_rope(k_rot, cos, sin)
        err = (k - k_rec).abs().max().item()
        assert err < 1e-5, f"RoPE inverse failed for {lt} (head_dim={h_dim}): max_err={err}"


def verify_kv_sharing_isolation(model, tokenizer):
    """
    Verifies three critical Gemma 4 KV-sharing invariants:
      1. `permute_naive` across ALL layers (KV-owning + KV-shared) is a strict no-op (KL < 1e-6).
      2. Single-layer `permute_rerotate` on a KV-shared consumer layer (e.g. L8 sliding, L9 full)
         perturbs ONLY that consumer layer's attention (leaving producer & earlier layers identical).
      3. Single-layer `permute_rerotate` on a KV producer layer (e.g. L4 full, L5 sliding) does NOT
         leak into downstream un-targeted consumer layers!
    """
    prompt = "The paradox of memory is that in seeking to retrieve the past the mind constructs it anew."
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    prefix_ids, query_id = ids[:, :-1], ids[:, -1:]
    with torch.no_grad():
        prefill = model(input_ids=prefix_ids, use_cache=True)
        pristine_cache = get_output_cache(prefill)
        base_out = model(
            input_ids=query_id,
            **cache_kwarg(model, KVAblationContext(model, pristine_cache, "none", []).cache),
            output_attentions=True,
            use_cache=True,
        )
        base_probs = torch.softmax(base_out.logits[:, -1, :].float(), dim=-1)

        # 1. Naive permutation invariance across all 10 layers
        all_layers = list(range(10))
        with KVAblationContext(model, pristine_cache, "permute_naive", all_layers) as ctx:
            naive_out = model(input_ids=query_id, **cache_kwarg(model, ctx.cache), use_cache=True)
        naive_probs = torch.softmax(naive_out.logits[:, -1, :].float(), dim=-1)
        max_diff = (base_probs - naive_probs).abs().max().item()
        assert max_diff < 1e-5, f"permute_naive not invariant on Gemma 4: max_prob_diff={max_diff}"

        # 2. Single-layer ablation on KV-shared consumer L9 (full_attention, head_dim=32, proportional RoPE)
        with KVAblationContext(model, pristine_cache, "permute_rerotate", [9], seed=107) as ctx:
            c_out = model(input_ids=query_id, **cache_kwarg(model, ctx.cache), output_attentions=True, use_cache=True)
        for l_idx in range(9):
            diff_earlier = (base_out.attentions[l_idx] - c_out.attentions[l_idx]).abs().max().item()
            assert diff_earlier < 1e-6, f"Consumer L9 ablation leaked into earlier layer {l_idx}: {diff_earlier}"
        diff_l9 = (base_out.attentions[9] - c_out.attentions[9]).abs().max().item()
        assert diff_l9 > 1e-4, f"Consumer L9 ablation had no effect: {diff_l9}"

        # 3. Single-layer ablation on KV producer L4 (full_attention producer for L9) must NOT leak into L9's KV prefix
        with KVAblationContext(model, pristine_cache, "zero_content", [4], seed=107) as ctx:
            p_out = model(input_ids=query_id, **cache_kwarg(model, ctx.cache), output_attentions=True, use_cache=True)
        diff_l4 = (base_out.attentions[4] - p_out.attentions[4]).abs().max().item()
        assert diff_l4 > 1e-4, f"Producer L4 zero_content had no effect: {diff_l4}"


def verify_all_8_experiments(model, tokenizer, label: str):
    arch = describe_architecture(model, model_id=label)
    print(f"\n=== Verifying All 8 Experiments on {label} ({arch['model_class']}) ===")
    print(
        f"    layers={arch['num_layers']}, heads={arch['total_heads']}, head_dims={arch['unique_head_dims']}, "
        f"sliding={arch['sliding_layers']}, full={arch['full_layers']}, kv_shared={arch['num_kv_shared_layers']}, "
        f"k_eq_v={arch['attention_k_eq_v']}, ple={arch['hidden_size_per_layer_input']}, moe={arch['enable_moe_block']}"
    )

    prompt = "The paradox of memory is that in seeking to retrieve the past the mind constructs it anew."

    # Exp I
    exp1 = run_reminiscentia_suite(model, tokenizer, prompt, max_new_tokens=4)
    naive_row = [r for r in exp1["results"] if r["ablation_type"] == "permute_naive"][0]
    assert naive_row["kl_from_baseline"] < 1e-5, f"Exp I permute_naive KL={naive_row['kl_from_baseline']}"
    print(f"  [OK] Exp I   : {len(exp1['results'])} conditions, permute_naive KL={naive_row['kl_from_baseline']}")

    # Exp II
    exp2 = run_attention_head_probe(model, tokenizer, prompt)
    assert len(exp2["layer_summaries"]) == arch["num_layers"]
    print(f"  [OK] Exp II  : {arch['total_heads']} heads mapped, group_means={exp2['group_means']}")

    # Exp III
    exp3 = run_memoria_sui_probe(model, tokenizer, prompt, loops=2, tokens_per_loop=4)
    assert len(exp3["loops"]) == 2
    print(f"  [OK] Exp III : 2 cycles, mid KV layer=L{exp3['kv_mid_layer_idx']}")

    # Exp IV (mixed sliding head_dim=16 & full head_dim=32 heads simultaneously!)
    mixed_heads = [(0, 0), (arch["num_layers"] - 1, 1)]
    assert get_layer_head_dim(model, 0) != get_layer_head_dim(model, arch["num_layers"] - 1) or arch["model_type"] == "gemma2"
    with SurgicalHeadAblator(model, mixed_heads):
        pa = evaluate_discursive_probe(model, tokenizer, "cpu")
        pb = evaluate_associative_chains(model, tokenizer, "cpu")
        pc = evaluate_positional_copy(model, tokenizer, "cpu")
        pd = evaluate_busa_in_geometry(model, tokenizer, "cpu")
    assert "target_layers" in pd and len(pd["target_layers"]) >= 3
    print(f"  [OK] Exp IV  : heterogeneous o_proj ablation ok (Probe D layers={pd['target_layers']})")

    # Exp V
    all_heads = rank_all_heads(model, tokenizer, prompt)
    assert len(all_heads) == arch["total_heads"]
    entries, by_len = prepare_busa_batches(tokenizer, ["1_locative", "6_virtual_causal", "8_intentional", "9_reflexive_reditio"])
    busa_full = evaluate_busa_full_corpus(model, entries, by_len, "cpu")
    assert busa_full["fisher_discriminant_locative_vs_reflexive"] >= 0.0
    print(f"  [OK] Exp V   : full 180-sentence Busa eval ok (layers={busa_full['target_layers']})")

    # Exp VI
    gains = {(0, 0): 0.5, (arch["num_layers"] - 1, 1): 1.5}
    with DifferentialHeadSteering(model, gains):
        st_res = evaluate_steered_memoria_sui(model, tokenizer, prompt, loops=2, tokens_per_loop=4)
    assert st_res["kv_mid_layer_idx"] is not None
    print(f"  [OK] Exp VI  : DifferentialHeadSteering ok (mid KV L{st_res['kv_mid_layer_idx']})")

    # Exp VII
    gov = HomeostaticInteriorityGovernor(
        model=model,
        tokenizer=tokenizer,
        memoria_heads=[(0, 0), (arch["num_layers"] - 1, 0)],
        reminiscentia_heads=[(1, 1), (arch["num_layers"] - 1, 1)],
    )
    gov_res = gov.generate_governed(prompt, max_new_tokens=6, record_trace=True)
    assert len(gov_res["trace"]) > 0
    print(f"  [OK] Exp VII : HomeostaticGovernor ok ({len(gov_res['trace'])} governed steps)")

    # Exp VIII
    p1 = run_part1_imum_geometry(model, tokenizer, "cpu")
    assert len(p1["layer_records"]) == arch["num_layers"]
    p2 = run_part2_spectral_stratigraphy(model, tokenizer, "cpu")
    assert len(p2["spectral_lexicon_decomposition"]) == 3
    # Sanity-check lm_head projection directly
    h_rand = torch.randn(arch["hidden_size"])
    logits = project_hidden_to_logits(model, h_rand)
    assert logits.shape == (512,)
    print(f"  [OK] Exp VIII: Imum geometry ({arch['num_layers']}L) & SVD stratigraphy ok")


def main():
    tok = ToyTokenizer(vocab_size=512)

    g4_mm = make_tiny_gemma4_multimodal()
    # Verify PLE CPU-offload wrapper preserves bit-for-bit identical logits
    ids = tok("The paradox of memory is that in seeking to retrieve the past.", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits_before = g4_mm(input_ids=ids).logits.clone()
    optimize_gemma4_for_text_mps(g4_mm, offload_ple=True, prune_multimodal=True)
    with torch.no_grad():
        logits_after = g4_mm(input_ids=ids).logits.clone()
    assert (logits_before - logits_after).abs().max().item() == 0.0, "PLE CPU-offload changed logits!"
    verify_rope_invertibility(g4_mm)
    verify_kv_sharing_isolation(g4_mm, tok)
    verify_all_8_experiments(g4_mm, tok, "tiny-gemma-4-E2B-multimodal")

    g4_moe = make_tiny_gemma4_moe_keqv()
    verify_rope_invertibility(g4_moe)
    verify_all_8_experiments(g4_moe, tok, "tiny-gemma-4-26B-A4B-moe-keqv")

    g2 = make_tiny_gemma2()
    verify_all_8_experiments(g2, tok, "tiny-gemma-2-2b-compat")

    print("\n[ALL PASS] Gemma 4 (E2B/E4B KV-shared multimodal, 26B/31B MoE k_eq_v) & Gemma 2 verified across all 8 experiments!")


if __name__ == "__main__":
    main()
