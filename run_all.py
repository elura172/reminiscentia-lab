"""
Unified runner for the Reminiscentia & Memoria Sui Diagnostic Lab (Gemma 4 & Gemma 2).
Loads `google/gemma-4-E2B` (or any Gemma 4 / Gemma 2 checkpoint via `--model`) and executes:
  - Experiment I  : KV-Cache Ablation & RoPE Relocation Probe (Reminiscentia vs. Memoria)
  - Experiment II : Attention Head Routing Phenotype Probe (Entropy + Reminiscentia Index R_{l,h})
  - Experiment III: Augustinian Memoria Sui Triad Probe (Memoria, Intelligentia, Voluntas)
"""

import argparse
import json
import os
import time

from gemma_adapter import DEFAULT_MODEL_ID, describe_architecture, load_model_and_tokenizer
from reminiscentia_probe import run_reminiscentia_suite
from attention_head_probe import run_attention_head_probe
from memoria_sui_probe import run_memoria_sui_probe


def main():
    ap = argparse.ArgumentParser(description="Run Experiments I–III on Gemma 4 / Gemma 2.")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model ID or local path.")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--out", default="runs/gemma4/experiment_report.json")
    args = ap.parse_args()

    print(f"[*] Loading {args.model} (device={args.device}, bfloat16, eager attention)...")
    t0 = time.time()
    model, tokenizer, device = load_model_and_tokenizer(args.model, device=args.device)
    arch = describe_architecture(model, model_id=args.model)
    print(
        f"[*] Loaded {arch['model_class']} on {device} in {time.time() - t0:.1f}s | "
        f"{arch['num_layers']}L x {arch['num_attention_heads']}H ({arch['total_heads']} heads) | "
        f"head_dims={arch['unique_head_dims']} | sliding={arch['sliding_layers']}/full={arch['full_layers']} | "
        f"kv_shared={arch['num_kv_shared_layers']} | PLE={arch['hidden_size_per_layer_input']}\n"
    )

    # --- Experiment I ---
    prompt_rem = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    print("=== [Experiment I] KV-Cache Ablation & RoPE Relocation (Reminiscentia vs. Memoria) ===")
    exp1 = run_reminiscentia_suite(model, tokenizer, prompt_rem, max_new_tokens=32)
    for row in exp1["results"]:
        print(
            f"  {row['condition']:<46} | KL={row['kl_from_baseline']:<8.4f} | "
            f"cos(h)={row['hidden_cosine_sim']:<6.4f} | -> {row['generated_text'][:60]!r}"
        )

    # --- Experiment II ---
    print(
        f"\n=== [Experiment II] Attention Head Phenotype Probe "
        f"({arch['num_layers']} Layers x {arch['num_attention_heads']} Heads = {arch['total_heads']} Heads) ==="
    )
    exp2 = run_attention_head_probe(model, tokenizer, prompt_rem)
    gm = exp2["group_means"]
    print(
        f"  Group Mean R | Sliding={gm['sliding_attention_mean_R']} | Full={gm['full_attention_mean_R']} | "
        f"KV-Owning={gm['kv_owning_mean_R']} | KV-Shared={gm['kv_shared_mean_R']}"
    )
    print("  Top 5 Associative Content Routers (Reminiscentia, R -> +1):")
    for h in exp2["top_reminiscentia_heads"][:5]:
        print(
            f"    L{h['layer']:02d}.H{h['head']} [{h['layer_type'][:4]}/{h['kv_sharing_mode'][:5]}/d={h['head_dim']}] | "
            f"R={h['reminiscentia_index']:+.3f} (JSD_pos={h['jsd_positional']:.3f}, JSD_sem={h['jsd_semantic']:.3f}) "
            f"| H={h['entropy']:.2f} | BOS={h['bos_sink_mass']:.2f}"
        )
    print("  Top 5 Static Positional Indexers (Memoria, R -> -1):")
    for h in exp2["top_memoria_heads"][:5]:
        print(
            f"    L{h['layer']:02d}.H{h['head']} [{h['layer_type'][:4]}/{h['kv_sharing_mode'][:5]}/d={h['head_dim']}] | "
            f"R={h['reminiscentia_index']:+.3f} (JSD_pos={h['jsd_positional']:.3f}, JSD_sem={h['jsd_semantic']:.3f}) "
            f"| H={h['entropy']:.2f} | BOS={h['bos_sink_mass']:.2f}"
        )

    # --- Experiment III ---
    seed_aug = (
        "The mind reflecting upon its own operations discovers that memory is not a static cabinet, "
        "but a living mirror in which"
    )
    print("\n=== [Experiment III] Augustinian Memoria Sui Loop (5 Recursive Cycles) ===")
    exp3 = run_memoria_sui_probe(model, tokenizer, seed_aug, loops=5, tokens_per_loop=16)
    for rec in exp3["loops"]:
        m = rec["memoria"]
        i = rec["intelligentia"]
        v = rec["voluntas"]
        print(
            f"  [Cycle {rec['cycle']}] "
            f"Memoria(||h||={m['state_vector_norm']:.1f}, rank_L{m['kv_mid_layer_idx']}={m['kv_effective_rank_mid']:.1f}) | "
            f"Intelligentia(self_attn={i['self_generated_attention_share']:.1%}, cos={i['interior_state_cosine_prev']:.3f}) | "
            f"Voluntas(H={v['predictive_entropy_nats']:.2f}, top1={v['mean_top1_confidence']:.2f})\n"
            f"            -> {rec['cycle_utterance']!r}"
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    report = {
        "model": args.model,
        "device": device,
        "architecture": arch,
        "experiment_1_reminiscentia_ablation": exp1,
        "experiment_2_attention_phenotypes": exp2,
        "experiment_3_augustinian_memoria_sui": exp3,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[+] Full ledger saved to {args.out}")


if __name__ == "__main__":
    main()
