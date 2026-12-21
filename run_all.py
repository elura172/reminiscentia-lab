"""
Unified runner for the Reminiscentia & Memoria Sui Diagnostic Lab.
Loads `google/gemma-2-2b` once on Apple Silicon (MPS) and executes:
  - Experiment I  : KV-Cache Ablation & RoPE Relocation Probe (Reminiscentia vs. Memoria)
  - Experiment II : Attention Head Routing Phenotype Probe (Entropy + Reminiscentia Index R_{l,h})
  - Experiment III: Augustinian Memoria Sui Triad Probe (Memoria, Intelligentia, Voluntas)
"""

import argparse
import json
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reminiscentia_probe import run_reminiscentia_suite
from attention_head_probe import run_attention_head_probe
from memoria_sui_probe import run_memoria_sui_probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-2b")
    ap.add_argument("--out", default="runs/experiment_report.json")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[*] Loading {args.model} on {device} (bfloat16, eager attention)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    print(f"[*] Model loaded in {time.time() - t0:.1f}s.\n")

    # --- Experiment I ---
    prompt_rem = (
        "The paradox of memory is that in seeking to retrieve the past, "
        "the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"
    )
    print("=== [Experiment I] KV-Cache Ablation & RoPE Relocation (Reminiscentia vs. Memoria) ===")
    exp1 = run_reminiscentia_suite(model, tokenizer, prompt_rem, max_new_tokens=32)
    for row in exp1["results"]:
        print(
            f"  {row['condition']:<34} | KL={row['kl_from_baseline']:<8.4f} | "
            f"cos(h)={row['hidden_cosine_sim']:<6.4f} | -> {row['generated_text'][:65]!r}"
        )

    # --- Experiment II ---
    print("\n=== [Experiment II] Attention Head Phenotype Probe (26 Layers x 8 Heads) ===")
    exp2 = run_attention_head_probe(model, tokenizer, prompt_rem)
    print("  Top 5 Associative Content Routers (Reminiscentia, R -> +1):")
    for h in exp2["top_reminiscentia_heads"][:5]:
        print(
            f"    L{h['layer']:02d}.H{h['head']} | R={h['reminiscentia_index']:+.3f} "
            f"(JSD_pos={h['jsd_positional']:.3f}, JSD_sem={h['jsd_semantic']:.3f}) "
            f"| H={h['entropy']:.2f} | BOS={h['bos_sink_mass']:.2f}"
        )
    print("  Top 5 Static Positional Indexers (Memoria, R -> -1):")
    for h in exp2["top_memoria_heads"][:5]:
        print(
            f"    L{h['layer']:02d}.H{h['head']} | R={h['reminiscentia_index']:+.3f} "
            f"(JSD_pos={h['jsd_positional']:.3f}, JSD_sem={h['jsd_semantic']:.3f}) "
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
            f"Memoria(||h||={m['state_vector_norm']:.1f}, rank={m['kv_effective_rank_L13']:.1f}) | "
            f"Intelligentia(self_attn={i['self_generated_attention_share']:.1%}, cos={i['interior_state_cosine_prev']:.3f}) | "
            f"Voluntas(H={v['predictive_entropy_nats']:.2f}, top1={v['mean_top1_confidence']:.2f})\n"
            f"            -> {rec['cycle_utterance']!r}"
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    report = {
        "model": args.model,
        "device": device,
        "experiment_1_reminiscentia_ablation": exp1,
        "experiment_2_attention_phenotypes": exp2,
        "experiment_3_augustinian_memoria_sui": exp3,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[+] Full ledger saved to {args.out}")


if __name__ == "__main__":
    main()
