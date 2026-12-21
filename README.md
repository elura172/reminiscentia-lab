# reminiscentia-lab

**White-Box Attention-Head Surgery, RoPE KV-Cache Interventions, and Closed-Loop Spectral Steering on `google/gemma-2-2b`**

[![Model: google/gemma-2-2b](https://img.shields.io/badge/Model-google%2Fgemma--2--2b-4285F4.svg)](https://huggingface.co/google/gemma-2-2b)
[![Preprint: 8-Page PDF](https://img.shields.io/badge/Preprint-MANUSCRIPT.pdf-b91c1c.svg)](MANUSCRIPT.pdf)
[![Full Write-up](https://img.shields.io/badge/Read-MANUSCRIPT.md-2b4c7e.svg)](MANUSCRIPT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

> **TL;DR:** An 8-experiment white-box interpretability and gradient-free surgical intervention suite on **`google/gemma-2-2b`** ($26$ layers, $208$ query heads, alternating Sliding-Window / Global Full Attention). By combining **RoPE un-rotation / re-rotation KV-cache surgery**, **GQA-safe `self_attn.o_proj` head-gain interventions**, and **residual-stream SVD spectral stratigraphy**, we map the mechanistic split between associative content routing (*reminiscentia*) and static positional coordinate indexing (*memoria*), uncover a sharp syntactic phase transition at $k=32$ ablated heads, and build a closed-loop **Homeostatic Governor** that eliminates greedy repetition loops (`1.000` 3-gram & 4-gram novelty over 80 tokens) while *raising* verbatim sequence-copy probability (`0.8907 → 0.9264`).

![Figure 1: Alternating Architectural Split & RoPE Permutation Paradox](paper/figures/fig1_reminiscentia_index_architecture.png)

---

## Key Empirical Findings on `google/gemma-2-2b`

1. **The RoPE Permutation Paradox & Paradoxical Liberation (`reminiscentia_probe.py`):**
   Naive post-RoPE shuffling of `(K, V)` inside `DynamicCache` is a strict mathematical no-op ($\text{KL} = 0.0000$, $\cos(h) = 1.0000$). Un-rotating keys via $R(-\theta_i)$, permuting token slots, and re-rotating to relocated addresses (`permute_rerotate`) breaks greedy repetition loops (*"memory of memory, which is the memory..."*) and releases distributed semantic reconstruction.
2. **Alternating Hybrid-Attention Division of Labor (`attention_head_probe.py`):**
   Scoring all $26 \times 8 = 208$ query heads with the **Reminiscentia Index** $\mathcal{R}_{l,h} \in [-1, +1]$ exposes Gemma 2's architectural split: **even (sliding-window) layers** act overwhelmingly as associative content routers ($\bar{\mathcal{R}}$ peaking at `+0.762` in Layer 14), whereas **odd (global) layers** house rigid positional coordinate indexers (`L05.H0` at $\mathcal{R} = -0.993$).
3. **Golden Window ($k \in [4,16]$) & Sharp Syntactic Cliff at $k=32$ (`dose_response_curve.py`):**
   Sweeping GQA-safe `self_attn.o_proj` head knockouts across $k \in \{0, 4, 8, 16, 32, 48\}$ heads reveals a Golden Window ($k=4\dots16$) where attenuating static *Memoria* heads boosts Thomistic *reditio* (`+42.9%`) and symbolic induction (`0.702 → 0.810`), followed by a sudden syntactic cliff at $k=32$ (verbatim copy accuracy plunges `89.6% → 35.4%`, Fisher mode separability `-38%`). Ablating up to $k=48$ ($23.1\%$) *Reminiscentia* heads leaves verbatim copy accuracy untouched at `89.6%`.
4. **Spectral Stratigraphy of the Residual Stream (`imum_probe.py`):**
   SVD of the live residual state $h_t$ against the preceding context trajectory shows `55%–78%` of residual energy (*In Summo*, top-2 PCs) carries punctuation, articles, and surface repetition, while the orthogonal `22%–45%` basal floor (*In Imo*) encodes the deep conceptual lexicon. Attenuating the surface wave ($\alpha_{\text{summum}} = 0.25$) breaks repetition loops (`3-gram div: 0.471 → 1.000`) with zero head edits.
5. **Closed-Loop *Ab-Imo* Homeostatic Governor (`homeostatic_governor.py`):**
   Fusing a Triadic online sensor (*Memoria, Intelligentia, Voluntas*) with continuous `o_proj` head-gain steering and dual-stage trajectory SVD projection achieves **`1.000` 3-gram and 4-gram novelty** across 80-token recursive loops while simultaneously improving verbatim sequence copy (`Mean 1st-Tok P: 0.8907 → 0.9264`, `Symbolic Ring P: 0.7016 → 0.8208`).

![Figure 2: Dose-Response Ablation Curves & The k=32 Syntactic Cliff](paper/figures/fig2_dose_response_phase_transition.png)

![Figure 5: Closed-Loop Ab-Imo Homeostatic Governor Benchmark & Telemetry](paper/figures/fig5_homeostatic_governor_telemetry.png)

---

## Experiment Suite & Recorded Ledgers

All raw experimental outputs are committed in `runs/` and can be inspected directly or used to regenerate all 5 publication figures.

| Exp | Script | Intervention / Probe | Recorded Ledger |
| :---: | :--- | :--- | :--- |
| **I** | [`reminiscentia_probe.py`](reminiscentia_probe.py) | RoPE un-rotation / re-rotation KV-cache surgery (`permute_naive`, `permute_rerotate`, `permute_kv_decouple`, `zero_content`) | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **II** | [`attention_head_probe.py`](attention_head_probe.py) | Per-head Shannon entropy & Reminiscentia Index $\mathcal{R}_{l,h} \in [-1,+1]$ across all $208$ Gemma-2-2B heads | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **III** | [`memoria_sui_probe.py`](memoria_sui_probe.py) | Augustinian Triad telemetry (*Memoria, Intelligentia, Voluntas*) over recursive self-referential generation | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **IV** | [`surgical_head_intervention.py`](surgical_head_intervention.py) | 8-head GQA-safe `self_attn.o_proj` surgical knockouts & cognitive double-dissociation battery | [`runs/surgical_head_interventions.json`](runs/surgical_head_interventions.json) |
| **V** | [`dose_response_curve.py`](dose_response_curve.py) | $k \in \{0, 4, 8, 16, 32, 48\}$ head ablation curves across Busa's 180-sentence `in` corpus ([`corpus.py`](corpus.py)) & cognitive battery | [`runs/dose_response_curve.json`](runs/dose_response_curve.json) |
| **VI** | [`interiority_steering.py`](interiority_steering.py) | 8-point Continuous Differential Interiority Gain Dial $(\gamma_{\text{mem}}, \gamma_{\text{rem}})$ on Top-16 heads | [`runs/interiority_steering.json`](runs/interiority_steering.json) |
| **VII** | [`homeostatic_governor.py`](homeostatic_governor.py) | Closed-loop Triadic Sensor + Dual-Stage Reflexive *Reditio* + *Ab Imo* SVD Spectral Governor | [`runs/homeostatic_governor.json`](runs/homeostatic_governor.json) |
| **VIII** | [`imum_probe.py`](imum_probe.py) | Ontological geometry of `10_imum_substrate` & Residual Stream Spectral Stratigraphy (*In Summo* vs. *In Imo*) | [`runs/imum_latent_probe.json`](runs/imum_latent_probe.json) |

Full write-up, mathematical derivations, and all 5 figures:
- **Markdown report:** [`MANUSCRIPT.md`](MANUSCRIPT.md)
- **8-page typeset PDF:** [`MANUSCRIPT.pdf`](MANUSCRIPT.pdf)
- **LaTeX source & figure generator:** [`paper/manuscript.tex`](paper/manuscript.tex) · [`paper/generate_figures.py`](paper/generate_figures.py)

---

## Quickstart & Reproduction

Requires Python $\ge 3.11$ and Hugging Face access to the gated [`google/gemma-2-2b`](https://huggingface.co/google/gemma-2-2b) checkpoint (`hf auth login`). Tested in `bfloat16` with eager attention on Apple Silicon (`mps`).

```bash
# Install dependencies
uv sync

# Run Experiments I–III (KV-cache RoPE ablation, 208-head index, Augustinian triad)
uv run python run_all.py

# Run Experiments IV–VIII individually
uv run python surgical_head_intervention.py
uv run python dose_response_curve.py
uv run python interiority_steering.py
uv run python imum_probe.py
uv run python homeostatic_governor.py

# Regenerate all 5 publication figures (PDF + 300 DPI PNG) from runs/*.json
uv sync --extra paper
uv run python paper/generate_figures.py
```

## License

MIT — see [`LICENSE`](LICENSE).
