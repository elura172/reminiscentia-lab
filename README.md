# reminiscentia-lab

**White-Box Attention-Head Surgery, RoPE KV-Cache Interventions, and Closed-Loop Spectral Steering for Gemma 4 & Gemma 2**

[![Target: Gemma 4](https://img.shields.io/badge/Target-google%2Fgemma--4--E2B%20%7C%20E4B-4285F4.svg)](https://huggingface.co/google/gemma-4-E2B)
[![Archival Baseline: Gemma 2](https://img.shields.io/badge/Baseline-google%2Fgemma--2--2b-64748b.svg)](https://huggingface.co/google/gemma-2-2b)
[![Preprint: 8-Page PDF](https://img.shields.io/badge/Preprint-MANUSCRIPT.pdf-b91c1c.svg)](MANUSCRIPT.pdf)
[![Full Write-up](https://img.shields.io/badge/Read-MANUSCRIPT.md-2b4c7e.svg)](MANUSCRIPT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

> **TL;DR:** An 8-experiment white-box interpretability and gradient-free surgical intervention suite built for **Gemma 4** (`google/gemma-4-E2B`, `E4B`, `26B-A4B`, `31B`) with full backward compatibility for the archival **`google/gemma-2-2b`** preprint baseline. By combining **layer-type-aware RoPE un-rotation / re-rotation KV-cache surgery** (covering both full RoPE and Gemma 4's proportional partial RoPE), **heterogeneous-head `self_attn.o_proj` surgical interventions**, **KV-sharing consumer isolation hooks**, and **residual-stream SVD spectral stratigraphy**, the lab maps the mechanistic split between associative content routing (*reminiscentia*) and static positional coordinate indexing (*memoria*) and steers generation with a closed-loop **Homeostatic Governor**.

![Figure 1: Alternating Architectural Split & RoPE Permutation Paradox](paper/figures/fig1_reminiscentia_index_architecture.png)

---

## Gemma 4 Architecture Support ([`gemma_adapter.py`](gemma_adapter.py))

All eight experiments route through [`gemma_adapter.py`](gemma_adapter.py), adapting the original Gemma 2 suite cleanly to every Gemma 4 architectural shift:

| Architectural Axis | Gemma 2 (`gemma-2-2b`) | Gemma 4 (`E2B` / `E4B` / `26B-A4B` / `31B`) | Adapter Handling |
| :--- | :--- | :--- | :--- |
| **Model Wrapper** | `Gemma2ForCausalLM` (`model.model`) | `Gemma4ForConditionalGeneration` (`model.model.language_model` + `config.get_text_config()`) or `Gemma4ForCausalLM` | Unified text-backbone & `text_config` resolution (`get_text_model`, `get_text_config`, `project_hidden_to_logits`). |
| **Hybrid Attention Ratio** | 1:1 alternating (`l % 2 == 0`) | 4:1 (`E2B`, 35L) / 5:1 (`E4B`, 42L) `layer_types` (`sliding_attention` / `full_attention`) | Reads `text_config.layer_types` directly; reports sliding vs. full mean $\mathcal{R}$ separately. |
| **Heterogeneous `head_dim`** | Uniform `256` across all layers | `256` on sliding layers, `512` (`global_head_dim`) on full-attention layers | `SurgicalHeadAblator` and `DifferentialHeadSteering` resolve `layer.self_attn.head_dim` per layer before reshaping `o_proj` inputs. |
| **Dual & Proportional RoPE** | Single `rotary_emb(x, pos_ids)` | `rotary_emb(x, pos_ids, layer_type=...)` — full RoPE ($\theta=10\text{k}$) on sliding, proportional 25% RoPE / 75% NoPE ($\theta=1\text{M}$) on full | Per-`layer_type` `(cos, sin)` dispatch with exact inverse `unrotate_rope` preserving NoPE dimensions (`cos=1, sin=0`). |
| **Cross-Layer KV Sharing** | None (all 26 layers own KV) | Trailing `num_kv_shared_layers` (20/35 in `E2B`, 18/42 in `E4B`) hold `DummyLayer` in `DynamicCache` and read `shared_kv_states` | `KVAblationContext` surgically hooks `self_attn` (`with_kwargs=True`) to isolate single-layer consumer ablations without mutating producers, and blocks producer ablations from leaking into un-targeted consumers. |
| **Cache API & Depth Bands** | `transformers 4.x` (`past_key_values`), 26L | `transformers >= 5.5` (`.cache`), `attention_k_eq_v`, PLE, MoE, 35L–60L | Automatic `cache` / `past_key_values` detection, non-dummy mid-KV layer lookup, multi-EOS support, and depth-proportional Busa / Imum layer bands. |

---

## Archival Baseline Findings (`google/gemma-2-2b`, `runs/`)

1. **The RoPE Permutation Paradox (`reminiscentia_probe.py`):** Naive post-RoPE shuffling of `(K, V)` is a strict mathematical no-op ($\text{KL} = 0.0000$, $\cos(h) = 1.0000$). Un-rotating keys via $R(-\theta_i)$, permuting token slots, and re-rotating to relocated addresses (`permute_rerotate`) breaks greedy repetition loops and releases distributed semantic reconstruction.
2. **Hybrid-Attention Division of Labor (`attention_head_probe.py`):** Scoring all 208 query heads with the **Reminiscentia Index** $\mathcal{R}_{l,h} \in [-1, +1]$ revealed that sliding-window layers act overwhelmingly as associative content routers ($\bar{\mathcal{R}}$ peaking at `+0.762` in L14), whereas global layers house rigid positional indexers (`L05.H0` at $\mathcal{R} = -0.993$).
3. **Golden Window ($k \in [4,16]$) & Sharp Syntactic Cliff at $k=32$ (`dose_response_curve.py`):** Attenuating static *Memoria* heads in $k=4\dots16$ boosts Thomistic *reditio* (`+42.9%`) and symbolic induction (`0.702 → 0.810`), followed by a syntactic cliff at $k=32$ (copy accuracy `89.6% → 35.4%`). Ablating up to $k=48$ ($23.1\%$) *Reminiscentia* heads leaves copy accuracy untouched at `89.6%`.
4. **Spectral Stratigraphy (`imum_probe.py`):** Trajectory SVD of the final residual state shows `55%–78%` of residual energy (*In Summo*, top-2 PCs) encodes punctuation, articles, and surface repetition, while the orthogonal `22%–45%` basal floor (*In Imo*) carries the conceptual lexicon.
5. **Closed-Loop *Ab-Imo* Homeostatic Governor (`homeostatic_governor.py`):** Achieves **`1.000` 3-gram and 4-gram novelty** across 80-token recursive loops while raising verbatim sequence-copy probability (`0.8907 → 0.9264`).

![Figure 2: Dose-Response Ablation Curves & The k=32 Syntactic Cliff](paper/figures/fig2_dose_response_phase_transition.png)

![Figure 5: Closed-Loop Ab-Imo Homeostatic Governor Benchmark & Telemetry](paper/figures/fig5_homeostatic_governor_telemetry.png)

---

## Experiment Suite & Ledgers

Archival Gemma-2-2B ledgers live in `runs/`; new Gemma 4 runs write by default to `runs/gemma4/` so baseline provenance stays intact.

| Exp | Script | Intervention / Probe | Archival Gemma-2 Ledger |
| :---: | :--- | :--- | :--- |
| **0** | [`gemma_adapter.py`](gemma_adapter.py) | Shared Gemma 4 / Gemma 2 backbone, dual/proportional RoPE, heterogeneous `head_dim`, and KV-sharing isolation hooks | — |
| **I** | [`reminiscentia_probe.py`](reminiscentia_probe.py) | RoPE un-rotation / re-rotation KV-cache surgery across both KV-owning and KV-shared consumer layers | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **II** | [`attention_head_probe.py`](attention_head_probe.py) | Per-head Shannon entropy & Reminiscentia Index $\mathcal{R}_{l,h}$ across all layers/heads (sliding vs. full, KV-owning vs. KV-shared) | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **III** | [`memoria_sui_probe.py`](memoria_sui_probe.py) | Augustinian Triad telemetry (*Memoria, Intelligentia, Voluntas*) over recursive self-referential generation | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **IV** | [`surgical_head_intervention.py`](surgical_head_intervention.py) | Dynamic top-$k$ GQA-safe `self_attn.o_proj` surgical knockouts & cognitive double-dissociation battery | [`runs/surgical_head_interventions.json`](runs/surgical_head_interventions.json) |
| **V** | [`dose_response_curve.py`](dose_response_curve.py) | $k$-head ablation curves across Busa's 180-sentence `in` corpus ([`corpus.py`](corpus.py)) & cognitive battery | [`runs/dose_response_curve.json`](runs/dose_response_curve.json) |
| **VI** | [`interiority_steering.py`](interiority_steering.py) | 8-point Continuous Differential Interiority Gain Dial $(\gamma_{\text{mem}}, \gamma_{\text{rem}})$ on Top-$k$ heads | [`runs/interiority_steering.json`](runs/interiority_steering.json) |
| **VII** | [`homeostatic_governor.py`](homeostatic_governor.py) | Closed-loop Triadic Sensor + Dual-Stage Reflexive *Reditio* + *Ab Imo* SVD Spectral Governor | [`runs/homeostatic_governor.json`](runs/homeostatic_governor.json) |
| **VIII** | [`imum_probe.py`](imum_probe.py) | Ontological geometry of `10_imum_substrate` & Residual Stream Spectral Stratigraphy (*In Summo* vs. *In Imo*) | [`runs/imum_latent_probe.json`](runs/imum_latent_probe.json) |

Full archival write-up, derivations, and publication figures:
- **Markdown report:** [`MANUSCRIPT.md`](MANUSCRIPT.md)
- **8-page typeset PDF:** [`MANUSCRIPT.pdf`](MANUSCRIPT.pdf)
- **LaTeX source & figure generator:** [`paper/manuscript.tex`](paper/manuscript.tex) · [`paper/generate_figures.py`](paper/generate_figures.py)

---

## Quickstart & Reproduction

Requires Python $\ge 3.11$, `transformers >= 5.5.0`, and Hugging Face access (`hf auth login`) to [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B) (or `google/gemma-4-E4B`, `google/gemma-4-26B-A4B-it`, `google/gemma-2-2b`).

```bash
# Install dependencies (including figure generation extra)
uv sync --extra paper

# Run offline architecture verification suite (Gemma 4 E2B/E4B KV-shared multimodal,
# Gemma 4 26B-A4B MoE + k_eq_v, and Gemma 2 backward compatibility)
uv run python tests/test_gemma4_adapter.py

# Run Experiments I–III on Gemma 4 E2B (default) -> runs/gemma4/experiment_report.json
uv run python run_all.py --model google/gemma-4-E2B

# Run Experiments IV–VIII on Gemma 4 E2B (or pass --model google/gemma-4-E4B)
uv run python surgical_head_intervention.py --model google/gemma-4-E2B
uv run python dose_response_curve.py --model google/gemma-4-E2B --doses 0,4,8,16,32,48,64
uv run python interiority_steering.py --model google/gemma-4-E2B
uv run python imum_probe.py --model google/gemma-4-E2B
uv run python homeostatic_governor.py --model google/gemma-4-E2B

# Generate all 5 publication figures for Gemma 4 ledgers
uv run python paper/generate_figures.py --runs-dir runs/gemma4 --out-dir paper/figures_gemma4
```

## License

MIT — see [`LICENSE`](LICENSE).
