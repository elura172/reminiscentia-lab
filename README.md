# reminiscentia-lab

**White-Box Attention-Head Surgery, RoPE KV-Cache Interventions, and Closed-Loop Spectral Steering on Gemma 4 & Gemma 2**

[![Live Results: Gemma 4 E2B](https://img.shields.io/badge/Live_Results-google%2Fgemma--4--E2B-4285F4.svg)](runs/gemma4/experiment_report.json)
[![Archival Baseline: Gemma 2](https://img.shields.io/badge/Baseline-google%2Fgemma--2--2b-64748b.svg)](runs/experiment_report.json)
[![Preprint: 8-Page PDF](https://img.shields.io/badge/Preprint-MANUSCRIPT.pdf-b91c1c.svg)](MANUSCRIPT.pdf)
[![Full Write-up](https://img.shields.io/badge/Read-MANUSCRIPT.md-2b4c7e.svg)](MANUSCRIPT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

> **TL;DR:** An 8-experiment white-box interpretability and gradient-free surgical intervention suite comparing **`google/gemma-4-E2B`** ($35$ layers, $280$ heads, 4:1 hybrid sliding/full attention, heterogeneous $256/512$ `head_dim`, 25% proportional RoPE / 75% NoPE on global layers, $20$ KV-shared consumer layers, Per-Layer Embeddings) against **`google/gemma-2-2b`** ($26$ layers, $208$ heads, 1:1 alternating full-RoPE attention). Running all 8 experiments live on `google/gemma-4-E2B` uncovers a **complete architectural inversion** from Gemma 2: Gemma 4's 75%-NoPE global full-attention layers flip into near-pure associative content routers ($\bar{\mathcal{R}} = +0.771$, peaking at `+1.000` in `L29.H5`/`L29.H4`), while early 100%-RoPE sliding layers become the positional/syntactic scaffold ($\bar{\mathcal{R}} = +0.142$, `L00.H1 = -0.999`), yielding a crisp triple-controlled causal double dissociation and a sharp geometric phase transition directly at Gemma 4's Layer 15 KV-sharing boundary.

![Figure 1 (Gemma 4 E2B): Hybrid Attention Split Across 35 Layers & KV-Sharing Boundary](paper/figures_gemma4/fig1_reminiscentia_index_architecture.png)

---

## Live Empirical Discovery: Gemma 2 vs. Gemma 4 Architectural Inversion

| Architectural & Empirical Finding | `google/gemma-2-2b` (`runs/`) | `google/gemma-4-E2B` (`runs/gemma4/`) |
| :--- | :--- | :--- |
| **Topology** | 26L × 8H (`208` heads), 1:1 sliding/full, uniform `d=256`, 100% RoPE | 35L × 8H (`280` heads), 4:1 sliding/full, `d=256/512`, 75% NoPE global, 20 KV-shared (`L15–L34`) |
| **RoPE Permutation Paradox (`permute_naive`)** | `KL = 0.0000`, `cos(h) = 1.0000` | **`KL = 0.0000`, `cos(h) = 1.0000`** across all 35 layers (KV-owning + KV-shared) |
| **Sliding vs. Global Mean $\bar{\mathcal{R}}$** | Sliding `+0.48` > Global `+0.20` | **INVERTED:** Global **`+0.771`** $\gg$ Sliding **`+0.142`** |
| **KV-Owning vs. KV-Shared Mean $\bar{\mathcal{R}}$** | N/A (all layers own KV) | KV-Owning (`L0–L14`) **`+0.005`** vs. KV-Shared (`L15–L34`) **`+0.465`** |
| **Purest *Reminiscentia* Head ($\mathcal{R} \to +1$)** | `L01.H0` (`+0.981`), `L14.H4` (`+0.976`) | **`L29.H5` (`+1.000`, `JSD_sem=0.000`)**, `L29.H4` (`+1.000`) — `d=512` global KV-shared |
| **Purest *Memoria* Head ($\mathcal{R} \to -1$)** | `L05.H0` (`-0.993`, global) | **`L00.H1` (`-0.999`)**, `L12.H3` (`-0.986`) — early `d=256` sliding KV-owning |
| **Causal Double Dissociation (Exp V)** | Killing *Memoria* (`k=32`) hits copy cliff (`89.6% → 35.4%`); killing *Reminiscentia* (`k=48`) keeps copy `89.6%` | At `k=48` (`17.1%`): neutral holds `CopyAcc=70.1%` / `SymRing=0.887`; killing *Reminiscentia* wipes out induction (`CopyAcc=8.3%`, `SymRing=0.001`) while keeping `Reditio=0.498`; killing *Memoria* collapses conceptual/relational geometry (`Reditio=0.009`, `Fisher=0.156`) |
| **Imum Phase-2 Zenith–Nadir Split (Exp VIII)** | `1_locative +0.433` vs. `8_intentional -0.354` | **`1_locative +0.504`** vs. **`8_intentional -0.381`** + sharp swap-asymmetry inversion right at the `L15` KV-sharing boundary |
| ***In Imo* Spectral Stratigraphy (Exp VIII)** | `α = 0.25` breaks stutter → *"archétypes in the soul"* | `α = 0.25` surfaces Thomistic *"way of similitude. The mind compares what it knows with what it does not know."* |
| **Ab-Imo Homeostatic Governor (Exp VII)** | `4g-Novelty: 0.364 → 1.000`, `CopyAcc = 89.6%` | **`4g-Novelty: 0.740 → 1.000`**, `3g-Div = 1.000`, `AssocMass: 0.405 → 0.416`, `CopyAcc = 89.6%` |

![Figure 2 (Gemma 4 E2B): Triple-Controlled Causal Double Dissociation Across k=0..64 Heads](paper/figures_gemma4/fig2_dose_response_phase_transition.png)

![Figure 4 (Gemma 4 E2B): 10_imum_substrate Geometry, L15 KV-Sharing Boundary Transition & SVD Stratigraphy](paper/figures_gemma4/fig4_imum_geometry_and_stratigraphy.png)

![Figure 5 (Gemma 4 E2B): Closed-Loop Ab-Imo Homeostatic Governor Benchmark & Autonomous Gain Adaptation](paper/figures_gemma4/fig5_homeostatic_governor_telemetry.png)

---

## Gemma 4 Architecture Support ([`gemma_adapter.py`](gemma_adapter.py))

All eight experiments route through [`gemma_adapter.py`](gemma_adapter.py), handling every Gemma 4 architectural shift transparently while preserving full Gemma 2 compatibility:

- **Multimodal Wrapper & `text_config` Unwrapping:** Resolves `model.model.language_model`, `config.get_text_config()`, and `final_logit_softcapping` identically across `Gemma4ForConditionalGeneration`, `Gemma4ForCausalLM`, and `Gemma2ForCausalLM`.
- **Heterogeneous Per-Layer `head_dim`:** `SurgicalHeadAblator` and `DifferentialHeadSteering` inspect `layer.self_attn.head_dim` per layer (`256` sliding vs. `512` global) before reshaping `self_attn.o_proj` pre-hook tensors.
- **Dual & Proportional Partial RoPE:** Dispatches `rotary_emb(x, pos_ids, layer_type=...)` per layer type and inverts exact rotary angles while keeping Gemma 4's 75% NoPE dimensions (`cos=1, sin=0`) strictly invariant.
- **Surgical KV-Sharing Isolation (`KVAblationContext`):** Handles `DummyLayer` slots in `DynamicCache` and registers `self_attn` pre-hooks (`with_kwargs=True`) on `shared_kv_states[layer_type]` to probe single KV-shared consumer layers without mutating producers and block producer ablations from leaking into un-targeted consumers.
- **16 GB Apple Silicon MPS PLE Offloading (`CPUOffloadedEmbedding`):** Automatically prunes unused vision/audio towers (~`0.95 GB`) for text-only experiments and keeps Gemma 4's `4.70 GB` Per-Layer Embedding lookup table pinned in host CPU RAM (bit-for-bit identical BF16 outputs, verified `max_diff == 0.0`), running the active `4.60 GB` 35-layer decoder cleanly on 16 GB Apple M2 Metal GPU (~`12s` load).

---

## Experiment Suite & Recorded Ledgers

| Exp | Script | Intervention / Probe | Gemma 4 E2B Ledger | Archival Gemma 2 Ledger |
| :---: | :--- | :--- | :--- | :--- |
| **0** | [`gemma_adapter.py`](gemma_adapter.py) | Shared Gemma 4 / Gemma 2 backbone, dual/proportional RoPE, heterogeneous `head_dim`, KV-sharing isolation hooks & MPS PLE offload | — | — |
| **I** | [`reminiscentia_probe.py`](reminiscentia_probe.py) | RoPE un-rotation / re-rotation KV-cache surgery across both KV-owning and KV-shared consumer layers | [`runs/gemma4/experiment_report.json`](runs/gemma4/experiment_report.json) | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **II** | [`attention_head_probe.py`](attention_head_probe.py) | Per-head Shannon entropy & Reminiscentia Index $\mathcal{R}_{l,h}$ across all layers/heads (sliding vs. full, KV-owning vs. KV-shared) | [`runs/gemma4/experiment_report.json`](runs/gemma4/experiment_report.json) | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **III** | [`memoria_sui_probe.py`](memoria_sui_probe.py) | Augustinian Triad telemetry (*Memoria, Intelligentia, Voluntas*) over recursive self-referential generation | [`runs/gemma4/experiment_report.json`](runs/gemma4/experiment_report.json) | [`runs/experiment_report.json`](runs/experiment_report.json) |
| **IV** | [`surgical_head_intervention.py`](surgical_head_intervention.py) | Dynamic top-$k$ GQA-safe `self_attn.o_proj` surgical knockouts & cognitive double-dissociation battery | [`runs/gemma4/surgical_head_interventions.json`](runs/gemma4/surgical_head_interventions.json) | [`runs/surgical_head_interventions.json`](runs/surgical_head_interventions.json) |
| **V** | [`dose_response_curve.py`](dose_response_curve.py) | $k$-head ablation curves across Busa's 180-sentence `in` corpus ([`corpus.py`](corpus.py)) & cognitive battery | [`runs/gemma4/dose_response_curve.json`](runs/gemma4/dose_response_curve.json) | [`runs/dose_response_curve.json`](runs/dose_response_curve.json) |
| **VI** | [`interiority_steering.py`](interiority_steering.py) | 8-point Continuous Differential Interiority Gain Dial $(\gamma_{\text{mem}}, \gamma_{\text{rem}})$ on Top-$k$ heads | [`runs/gemma4/interiority_steering.json`](runs/gemma4/interiority_steering.json) | [`runs/interiority_steering.json`](runs/interiority_steering.json) |
| **VII** | [`homeostatic_governor.py`](homeostatic_governor.py) | Closed-loop Triadic Sensor + Dual-Stage Reflexive *Reditio* + *Ab Imo* SVD Spectral Governor | [`runs/gemma4/homeostatic_governor.json`](runs/gemma4/homeostatic_governor.json) | [`runs/homeostatic_governor.json`](runs/homeostatic_governor.json) |
| **VIII** | [`imum_probe.py`](imum_probe.py) | Ontological geometry of `10_imum_substrate` & Residual Stream Spectral Stratigraphy (*In Summo* vs. *In Imo*) | [`runs/gemma4/imum_latent_probe.json`](runs/gemma4/imum_latent_probe.json) | [`runs/imum_latent_probe.json`](runs/imum_latent_probe.json) |

Publication figures & archival preprint:
- **Gemma 4 E2B Figures (PDF + 300 DPI PNG):** [`paper/figures_gemma4/`](paper/figures_gemma4/)
- **Archival Gemma 2 Preprint & Figures:** [`MANUSCRIPT.md`](MANUSCRIPT.md) · [`MANUSCRIPT.pdf`](MANUSCRIPT.pdf) · [`paper/manuscript.tex`](paper/manuscript.tex) · [`paper/figures/`](paper/figures/)

---

## Quickstart & Reproduction

Requires Python $\ge 3.11$ and `transformers >= 5.5.0`. `google/gemma-4-E2B` is ungated (Apache 2.0, `10.28 GB`) and runs out of the box on 16 GB Apple Silicon (`mps`) via automatic PLE host-RAM offloading.

```bash
# Install dependencies (including figure generation extra)
uv sync --extra paper

# Run offline architecture & parity verification suite (Gemma 4 E2B/E4B KV-shared multimodal,
# Gemma 4 26B-A4B MoE + k_eq_v, PLE CPU-offload parity, and Gemma 2 backward compatibility)
uv run python tests/test_gemma4_adapter.py

# Run Experiments I–III on Gemma 4 E2B (default) -> runs/gemma4/experiment_report.json
uv run python run_all.py --model google/gemma-4-E2B

# Run Experiments IV–VIII on Gemma 4 E2B (or pass --model google/gemma-4-E4B)
uv run python surgical_head_intervention.py --model google/gemma-4-E2B
uv run python dose_response_curve.py --model google/gemma-4-E2B --doses 0,4,8,16,32,48,64
uv run python interiority_steering.py --model google/gemma-4-E2B
uv run python imum_probe.py --model google/gemma-4-E2B
uv run python homeostatic_governor.py --model google/gemma-4-E2B

# Regenerate all 5 publication figures for Gemma 4 ledgers
uv run python paper/generate_figures.py --runs-dir runs/gemma4 --out-dir paper/figures_gemma4
```

## License

MIT — see [`LICENSE`](LICENSE).
