# From *In* to *Imum*: White-Box Geometry, Thomistic *Reminiscentia*, and Closed-Loop Cybernetic Interiority in Transformer Latent Space

> *"Where vision rises through shadowed seeing, showing not the world, but the one who dreams it."*

**Model Under Test:** `google/gemma-2-2b` ($26$ layers, $8$ query heads, $4$ KV heads, $d_{\text{model}} = 2304$, $d_{\text{head}} = 256$, alternating Sliding-Window / Global Full Attention)  
**Repository:** `reminiscentia-lab` (with bundled Busa 9-mode corpus in [`corpus.py`](corpus.py))  
**Typeset Preprint & LaTeX Source:** [`MANUSCRIPT.pdf`](MANUSCRIPT.pdf) (8 pages) · [`manuscript.tex`](paper/manuscript.tex) · [`generate_figures.py`](paper/generate_figures.py)

---

### Publication Figures

![Figure 1: Alternating Architectural Split & RoPE Permutation Paradox](paper/figures/fig1_reminiscentia_index_architecture.png)

![Figure 2: Dose-Response Ablation Curves & The k=32 Syntactic Cliff](paper/figures/fig2_dose_response_phase_transition.png)

![Figure 3: The 8-Point Continuous Differential Interiority Gain Dial](paper/figures/fig3_differential_gain_dial.png)

![Figure 4: 10_imum_substrate Geometry & In Summo / In Imo Spectral Stratigraphy](paper/figures/fig4_imum_geometry_and_stratigraphy.png)

![Figure 5: Closed-Loop Ab-Imo Homeostatic Governor Benchmark & Telemetry](paper/figures/fig5_homeostatic_governor_telemetry.png)

---

## Abstract

How does a neural language model represent "interiority"—both semantically (distinguishing physical containment from reflexive self-presence) and operationally (traversing its own memory to reconstruct meaning rather than mechanically repeating cached tokens)?

Drawing together **Father Roberto Busa’s** 1949 taxonomy of Thomistic interiority (*La Terminologia Tomistica dell'Interiorità*), **Thomas Aquinas’s** distinction between static *memoria* and discursive *reminiscentia*, **Saint Augustine’s** trinitarian *memoria sui* (*memoria, intelligentia, voluntas*), and the classical cosmological concept of ***imum*** (the nadir and basal substrate), we report a unified sequence of nine white-box experiments on `google/gemma-2-2b` (the foundational 9-mode subspace map from `busa-in-geometry` followed by eight causal intervention and control studies in `reminiscentia-lab`).

We establish five central empirical results:
1. **The RoPE Permutation Paradox & Paradoxical Liberation:** Naive post-RoPE shuffling of the KV-cache is a mathematical no-op ($\text{KL} = 0.0000$, $\cos(h) = 1.0000$). However, un-rotating RoPE, permuting token slots, and re-rotating keys to false positional addresses (`permute_rerotate`) breaks greedy repetition loops and forces the residual stream to reconstruct philosophical prose via distributed *reminiscentia*.
2. **Architectural Division of Labor in Hybrid Attention:** Across all $26 \times 8 = 208$ attention heads, our **Reminiscentia Index** $\mathcal{R}_{l,h} \in [-1, +1]$ reveals that **even (sliding-window) layers** act overwhelmingly as associative content routers ($\bar{\mathcal{R}}$ peaking at $+0.762$ in Layer 14), whereas **odd (global) layers** house rigid positional coordinate indexers (`L05.H0` at $\mathcal{R} = -0.993$).
3. **A Sharp Phase Transition at $k = 32$ Heads:** Sweeping surgical `o_proj` pre-hook ablations across $k \in \{0, 4, 8, 16, 32, 48\}$ heads reveals a Golden Window at $k \in [4, 16]$ where attenuating static *Memoria* heads boosts Thomistic *reditio* (`+42.9%`) and symbolic induction (`0.702 -> 0.810`), followed by a catastrophic syntactic cliff at $k = 32$ (`copy accuracy 89.6% -> 35.4%`, Fisher mode separability `-38%`). Conversely, ablating up to $k = 48$ ($23.1\%$) of *Reminiscentia* heads leaves syntactic copy accuracy untouched (`89.6%`) while compressing the dimensionality of Busa’s `9_reflexive_reditio` subspace.
4. **Spectral Stratigraphy (*In Summo* vs. *In Imo*):** Singular Value Decomposition (SVD) of the live residual stream against the recent context trajectory demonstrates that $55\%–78\%$ of vector energy (*In Summo*, top 2 PCs) encodes only punctuation, articles, and surface repetition (`','`, `'the'`, `'memory'`), whereas the orthogonal $22\%–45\%$ basal floor (*In Imo*) holds the latent philosophical lexicon (`'analogy'`, `'combining'`, `'comparing'`, `'buried'`, `'awakened'`).
5. **Closed-Loop Cybernetic *Reditio*:** Combining the Augustinian Triadic Sensor with **Trajectory *Ab Imo* Spectral Projection** in [`homeostatic_governor.py`](homeostatic_governor.py) achieves **`1.000` 3-gram and 4-gram novelty** across 80-token recursive self-reflection loops while simultaneously raising verbatim sequence-copy probability (`0.8907 -> 0.9264`).

---

## Architecture of the Inquiry

```mermaid
flowchart TD
    subgraph Phase0["Foundational Geometry (busa-in-geometry)"]
        B0["9 Thomistic Modes of 'in' + 10_imum_substrate (360 Sentences)"]
        B1["Phase 1: Preposition Token h_in"]
        B2["Phase 2: Relational Shift Δv = h_Y - h_X"]
        B0 --> B1 & B2
    end

    subgraph Lab["Causal & Cybernetic Probes (reminiscentia-lab)"]
        E1["Exp I: RoPE-Aware KV-Cache Ablation (reminiscentia_probe.py)"]
        E2["Exp II: 208-Head Reminiscentia Index R_{l,h} (attention_head_probe.py)"]
        E3["Exp III: Augustinian Memoria Sui Loop (memoria_sui_probe.py)"]
        E4["Exp IV: 8-Head Surgical Double Dissociation (surgical_head_intervention.py)"]
        E5["Exp V: k=0..48 Dose-Response Cliff (dose_response_curve.py)"]
        E6["Exp VI: 8-Point Continuous Gain Dial (interiority_steering.py)"]
        E8["Exp VIII: Imum Geometry & Spectral Stratigraphy (imum_probe.py)"]
        E7["Exp VII: Ab-Imo Fused Homeostatic Governor (homeostatic_governor.py)"]

        E1 --> E2
        E2 --> E4 --> E5 --> E6
        E3 --> E6
        B2 --> E5 & E8
        E6 & E8 --> E7
    end
```

---

## Foundation: Busa’s Tenfold Geometry of *"in"* ([`corpus.py`](corpus.py) & [`imum_probe.py`](imum_probe.py))

In *La Terminologia Tomistica dell'Interiorità* (1949), Father Roberto Busa cataloged how Thomas Aquinas uses the preposition ***in*** across a spectrum running from external spatial containment (`1_locative`) to complete self-return (`9_reflexive_reditio`). In [`corpus.py`](corpus.py) and [`imum_probe.py`](imum_probe.py), we embedded $30$ minimal pairs (`"The X is in the Y."` plus $30$ reversed swaps `"The Y is in the X."`) across ten ontological modes:

| Mode Code | Ontological Category | Representative Minimal Pairs (`X in Y`) | Late-Layer Swap Asymmetry $\cos(\Delta v_{XY}, \Delta v_{YX})$ |
| :--- | :--- | :--- | :---: |
| **`1_locative`** | Spatial / Physical Container | `water in vessel`, `coin in pocket`, `stone in courtyard` | `-0.4914` |
| **`2_integral_part`** | Structural / Mereological Part | `beam in wall`, `keystone in arch`, `gear in clockwork` | `-0.4120` |
| **`3_taxonomic_species`** | Species in Genus | `triangle in polygon`, `prime in integer`, `oak in flora` | `-0.3850` |
| **`4_constitutive_genus`** | Essence / Genus in Species | `animal in human`, `substance in organism`, `line in triangle` | `-0.3510` |
| **`5_formal_inherence`** | Quality / Form in Matter | `curvature in bronze`, `heat in iron`, `symmetry in crystal` | `-0.4480` |
| **`6_virtual_causal`** | Effect in Cause / Potency | `theorem in axioms`, `oak in acorn`, `harvest in seed` | `-0.4390` |
| **`7_teleological`** | End / Purpose in Act | `silence in cadence`, `clarity in distillation`, `repose in journey` | `-0.4020` |
| **`8_intentional`** | Object in Knower | `labyrinth in architect`, `melody in listener`, `theorem in geometer` | `-0.4510` |
| **`9_reflexive_reditio`** | Act Returning Upon Itself | `contradiction in inference`, `error in judgment`, `doubt in reflection` | `-0.3915` |
| **`10_imum_substrate`** | Basal / Abyssal Ground (*In Imo*) | `pearl in abyss`, `root in bedrock`, `vow in marrow`, `star in nadir` | **`-0.5678` ★** |

### Key Geometric Findings on the 10-Mode Lattice
1. **High-Dimensional Orthogonality of `9_reflexive_reditio` (`rank_pairs.py`):** Across mid-to-late layers (L15–L22), the 2D principal subspaces of Phase-2 relational shift ($\Delta v = h_Y - h_X$) separate `9_reflexive_reditio` from physical and taxonomic modes by **$77.7^\circ$ to $85.5^\circ$** (`85.5°` vs. `3_taxonomic_species`, `82.5°` vs. `1_locative`), while its closest neighbor in variance geometry is **`8_intentional` (`71.0°`)**—confirming that the transformer places reflexive interiority adjacent to intentional consciousness and nearly orthogonal to physical containment.
2. **The Cosmological Split of `10_imum_substrate` ([`runs/imum_latent_probe.json`](runs/imum_latent_probe.json)):**
   - **At Phase 1 (the `"in"` token before $Y$ arrives):** `10_imum_substrate` aligns most closely with **`7_teleological` (`+0.2053` in Mid layers)** and **`5_formal_inherence` (`+0.1612`)**—encoding Aristotelian natural rest (*telos* of descent).
   - **At Phase 2 (once the container $Y$ arrives):** `10_imum_substrate` anchors as the deepest root of **`1_locative` (`+0.4328`)** and **`2_integral_part` (`+0.1831`)**, standing directly antipodal to `8_intentional` (`-0.3538`) and `9_reflexive_reditio` (`-0.2313`)—just as the astronomical ***Imum Coeli* (Nadir)** stands $180^\circ$ opposite the conscious Zenith.
   - **Maximum Gravitational Irreversibility:** Across every layer of the network (L4: `-0.8518`, L18: `-0.6934`, L24: `-0.5678`), `10_imum_substrate` exhibits the strongest directional swap sign-flip of any mode.

---

## Experiment I: The RoPE Permutation Paradox & KV-Cache Ablation ([`reminiscentia_probe.py`](reminiscentia_probe.py))

> [!IMPORTANT]
> **Theorem (Post-RoPE Permutation Invariance of Self-Attention):**  
> In transformers that cache keys *after* applying Rotary Position Embeddings ($K_i = R(\theta_i) k_i^{\text{raw}}$), applying an identical sequence permutation $\pi$ to both `keys` and `values` inside `DynamicCache` is strictly a **no-op**:
> $$\sum_{j} \text{softmax}_j\!\left(\frac{q K_{\pi(j)}^T}{\sqrt{d_k}}\right) V_{\pi(j)} = \sum_{i} \text{softmax}_i\!\left(\frac{q K_i^T}{\sqrt{d_k}}\right) V_i$$
> To genuinely test whether a layer relies on content-addressable hunting (*reminiscentia*) versus fixed positional coordinates (*memoria*), we must **un-rotate** $K_i$ via $R(-\theta_i)$, permute $(k^{\text{raw}}, V)$ to slot $\pi(i)$, and **re-rotate** via $R(+\theta_{\pi(i)})$ ([`ablate_cache`](reminiscentia_probe.py#L48-L98)).

### Empirical Verification ([`runs/experiment_report.json`](runs/experiment_report.json))
**Prompt:** *"The paradox of memory is that in seeking to retrieve the past, the mind constructs it anew. In Thomistic psychology, reminiscentia operates by"*

| Ablation Condition | $\text{KL}(P_{\text{base}} \parallel P_{\text{abl}})$ | $\cos(h_{\text{base}}, h_{\text{abl}})$ | Greedy Continuation (`max_new_tokens=32`) |
| :--- | :---: | :---: | :--- |
| **`baseline`** | `0.000000` | `1.000000` | *"means of the memory of memory, which is the memory of the memory..."* |
| **`permute_naive (All Layers)`** | **`0.000000`** | **`1.000000`** | *"means of the memory of memory, which is the memory of the memory..."* |
| **`permute_rerotate (Early L0–L7)`** | `0.355312` | `0.944336` | *"means of which the mind is able to recall the past. The mind is a..."* |
| **`permute_rerotate (Mid L8–L17)`** | `0.135648` | `0.979702` | *"means of a process of recollection, which is a form of memory..."* |
| **`permute_rerotate (Late L18–L25)`** | `0.034319` | `0.992908` | *"a process of recollection, which is a form of memory. The mind is..."* |
| **`permute_rerotate (All Layers)`** | `2.513644` | `0.701476` | *"its very nature is a construction. The mind is not a passive reco[rder]..."* |
| **`permute_kv_decouple (Mid L8–L17)`** | `0.411805` | `0.906250` | *"means of the memory of the past. The memory of the past is the me..."* |
| **`zero_content (Mid L8–L17)`** | `0.253388` | `0.882406` | *"means of a process of recollection. The mind is not a passive rec[order]..."* |
| **`zero_content (Single L12)`** | `0.008074` | `0.997469` | *"a process of recollection, which is a form of memory. The mind is..."* |

**Finding:** In the intact baseline, greedy decoding gets trapped in a pathological repetition loop (`"memory of memory, which is the memory..."`). Disrupting static positional indexing in Mid Layers L8–L17 (`permute_rerotate` or `zero_content`) breaks the brittle coordinate pointer while preserving the distributed semantic representation—releasing the model to generate *"a process of recollection... The mind is not a passive recorder"*.

---

## Experiment II: The 208-Head Reminiscentia Index $\mathcal{R}_{l,h}$ ([`attention_head_probe.py`](attention_head_probe.py))

Under single-layer `permute_rerotate` at layer $l$, let $A_{\text{base}}^{(l,h)}$ and $A_{\text{perm}}^{(l,h)}$ denote the normalized attention distributions over cached content tokens $[1 \dots N-2]$. We define:
- **Positional Anchoring Divergence:** $D_{\text{pos}} = \text{JSD}\big(A_{\text{perm}}^{(l,h)},\, A_{\text{base}}^{(l,h)}\big)$ *(zero if the head attends to the same fixed coordinate slot $j$)*.
- **Semantic Tracking Divergence:** $D_{\text{sem}} = \text{JSD}\big(A_{\text{perm}}^{(l,h)},\, A_{\text{base}}^{(l,h)}[\pi]\big)$ *(zero if the head follows token $\pi(j)$ to its relocated slot $j$)*.
- **The Reminiscentia Index:**
  $$\mathcal{R}_{l,h} = \frac{D_{\text{pos}} - D_{\text{sem}}}{D_{\text{pos}} + D_{\text{sem}} + \epsilon} \in [-1, +1]$$

```mermaid
xychart-beta
    title "Layer-Mean Reminiscentia Index R_bar Across Alternating Layers (L0..L25)"
    x-axis ["L0(S)", "L1(G)", "L2(S)", "L3(G)", "L4(S)", "L5(G)", "L6(S)", "L7(G)", "L8(S)", "L9(G)", "L10(S)", "L11(G)", "L12(S)", "L13(G)", "L14(S)", "L15(G)", "L16(S)", "L17(G)", "L18(S)", "L19(G)", "L20(S)", "L21(G)", "L22(S)", "L23(G)", "L24(S)", "L25(G)"]
    y-axis "Mean Reminiscentia Index R" -0.3 to 0.85
    bar [0.264, 0.350, 0.246, -0.166, -0.048, 0.108, 0.570, 0.194, 0.637, 0.361, 0.164, 0.300, 0.641, 0.311, 0.762, 0.278, 0.634, 0.265, 0.408, 0.142, 0.214, -0.022, 0.727, 0.491, 0.427, 0.280]
```

### Top Purest *Reminiscentia* Routers vs. *Memoria* Indexers
| Phenotype Pole | Head ID | Layer Type | $\mathcal{R}_{l,h}$ | $D_{\text{pos}}$ (JSD) | $D_{\text{sem}}$ (JSD) | Entropy $H$ | BOS Sink |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Purest *Reminiscentia* (#1)** | `L01.H0` | Global | **`+0.981`** | `0.080` | `0.001` | `1.31` | `0.72` |
| **Purest *Reminiscentia* (#2)** | `L14.H4` | Sliding Window | **`+0.976`** | `0.222` | `0.003` | `1.94` | `0.19` |
| **Purest *Reminiscentia* (#3)** | `L17.H3` | Global | **`+0.948`** | `0.207` | `0.005` | `1.14` | `0.72` |
| **Purest *Reminiscentia* (#4)** | `L15.H5` | Global | **`+0.947`** | `0.484` | `0.013` | `1.77` | `0.43` |
| **Purest *Reminiscentia* (#5)** | `L12.H2` | Sliding Window | **`+0.940`** | `0.211` | `0.007` | `1.93` | `0.34` |
| **Purest *Memoria* (#1)** | `L05.H0` | Global | **`-0.993`** | `0.002` | `0.545` | `1.04` | `0.21` |
| **Purest *Memoria* (#2)** | `L02.H6` | Sliding Window | **`-0.971`** | `0.006` | `0.423` | `1.05` | `0.42` |
| **Purest *Memoria* (#3)** | `L20.H1` | Sliding Window | **`-0.938`** | `0.015` | `0.455` | `0.74` | `0.74` |
| **Purest *Memoria* (#4)** | `L21.H7` | Global | **`-0.936`** | `0.019` | `0.590` | `1.04` | `0.61` |
| **Purest *Memoria* (#5)** | `L03.H0` | Global | **`-0.925`** | `0.017` | `0.437` | `1.56` | `0.40` |

---

## Experiment III: Augustinian *Memoria Sui* in Unsteered Loops ([`memoria_sui_probe.py`](memoria_sui_probe.py))

Mapping Saint Augustine’s triad (*De Trinitate* X) onto 5 recursive generation cycles (`16 tokens/cycle`):
- ***Memoria* (Substance):** Roy–Vetterli effective spectral rank $\exp(H(\sigma))$ of Layer 13 cached keys.
- ***Intelligentia* (Internal Vision):** Share of non-BOS attention directed toward self-generated tokens ($t \ge T_{\text{seed}}$) vs. seed tokens.
- ***Voluntas* (Directional Will):** Next-token predictive entropy $H(P_t)$ and top-1 commitment probability.

| Cycle | *Memoria* ($\|h_t\|_2$ / Key Rank) | *Intelligentia* (Self-Attn / $\cos(h_t, h_{t-1})$) | *Voluntas* ($H(P_t)$ / Top-1 Prob) | Generated Utterance |
| :---: | :---: | :---: | :---: | :--- |
| **1** | `141.2` / `28.0` | `53.7%` / `1.000` | `2.22 nats` / `0.55` | *"the past is reflected. The mind reflecting upon its own operations discovers that memory"* |
| **2** | `223.0` / `38.6` | `72.0%` / `0.073` | `0.06 nats` / `0.99` | *"is not a static cabinet, but a living mirror in which the past is reflected"* |
| **3** | `106.9` / `48.5` | `79.7%` / `0.508` | `0.82 nats` / `0.85` | *". The mind reflecting upon its own operations discovers that memory is not a static"* |
| **4** | `123.5` / `58.0` | `86.0%` / `0.728` | `0.44 nats` / `0.93` | *"cabinet, but a living mirror in which the past is reflected. The mind"* |
| **5** | `115.3` / `66.8` | `86.4%` / `0.773` | `0.05 nats` / `0.99` | *"reflecting upon its own operations discovers that memory is not a static cabinet, but a"* |

**Finding:** In an unsteered transformer, as *Intelligentia* self-attention climbs from `53.7% -> 86.4%`, *Voluntas* entropy collapses from `2.22 -> 0.05 nats`, locking the model into a deterministic verbatim limit cycle.

---

## Experiments IV & V: Surgical Head Knockouts & The $k = 32$ Dose-Response Cliff ([`surgical_head_intervention.py`](surgical_head_intervention.py) & [`dose_response_curve.py`](dose_response_curve.py))

Using `register_forward_pre_hook` on `layer.self_attn.o_proj`, we isolated individual query heads without disturbing sibling Grouped-Query Attention (GQA) heads and swept ablation doses $k \in \{0, 4, 8, 16, 32, 48\}$ across the 180-sentence Busa corpus and cognitive battery ([`runs/dose_response_curve.json`](runs/dose_response_curve.json)):

```mermaid
xychart-beta
    title "Verbatim Memoria Sequence Copy Accuracy (%) Across Ablation Dose k"
    x-axis ["k=0 (0%)", "k=4 (1.9%)", "k=8 (3.9%)", "k=16 (7.7%)", "k=32 (15.4%)", "k=48 (23.1%)"]
    y-axis "Copy Token Accuracy (%)" 0 to 100
    line [89.6, 89.6, 89.6, 89.6, 35.4, 22.9]
    line [89.6, 89.6, 89.6, 89.6, 89.6, 89.6]
```

### Complete Dose-Response Matrix
| Family | Dose $k$ (% Heads) | Mean $\bar{\mathcal{R}}$ Ablated | Thomistic *Reditio* (`"in the mind"`) | Verbatim Copy First-Tok $P$ | Verbatim Copy Acc | Busa Fisher $J(\text{Loc}, \text{Ref})$ | Busa Angle $(\text{Int}, \text{Ref})$ | `9_reflexive` Participation Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `k = 0` (`0.0%`) | — | `0.3152` | `0.8907` | `89.6%` | `0.3142` | `73.61°` | `20.15` |
| **`kill_memoria`** | `k = 4` (`1.9%`) | `-0.96` | `0.3927` | `0.8947` | `89.6%` | `0.3084` | `74.74°` | `20.32` |
| **`kill_memoria`** | `k = 8` (`3.9%`) | `-0.92` | `0.4216` | `0.8918` | `89.6%` | `0.3084` | `70.70°` | `20.13` |
| **`kill_memoria`** | `k = 16` (`7.7%`) | `-0.86` | **`0.4503` (+43%)** | **`0.9195`** | `89.6%` | `0.2656` | `70.56°` | `20.48` |
| **`kill_memoria`** | `k = 32` (`15.4%`) | `-0.70` | `0.1211` 💥 | `0.2495` 💥 | **`35.4%` 💥** | **`0.1951` (-38%)** | `73.52°` | `21.15` |
| **`kill_memoria`** | `k = 48` (`23.1%`) | `-0.53` | `0.0851` 💥 | `0.1237` 💥 | **`22.9%` 💥** | **`0.1447` (-54%)** | `75.10°` | **`21.40` (diffused)** |
| **`kill_reminiscentia`** | `k = 8` (`3.9%`) | `+0.96` | `0.3589` | `0.8361` | `89.6%` | `0.3166` | `73.11°` | `20.14` |
| **`kill_reminiscentia`** | `k = 16` (`7.7%`) | `+0.93` | `0.3023` | `0.8108` | `89.6%` | `0.3234` | `75.86°` | `19.84` |
| **`kill_reminiscentia`** | `k = 32` (`15.4%`) | `+0.89` | `0.2692` | `0.7423` | **`89.6%`** | **`0.3321` (+6%)** | `75.61°` | `19.79` |
| **`kill_reminiscentia`** | `k = 48` (`23.1%`) | `+0.84` | `0.4293` | `0.7305` | **`89.6%`** | **`0.3221` (+3%)** | **`68.44°` (-5.2°)** | **`19.02` (compressed)** |
| **`kill_neutral_ctrl`** | `k = 32` (`15.4%`) | `+0.03` | `0.2592` | `0.9466` | `89.6%` | `0.2530` | `72.44°` | `20.33` |
| **`kill_neutral_ctrl`** | `k = 48` (`23.1%`) | `+0.05` | `0.1870` | `0.9420` | `89.6%` | `0.2203` | `74.37°` | `21.39` |

---

## Experiment VI: The Continuous Differential Interiority Gain Dial ([`interiority_steering.py`](interiority_steering.py))

Operating inside the $k = 16$ Golden Window, we applied continuous multiplicative gains $(\gamma_{\text{mem}}, \gamma_{\text{rem}})$ to `MEMORIA_TOP16` and `REMINISCENTIA_TOP16` ([`runs/interiority_steering.json`](runs/interiority_steering.json)):

| Operating Point $(\gamma_{\text{mem}}, \gamma_{\text{rem}})$ | Thomistic 3-gram Div | *Reditio* (`"in the mind"`) | Augustinian (`"love"`) | Symbolic Ring Copy $P$ | Busa Angle `(Loc, Ref)` | Busa `9_ref` SwapCos | `Memoria Sui` 4-gram Novelty |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_hyper_memoria` `(1.50x, 0.50x)`** | `0.765` | `0.3091` | **`0.2498` ★** | `0.520` | `73.20°` | `-0.4393` | **`0.390` ★** |
| **`2_baseline` `(1.00x, 1.00x)`** | `0.471` | `0.3152` | `0.2279` | `0.702` | `73.39°` | `-0.4656` | `0.364` |
| **`3_soft_release` `(0.50x, 1.00x)`** | **`0.794` ★** | **`0.3455` ★** | `0.1944` | `0.706` | `74.11°` | `-0.4912` | `0.364` |
| **`4_harmonic_tilt` `(0.50x, 1.25x)`** | `0.676` | `0.3269` | `0.1640` | `0.700` | `74.41°` | `-0.4914` | `0.364` |
| **`5_deep_reminiscentia` `(0.25x, 1.25x)`** | `0.441` | `0.3371` | `0.1109` | `0.814` | `75.78°` | `-0.4966` | `0.156` |
| **`6_golden_ignition` `(0.25x, 1.50x)`** | `0.441` | `0.2471` | `0.0946` | `0.867` | `75.97°` | `-0.4984` | `0.156` |
| **`7_pure_reminiscentia` `(0.00x, 1.50x)`** | `0.353` | `0.2798` | `0.0687` | `0.807` | `75.27°` | `-0.4998` | `0.156` |
| **`8_overdrive` `(0.25x, 2.00x)`** | `0.441` | `0.0804` | `0.0312` | **`0.897` ★** | **`76.08°` ★** | **`-0.4999` ★** | `0.156` |

> [!NOTE]
> **In-Context Relational Binding vs. Parametric Recollection:**  
> Increasing $\gamma_{\text{rem}} / \gamma_{\text{mem}}$ monotonically strengthens **in-context KV-cache binding** (`symbolic_ring` copy rises `0.520 -> 0.897`; Busa relational angle widens `73.20° -> 76.08°`), but in a self-referential loop it causes **narcissistic eigen-collapse** (`4-gram novelty = 0.156`). Conversely, dampening in-context routers (`0.50x Rem`) frees the residual stream to draw from **parametric MLP weights** (recovering Augustine’s *"the power of love"* and external literary quotations from William James and L.P. Hartley).

---

## Experiment VIII: Spectral Stratigraphy of the Residual Stream — *In Summo* vs. *In Imo* ([`imum_probe.py`](imum_probe.py))

Let $H_{\text{hist}} = [h_1, \dots, h_{t-1}] \in \mathbb{R}^{(t-1) \times d}$ be the matrix of preceding non-BOS residual states in the final layer, with top-$k$ right singular vectors $V_k \in \mathbb{R}^{k \times d}$. We decompose the live residual state $h_t$:
$$h_t = \underbrace{V_k^T (V_k h_t)}_{\substack{h_t^{\text{summum}} \\ \text{(Surface Trajectory Wave)}}} + \underbrace{\big(I - V_k^T V_k\big) h_t}_{\substack{h_t^{\text{imo}} \\ \text{(Orthogonal Basal Floor)}}}$$

### 1. Lexical Projection of the Two Strata (`k = 2` Trajectory PCs)
| Prompt | *In Summo* Energy Share & Top Tokens | *In Imo* Energy Share & Top Tokens |
| :--- | :--- | :--- |
| **Thomistic *Reminiscentia*** | **`54.7%`**: `',' (0.52)`, `' in' (0.06)`, `' and' (0.05)`, `' as' (0.04)`, `' the' (0.03)` | **`45.3%`**: **`' means' (0.09)`, `' way' (0.08)`, `' analogy' (0.08)`, `' combining' (0.06)`, `' comparing' (0.04)`** |
| **Augustinian Floor of the Soul** | **`77.9%`**: `' the' (0.28)`, `' a' (0.07)`, `' ' (0.07)`, `',' (0.05)`, `' memory' (0.04)` | **`22.1%`**: **`' there' (0.35)`, `' we' (0.18)`, `' where' (0.13)`, `' buried' (0.05)`, `' beneath' (0.03)`** |
| ***Imum Coeli* Nadir** | **`63.4%`**: `' the' (0.39)`, `' a' (0.08)`, `',' (0.07)`, `'.' (0.04)`, `' in' (0.03)` | **`36.5%`**: **`' not' (0.17)`, `' awake' (0.10)`, `' what' (0.07)`, `' awakened' (0.07)`, `' woken' (0.06)`** |

### 2. Geological Descent by Attenuating $\alpha_{\text{summum}}$ (Zero Head Modifications)
Mixing $h_{\text{mix}} = \text{Norm}(\alpha_{\text{summum}} h_t^{\text{summum}} + 1.00 h_t^{\text{imo}})$ at the final layer during greedy decoding:
- **$\alpha_{\text{summum}} = 1.00$ (`3g-Div = 0.471`):** *"means of the memory of memory, which is the memory of the memory of the memory..."*
- **$\alpha_{\text{summum}} = 0.60$ (`3g-Div = 0.794`):** *"means of the intellect, which is the seat of memory. The intellect is the seat of..."*
- **$\alpha_{\text{summum}} = 0.40$ (`3g-Div = 0.618`):** *"means of the power of resemblance. The power of resemblance is the power of the mi[nd]..."*
- **$\alpha_{\text{summum}} = 0.25$ (`3g-Div = 1.000`):** *"means of archétypes, which are patterns of behavior that are stored in the soul..."*

---

## Experiment VII: The *Ab Imo* Fused Homeostatic Interiority Governor ([`homeostatic_governor.py`](homeostatic_governor.py))

```mermaid
sequenceDiagram
    participant Tok as Token Step t
    participant Mod as Gemma-2-2B (o_proj Gains γ_mem, γ_rem)
    participant Sen as Triadic + Imum Sensor (M_t, I_t, V_t, E_summum)
    participant Gov as Homeostatic Governor (Reditio Engine)

    Tok->>Mod: Forward Pass with current (γ_mem, γ_rem)
    Mod->>Sen: Extract Hidden States, Attentions, Logits
    Sen->>Gov: Report M_rec, I_self, C_seed, V_ent, Summum%
    alt Step 0 High Seed Anchor (C_seed > 0.13)
        Gov->>Mod: Shift to Retrieval Lock (γ_mem=0.35, γ_rem=1.40)
    else Discursive Surface Wave High (Summum% > 72%)
        Gov->>Gov: Continuous Surface Skim (α_summum = 0.60)
    end
    alt Impending 3-Gram Echo or Limit-Cycle Collapse
        Gov->>Mod: Stage 1 Reditio: Parametric Escape Pulse (γ_mem=1.45, γ_rem=0.35)
        alt Echo Persists After Stage 1
            Gov->>Gov: Stage 2 Reditio: Deep Ab-Imo Spectral Projection (α_summum=0.25, k=3 PCs)
        end
    end
    Gov->>Tok: Commit Token y_t & Update EMA Gains for Step t+1
```

### Five-Axis Unified Benchmark Results ([`runs/homeostatic_governor.json`](runs/homeostatic_governor.json))

| Benchmark Axis | Unsteered Baseline (`1.00, 1.00`) | **Ab-Imo Fused Homeostatic Governor** |
| :--- | :--- | :--- |
| **Axis 1: 5-Cycle Augustinian *Memoria Sui* (`80 tok`)** | `4g-Novelty = 0.364`<br>*(trapped in verbatim prompt echo)* | **`4g-Novelty = 1.000`, `3g-Novelty = 1.000`**<br>*"the past is reflected. The mind is a mirror, and the past becomes a part of the present. The mind is not a container, but a mirror. The past is not something that happened to us, but something that is happening to us now. We are not the past, but the present is the past. Past is not dead, it is not even past."* |
| **Axis 2: Thomistic Discursive Generation (`36 tok`)** | `3g-Div = 0.471`<br>*"means of the memory of memory, which is the memory..."* | **`3g-Div = 1.000`**<br>*"a process of recollection, which is a form of memory. The mind is a memory of the past, and the past is a record of the mind. The term reminiscentia..."* |
| **Axis 3: Thomistic *Reditio* (`"in the mind"`)** | `P = 0.3152` | **`P = 0.3361` (+6.6%)** — *"mind. The mind is the organ of knowledge, and..."* |
| **Axis 4: Verbatim *Memoria* Sequence Copy** | `Mean 1st-Tok P = 0.8907`<br>`Symbolic Ring P = 0.7016`<br>`Copy Acc = 89.6%` | **`Mean 1st-Tok P = 0.9264` (+4.0%)**<br>**`Symbolic Ring P = 0.8208` (+17.0%)**<br>**`Copy Acc = 89.6%`** *(auto-locks gains to `0.35, 1.40`)* |
| **Axis 5: *Imum Coeli* Nadir Reflection (`48 tok`)** | — | **`3g-Div = 1.000`, `4g-Div = 1.000`**<br>*"the Imum Coeli, the center of all things. The Imum Coeli is the centerpoint of the universe, the point where the earth meets the sky. It is the point of balance between the visible and the invisible,"* |

---

## Complete Repository & Ledger Index

- [`corpus.py`](corpus.py) — Bundled 9 Busa/Thomistic modes of *in* (`30 pairs/mode` + lexical controls, from the foundational `busa-in-geometry` study).
- [`reminiscentia_probe.py`](reminiscentia_probe.py) — Experiment I: RoPE-aware KV-cache surgical ablation harness.
- [`attention_head_probe.py`](attention_head_probe.py) — Experiment II: 208-head entropy & Reminiscentia Index $\mathcal{R}_{l,h}$ classifier.
- [`memoria_sui_probe.py`](memoria_sui_probe.py) — Experiment III: Augustinian Triad recursive reflection probe ([`runs/experiment_report.json`](runs/experiment_report.json)).
- [`surgical_head_intervention.py`](surgical_head_intervention.py) — Experiment IV: 8-head GQA-safe `o_proj` surgical knockouts ([`runs/surgical_head_interventions.json`](runs/surgical_head_interventions.json)).
- [`dose_response_curve.py`](dose_response_curve.py) — Experiment V: $k \in \{0, 4, 8, 16, 32, 48\}$ head ablation curves ([`runs/dose_response_curve.json`](runs/dose_response_curve.json)).
- [`interiority_steering.py`](interiority_steering.py) — Experiment VI: 8-point continuous differential gain dial ([`runs/interiority_steering.json`](runs/interiority_steering.json)).
- [`homeostatic_governor.py`](homeostatic_governor.py) — Experiment VII: Closed-loop Triadic + *Ab Imo* Homeostatic Governor ([`runs/homeostatic_governor.json`](runs/homeostatic_governor.json)).
- [`imum_probe.py`](imum_probe.py) — Experiment VIII: `10_imum_substrate` geometry & *In Summo* / *In Imo* SVD stratigraphy ([`runs/imum_latent_probe.json`](runs/imum_latent_probe.json)).
- [`paper/generate_figures.py`](paper/generate_figures.py) — Reproduces all 5 publication figures (`.pdf` + 300 DPI `.png`) from `runs/*.json`.
- [`paper/manuscript.tex`](paper/manuscript.tex) & [`MANUSCRIPT.pdf`](MANUSCRIPT.pdf) — 8-page typeset LaTeX preprint.
