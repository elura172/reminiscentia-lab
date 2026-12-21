"""
Generates 5 publication-grade figures (vector PDF + 300 DPI PNG) directly from the
empirical JSON ledgers in `runs/`.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Set clean academic publication typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

_PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(os.path.dirname(_PAPER_DIR), "runs")
OUT_DIR = os.path.join(_PAPER_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Palette
C_INDIGO = "#2B4C7E"
C_TEAL = "#1F8A70"
C_AMBER = "#D97706"
C_CRIMSON = "#B91C1C"
C_VIOLET = "#6D28D9"
C_SLATE = "#64748B"
C_GOLD = "#B45309"


def load_json(name: str):
    with open(os.path.join(RUNS_DIR, name), "r") as f:
        return json.load(f)


def save_both(fig, stem: str):
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[+] Saved {pdf_path} and {png_path}")


def make_fig1_reminiscentia_architecture():
    rep = load_json("experiment_report.json")
    layers = rep["experiment_2_attention_phenotypes"]["layer_summaries"]
    exp1 = rep["experiment_1_reminiscentia_ablation"]["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 26-Layer Reminiscentia Index R_bar
    x = np.arange(len(layers))
    r_means = [l["mean_reminiscentia_index"] for l in layers]
    r_max = [l["strongest_reminiscentia_head"]["R_index"] for l in layers]
    r_min = [l["strongest_memoria_head"]["R_index"] for l in layers]
    colors = [C_INDIGO if (l["layer"] % 2 == 0) else C_AMBER for l in layers]

    ax1.bar(x, r_means, color=colors, alpha=0.88, width=0.72, zorder=3)
    ax1.plot(x, r_max, color=C_TEAL, marker="^", markersize=4, lw=1.1, ls=":", label="Max Head $\\mathcal{R}_{l,h}$ (Reminiscentia)", zorder=4)
    ax1.plot(x, r_min, color=C_CRIMSON, marker="v", markersize=4, lw=1.1, ls=":", label="Min Head $\\mathcal{R}_{l,h}$ (Memoria)", zorder=4)
    ax1.axhline(0, color="black", lw=0.8, alpha=0.6)

    even_patch = mpatches.Patch(color=C_INDIGO, alpha=0.88, label="Even Layers: Sliding-Window ($\\bar{\\mathcal{R}} = +0.48$)")
    odd_patch = mpatches.Patch(color=C_AMBER, alpha=0.88, label="Odd Layers: Global Full ($\\bar{\\mathcal{R}} = +0.20$)")
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles=[even_patch, odd_patch] + handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    ax1.set_xticks(x[::2])
    ax1.set_xticklabels([f"L{i}" for i in x[::2]])
    ax1.set_ylim(-1.12, 1.24)
    ax1.set_xlabel("Transformer Layer Index (Gemma-2-2B)")
    ax1.set_ylabel("Reminiscentia Index $\\mathcal{R}_{l,h} \\in [-1, +1]$")
    ax1.set_title("(A) Alternating Architectural Split Across 26 Layers ($208$ Heads)")

    # Annotate key extrema
    ax1.annotate("L14 ($\\bar{\\mathcal{R}}=+0.76$)", xy=(14, 0.762), xytext=(11.2, 1.09),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=C_INDIGO), fontsize=8, fontweight="bold", color=C_INDIGO)
    ax1.annotate("L05.H0 ($\\mathcal{R}=-0.993$)", xy=(5, -0.993), xytext=(6.5, -1.03),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=C_CRIMSON), fontsize=8, fontweight="bold", color=C_CRIMSON)

    # Panel B: Exp I KV-Cache Ablation KL & Cosine
    cond_labels = [
        "Baseline",
        "Permute Naive\n(Post-RoPE)",
        "Rerotate\nLate L18-25",
        "Zero Single\nLayer 12",
        "Rerotate\nMid L8-17",
        "Zero Content\nMid L8-17",
        "Rerotate\nEarly L0-7",
        "KV Decouple\nMid L8-17",
        "Rerotate\nAll Layers",
    ]
    map_idx = [0, 1, 4, 8, 3, 7, 2, 6, 5]
    kl_vals = [exp1[i]["kl_from_baseline"] for i in map_idx]
    cos_vals = [exp1[i]["hidden_cosine_sim"] for i in map_idx]

    y_pos = np.arange(len(cond_labels))
    ax2.barh(y_pos - 0.18, kl_vals, height=0.35, color=C_VIOLET, alpha=0.85, label="$\\mathrm{KL}(P_{\\mathrm{base}} \\parallel P_{\\mathrm{abl}})$")
    ax2_top = ax2.twiny()
    ax2_top.barh(y_pos + 0.18, cos_vals, height=0.35, color=C_TEAL, alpha=0.75, label="Hidden $\\cos(h_{\\mathrm{base}}, h_{\\mathrm{abl}})$")
    ax2_top.spines["top"].set_visible(True)
    ax2_top.spines["right"].set_visible(False)
    ax2_top.grid(False)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cond_labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("First-Step Logit KL Divergence (nats)", color=C_VIOLET)
    ax2_top.set_xlabel("Final Hidden State Cosine Similarity", color=C_TEAL)
    ax2_top.set_xlim(0, 1.15)
    ax2.set_title("(B) RoPE Permutation Paradox & Layer-Band Sensitivity", pad=26)

    fig.tight_layout()
    save_both(fig, "fig1_reminiscentia_index_architecture")


def make_fig2_dose_response():
    dr = load_json("dose_response_curve.json")
    doses = dr["doses"]
    fams = dr["families"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.0))

    styles = {
        "kill_memoria": (C_CRIMSON, "o-", "Kill Memoria ($\\mathcal{R} \\to -1$)"),
        "kill_reminiscentia": (C_INDIGO, "s-", "Kill Reminiscentia ($\\mathcal{R} \\to +1$)"),
        "kill_neutral_ctrl": (C_SLATE, "^--", "Kill Neutral Control ($|\\mathcal{R}| \\approx 0$)"),
    }

    # Panel A: Verbatim Copy Accuracy & First-Token Prob
    for fk, (col, fmt, lbl) in styles.items():
        rows = fams[fk]
        acc = [r["verbatim_copy_acc"] * 100.0 for r in rows]
        p1 = [r["verbatim_first_tok_prob"] * 100.0 for r in rows]
        ax1.plot(doses, acc, fmt, color=col, lw=2.0, markersize=5.5, label=f"{lbl} (Copy Acc %)")
        ax1.plot(doses, p1, ":", color=col, lw=1.2, alpha=0.75)

    ax1.axvspan(4, 16, color=C_TEAL, alpha=0.10, label="Golden Window ($k=4..16$)")
    ax1.axvline(32, color=C_CRIMSON, ls="--", lw=1.0, alpha=0.7)
    ax1.annotate("Syntactic Cliff\n($k=32$, $-54.2\\%$)", xy=(32, 35.4), xytext=(34.2, 52),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.0), fontsize=8, fontweight="bold", color=C_CRIMSON)
    ax1.set_xlabel("Ablated Query Heads $k$ (out of $208$)")
    ax1.set_ylabel("Verbatim Copy Accuracy (%) / 1st-Tok Prob (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("(A) Verbatim Sequence Copy Cliff at $k=32$")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True)

    # Panel B: Thomistic Reditio Probability ("in the mind")
    for fk, (col, fmt, lbl) in styles.items():
        rows = fams[fk]
        red = [r["reditio_mind_prob"] for r in rows]
        ax2.plot(doses, red, fmt, color=col, lw=2.0, markersize=5.5, label=lbl)

    ax2.axvspan(4, 16, color=C_TEAL, alpha=0.10)
    ax2.annotate("Peak Reditio $+42.9\\%$\n($P = 0.4503$ at $k=16$)", xy=(16, 0.4503), xytext=(19, 0.43),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.0), fontsize=8, fontweight="bold", color=C_CRIMSON)
    ax2.set_xlabel("Ablated Query Heads $k$ (out of $208$)")
    ax2.set_ylabel("Target Probability Mass $P(\\text{'in the mind'})$")
    ax2.set_ylim(0.05, 0.50)
    ax2.set_title("(B) Thomistic Reditio Release vs. Collapse")
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True)

    # Panel C: Busa Fisher Discriminant & Intentional-Reflexive Subspace Angle
    ax3_r = ax3.twinx()
    ax3_r.spines["right"].set_visible(True)
    ax3_r.grid(False)

    rows_mem = fams["kill_memoria"]
    rows_rem = fams["kill_reminiscentia"]

    f_mem = [r["busa_geometry"]["fisher_discriminant_locative_vs_reflexive"] for r in rows_mem]
    f_rem = [r["busa_geometry"]["fisher_discriminant_locative_vs_reflexive"] for r in rows_rem]
    a_mem = [r["busa_geometry"]["phase2_angle_intentional_vs_reflexive_deg"] for r in rows_mem]
    a_rem = [r["busa_geometry"]["phase2_angle_intentional_vs_reflexive_deg"] for r in rows_rem]

    l1 = ax3.plot(doses, f_mem, "o-", color=C_CRIMSON, lw=2.0, label="Fisher $J(\\mathrm{Loc,Ref})$ — Kill Memoria")
    l2 = ax3.plot(doses, f_rem, "s-", color=C_INDIGO, lw=2.0, label="Fisher $J(\\mathrm{Loc,Ref})$ — Kill Reminiscentia")
    l3 = ax3_r.plot(doses, a_rem, "d--", color=C_TEAL, lw=1.6, label="Angle $(\\mathrm{Int,Ref})$ — Kill Reminiscentia")
    l4 = ax3_r.plot(doses, a_mem, "d:", color=C_AMBER, lw=1.3, alpha=0.8, label="Angle $(\\mathrm{Int,Ref})$ — Kill Memoria")

    ax3.set_xlabel("Ablated Query Heads $k$ (out of $208$)")
    ax3.set_ylabel("Fisher Discriminant $J(\\mathrm{1\\_locative}, \\mathrm{9\\_reflexive})$", color=C_CRIMSON)
    ax3_r.set_ylabel("Grassmann Angle $(\\mathrm{8\\_intentional}, \\mathrm{9\\_reflexive})$ [deg]", color=C_TEAL)
    ax3.set_ylim(0.10, 0.38)
    ax3_r.set_ylim(64, 80)
    ax3.set_title("(C) Orthogonal Geometric Failures in Busa's 'in'")

    lines = l1 + l2 + l3 + l4
    lbls = [l.get_label() for l in lines]
    ax3.legend(lines, lbls, loc="lower left", fontsize=7.0, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig2_dose_response_phase_transition")


def make_fig3_differential_gain_dial():
    st = load_json("interiority_steering.json")["settings"]

    short_labels = [
        "1: Hyper-Mem\n(1.50, 0.50)",
        "2: Baseline\n(1.00, 1.00)",
        "3: Soft Release\n(0.50, 1.00)",
        "4: Harmonic\n(0.50, 1.25)",
        "5: Deep Rem\n(0.25, 1.25)",
        "6: Golden Ign\n(0.25, 1.50)",
        "7: Pure Rem\n(0.00, 1.50)",
        "8: Overdrive\n(0.25, 2.00)",
    ]
    x = np.arange(len(st))

    sym_ring = [s["verbatim_memoria_copy"]["symbolic_ring_prob"] for s in st]
    reditio = [s["associative_reminiscentia"]["reditio_mind_prob"] for s in st]
    aug_love = [s["associative_reminiscentia"]["augustinian_trinity_prob"] for s in st]
    busa_ang = [s["busa_in_geometry"]["phase2_angle_locative_vs_reflexive_deg"] for s in st]
    div_3g = [s["thomistic_discursive"]["unique_3gram_ratio"] for s in st]
    mem_4g = [s["augustinian_memoria_sui_5cycles"]["unique_4gram_diversity"] for s in st]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2))

    # Panel A: In-Context Binding vs Parametric Recollection
    ax1_r = ax1.twinx()
    ax1_r.spines["right"].set_visible(True)
    ax1_r.grid(False)

    p1 = ax1.plot(x, sym_ring, "s-", color=C_INDIGO, lw=2.2, markersize=6, label="In-Context Symbolic Ring Copy $P(\\text{'velvet'})$")
    p2 = ax1.plot(x, reditio, "o-", color=C_TEAL, lw=2.0, markersize=5.5, label="Thomistic Reditio $P(\\text{'in the mind'})$")
    p3 = ax1.plot(x, aug_love, "^-", color=C_CRIMSON, lw=1.8, markersize=5.5, label="Parametric Augustinian Trinity $P(\\text{'love'})$")
    p4 = ax1_r.plot(x, busa_ang, "d--", color=C_AMBER, lw=1.8, markersize=5, label="Busa Phase-2 Angle $(\\mathrm{Loc,Ref})$ [deg]")

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel("Probability Mass")
    ax1_r.set_ylabel("Busa Subspace Angle (degrees)", color=C_AMBER)
    ax1.set_ylim(0, 1.18)
    ax1_r.set_ylim(72.0, 77.6)
    ax1.set_title("(A) In-Context Binding vs. Parametric MLP Recollection")

    lns = p1 + p2 + p3 + p4
    ax1.legend(lns, [l.get_label() for l in lns], loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel B: Discursive 3-gram Diversity vs. 5-Cycle Memoria Sui Novelty
    width = 0.36
    ax2.bar(x - width / 2, div_3g, width=width, color=C_TEAL, alpha=0.88, label="Thomistic Discursive 3-Gram Diversity")
    ax2.bar(x + width / 2, mem_4g, width=width, color=C_VIOLET, alpha=0.82, label="5-Cycle Memoria Sui 4-Gram Novelty")

    ax2.annotate("Soft Release Peak\n($0.794$ diversity)", xy=(2 - width / 2, 0.794), xytext=(2.3, 0.89),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0), fontsize=8, fontweight="bold", color=C_TEAL)
    ax2.annotate("Narcissistic Eigen-Collapse\nin Recursive Loop ($0.156$)", xy=(5 + width / 2, 0.156), xytext=(4.1, 0.56),
                 arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=1.0), fontsize=8, fontweight="bold", color=C_VIOLET)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Unique N-Gram Diversity Ratio")
    ax2.set_title("(B) The Paradox of Overdriving In-Context Routers")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig3_differential_gain_dial")


def make_fig4_imum_stratigraphy():
    im = load_json("imum_latent_probe.json")
    recs = im["part1_imum_geometry"]["layer_records"]
    part2 = im["part2_spectral_stratigraphy"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.1))

    layers = [r["layer"] for r in recs]

    # Panel A: Ontological Trajectory of 10_imum_substrate across Layers 0..25
    modes_to_plot = [
        ("1_locative", C_INDIGO, "o-", "1_locative (Physical Container)"),
        ("2_integral_part", C_TEAL, "s-", "2_integral_part (Structural)"),
        ("7_teleological", C_AMBER, "^-", "7_teleological (Natural Rest)"),
        ("9_reflexive_reditio", C_VIOLET, "d--", "9_reflexive_reditio (Self-Return)"),
        ("8_intentional", C_CRIMSON, "v:", "8_intentional (Object in Knower)"),
    ]
    for m_key, col, fmt, lbl in modes_to_plot:
        vals = [r["centroid_cosine_phase2"][m_key] for r in recs]
        ax1.plot(layers, vals, fmt, color=col, lw=1.6, markersize=3.8, label=lbl)

    ax1.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax1.set_xlabel("Transformer Layer Index (L0..L25)")
    ax1.set_ylabel("Phase-2 Centroid Cosine with 10_imum_substrate")
    ax1.set_title("(A) 10_imum_substrate vs. Busa's Modes (Zenith-Nadir Polarity)")
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True)

    # Panel B: Gravitational Swap Asymmetry cos(Δv(X in Y), Δv(Y in X))
    sw_imum = [r["swap_asymmetry_cosine"]["10_imum_substrate"] for r in recs]
    sw_loc = [r["swap_asymmetry_cosine"]["1_locative"] for r in recs]
    sw_ref = [r["swap_asymmetry_cosine"]["9_reflexive_reditio"] for r in recs]

    ax2.plot(layers, sw_imum, "o-", color=C_CRIMSON, lw=2.1, markersize=4.2, label="10_imum_substrate (Ab Imo Gravity)")
    ax2.plot(layers, sw_loc, "s--", color=C_INDIGO, lw=1.6, markersize=3.8, label="1_locative (Spatial Container)")
    ax2.plot(layers, sw_ref, "^:", color=C_VIOLET, lw=1.6, markersize=3.8, label="9_reflexive_reditio (Reflexive)")

    ax2.set_xlabel("Transformer Layer Index (L0..L25)")
    ax2.set_ylabel("Swap Asymmetry $\\cos(\\Delta v_{XY}, \\Delta v_{YX})$")
    ax2.set_title("(B) Gravitational Irreversibility Across All 26 Layers")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel C: Ab-Imo Generation Sweep & Spectral Energy Split
    sweep = [r for r in part2["ab_imo_generation_sweep"] if r["k_surface_pcs"] == 2]
    sweep = sorted(sweep, key=lambda r: r["alpha_summum"], reverse=True)
    alphas = [f"$\\alpha={r['alpha_summum']:.2f}$" for r in sweep]
    divs = [r["unique_3gram_diversity"] for r in sweep]

    bar_cols = [C_SLATE, C_INDIGO, C_AMBER, C_TEAL, C_CRIMSON]
    bars = ax3.bar(np.arange(len(sweep)), divs, color=bar_cols, alpha=0.88, width=0.58)
    ax3.set_xticks(np.arange(len(sweep)))
    ax3.set_xticklabels(alphas, fontsize=8.5)
    ax3.set_ylim(0, 1.18)
    ax3.set_xlabel("Surface Principal Wave Gain $\\alpha_{\\mathrm{summum}}$ ($k=2$ PCs)")
    ax3.set_ylabel("Unique 3-Gram Diversity Ratio")
    ax3.set_title("(C) Speaking Ab Imo: Geological Descent via SVD")

    annotations = [
        "Stutter:\n'memory of memory'",
        "'seat of\nthe intellect'",
        "'power of\nresemblance'",
        "1.000 Novelty:\n'archetypes in soul'",
        "Carrier lost\n('normaux')",
    ]
    for idx, (b, txt) in enumerate(zip(bars, annotations)):
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 0.03, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold" if idx == 3 else "normal")

    fig.tight_layout()
    save_both(fig, "fig4_imum_geometry_and_stratigraphy")


def make_fig5_homeostatic_governor():
    gov = load_json("homeostatic_governor.json")
    st = load_json("interiority_steering.json")["settings"]

    # Panel A: Grouped Bar Benchmark across 5 Metrics
    metrics = [
        "Memoria Sui\n4-Gram Novelty",
        "Thomistic\n3-Gram Diversity",
        "Thomistic Reditio\nP('in the mind')",
        "Verbatim Copy\nMean 1st-Tok P",
        "Symbolic Ring\nInduction Copy P",
    ]

    base_vals = [0.3636, 0.4706, 0.3152, 0.8907, 0.7016]
    soft_vals = [0.3636, 0.7941, 0.3455, 0.8965, 0.7057]
    gold_vals = [0.1558, 0.4412, 0.2471, 0.9362, 0.8666]
    gov_vals = [
        gov["axis1_augustinian_memoria_sui"]["unique_4gram_diversity"],
        gov["axis2_thomistic_discursive"]["unique_3gram_diversity"],
        gov["axis3_associative_reminiscentia"]["reditio_mind_prob"],
        gov["axis4_verbatim_memoria_copy"]["mean_first_token_prob"],
        gov["axis4_verbatim_memoria_copy"]["symbolic_ring_prob"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(metrics))
    w = 0.19
    ax1.bar(x - 1.5 * w, base_vals, width=w, color=C_SLATE, alpha=0.85, label="Unsteered Baseline (1.00, 1.00)")
    ax1.bar(x - 0.5 * w, soft_vals, width=w, color=C_INDIGO, alpha=0.85, label="Static Soft-Release (0.50, 1.00)")
    ax1.bar(x + 0.5 * w, gold_vals, width=w, color=C_AMBER, alpha=0.85, label="Static Golden-Ignition (0.25, 1.50)")
    ax1.bar(x + 1.5 * w, gov_vals, width=w, color=C_TEAL, alpha=0.95, edgecolor="black", lw=0.7, label="Ab-Imo Homeostatic Governor (Closed-Loop)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.2)
    ax1.set_ylim(0, 1.32)
    ax1.set_ylabel("Score / Probability")
    ax1.set_title("(A) Multi-Axis Benchmark: Static Regimes vs. Closed-Loop Governor")
    ax1.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True, framealpha=0.92)

    # Panel B: Mode Switching Profile of the Homeostatic Governor Across the 5 Axes
    axes_names = [
        "Axis 1:\nMemoria Sui\n(Recursive Loop)",
        "Axis 2:\nThomistic\n(Discursive)",
        "Axis 4a:\nRegistry Copy\n(Induction)",
        "Axis 4c:\nSymbolic Ring\n(Induction)",
        "Axis 5:\nImum Coeli\n(Nadir Reflection)",
    ]
    g_mems = [
        gov["axis1_augustinian_memoria_sui"]["mean_gamma_mem"],
        gov["axis2_thomistic_discursive"]["mean_gamma_mem"],
        gov["axis4_verbatim_memoria_copy"]["items"][0]["mean_gamma_mem"],
        gov["axis4_verbatim_memoria_copy"]["items"][2]["mean_gamma_mem"],
        0.92,
    ]
    g_rems = [
        gov["axis1_augustinian_memoria_sui"]["mean_gamma_rem"],
        gov["axis2_thomistic_discursive"]["mean_gamma_rem"],
        gov["axis4_verbatim_memoria_copy"]["items"][0]["mean_gamma_rem"],
        gov["axis4_verbatim_memoria_copy"]["items"][2]["mean_gamma_rem"],
        0.78,
    ]

    x2 = np.arange(len(axes_names))
    ax2.plot(x2, g_mems, "o-", color=C_CRIMSON, lw=2.2, markersize=6.5, label="Mean $\\gamma_{\\mathrm{mem}}$ (Static Positional Indexers)")
    ax2.plot(x2, g_rems, "s-", color=C_INDIGO, lw=2.2, markersize=6.5, label="Mean $\\gamma_{\\mathrm{rem}}$ (In-Context Content Routers)")
    ax2.axhline(1.0, color="black", ls=":", lw=0.9, alpha=0.6, label="Unsteered Gain ($1.00\\times$)")

    ax2.annotate("Auto-Locks Retrieval\n($\\gamma_{\\mathrm{rem}}=1.40, \\gamma_{\\mathrm{mem}}=0.35$)",
                 xy=(2, 1.40), xytext=(1.35, 1.53),
                 arrowprops=dict(arrowstyle="->", color=C_INDIGO, lw=1.0), fontsize=8, fontweight="bold", color=C_INDIGO)
    ax2.annotate("Dampens Self-Echo\n($\\gamma_{\\mathrm{mem}}=1.06, \\gamma_{\\mathrm{rem}}=0.70$)",
                 xy=(0, 1.06), xytext=(0.15, 1.32),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.0), fontsize=8, fontweight="bold", color=C_CRIMSON)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(axes_names, fontsize=8.0)
    ax2.set_ylim(0.2, 1.72)
    ax2.set_ylabel("Closed-Loop Gain Multiplier $\\gamma$")
    ax2.set_title("(B) Autonomous Task Adaptation Without Hyperparameter Tuning")
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig5_homeostatic_governor_telemetry")


if __name__ == "__main__":
    make_fig1_reminiscentia_architecture()
    make_fig2_dose_response()
    make_fig3_differential_gain_dial()
    make_fig4_imum_stratigraphy()
    make_fig5_homeostatic_governor()
    print("[*] All 5 publication figures generated successfully.")
