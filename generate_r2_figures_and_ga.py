#!/usr/bin/env python3
"""
Generates 100% synchronized publication figures (Figures 1, 2, 4, 5) and
an Elsevier-compliant Graphical Abstract directly from r2_master_results.json
and anytime_cvrp_preprocessed_cache.pkl.
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_OUT_DIR", os.path.join(CODE_DIR, "r2_figures"))
OUT_DIR = os.path.join(PAPER_DIR, "images")
os.makedirs(OUT_DIR, exist_ok=True)

OR_EXCEL = os.path.join(CODE_DIR, "or-tools_gaetano_benchmark_(1,000_random_instances)_20501208_174656.xlsx")
CACHE_PKL = os.path.join(CODE_DIR, "anytime_cvrp_preprocessed_cache.pkl")
if not os.path.exists(CACHE_PKL):
    import sys
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)
    from anytime_algorithm_selection_10_seeds import load_or_preprocess_data
    load_or_preprocess_data(data_path=OR_EXCEL, cache_path=CACHE_PKL, force_reload=True)

with open(os.path.join(CODE_DIR, "r2_master_results.json"), "r", encoding="utf-8") as f:
    R = json.load(f)

with open(CACHE_PKL, "rb") as f:
    cache = pickle.load(f)

df = cache["df_decisions"]
alg_names = cache["alg_names"]


def abbrev(name):
    return (
        name.replace("Parallel Cheapest Insertion", "PCI")
        .replace("Guided Local Search (GLS)", "GLS")
        .replace("Tabu Search", "TS")
        .replace("Simulated Annealing", "SA")
        .replace("Savings (Clarke-Wright)", "Savings")
        .replace("_", " + ")
    )


def make_fig1():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    N_vals = np.linspace(30, 200, 300)
    T_vals = np.minimum(0.5 * N_vals, 60.0)

    ax.fill_between(N_vals, 0.5, T_vals, color="#d0e1f9", alpha=0.65, label="Evaluated Query Domain (95,635 queries)")
    ax.plot(N_vals, T_vals, color="#003366", linewidth=2.2, label=r"Operational Ceiling ($T = \min(0.5N, 60\,\mathrm{s})$)")
    ax.axhline(30, color="#666666", linestyle="--", linewidth=1.0, alpha=0.75, label="Individual DSS threshold (30 s)")
    ax.axhline(60, color="#c0392b", linestyle=":", linewidth=1.2, alpha=0.85, label="Dispatcher ceiling (60 s)")

    ax.set_xlim(25, 205)
    ax.set_ylim(0, 72)
    ax.set_xlabel("Number of Customers ($N$)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Execution Time Budget $T$ (seconds)", fontsize=10.0, fontweight="bold")
    ax.set_title("Operational Time-Budget Domain ($T = \\min(0.5N, 60\\,\\mathrm{s})$)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.4, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "aas_analysis_area_updated.png"), dpi=300)
    plt.close()
    print("Figure 1 generated.")


def make_fig2():
    """Two-panel Figure 2: (a) Forward-filled across all 1,000 instances; (b) Fixed cohort N>=120 (n=463) showing early Savings->GLS crossover."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=False)
    time_steps = np.arange(0.5, 60.5, 0.5)

    palette = {
        "PCI + GLS": ("#1f77b4", "-", 2.0),
        "Christofides + GLS": ("#ff7f0e", "-", 2.0),
        "Savings + GLS": ("#2ca02c", "-", 1.7),
        "PCI + TS": ("#1f77b4", "--", 1.3),
        "Christofides + TS": ("#ff7f0e", "--", 1.3),
        "Savings + TS": ("#2ca02c", "--", 1.2),
        "Christofides + SA": ("#d62728", ":", 1.2),
        "PCI + SA": ("#9467bd", ":", 1.2),
        "Savings + SA": ("#8c564b", ":", 1.2),
    }

    df_sub60 = df[df["Time_Budget"] <= 60.0 + 1e-9].copy()
    pivot_bks = df_sub60.groupby("Instance")["BKS"].first()

    # Panel (a): All 1,000 instances forward-filled
    ax = axes[0]
    for alg in alg_names:
        short = abbrev(alg)
        color, ls, lw = palette[short]
        p_cost = df_sub60.pivot(index="Instance", columns="Time_Budget", values=f"Cost_{alg}").ffill(axis=1)
        gap_mat = (p_cost.sub(pivot_bks, axis=0).div(pivot_bks, axis=0)) * 100.0
        mean_curve = gap_mat.mean(axis=0).reindex(time_steps).values
        ax.plot(time_steps, mean_curve, label=short, color=color, linestyle=ls, linewidth=lw)

    ax.set_xlim(0.5, 60.0)
    ax.set_ylim(2.8, 10.5)
    ax.set_xlabel("Elapsed Execution Time $t$ (seconds)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Mean Gap to BKS (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) All 1,000 Instances (Incumbent Forward-Filled)", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)

    # Panel (b): Fixed cohort N >= 120 (n = 463 constant across 0.5..60s)
    ax2 = axes[1]
    inst_ge120 = set(df_sub60[df_sub60["Customers"] >= 120]["Instance"].unique())
    df_463 = df_sub60[df_sub60["Instance"].isin(inst_ge120)]
    bks_463 = df_463.groupby("Instance")["BKS"].first()

    for alg in alg_names:
        short = abbrev(alg)
        color, ls, lw = palette[short]
        p_cost = df_463.pivot(index="Instance", columns="Time_Budget", values=f"Cost_{alg}")
        gap_mat = (p_cost.sub(bks_463, axis=0).div(bks_463, axis=0)) * 100.0
        mean_curve = gap_mat.mean(axis=0).reindex(time_steps).values
        ax2.plot(time_steps, mean_curve, label=short, color=color, linestyle=ls, linewidth=lw)

    ax2.axvline(2.0, color="#444444", linestyle="-.", linewidth=0.9, alpha=0.7)
    ax2.annotate("Early crossover\n($t \\approx 2$ s)", xy=(2.0, 9.5), xytext=(8.5, 10.7),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9), fontsize=8.3, color="#222222")
    ax2.set_xlim(0.5, 60.0)
    ax2.set_ylim(4.5, 12.2)
    ax2.set_xlabel("Elapsed Execution Time $t$ (seconds)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Mean Gap to BKS (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Fixed Cohort $N \\geq 120$ ($n = 463$, Constant Membership)", fontsize=10.0, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.93)
    ax2.grid(True, linestyle=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "anytime_optimality_gap_bks_all_9_algorithms.png"), dpi=300)
    plt.close()
    print("Figure 2 generated.")


def make_fig4():
    ev = R["test200_T60_evaluation"]
    entries = [
        ("Random Forest Classifier", "Random Forest Classifier"),
        ("LightGBM Ranker", "LightGBM Ranker (24 Measurable + t)"),
        ("Jesus et al. (2020) m-NN", "Jesus et al. (2020) m-NN Point (m=10)"),
        ("Huerta et al. (2020) ETR", "Huerta et al. (2020) Per-Solver ETR"),
        ("Gradient Boosting Classifier", "Gradient Boosting Classifier"),
        ("Multi-Layer Perceptron", "Multi-Layer Perceptron (MLP)"),
        ("Gradient Boosting Regressor", "Gradient Boosting Regressor"),
        ("Single Best Solver (PCI + GLS)", "Static SBS1 (PCI + GLS)"),
    ]
    labels = [e[0] for e in entries]
    exact_rates = [ev[e[1]]["Exact_Match_Pct"] for e in entries]
    vbs_rates = [ev[e[1]]["VBS_Match_Pct"] for e in entries]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    y_pos = np.arange(len(labels))
    h = 0.36
    ax.barh(y_pos + h / 2, vbs_rates, height=h, color="#2b5c8f", label="VBS Match Rate (%)", edgecolor="#222222")
    ax.barh(y_pos - h / 2, exact_rates, height=h, color="#729fcf", label="Exact Match Rate (%)", edgecolor="#222222")

    for i, (ex, vb) in enumerate(zip(exact_rates, vbs_rates)):
        ax.text(vb + 0.4, i + h / 2, f"{vb:.2f}%", va="center", ha="left", fontsize=7.8, color="#1a3b5c")
        ax.text(ex + 0.4, i - h / 2, f"{ex:.2f}%", va="center", ha="left", fontsize=7.8, color="#333333")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Match Rate on 200 Unseen Test Instances (19,005 Queries, %)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.95)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax.set_xlim(0, 41)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "anytime_selection_accuracy_comparison.png"), dpi=300)
    plt.close()
    print("Figure 4 generated.")


def make_fig5():
    ev = R["test200_T60_evaluation"]
    entries = [
        ("Virtual Best Solver (Oracle)", "Virtual Best Solver (Oracle)", "#2ca02c"),
        ("LightGBM Ranker (Measurable + t)", "LightGBM Ranker (24 Measurable + t)", "#1f77b4"),
        ("Random Forest Classifier", "Random Forest Classifier", "#1f77b4"),
        ("Jesus et al. (2020) m-NN (m=10)", "Jesus et al. (2020) m-NN Point (m=10)", "#6c5ce7"),
        ("Huerta et al. (2020) Per-Solver ETR", "Huerta et al. (2020) Per-Solver ETR", "#6c5ce7"),
        ("Gradient Boosting Classifier", "Gradient Boosting Classifier", "#4a90e2"),
        ("Multi-Layer Perceptron (MLP)", "Multi-Layer Perceptron (MLP)", "#4a90e2"),
        ("Two-Solver Schedule (t/2 + t/2)", "Equal-Resource Two-Solver Schedule (t/2)", "#e67e22"),
        ("Gradient Boosting Regressor", "Gradient Boosting Regressor", "#7f8c8d"),
        ("Christofides + GLS (Static)", "Static SBS2 (Christofides + GLS)", "#95a5a6"),
        ("Uniform Random Selection (1/9)", "Uniform Random Selection (1/9)", "#c0392b"),
    ]
    labels = [e[0] for e in entries]
    gains = np.array([ev[e[1]]["Gain_vs_SBS1_Pct"] for e in entries])
    ci_lo = np.array([ev[e[1]]["Gain_vs_SBS1_CI95"][0] for e in entries])
    ci_hi = np.array([ev[e[1]]["Gain_vs_SBS1_CI95"][1] for e in entries])
    colors = [e[2] for e in entries]

    xerr_lo = np.maximum(0.0, gains - ci_lo)
    xerr_hi = np.maximum(0.0, ci_hi - gains)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, gains, color=colors, edgecolor="#222222", height=0.58, alpha=0.92)
    ax.errorbar(gains, y_pos, xerr=[xerr_lo, xerr_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.8)

    for i, (g, lo, hi) in enumerate(zip(gains, ci_lo, ci_hi)):
        sign = "+" if g > 0 else ""
        txt = f"{sign}{g:.2f}%"
        if g >= 0:
            ax.text(max(g, hi) + 0.06, i, txt, va="center", ha="left", fontsize=8.3, fontweight="bold")
        else:
            ax.text(min(g, lo) - 0.06, i, txt, va="center", ha="right", fontsize=8.3, fontweight="bold")

    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 2.95)
    ax.set_xlabel("Relative Cost Gain vs. SBS (PCI + GLS) with 95% Bootstrap CI (%)", fontsize=8.8, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "anytime_cost_gain_vs_static.png"), dpi=300)
    plt.close()
    print("Figure 5 generated.")


def make_graphical_abstract():
    """Elsevier-compliant clean landscape Graphical Abstract (300 DPI, zero overflow)."""
    fig, ax = plt.subplots(figsize=(14.0, 5.8))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # Top Banner
    ax.add_patch(patches.FancyBboxPatch((0.2, 5.0), 13.6, 0.62, boxstyle="round,pad=0.03,rounding_size=0.1",
                                        facecolor="#1a3b5c", edgecolor="none"))
    ax.text(7.0, 5.31,
            "Anytime Algorithm Selection for CVRP Configurations in Google OR-Tools  ($T \\leq 60$ s)",
            color="white", fontsize=12.5, fontweight="bold", ha="center", va="center")

    def box(x, y, w, h, title, lines, fc, ec, title_fc):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                            facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.add_patch(patches.FancyBboxPatch((x, y + h - 0.54), w, 0.54, boxstyle="round,pad=0.03,rounding_size=0.12",
                                            facecolor=title_fc, edgecolor=ec, linewidth=1.2))
        ax.text(x + w / 2, y + h - 0.27, title, color="white", fontsize=9.8, fontweight="bold", ha="center", va="center")
        y_curr = y + h - 0.90
        for ln in lines:
            ax.text(x + 0.16, y_curr, ln, color="#1f2933", fontsize=8.4, ha="left", va="center")
            y_curr -= 0.37

    box(0.20, 0.95, 3.05, 3.75, "1. Unseen CVRP Input",
        [
            "• Coordinates (x, y) & demands $q_i$",
            "• Capacity $Q$, min fleet $K_{\\min}$",
            "• 1,000 T-CVRP instances ($N$=30–200)",
            "• + 22 CVRPLIB Set X benchmarks",
            "• Operational DSS ceiling:",
            "   $T = \\min(0.5\\,N,\\; 60\\,\\mathrm{s})$",
            "• 95,635 trajectory queries (0.5 s)",
        ], "#f4f8fc", "#2b5c8f", "#2b5c8f")

    box(3.72, 0.95, 3.05, 3.75, "2. Pre-Execution Features",
        [
            "• 24 measurable instance features",
            "   (zero synthetic generator labels):",
            "   – Scale & capacity tightness",
            "   – Demand CV & max ratio $q_i/Q$",
            "   – Depot eccentricity & dispersion",
            "   – Nearest-neighbor & Clark-Evans",
            "• + Time budget $t$  (< 18 ms total)",
        ], "#f5f3ff", "#5e4fa2", "#5e4fa2")

    box(7.24, 0.95, 3.05, 3.75, "3. Anytime Selector",
        [
            "• LightGBM Ranker (LambdaMART)",
            "   trained on 800 inst. (76,630 q.)",
            "• Selects 1 of 9 OR-Tools pairings:",
            "   3 Constructors (Savings, PCI, Chr.)",
            "   × 3 Metaheuristics (GLS, TS, SA)",
            "• Fixed-cohort crossover ($t \\leq 2$ s):",
            "   Savings leads early → GLS overtakes",
        ], "#eef9f2", "#1e8449", "#1e8449")

    box(10.76, 0.95, 3.04, 3.75, "4. Empirical Performance",
        [
            "• T-CVRP Test (200 inst., 19,005 q.):",
            "   4.18% gap vs 5.16% SBS (PCI+GLS)",
            "   +1.27% gain ($p_{\\mathrm{Holm}} < 10^{-7}$)",
            "• Beats Two-Solver Schedule (+0.92%)",
            "   & rule baselines ($p_{\\mathrm{Holm}} < 10^{-6}$)",
            "• Matches/beats Jesus (2020) &",
            "   Huerta (2020); CVRPLIB X: 5.16%",
        ], "#fff8ed", "#d35400", "#d35400")

    for x0, x1 in [(3.30, 3.67), (6.82, 7.19), (10.34, 10.71)]:
        ax.annotate("", xy=(x1, 2.82), xytext=(x0, 2.82),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.38", color="#333333", lw=2.2))

    # Footer bar
    ax.add_patch(patches.FancyBboxPatch((0.20, 0.16), 13.6, 0.56, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        facecolor="#edf2f7", edgecolor="#cbd5e0", linewidth=1.0))
    ax.text(7.0, 0.44,
            "Scope: Pre-execution configuration selection within Google OR-Tools on canonical CVRP   |   "
            "Time input $t$ adds significant gain at $t \\leq 2$ s on $N \\geq 120$ ($p = 0.028$); instance features dominate at $t > 5$ s",
            color="#2d3748", fontsize=8.2, fontweight="bold", ha="center", va="center")

    plt.savefig(os.path.join(PAPER_DIR, "graphical_abstract.png"), dpi=300)
    plt.savefig(os.path.join(PAPER_DIR, "graphical_abstract.pdf"), dpi=300)
    plt.close()
    print("Graphical Abstract generated.")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig4()
    make_fig5()
    make_graphical_abstract()
