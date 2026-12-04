#!/usr/bin/env python3
"""
Generates an updated R2 Graphical Abstract faithfully preserving the R1 4-card
publication layout (with embedded mini-plots) and 100% reconciled R2 metrics.
"""
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_OUT_DIR", os.path.join(CODE_DIR, "r2_figures"))
os.makedirs(PAPER_DIR, exist_ok=True)

OR_EXCEL = os.path.join(CODE_DIR, "or-tools_gaetano_benchmark_(1,000_random_instances)_20501208_174656.xlsx")
CACHE_PKL = os.path.join(CODE_DIR, "anytime_cvrp_preprocessed_cache.pkl")
if not os.path.exists(CACHE_PKL):
    import sys
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)
    from anytime_algorithm_selection_10_seeds import load_or_preprocess_data
    load_or_preprocess_data(data_path=OR_EXCEL, cache_path=CACHE_PKL, force_reload=True)

# Load real fixed-cohort N>=120 trajectories for Card 2 mini-plot
with open(CACHE_PKL, "rb") as f:
    cache = pickle.load(f)
df = cache["df_decisions"]
df60 = df[df["Time_Budget"] <= 60.0 + 1e-9]
inst_120 = set(df60[df60["Customers"] >= 120]["Instance"].unique())
df463 = df60[df60["Instance"].isin(inst_120)]
bks463 = df463.groupby("Instance")["BKS"].first()
ts_plot = np.arange(0.5, 60.5, 0.5)

def get_curve(alg_col):
    piv = df463.pivot(index="Instance", columns="Time_Budget", values=alg_col)
    gap = (piv.sub(bks463, axis=0).div(bks463, axis=0)) * 100.0
    return gap.mean(axis=0).reindex(ts_plot).values

c_sav = get_curve("Cost_Savings (Clarke-Wright)_Guided Local Search (GLS)")
c_pci = get_curve("Cost_Parallel Cheapest Insertion_Guided Local Search (GLS)")
c_chr = get_curve("Cost_Christofides_Guided Local Search (GLS)")

fig = plt.figure(figsize=(16.0, 7.2), facecolor="#f8f9fa")
ax = fig.add_axes([0, 0, 1, 1], facecolor="#f8f9fa")
ax.set_xlim(0, 16)
ax.set_ylim(0, 7.2)
ax.axis("off")

# Title & Subtitle
ax.text(8.0, 6.84, "Anytime Algorithm Selection for the Capacitated Vehicle Routing Problem",
        fontsize=17, fontweight="bold", color="#111827", ha="center", va="center")
ax.text(8.0, 6.48, "Google OR-Tools Configurations  •  Operational DSS Limits ($T \\leq 60$ s)  •  24 Measurable Features  •  Pre-Execution Selection",
        fontsize=10.5, fontweight="bold", color="#374151", ha="center", va="center")

def card(x, y, w, h, fc, ec, title, tc):
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.18",
                                        facecolor=fc, edgecolor=ec, linewidth=1.8))
    ax.text(x + w / 2, y + h - 0.34, title, fontsize=11.8, fontweight="bold", color=tc, ha="center", va="center")
    ax.plot([x + 0.22, x + w - 0.22], [y + h - 0.58, y + h - 0.58], color=ec, lw=0.9, alpha=0.65)

# 4 Cards
card(0.28, 0.25, 3.60, 5.98, "#eef5ff", "#60a5fa", "1. Operational Input & Budget", "#1d4ed8")
card(4.24, 0.25, 3.60, 5.98, "#fff7ed", "#fb923c", "2. Solver Portfolio & Crossovers", "#c2410c")
card(8.20, 0.25, 3.60, 5.98, "#f5f3ff", "#a78bfa", "3. Anytime Selection Model", "#6d28d9")
card(12.16, 0.25, 3.56, 5.98, "#ecfdf5", "#34d399", "4. Validated Performance", "#047857")

# Connecting arrows
for x0, x1 in [(3.93, 4.19), (7.89, 8.15), (11.85, 12.11)]:
    ax.annotate("", xy=(x1, 3.24), xytext=(x0, 3.24),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.35", color="#2563eb", lw=2.4))

# --- CARD 1 CONTENT ---
ax.text(2.08, 5.36, "CVRP Instance ($N \\in [30, 200]$)", fontsize=10.2, fontweight="bold", color="#111827", ha="center")
# Mini topology plot
ax_top = fig.add_axes([0.032, 0.54, 0.082, 0.165], facecolor="white")
ax_top.set_title("Raw Topology", fontsize=8.0, fontweight="bold", color="#374151", pad=3)
depot = (0.5, 0.5)
r1 = [depot, (0.2, 0.85), (0.12, 0.55), (0.3, 0.48), depot]
r2 = [depot, (0.72, 0.85), (0.90, 0.72), (0.82, 0.45), depot]
r3 = [depot, (0.35, 0.20), (0.62, 0.14), (0.72, 0.30), depot]
for r, col in [(r1, "#2563eb"), (r2, "#16a34a"), (r3, "#ea580c")]:
    xs, ys = zip(*r)
    ax_top.plot(xs, ys, color=col, lw=1.4)
    ax_top.scatter(xs[1:-1], ys[1:-1], color=col, s=16, zorder=3)
ax_top.scatter([0.5], [0.5], color="#dc2626", marker="s", s=36, zorder=4)
ax_top.set_xlim(0, 1); ax_top.set_ylim(0, 1); ax_top.set_xticks([]); ax_top.set_yticks([])
for sp in ax_top.spines.values(): sp.set_edgecolor("#cbd5e1")

c1_lines = [
    "• Coords $(x_i,y_i) \\in [0,1000]^2$",
    "• General demands $q_i \\geq 1$",
    "• Vehicle capacity $Q$",
    "• Min. fleet $K_{\\min} = \\lceil\\sum q_i/Q\\rceil$",
    "• 1,000 T-CVRP instances",
    "• + 22 CVRPLIB Set X",
]
for idx, ln in enumerate(c1_lines):
    ax.text(1.94, 5.02 - idx * 0.23, ln, fontsize=7.9, color="#1f2937", ha="left", va="center")

ax.text(2.08, 3.52, "Interactive DSS Time Budget", fontsize=10.0, fontweight="bold", color="#111827", ha="center")
ax.add_patch(patches.FancyBboxPatch((0.52, 2.86), 3.12, 0.46, boxstyle="round,pad=0.03,rounding_size=0.10",
                                    facecolor="white", edgecolor="#3b82f6", lw=1.3))
ax.text(2.08, 3.09, "$T_i = \\min(0.5\\,N_i,\\; 60\\,\\mathrm{s})$", fontsize=10.8, fontweight="bold", color="#1d4ed8", ha="center", va="center")

# Mini budget plot
ax_b = fig.add_axes([0.052, 0.195, 0.168, 0.175], facecolor="white")
nv = np.linspace(30, 200, 100); tv = np.minimum(0.5 * nv, 60.0)
ax_b.fill_between(nv, 0, tv, color="#dbeafe", alpha=0.8)
ax_b.plot(nv, tv, color="#1d4ed8", lw=2.0)
ax_b.axhline(60, color="#dc2626", ls="--", lw=1.1)
ax_b.text(130, 63, "60 s DSS Ceiling", fontsize=7.4, fontweight="bold", color="#dc2626")
ax_b.set_xlim(30, 200); ax_b.set_ylim(0, 74)
ax_b.set_xticks([30, 60, 120, 200]); ax_b.set_yticks([15, 30, 60])
ax_b.tick_params(labelsize=7.4)
ax_b.set_xlabel("Customers $N$", fontsize=7.8, fontweight="bold", labelpad=2)
ax_b.set_ylabel("Budget $T$ (s)", fontsize=7.8, fontweight="bold", labelpad=2)
ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

ax.text(2.08, 0.56, "Synchronous response • 0.5 s checkpoints\n95,635 total queries (19,005 test queries)",
        fontsize=7.8, color="#374151", ha="center", va="center")

# --- CARD 2 CONTENT ---
ax.text(6.04, 5.40, "Google OR-Tools Portfolio (3 × 3 = 9)", fontsize=10.0, fontweight="bold", color="#111827", ha="center")
ax.add_patch(patches.FancyBboxPatch((4.48, 3.30), 3.12, 1.92, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="white", edgecolor="#fdba74", lw=1.2))
ax.text(4.62, 5.04, "3 Construction Heuristics:", fontsize=8.4, fontweight="bold", color="#c2410c")
ax.text(4.68, 4.82, "• Parallel Cheapest Insertion (PCI)\n• Christofides Algorithm\n• Clarke & Wright Savings",
        fontsize=7.9, color="#1f2937", va="top", linespacing=1.28)
ax.text(4.62, 4.10, "× 3 Local Search Metaheuristics:", fontsize=8.4, fontweight="bold", color="#c2410c")
ax.text(4.68, 3.88, "• Guided Local Search (GLS)\n• Tabu Search (TS)\n• Simulated Annealing (SA)",
        fontsize=7.9, color="#1f2937", va="top", linespacing=1.28)

ax.text(6.04, 3.04, "Fixed-Cohort Crossovers ($N \\geq 120$)", fontsize=9.8, fontweight="bold", color="#111827", ha="center")
ax_c = fig.add_axes([0.298, 0.195, 0.172, 0.205], facecolor="white")
ax_c.plot(ts_plot, c_sav, color="#ea580c", lw=1.8, label="Savings+GLS (leads $t\\leq 2$ s)")
ax_c.plot(ts_plot, c_chr, color="#1d4ed8", lw=1.8, label="Christof.+GLS (overtakes)")
ax_c.plot(ts_plot, c_pci, color="#0d9488", lw=1.6, ls="--", label="PCI+GLS")
ax_c.axvline(2.0, color="#6b7280", ls=":", lw=1.0)
ax_c.set_xlim(0.5, 60); ax_c.set_ylim(4.6, 11.2)
ax_c.tick_params(labelsize=7.4)
ax_c.set_xlabel("Runtime Budget $t$ (s)", fontsize=7.8, fontweight="bold", labelpad=2)
ax_c.set_ylabel("Gap to BKS (%)", fontsize=7.8, fontweight="bold", labelpad=2)
ax_c.legend(loc="upper right", fontsize=6.5, framealpha=0.92)
ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

ax.text(6.04, 0.56, "Zero composition bias ($n=463$ constant):\nSavings leads $t\\leq 2$ s; GLS overtakes by 2.5–5 s",
        fontsize=7.7, color="#374151", ha="center", va="center")

# --- CARD 3 CONTENT ---
ax.text(10.00, 5.36, "24 Measurable Instance Features", fontsize=10.0, fontweight="bold", color="#111827", ha="center")
ax.add_patch(patches.FancyBboxPatch((8.44, 3.68), 3.12, 1.50, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="white", edgecolor="#c4b5fd", lw=1.2))
ax.text(10.00, 4.96, "Extracted pre-execution from raw VRP:", fontsize=8.3, fontweight="bold", color="#6d28d9", ha="center")
ax.text(8.62, 4.66, "• Scale & Capacity Tightness (6 features)\n• Demand Distribution & Ratios (5 features)\n• Depot Geometry & Eccentricity (5 features)\n• Customer NN & Spatial Topology (8 features)",
        fontsize=7.9, color="#1f2937", va="top")

ax.add_patch(patches.FancyBboxPatch((8.54, 3.04), 2.92, 0.42, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    facecolor="#ede9fe", edgecolor="#8b5cf6", lw=1.2))
ax.text(10.00, 3.25, "+ Operational Time Budget $t$", fontsize=8.8, fontweight="bold", color="#5b21b6", ha="center", va="center")
ax.annotate("", xy=(10.00, 2.66), xytext=(10.00, 3.01),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.28", color="#7c3aed", lw=1.8))

ax.add_patch(patches.FancyBboxPatch((8.44, 1.48), 3.12, 1.15, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor="#1e1b4b", edgecolor="#312e81", lw=1.4))
ax.text(10.00, 2.38, "LightGBM Ranker (LambdaMART)", fontsize=9.2, fontweight="bold", color="#93c5fd", ha="center")
ax.text(10.00, 1.88, "• Dense relevance grades (0 to 8)\n• 5-fold instance-grouped CV\n• Benchmarked vs. RF, Jesus & Huerta AAS",
        fontsize=7.6, color="#e0e7ff", ha="center", va="center")

ax.add_patch(patches.FancyBboxPatch((8.44, 0.42), 3.12, 0.86, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="white", edgecolor="#22c55e", lw=1.3))
ax.text(10.00, 1.04, "Total Selection Latency: < 18 ms", fontsize=8.8, fontweight="bold", color="#15803d", ha="center")
ax.text(10.00, 0.68, "Mean 17.86 ms (P95 41.1 ms)\n< 0.12% of shortest 15 s budget",
        fontsize=7.6, color="#374151", ha="center", va="center")

# --- CARD 4 CONTENT ---
ax.text(13.94, 5.36, "T-CVRP Test (200 Unseen Instances)", fontsize=9.8, fontweight="bold", color="#111827", ha="center")
ax.add_patch(patches.FancyBboxPatch((12.38, 4.46), 3.12, 0.74, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="#dcfce7", edgecolor="#16a34a", lw=1.4))
ax.text(13.94, 4.96, "+1.27% Cost Reduction vs. SBS", fontsize=10.2, fontweight="bold", color="#15803d", ha="center")
ax.text(13.94, 4.66, "Captures 62.6% of VBS Margin (+2.03%, $p_{\\mathrm{Holm}}<10^{-7}$)",
        fontsize=7.5, fontweight="bold", color="#166534", ha="center")

# Bar chart (horizontally centered inside Card 4)
ax_bar = fig.add_axes([0.822, 0.285, 0.132, 0.255], facecolor="#ecfdf5")
ax_bar.set_title("Mean Gap to BKS (% ↓)", fontsize=8.4, fontweight="bold", color="#111827", pad=5)
m_lbls = ["Default", "PCI+GLS", "Chr.+GLS", "Sched. (t/2)", "Ranker", "VBS"]
m_vals = [6.83, 5.16, 4.86, 4.75, 4.18, 3.14]
m_cols = ["#94a3b8", "#64748b", "#475569", "#f59e0b", "#16a34a", "#0284c7"]
yp = np.arange(len(m_lbls))
ax_bar.barh(yp, m_vals, color=m_cols, height=0.62)
for i, v in enumerate(m_vals):
    ax_bar.text(v + 0.18, i, f"{v:.2f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#111827")
ax_bar.set_yticks(yp); ax_bar.set_yticklabels(m_lbls, fontsize=7.5, fontweight="bold")
ax_bar.invert_yaxis(); ax_bar.set_xlim(0, 9.2); ax_bar.set_xticks([0, 2, 4, 6, 8])
ax_bar.tick_params(axis="x", labelsize=7.2)
ax_bar.spines["top"].set_visible(False); ax_bar.spines["right"].set_visible(False)

# CVRPLIB & Scope box
ax.add_patch(patches.FancyBboxPatch((12.38, 0.42), 3.12, 1.24, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="white", edgecolor="#3b82f6", lw=1.3))
ax.text(13.94, 1.44, "Transfer & Scope (OR-Tools CVRP)", fontsize=8.4, fontweight="bold", color="#1d4ed8", ha="center")
ax.text(13.94, 0.90, "CVRPLIB Set X ($n=22$): 5.16% gap vs.\n5.92% PCI+GLS & 5.83% Chr.+GLS ($p=0.041$)\nvs. Tuned OR-Tools: +0.42% agg. cost ($p=0.181$)\nScope: OR-Tools configs (HGS-CVRP: 0.043%)",
        fontsize=6.9, color="#374151", ha="center", va="center")

plt.savefig(os.path.join(PAPER_DIR, "graphical_abstract.png"), dpi=300)
plt.savefig(os.path.join(PAPER_DIR, "graphical_abstract.pdf"), dpi=300)
plt.close()
print("Updated R2 Graphical Abstract matching R1 4-card style!")
