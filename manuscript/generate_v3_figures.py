import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

from pathlib import Path
_SCRIPT_DIR = Path(__file__).resolve().parent
_CAND_VER = _SCRIPT_DIR.parent / "audit_p0_p1_p2_verified"
if _CAND_VER.is_dir():
    BASE_UP = str(_CAND_VER)
    BASE_B = str(_CAND_VER)
    OUT_DIR = str(_SCRIPT_DIR)
else:
    BASE_UP = str(_SCRIPT_DIR / "audit_p0_p1_p2_verified")
    BASE_B = BASE_UP
    OUT_DIR = str(_SCRIPT_DIR)

# Color palette (colorblind-safe academic)
C_HIER = "#1B5E9E"   # deep blue
C_OLD  = "#D62728"   # crimson
C_KRR  = "#2CA02C"   # forest green
C_BLOS = "#9467BD"   # purple
C_MLP  = "#FF7F0E"   # orange
C_DROP = "#E66101"   # burnt orange
C_NAIV = "#7F7F7F"   # slate gray
C_FLR  = "#B8B8B8"   # light gray

# ============================================================================
# FIG 1: 3-Seed Signed Extrapolation Bias by Mutational Order (avGFP)
# ============================================================================
df_ord = pd.read_csv(os.path.join(BASE_UP, "p0_avgfp_3seed_by_order.csv"))
k_order = ["3", "4", "5", "6", "7", "8", "9", "10+"]
x_idx = np.arange(len(k_order))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True)

panels = [
    (axes[0], "avGFP_n5562", "A. avGFP ($n=5,562$, 3 seeds: 200–202)", [
        ("Active-GE-2nd-Hier-v75", "HierEpi-Tobit (v7.5)", C_HIER, "o", "-", 2.1),
        ("Active-GE-2nd-old", "Zero-Centered (old)", C_OLD, "s", "--", 1.8),
        ("KRR-RBF-Hamming-AutoTail", "KRR-RBF-Hamming", C_KRR, "^", "-.", 1.5),
        ("BLOSUM62-KRR-AutoTail", "BLOSUM62-KRR", C_BLOS, "D", ":", 1.5),
        ("MLP-2Layer-Tobit-AutoTail", "MLP-2Layer-Tobit", C_MLP, "v", "-", 1.3),
    ]),
    (axes[1], "avGFP_n1500", "B. avGFP ($n=1,500$, 3 seeds: 200–202)", [
        ("Active-GE-2nd-Hier-v75", "HierEpi-Tobit (v7.5)", C_HIER, "o", "-", 2.1),
        ("Active-GE-2nd-old", "Zero-Centered (old)", C_OLD, "s", "--", 1.8),
        ("BLOSUM62-KRR-AutoTail", "BLOSUM62-KRR", C_BLOS, "D", ":", 1.6),
    ]),
]

for ax, ds, title, models in panels:
    ax.axhline(0.0, color="#444444", lw=0.8, ls=":", zorder=1)
    for m_key, label, color, marker, ls, lw in models:
        sub = df_ord[(df_ord["dataset"] == ds) & (df_ord["model"] == m_key)].copy()
        sub["k_str"] = sub["k_label"].astype(str)
        sub = sub.set_index("k_str").loc[k_order]
        mean = sub["signed_bias_mean"].values
        std = sub["signed_bias_std"].values
        ax.plot(x_idx, mean, label=label, color=color, marker=marker, markersize=4.2, ls=ls, lw=lw, zorder=3)
        ax.fill_between(x_idx, mean - std, mean + std, color=color, alpha=0.16, zorder=2)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(k_order)
    ax.set_xlabel("Mutational Order $k$ (Test Variants, $k \\geq 3$)")
    ax.set_title(title, pad=6)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="upper left")

axes[0].set_ylabel("Signed Bias: $\\mathbb{E}[\\hat{y}_{\\mathrm{clp}} - y]$")
axes[0].set_ylim(-0.38, 1.44)

# Clean non-overlapping peak annotations
axes[0].annotate("Peak +0.822\n($k=8$)", xy=(5, 0.822), xytext=(3.6, 1.03),
                 fontsize=7.2, color=C_OLD, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_OLD, lw=0.8))
axes[0].annotate("Near-zero ($k\\leq 6$); $-0.105$ at $k=8$", xy=(5, -0.105), xytext=(0.4, -0.185),
                 fontsize=7.0, color=C_HIER,
                 arrowprops=dict(arrowstyle="->", color=C_HIER, lw=0.8))
axes[1].annotate("Peak +1.202 ($k=9$)", xy=(6, 1.202), xytext=(3.6, 1.28),
                 fontsize=7.2, color=C_OLD, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_OLD, lw=0.8))

fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(OUT_DIR, "fig1_bias_by_order_3seed.pdf"), bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 2: Within-Order Spearman (3-seed) + Two-Wheel Drop-Floor Ablation
# ============================================================================
df_drop = pd.read_csv(os.path.join(BASE_B, "p1_drop_floor_comparison.csv"))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel A: Within-order Spearman (n=5562, 3 seeds)
ax = axes[0]
for m_key, label, color, marker, ls in [
    ("Active-GE-2nd-Hier-v75", "HierEpi-Tobit (v7.5)", C_HIER, "o", "-"),
    ("Active-GE-2nd-old", "Zero-Centered (old)", C_OLD, "s", "--"),
    ("KRR-RBF-Hamming-AutoTail", "KRR-RBF-Hamming", C_KRR, "^", "-."),
]:
    sub = df_ord[(df_ord["dataset"] == "avGFP_n5562") & (df_ord["model"] == m_key)].copy()
    sub["k_str"] = sub["k_label"].astype(str)
    sub = sub.set_index("k_str").loc[k_order]
    m = sub["within_order_spearman_mean"].values
    s = sub["within_order_spearman_std"].values
    ax.plot(x_idx, m, label=label, color=color, marker=marker, markersize=4.0, ls=ls, lw=1.7)
    ax.fill_between(x_idx, m - s, m + s, color=color, alpha=0.16)

ax.axhline(0.0, color="#555555", lw=0.7, ls=":")
ax.set_xticks(x_idx)
ax.set_xticklabels(k_order)
ax.set_xlabel("Mutational Order $k$")
ax.set_ylabel("Within-Order Spearman $\\rho$")
ax.set_title("A. Within-Order Ranking (avGFP $n=5,562$)", pad=6)
ax.set_ylim(-0.08, 0.96)
ax.grid(axis="y", alpha=0.25, lw=0.6)
ax.legend(frameon=False, loc="upper right")
ax.text(0.05, 0.14, "HierEpi vs. old:\nidentical within-order $\\rho$\n(HierEpi 0.403 vs. old 0.400)",
        transform=ax.transAxes, fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F7FB", edgecolor="#B8CCE4", lw=0.7))

# Panel B: Counterfactual Censoring Ablation (RMSE_clp)
ax = axes[1]
ds_list = ["CR9114-H3", "DHFR-folA-9nt", "PhoQ-A", "avGFP_n5562"]
ds_labels = ["CR9114-H3\n(89% flr)", "DHFR-9nt\n(93% flr)", "PhoQ-A\n(64% flr)", "avGFP\n($n=5562$)"]
methods = [
    ("HierEpi-Tobit (v7.5)", "HierEpi-Tobit", C_HIER),
    ("Naive-Uncensored", "Naive-Uncens.", C_NAIV),
    ("Drop-Floor", "Drop-Floor", C_DROP),
    ("Floor-Only (Trivial)", "Floor-Only", C_FLR),
]
# Normalize to HierEpi-Tobit=1.0 OR plot raw RMSE_clp? Raw RMSE_clp is super clear if avGFP Floor-Only (1.49) doesn't squash CR9114 (0.077).
# Better: plot relative RMSE ratio (method / HierEpi-Tobit) OR raw RMSE_clp with cap! Actually raw RMSE_clp on CR9114/DHFR/PhoQ/avGFP has max 1.49 (Floor-Only avGFP) and min 0.077. Ratio (Method RMSE / HierEpi-Tobit RMSE) puts all 4 datasets on one crisp scale! Let's show Ratio with exact raw RMSE labels on top!
x_ds = np.arange(len(ds_list))
w = 0.20
for idx_m, (m_key, m_lbl, col) in enumerate(methods):
    ratios, errs, raws = [], [], []
    for ds in ds_list:
        ref = df_drop[(df_drop["dataset"] == ds) & (df_drop["method"] == "HierEpi-Tobit (v7.5)")]["rmse_clp_mean"].values[0]
        row = df_drop[(df_drop["dataset"] == ds) & (df_drop["method"] == m_key)]
        val = row["rmse_clp_mean"].values[0]
        sd = row["rmse_clp_std"].values[0]
        ratios.append(val / ref)
        errs.append(sd / ref)
        raws.append(val)
    pos = x_ds + (idx_m - 1.5) * w
    bars = ax.bar(pos, ratios, width=w * 0.92, yerr=errs, capsize=2.0,
                  color=col, edgecolor="#222222", linewidth=0.4, label=m_lbl, error_kw=dict(lw=0.7))
    # annotate key bars
    for b, r, e, raw in zip(bars, ratios, errs, raws):
        if r >= 1.12 or m_key == "HierEpi-Tobit (v7.5)":
            txt = f"{raw:.2f}" if raw >= 0.1 else f"{raw:.3f}"
            ax.text(b.get_x() + b.get_width()/2, r + e + 0.08, txt,
                    ha="center", va="bottom", fontsize=6.0, rotation=90)

ax.axhline(1.0, color=C_HIER, lw=0.8, ls=":", alpha=0.7)
ax.set_xticks(x_ds)
ax.set_xticklabels(ds_labels)
ax.set_ylabel("Relative $\\mathrm{RMSE}_{\\mathrm{clp}}$ (HierEpi = 1.0)")
ax.set_title("B. Censoring Counterfactual Ablation (3 seeds)", pad=6)
ax.set_ylim(0, 5.25)
ax.grid(axis="y", alpha=0.25, lw=0.6)
ax.legend(frameon=False, loc="upper right", ncol=2, columnspacing=0.8)

fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(OUT_DIR, "fig2_calibration_and_two_wheel.pdf"), bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 3: Empirical Niche Boundary (Sample Size n & Censoring Severity Sweep)
# ============================================================================
df_niche = pd.read_csv(os.path.join(BASE_UP, "p1_n_k_niche_slice.csv"))
df_sweep = pd.read_csv(os.path.join(BASE_UP, "p1_censoring_sweep.csv"))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))

# Panel A: Sample-size scaling on avGFP
ax = axes[0]
n_vals = [200, 500, 1000, 1500, 3000, 5562]
for m_key, label, color, marker, ls, lw in [
    ("HierEpi-Tobit (v7.5)", "HierEpi-Tobit (v7.5)", C_HIER, "o", "-", 2.1),
    ("Drop-Floor", "Drop-Floor", C_DROP, "v", "--", 1.5),
    ("BLOSUM62-KRR", "BLOSUM62-KRR", C_BLOS, "D", ":", 1.6),
    ("KRR-RBF-Hamming", "KRR-RBF-Hamming", C_KRR, "^", "-.", 1.4),
    ("Zero-Centered (old)", "Zero-Centered (old)", C_OLD, "s", "--", 1.5),
]:
    sub = df_niche[df_niche["method"] == m_key].set_index("n_train").loc[n_vals]
    m = sub["rmse_clp_mean"].values
    s = sub["rmse_clp_std"].values
    ax.plot(n_vals, m, label=label, color=color, marker=marker, markersize=4.2, ls=ls, lw=lw)
    ax.fill_between(n_vals, m - s, m + s, color=color, alpha=0.14)

ax.set_xscale("log")
ax.set_xticks(n_vals)
ax.set_xticklabels([str(v) for v in n_vals])
ax.axvline(500, color="#666666", lw=0.8, ls=":")
ax.text(540, 1.53, "HierEpi #1\n($n \\geq 500$)", fontsize=7.0, color=C_HIER, fontweight="bold")
ax.set_xlabel("Training Sample Size $n$ (log scale)")
ax.set_ylabel("Test $\\mathrm{RMSE}_{\\mathrm{clp}}$ ($k \\geq 3$, 3 seeds)")
ax.set_title("A. Sample-Size Niche on avGFP", pad=6)
ax.set_ylim(0.32, 1.72)
ax.grid(axis="y", alpha=0.25, lw=0.6)
ax.legend(frameon=False, loc="upper right", fontsize=6.7)

# Panel B: Artificial Censoring Severity Sweep (Spearman on avGFP_n1500 & GB1-B, leak-free train quantiles)
ax = axes[1]
df_sweep["target_floor_pct"] = (df_sweep["target_train_floor"] * 100).round().astype(int)
floors = [0, 20, 50, 80]
for m_key, label, color, marker, ls, lw in [
    ("HierEpi-Tobit (v7.5)", "HierEpi-Tobit (avGFP)", C_HIER, "o", "-", 2.0),
    ("Drop-Floor", "Drop-Floor (avGFP)", C_DROP, "s", "--", 1.8),
    ("KRR-RBF", "KRR-RBF (avGFP)", C_KRR, "^", "-.", 1.4),
]:
    sub = df_sweep[(df_sweep["dataset"] == "avGFP_n1500") & (df_sweep["method"] == m_key)].set_index("target_floor_pct").loc[floors]
    m = sub["spearman_mean"].values
    s = sub["spearman_std"].values
    ax.plot(floors, m, label=label, color=color, marker=marker, markersize=4.2, ls=ls, lw=lw)
    ax.fill_between(floors, m - s, m + s, color=color, alpha=0.15)

# Full 0/20/50/80% sweep on GB1-B
for m_key, label, color, marker, ls in [
    ("HierEpi-Tobit (v7.5)", "HierEpi-Tobit (GB1-B)", "#4E9A06", "D", ":"),
    ("Drop-Floor", "Drop-Floor (GB1-B)", "#CC0000", "x", ":"),
]:
    sub = df_sweep[(df_sweep["dataset"] == "GB1-B") & (df_sweep["method"] == m_key)].set_index("target_floor_pct").loc[floors]
    m = sub["spearman_mean"].values
    s = sub["spearman_std"].values
    ax.plot(floors, m, label=label, color=color, marker=marker, markersize=4.2, ls=ls, lw=1.4)

ax.axhline(0.0, color="#444444", lw=0.7, ls=":")
ax.annotate("Drop-Floor collapses\n($\\rho = -0.104$)", xy=(79.5, -0.108), xytext=(38, -0.215),
            fontsize=6.6, color=C_DROP, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_DROP, lw=0.8, connectionstyle="arc3,rad=0.12"))
ax.set_xticks(floors)
ax.set_xticklabels(["0%", "20%", "50%", "80%"])
ax.set_xlabel("Target Floor Censoring Severity")
ax.set_ylabel("Test Spearman $\\rho$ (3 seeds)")
ax.set_title("B. Artificial Floor Censoring Sweep", pad=6)
ax.set_ylim(-0.25, 0.88)
ax.grid(axis="y", alpha=0.25, lw=0.6)
ax.legend(frameon=False, loc="lower left", fontsize=6.3, bbox_to_anchor=(0.0, 0.01))

fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(OUT_DIR, "fig3_niche_and_censoring_boundary.pdf"), bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 4: Pairwise Epistasis Map Distortion (P2-2) + Floor Prevalence Audit (P1-3)
# ============================================================================
with open(os.path.join(BASE_UP, "p2_reanalysis_epistasis_shift.json")) as f:
    ep_data = json.load(f)["summary"]
df_prev14 = pd.read_csv(os.path.join(BASE_UP, "p1_dms_floor_prevalence.csv"))
# Deduplicate avGFP (n=1500 and n=5562 represent the same landscape)
df_prev14_u = df_prev14[df_prev14["dataset"] != "avGFP (n=1500)"].copy()
df_pg = pd.read_csv(os.path.join(BASE_UP, "p1_proteingym_multimutant_floor_audit.csv"))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: Pairwise Epistasis Variance Share (%) from verified merged P2-2
ax = axes[0]
ep_map = {r["dataset"]: r for r in ep_data}
ep_order = ["CR9114-H3", "PhoQ-A", "DHFR-folA-9nt"]
x_ep = np.arange(len(ep_order))
w = 0.25

vals_tobit = [ep_map[d]["epi_var_share_tobit"] * 100 for d in ep_order]
vals_naive = [ep_map[d]["epi_var_share_naive_unc"] * 100 for d in ep_order]
vals_drop  = [ep_map[d]["epi_var_share_drop_floor"] * 100 for d in ep_order]

b1 = ax.bar(x_ep - w, vals_tobit, width=w*0.92, color=C_HIER, edgecolor="#222", lw=0.4, label="HierEpi-Tobit")
b2 = ax.bar(x_ep,     vals_naive, width=w*0.92, color=C_NAIV, edgecolor="#222", lw=0.4, label="Naive-Uncens.")
b3 = ax.bar(x_ep + w, vals_drop,  width=w*0.92, color=C_DROP, edgecolor="#222", lw=0.4, label="Drop-Floor")

for bars in (b1, b2, b3):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.3)

ax.annotate("6.7$\\times$ inflation\n(Jaccard 0.24)", xy=(0.0, vals_naive[0] + 2.4), xytext=(0.28, 26.5),
            fontsize=6.4, color="#333333", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.7))
ax.annotate("Drop: 6.1$\\times$ atten.\n(Jaccard 0.49)", xy=(1 + w, vals_drop[1] + 2.8), xytext=(0.74, 15.8),
            fontsize=6.3, color=C_DROP, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_DROP, lw=0.7))
ax.annotate("Drop: 3.7% true flips\n(+11.7% zeroed)", xy=(2 + w, vals_drop[2] + 2.4), xytext=(1.38, 27.5),
            fontsize=6.3, color=C_DROP, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_DROP, lw=0.7))

ax.set_xticks(x_ep)
ax.set_xticklabels(["CR9114-H3\n(89% flr)", "PhoQ-A\n(64% flr)", "DHFR-9nt\n(93% flr)"])
ax.set_ylabel("Pairwise Deviation Variance Share (%)")
ax.set_title("A. Floor Preprocessing Distorts Epistasis Maps", pad=6)
ax.set_ylim(0, 36.5)
ax.grid(axis="y", alpha=0.25, lw=0.6)
ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=6.2, columnspacing=0.8, handletextpad=0.4)

# Panel B: Floor Prevalence — 14 Combinatorial Landscapes vs 69 ProteinGym Multi-Mutant Assays
ax = axes[1]
bins = [0, 5, 20, 50, 100.1]
bin_labels = ["<5%", "5–20%", "20–50%", ">50%"]

c14 = np.histogram(df_prev14_u["floor_frac"].values * 100, bins=bins)[0] / len(df_prev14_u) * 100
cpg = np.histogram(df_pg["exact_floor_frac"].values * 100, bins=bins)[0] / len(df_pg) * 100

xb = np.arange(len(bin_labels))
wb = 0.36
p1 = ax.bar(xb - wb/2, c14, width=wb*0.92, color=C_HIER, edgecolor="#222", lw=0.4, label="Combinatorial (n=14)")
p2 = ax.bar(xb + wb/2, cpg, width=wb*0.92, color="#8DA0CB", edgecolor="#222", lw=0.4, label="ProteinGym Multi (n=69)")

for bars in (p1, p2):
    for b in bars:
        h = b.get_height()
        if h > 0:
            ax.text(b.get_x() + b.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.6)

ax.set_xticks(xb)
ax.set_xticklabels(bin_labels)
ax.set_xlabel("Exact Detection-Floor Fraction")
ax.set_ylabel("Share of Datasets (%)")
ax.set_title("B. Floor Prevalence Across Benchmarks", pad=6)
ax.set_ylim(0, 108)
ax.grid(axis="y", alpha=0.25, lw=0.6)
ax.legend(frameon=False, loc="upper right", fontsize=6.9)

fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(OUT_DIR, "fig4_epistasis_shift_and_prevalence.pdf"), bbox_inches="tight")
plt.close(fig)

print("All 4 vector PDF figures generated successfully!")
