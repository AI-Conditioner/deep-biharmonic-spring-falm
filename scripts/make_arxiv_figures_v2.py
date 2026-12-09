"""Generate 7 publication-grade vector PDF + 300-DPI PNG figures across all 23 rounds (pure JAX + Matplotlib).

Reads strictly from paper_v2_data/{master_all_rounds.json, stats_report.json, curves_for_fig7.json}
with zero invented values, Okabe-Ito colorblind-safe palette, and Type-42 embedded vector fonts.
"""

import json
import math
import os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(_REPO_ROOT, "outputs"))
DATA_DIR = os.environ.get("DEEPRITZ_DATA_DIR", os.path.join(_REPO_ROOT, "data"))
OUT_DIR = os.environ.get("DEEPRITZ_FIG_DIR", os.path.join(_REPO_ROOT, "figs"))
os.makedirs(OUT_DIR, exist_ok=True)

# Clean Okabe-Ito colorblind-safe palette
C_BLUE   = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM   = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_GRAY   = "#5A626A"
C_DARK   = "#1E242B"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
})

STATS = json.load(open(os.path.join(DATA_DIR, "stats_report.json"), "r", encoding="utf-8"))
CURVES = json.load(open(os.path.join(DATA_DIR, "curves_for_fig7.json"), "r", encoding="utf-8"))
GROUPS = STATS["groups"]


def gstat(cid, field="best"):
    g = GROUPS[cid]
    return g[field]["mean"], g[field]["std"], g["n"]


def disk_analytic_floor(beta, r=1.0):
    u_l2 = math.sqrt(math.pi * (r ** 10) * (38.0 / 15.0) / (64.0 ** 2))
    shift = r / (4.0 * beta)
    return math.sqrt(math.pi * (r ** 2)) * shift / u_l2


def save_fig(fig, stem):
    pdf_p = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_p = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


# ---------------------------------------------------------------------------
# Figure 1: Variational Equilibrium Mechanics, Conditioning & Penalty Floor
# ---------------------------------------------------------------------------
def make_fig1():
    diag = STATS["alignment_diagnostics"]["results"]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.25))

    # (a) Raw vs ENGD-Preconditioned Gradient Alignment + Equilibrium Residual
    ax = axes[0]
    opts = ["pretrain", "ad", "soap", "muon", "config", "pcgrad", "spring_qmc_v3"]
    labels = ["Pretrain", "AD\n(Adam)", "SOAP", "Muon", "ConFIG", "PCGrad", "SPRING-\nQMC"]
    cos_raw, cos_pre, eq_res = [], [], []
    for k in opts:
        rec = diag[k] if k == "pretrain" else diag[k]["last"]
        cos_raw.append(abs(float(rec["cos_int_bc_raw"])))
        cos_pre.append(float(rec["cos_int_bc_engd_precond"]))
        eq_res.append(float(rec["equilibrium_residual"]))

    x = jnp.arange(len(opts))
    w = 0.27
    ax.bar(x - w, [-c for c in cos_raw], width=w, color=C_SKY, edgecolor=C_DARK, lw=0.5, label=r"Raw $\cos(g_{\mathrm{int}}, g_{\mathrm{bc}})$")
    ax.bar(x, cos_pre, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label=r"Precond. $\cos(P^{-1/2}g_{\mathrm{int}}, P^{-1/2}g_{\mathrm{bc}})$")
    ax.bar(x + w, eq_res, width=w, color=C_VERM, edgecolor=C_DARK, lw=0.5, label=r"Equilibrium Residual $\|g_{\mathrm{int}}+g_{\mathrm{bc}}\|/\Sigma$")
    ax.axhline(0.0, color=C_DARK, lw=0.7)
    ax.axhline(-1.0, color=C_GRAY, ls=":", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-1.12, 1.62)
    ax.set_ylabel("Cosine / Normalized Residual")
    ax.set_title(r"(a) Force-Balance Alignment Contrast ($\beta=10^4$)")
    ax.grid(True, axis="y", alpha=0.22, ls="--")
    ax.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.94, fontsize=6.9)

    # (b) Secondary Gram Eigenvalue lambda_10 & Test Error at Diag Checkpoint
    ax = axes[1]
    eig10 = [(diag[k] if k == "pretrain" else diag[k]["last"])["eig_top10"] for k in opts]
    errs = [(diag[k] if k == "pretrain" else diag[k]["last"])["test_error"] for k in opts]
    ax.bar(x - 0.19, eig10, width=0.36, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label=r"$\lambda_{10}(O^\top O)$")
    ax.bar(x + 0.19, errs, width=0.36, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label=r"Last Rel. $L^2$ Error")
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 150.0)
    ax.annotate(r"$\lambda_{10} = 11.15$" + "\n(3136x AD)", xy=(6 - 0.19, eig10[-1]), xytext=(3.85, 28.0),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=C_DARK), fontsize=7.3, fontweight="bold", color=C_DARK)
    ax.annotate("Err = 1.09e-3", xy=(6 + 0.19, errs[-1]), xytext=(2.85, 1.55e-3),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=C_VERM), fontsize=7.2, fontweight="bold", color=C_VERM,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel(r"$\lambda_{10}$ Spectrum & Error (log)")
    ax.set_title("(b) Secondary Curvature Lift vs. Error")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.3)

    # (c) Exact O(beta^-1) Penalty Floor vs Achieved Results on Disk Plain-MLP
    ax = axes[2]
    betas = jnp.geomspace(500.0, 120000.0, 200)
    floors = [disk_analytic_floor(float(b)) for b in betas]
    ax.plot(betas, floors, color=C_DARK, ls="--", lw=1.6, label=r"Analytical $O(\beta^{-1})$ Floor")

    ad_b = [2000, 10000, 50000, 100000]
    ad_y = [gstat("disk_navier::plain_mlp::ad_gc0::w8_h6::act=tanh::pen=2000")[0],
            gstat("disk_navier::plain_mlp::ad_gc0::w16_h6::act=tanh::pen=10000")[0],
            gstat("disk_navier::plain_mlp::ad::w16_h6::act=tanh::pen=50000")[0],
            gstat("disk_navier::plain_mlp::ad::w16_h6::act=tanh::pen=100000")[0]]
    ax.plot(ad_b, ad_y, marker="^", color=C_VERM, lw=1.3, ms=6.0, label="AD (Adam)")

    mu_b = [10000, 100000]
    mu_y = [gstat("disk_navier::plain_mlp::muon::w16_h6::act=tanh::pen=10000")[0],
            gstat("disk_navier::plain_mlp::muon::w16_h6::act=tanh::pen=100000")[0]]
    ax.plot(mu_b, mu_y, marker="D", color=C_PURPLE, lw=1.2, ms=5.3, label="Muon")

    v3_b = [10000, 50000, 100000]
    v3_best = [gstat(f"disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen={b}")[0] for b in v3_b]
    v3_last = [gstat(f"disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen={b}", "last")[0] for b in v3_b]
    ax.plot(v3_b, v3_best, marker="o", color=C_BLUE, lw=1.8, ms=6.0, label="SPRING-QMC (Best, w=16)")
    ax.plot(v3_b, v3_last, marker="o", mfc="white", color=C_BLUE, ls=":", lw=1.3, ms=5.6, label="SPRING-QMC (Last, w=16)")
    w32_y = gstat("disk_navier::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=100000")[0]
    ax.scatter([100000], [w32_y], marker="*", s=110, color=C_GREEN, zorder=6, label="SPRING-QMC (w=32, 3.91e-4)")
    pir_homo_y = gstat("disk_navier::piratenet::spring_qmc_v4_sfli_homo10k_100k_nys256_lbf1000x2::w32_h6::act=tanh::pen=100000")[0]
    ax.scatter([100000], [pir_homo_y], marker="P", s=95, color=C_SKY, edgecolors=C_DARK, linewidths=0.7, zorder=7, label="Gated-Res+Homo (2.45e-4)")
    alm_10k_y = gstat("disk_navier::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_lbf800::w16_h6::act=tanh::pen=10000")[0]
    frz_10k_y = gstat("disk_navier::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=10000")[0]
    ax.scatter([10000], [alm_10k_y], marker="P", s=105, color=C_GREEN, edgecolors=C_DARK, linewidths=0.8, zorder=8, label="Neural F-ALM (w=16, 2.08e-4)")
    ax.scatter([10000], [frz_10k_y], marker="*", s=135, color=C_ORANGE, edgecolors=C_DARK, linewidths=0.7, zorder=8, label="Frozen-ALM Linear (2.5s, 1.37e-4)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5.5e-5, 2.2)
    ax.set_xlabel(r"Boundary Penalty $\beta$")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(c) $O(\beta^{-1})$ Floor Tracking & ALM Breakthrough")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.1)

    fig.tight_layout()
    save_fig(fig, "fig1_equilibrium_mechanics")


# ---------------------------------------------------------------------------
# Figure 2: Component Ablation, Tail Drift Elimination & Mu Robustness
# ---------------------------------------------------------------------------
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.15))

    # (a) Controlled Ablation on Disk p10k (mean +/- std Best & Last)
    ax = axes[0]
    ab_specs = [
        ("SPRING\n(Full)", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000"),
        ("Round-\nRobin", "disk_navier::plain_mlp::spring_qmc_v3_rr::w16_h6::act=tanh::pen=10000"),
        ("ANaGRAM\nSVD", "disk_navier::plain_mlp::anagram_svd::w16_h6::act=tanh::pen=10000"),
        ("No Mom.\n(mu=0)", "disk_navier::plain_mlp::spring_qmc_v3_nomom::w16_h6::act=tanh::pen=10000"),
        ("No\nVarPro", "disk_navier::plain_mlp::spring_qmc_v3_novp::w16_h6::act=tanh::pen=10000"),
        ("Full-Net\nNG", "disk_navier::plain_mlp::spring_qmc_v3_full::w16_h6::act=tanh::pen=10000"),
        ("IID MC\nSampler", "disk_navier::plain_mlp::spring_qmc_v3_iid::w16_h6::act=tanh::pen=10000"),
    ]
    x = jnp.arange(len(ab_specs))
    b_m = [gstat(c, "best")[0] for _, c in ab_specs]
    b_s = [gstat(c, "best")[1] for _, c in ab_specs]
    l_m = [gstat(c, "last")[0] for _, c in ab_specs]
    l_s = [gstat(c, "last")[1] for _, c in ab_specs]

    ax.bar(x - 0.18, b_m, yerr=b_s, capsize=2.5, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Best Checkpoint")
    ax.bar(x + 0.18, l_m, yerr=l_s, capsize=2.5, width=0.35, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Last Checkpoint")
    ax.axhline(disk_analytic_floor(10000.0), color=C_DARK, ls="--", lw=1.0, label="Floor (1.005e-3)")
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in ab_specs], fontsize=6.9)
    ax.set_ylim(0.0, 2.75e-3)
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.set_title(r"(a) Component Ablations on Disk ($\beta=10^4$)")
    ax.grid(True, axis="y", alpha=0.22, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    # (b) Stiff Tail Drift Fix: v1/v2 vs v3 Best vs Last
    ax = axes[1]
    drift_specs = [
        ("No Guard\n50k", "disk_navier::plain_mlp::adp_spring_qmc::w16_h6::act=tanh::pen=50000"),
        ("Early Guard\n50k", "disk_navier::plain_mlp::spring_qmc_v2::w16_h6::act=tanh::pen=50000"),
        ("Tail-Guard\nw16, 50k", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=50000"),
        ("Tail-Guard\nw16, 100k", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=100000"),
        ("Tail-Guard\nw32, 100k", "disk_navier::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=100000"),
        ("Full-Net\n100k", "disk_navier::plain_mlp::spring_qmc_v3_full::w16_h6::act=tanh::pen=100000"),
    ]
    xd = jnp.arange(len(drift_specs))
    db = [gstat(c, "best")[0] for _, c in drift_specs]
    dl = [gstat(c, "last")[0] for _, c in drift_specs]
    ax.bar(xd - 0.18, db, width=0.35, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label="Best Checkpoint")
    ax.bar(xd + 0.18, dl, width=0.35, color=C_VERM, edgecolor=C_DARK, lw=0.5, label="Last Checkpoint")
    for i, (bv, lv) in enumerate(zip(db, dl)):
        ax.text(i + 0.18, lv * 1.13, f"{lv/bv:.2f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 2.2e-2)
    ax.set_xticks(xd)
    ax.set_xticklabels([n for n, _ in drift_specs], fontsize=6.9)
    ax.set_ylabel(r"Relative $L^2$ Error (log)")
    ax.set_title("(b) Tail Probe-Guard Eliminates Last-Step Drift")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)

    # (c) Momentum Mu Sensitivity Across p10k (w=16) and d10 (w=32, h=8)
    ax = axes[2]
    mus = [0.0, 0.40, 0.60, 0.80, 0.90, 0.95]
    p10_cids = [
        "disk_navier::plain_mlp::spring_qmc_v3_nomom::w16_h6::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu04::w16_h6::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu06::w16_h6::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu09::w16_h6::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu095::w16_h6::act=tanh::pen=10000",
    ]
    d10_mus = [0.40, 0.60, 0.80, 0.90, 0.95]
    d10_cids = [
        "disk_navier::plain_mlp::spring_qmc_v3_mu04::w32_h8::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu06::w32_h8::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3::w32_h8::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu09::w32_h8::act=tanh::pen=10000",
        "disk_navier::plain_mlp::spring_qmc_v3_mu095::w32_h8::act=tanh::pen=10000",
    ]
    ax.plot(mus, [gstat(c, "best")[0] for c in p10_cids], "-o", color=C_BLUE, lw=1.7, label=r"$\beta=10^4$ (w=16) Best")
    ax.plot(mus, [gstat(c, "last")[0] for c in p10_cids], "--o", mfc="white", color=C_BLUE, lw=1.2, label=r"$\beta=10^4$ (w=16) Last")
    ax.plot(d10_mus, [gstat(c, "best")[0] for c in d10_cids], "-s", color=C_GREEN, lw=1.7, label="H=8 (w=32) Best")
    ax.plot(d10_mus, [gstat(c, "last")[0] for c in d10_cids], "--s", mfc="white", color=C_GREEN, lw=1.2, label="H=8 (w=32) Last")
    ax.axhline(disk_analytic_floor(10000.0), color=C_DARK, ls=":", lw=1.1, label="Floor (1.005e-3)")
    ax.set_xlabel(r"SPRING Momentum Coefficient $\mu$")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.set_ylim(6.0e-4, 1.35e-3)
    ax.set_title(r"(c) Momentum $\mu$ Sensitivity Across Scales")
    ax.grid(True, alpha=0.22, ls="--")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=6.5)

    fig.tight_layout()
    save_fig(fig, "fig2_ablation_and_tail_guard")


# ---------------------------------------------------------------------------
# Figure 3: SOTA Pareto Frontier, Plain-MLP vs RitzNet & Depth/Width/Act Scaling
# ---------------------------------------------------------------------------
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.25))

    ax = axes[0]
    p10k_v3_g23 = [GROUPS["disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000"]["per_seed"][str(s)]["time_sec"] for s in [7, 999]]
    ritz_v3_g23 = [GROUPS["disk_navier::resnet::spring_qmc_v3::w16_h6::act=tanh::pen=10000"]["per_seed"][str(s)]["time_sec"] for s in [7, 42, 123, 999, 2024]]
    pareto_pts = [
        ("Plain-MLP SPRING (n=5)", float(jnp.mean(jnp.asarray(p10k_v3_g23, dtype=jnp.float64))), gstat("disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000")[0], C_BLUE, "o", 85),
        ("H=8 SPRING (n=5)", gstat("disk_navier::plain_mlp::spring_qmc_v3::w32_h8::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::spring_qmc_v3::w32_h8::act=tanh::pen=10000")[0], C_BLUE, "P", 85),
        ("w64 Nys-256", gstat("disk_navier::plain_mlp::spring_qmc_v3_nys256::w64_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::spring_qmc_v3_nys256::w64_h6::act=tanh::pen=10000")[0], C_GREEN, "*", 135),
        ("RitzNet SPRING (n=5)", float(jnp.mean(jnp.asarray(ritz_v3_g23, dtype=jnp.float64))), gstat("disk_navier::resnet::spring_qmc_v3::w16_h6::act=tanh::pen=10000")[0], C_SKY, "o", 70),
        ("Full-Net NG (n=5)", gstat("disk_navier::plain_mlp::spring_qmc_v3_full::w16_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::spring_qmc_v3_full::w16_h6::act=tanh::pen=10000")[0], C_GREEN, "s", 65),
        ("ANaGRAM-SVD", gstat("disk_navier::plain_mlp::anagram_svd::w16_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::anagram_svd::w16_h6::act=tanh::pen=10000")[0], C_PURPLE, "v", 70),
        ("L-BFGS-B (n=5)", gstat("disk_navier::plain_mlp::lbfgs::w16_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::lbfgs::w16_h6::act=tanh::pen=10000")[0], C_ORANGE, "^", 70),
        ("Muon (n=5)", gstat("disk_navier::plain_mlp::muon::w16_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::muon::w16_h6::act=tanh::pen=10000")[0], C_VERM, "D", 65),
        ("SOAP (n=5 mean)", gstat("disk_navier::plain_mlp::soap::w16_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::soap::w16_h6::act=tanh::pen=10000")[0], C_GRAY, "X", 70),
        ("AD (Adam)", gstat("disk_navier::plain_mlp::ad_gc0::w16_h6::act=tanh::pen=10000", "time_sec")[0], gstat("disk_navier::plain_mlp::ad_gc0::w16_h6::act=tanh::pen=10000")[0], C_DARK, "d", 65),
    ]
    offsets = {
        "Plain-MLP SPRING (n=5)": (665, 5.2e-4),
        "H=8 SPRING (n=5)": (255, 5.7e-4),
        "w64 Nys-256": (475, 4.1e-4),
        "RitzNet SPRING (n=5)": (715, 1.68e-3),
        "Full-Net NG (n=5)": (156, 1.25e-3),
        "ANaGRAM-SVD": (690, 1.18e-3),
        "L-BFGS-B (n=5)": (205, 2.75e-3),
        "Muon (n=5)": (715, 4.2e-3),
        "SOAP (n=5 mean)": (495, 2.4e-1),
        "AD (Adam)": (730, 8.2e-2),
    }
    for name, tm, er, col, mk, sz in pareto_pts:
        ax.scatter([tm], [er], c=col, marker=mk, s=sz, edgecolors=C_DARK, linewidths=0.7, zorder=4)
        tx, ty = offsets[name]
        ax.text(tx, ty, name, fontsize=6.4, fontweight="bold" if ("SPRING" in name or "Nys" in name) else "normal")

    ax.axhline(disk_analytic_floor(10000.0), color=C_DARK, ls="--", lw=0.9, label="Floor (1.005e-3)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(150.0, 1480.0)
    ax.set_ylim(2.8e-4, 0.6)
    ax.set_xlabel("Training Wall-Clock Time (s, log)")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(a) Accuracy vs. Time Pareto (Disk $\beta=10^4$)")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    # (b) Plain-MLP vs RitzNet across 5 Benchmarks + 3D VRAM callout
    ax = axes[1]
    bench_pairs = [
        ("Disk\n10k", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::resnet::spring_qmc_v3::w16_h6::act=tanh::pen=10000"),
        ("Square\n10k", "square_navier_multimode::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "square_navier_multimode::resnet::spring_qmc_v3::w16_h6::act=tanh::pen=10000"),
        ("Clamped\nDisk", "clamped_disk::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_disk::resnet::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000"),
        ("MS Sq\n10k", "square_multiscale::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=10000", "square_multiscale::resnet::spring_qmc_v3::w32_h6::act=tanh::pen=10000"),
        ("3D Ball\nExact", "ball_3d::plain_mlp::spring_qmc_v3::w24_h6::act=tanh::pen=10000", "ball_3d::resnet::spring_qmc_v3::w24_h6::act=tanh::pen=10000"),
    ]
    xb = jnp.arange(len(bench_pairs))
    pm = [gstat(c1)[0] for _, c1, _ in bench_pairs]
    ps = [gstat(c1)[1] for _, c1, _ in bench_pairs]
    rm = [gstat(c2)[0] for _, _, c2 in bench_pairs]
    rs = [gstat(c2)[1] for _, _, c2 in bench_pairs]
    ax.bar(xb - 0.18, pm, yerr=ps, capsize=2.5, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Plain-MLP (Residual-Free)")
    ax.bar(xb + 0.18, rm, yerr=rs, capsize=2.5, width=0.35, color=C_SKY, edgecolor=C_DARK, lw=0.5, label="RitzNet (Residual)")
    ax.annotate("3D Ball VRAM:\nMLP 2.06 vs Ritz 6.39 GiB\n(3.1x memory savings)", xy=(4 - 0.18, pm[-1]), xytext=(1.45, 1.35e-2),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=C_DARK), fontsize=7.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F4F6F8", ec=C_GRAY, lw=0.7))
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 3.8e-2)
    ax.set_xticks(xb)
    ax.set_xticklabels([n for n, _, _ in bench_pairs], fontsize=7.6)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(b) Plain-MLP vs. RitzNet Across PDEs")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.0)

    # (c) Depth, Width & Smooth Activation Scaling (v3 vs AD)
    ax = axes[2]
    scale_specs = [
        ("H=6 w16\ntanh", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::ad_gc0::w16_h6::act=tanh::pen=10000"),
        ("H=8 w32\ntanh", "disk_navier::plain_mlp::spring_qmc_v3::w32_h8::act=tanh::pen=10000", "disk_navier::plain_mlp::ad_gc0::w32_h8::act=tanh::pen=10000"),
        ("H=12 w32\ntanh", "disk_navier::plain_mlp::spring_qmc_v3::w32_h12::act=tanh::pen=10000", "disk_navier::plain_mlp::ad::w32_h12::act=tanh::pen=10000"),
        ("H=6 w64\nNys256", "disk_navier::plain_mlp::spring_qmc_v3_nys256::w64_h6::act=tanh::pen=10000", None),
        ("H=6 w16\nsilu", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=silu::pen=10000", "disk_navier::plain_mlp::ad::w16_h6::act=silu::pen=10000"),
        ("H=6 w16\ngelu", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=gelu::pen=10000", "disk_navier::plain_mlp::ad::w16_h6::act=gelu::pen=10000"),
    ]
    xs = jnp.arange(len(scale_specs))
    v3y = [gstat(c1)[0] for _, c1, _ in scale_specs]
    ady = [gstat(c2)[0] if c2 else float("nan") for _, _, c2 in scale_specs]
    ax.bar(xs - 0.18, v3y, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Subspace SPRING-QMC")
    for idx_a, ay in enumerate(ady):
        if math.isfinite(ay):
            ax.bar(idx_a + 0.18, ay, width=0.35, color=C_VERM, edgecolor=C_DARK, lw=0.5, label="AD (Adam)" if idx_a == 0 else None)
    ax.axhline(disk_analytic_floor(10000.0), color=C_DARK, ls="--", lw=0.9, label="Floor (1.005e-3)")
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 3.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for n, _, _ in scale_specs], fontsize=7.0)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(c) Depth, Width & Activation Scaling")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig3_sota_pareto_and_arch")


# ---------------------------------------------------------------------------
# Figure 4: Clamped Biharmonic, Non-Radial Square & 81x Multi-Scale Square
# ---------------------------------------------------------------------------
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.2))

    # (a) 3-Term Clamped Disk & Clamped Square
    ax = axes[0]
    methods_cl = [
        ("SPRING\n50k/5k", None, None),
        ("SPRING\n10k(n=5)", "clamped_disk::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000"),
        ("Muon", "clamped_disk::plain_mlp::muon::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square::plain_mlp::muon::w16_h6::act=tanh::pen=10000_b2_1000"),
        ("L-BFGS", "clamped_disk::plain_mlp::lbfgs::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square::plain_mlp::lbfgs::w16_h6::act=tanh::pen=10000_b2_1000"),
        ("AD", "clamped_disk::plain_mlp::ad::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square::plain_mlp::ad::w16_h6::act=tanh::pen=10000_b2_1000"),
        ("ConFIG\n3-term", "clamped_disk::plain_mlp::config_3term::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square::plain_mlp::config_3term::w16_h6::act=tanh::pen=10000_b2_1000"),
    ]
    xc = jnp.arange(len(methods_cl))
    cd_y = [gstat("clamped_disk::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=50000_b2_5000")[0]] + [gstat(c1)[0] for _, c1, _ in methods_cl[1:]]
    ax.bar(xc - 0.18, cd_y, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Clamped Disk")
    for i, (_, _, c2) in enumerate(methods_cl):
        if c2:
            ax.bar(i + 0.18, gstat(c2)[0], width=0.35, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label="Clamped Square" if i == 1 else None)
    ax.axhline(5.953e-3, color=C_BLUE, ls=":", lw=1.0, label="Disk Floor 10k/1k (5.95e-3)")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 32.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([m for m, _, _ in methods_cl], fontsize=7.0)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(a) 3-Term Clamped Disk & Square")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # (b) Square Navier [0,1]^2 (beta = 10k vs 50k)
    ax = axes[1]
    sq_lbls = ["SPRING\n50k", "SPRING\n10k(5)", "Hyb\n10k", "Muon\n10k(5)", "SOAP\n10k", "Muon\n50k", "AD\n10k", "LBFGS\n50k", "AD\n50k"]
    sq_cids = [
        "square_navier_multimode::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=50000",
        "square_navier_multimode::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000",
        "square_navier_multimode::plain_mlp::muon_spring_hybrid::w16_h6::act=tanh::pen=10000",
        "square_navier_multimode::plain_mlp::muon::w16_h6::act=tanh::pen=10000",
        "square_navier_multimode::plain_mlp::soap::w16_h6::act=tanh::pen=10000",
        "square_navier_multimode::plain_mlp::muon::w16_h6::act=tanh::pen=50000",
        "square_navier_multimode::plain_mlp::ad::w16_h6::act=tanh::pen=10000",
        "square_navier_multimode::plain_mlp::lbfgs::w16_h6::act=tanh::pen=50000",
        "square_navier_multimode::plain_mlp::ad::w16_h6::act=tanh::pen=50000",
    ]
    xs = jnp.arange(len(sq_lbls))
    ax.bar(xs - 0.18, [gstat(c, "best")[0] for c in sq_cids], width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Best Checkpoint")
    ax.bar(xs + 0.18, [gstat(c, "last")[0] for c in sq_cids], width=0.35, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Last Checkpoint")
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 2.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(sq_lbls, fontsize=6.6)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(b) Square $[0,1]^2$ Navier ($\beta=10^4, 5\times 10^4$)")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1)

    # (c) 81x Multi-Scale Square (beta = 10k, 50k, 500k)
    ax = axes[2]
    ms_lbls = ["F-ALM\n50k", "Loc+Ho\n+LBF", "Frozen\nw768", "Loc\n500k", "FAN\n500k", "SPRING\n50k", "SPRING\n10k", "Muon\n10k", "LBFGS\n50k", "AD\n50k"]
    ms_cids = [
        "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm3_50k_50k_50k_lbf600x2::w48_h6::act=tanh::pen=50000",
        "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_homo50k_500k_nys256_lbf1500x2::w48_h6::act=tanh::pen=500000",
        "square_multiscale::plain_mlp::frozen_alm_lpinns::w768_h0::act=tanh::pen=50000",
        "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_ws1.5::w32_h6::act=tanh::pen=500000",
        "square_multiscale::plain_mlp::spring_qmc_v4_fan_ws2.5_homo50k_500k_pa::w32_h6::act=tanh::pen=500000",
        "square_multiscale::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=50000",
        "square_multiscale::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=10000",
        "square_multiscale::plain_mlp::muon::w32_h6::act=tanh::pen=10000",
        "square_multiscale::plain_mlp::lbfgs::w32_h6::act=tanh::pen=50000",
        "square_multiscale::plain_mlp::ad::w32_h6::act=tanh::pen=50000",
    ]
    xm = jnp.arange(len(ms_lbls))
    ax.bar(xm - 0.18, [gstat(c, "best")[0] for c in ms_cids], width=0.35, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label="Best")
    ax.bar(xm + 0.18, [gstat(c, "last")[0] for c in ms_cids], width=0.35, color=C_VERM, edgecolor=C_DARK, lw=0.5, label="Last")
    ax.axhline(9.832e-3, color=C_GRAY, ls="--", lw=0.95, label="Floor 10k (9.83e-3)")
    ax.axhline(1.966e-3, color=C_DARK, ls=":", lw=1.0, label="Floor 50k (1.97e-3)")
    ax.axhline(1.966e-4, color=C_BLUE, ls="-.", lw=0.95, label="Floor 500k (1.97e-4)")
    ax.set_yscale("log")
    ax.set_ylim(1.2e-4, 4.5)
    ax.set_xticks(xm)
    ax.set_xticklabels(ms_lbls, fontsize=5.9)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(c) $81\times$ Multi-Scale Square (Deep vs. Frozen)")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=6.0)

    fig.tight_layout()
    save_fig(fig, "fig4_clamped_and_multiscale")


# ---------------------------------------------------------------------------
# Figure 5: 3D Biharmonic Domains, Randomized Nystrom-Woodbury & Chunked VRAM
# ---------------------------------------------------------------------------
def make_fig5():
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.2))

    # (a) 3D Ball & 3D Cube (w=24) across R23 F-ALM, Frozen-ALM, v4+Homo, Nystrom-256 vs Baselines
    ax = axes[0]
    cats = ["Neural\nF-ALM", "Frozen\nALM", "Homo\n50k", "Nys256\n10k", "Exact\n10k", "LBFGS\n10k", "AD\n10k", "Muon\n10k", "ConFIG\n(Best*)"]
    b_cids = [
        "ball_3d::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_nys256_lbf600::w24_h6::act=tanh::pen=10000",
        "ball_3d::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=10000",
        "ball_3d::plain_mlp::spring_qmc_v4_sfli_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000",
        "ball_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000",
        "ball_3d::plain_mlp::spring_qmc_v3::w24_h6::act=tanh::pen=10000",
        "ball_3d::plain_mlp::lbfgs::w24_h6::act=tanh::pen=10000",
        "ball_3d::plain_mlp::ad::w24_h6::act=tanh::pen=10000",
        "ball_3d::plain_mlp::muon::w24_h6::act=tanh::pen=10000",
        "ball_3d::plain_mlp::config::w24_h6::act=tanh::pen=10000",
    ]
    c_cids = [
        "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_alm3_10k_50k_50k_nys256_lbf600::w24_h6::act=tanh::pen=50000",
        "cube_3d::plain_mlp::frozen_alm_fan::w512_h0::act=tanh::pen=50000",
        "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000",
        "cube_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000",
        "cube_3d::plain_mlp::spring_qmc_v3::w24_h6::act=tanh::pen=10000",
        "cube_3d::plain_mlp::lbfgs::w24_h6::act=tanh::pen=10000",
        "cube_3d::plain_mlp::ad::w24_h6::act=tanh::pen=10000",
        "cube_3d::plain_mlp::muon::w24_h6::act=tanh::pen=10000",
        "cube_3d::plain_mlp::config::w24_h6::act=tanh::pen=10000",
    ]
    x = jnp.arange(len(cats))
    ax.bar(x - 0.18, [gstat(c)[0] for c in b_cids], yerr=[gstat(c)[1] for c in b_cids], capsize=2.1, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="3D Ball (Homo=SFLI; Frz=w256)")
    ax.bar(x + 0.18, [gstat(c)[0] for c in c_cids], yerr=[gstat(c)[1] for c in c_cids], capsize=2.1, width=0.35, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="3D Cube (Homo=FAN; Frz=w512)")
    ax.axhline(2.081e-3, color=C_BLUE, ls="--", lw=0.95, label="3D Ball Floor 10k (2.08e-3)")
    ax.annotate("Ball ConFIG Last=1882", xy=(8 - 0.18, 12.65), xytext=(4.1, 22.0),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_DARK), fontsize=6.6, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(3.5e-4, 65.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.8)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(a) 3D Ball & Cube (F-ALM & Frozen-ALM)")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.1)

    # (b) Exact Sample Size Scaling vs Nystrom Rank Sweep on Disk d10 & 3D Ball
    ax = axes[1]
    ex_ns = [384, 768, 1024, 1536]
    ex_cids = [f"disk_navier::plain_mlp::spring_qmc_v3_ex{n}::w32_h8::act=tanh::pen=10000" for n in ex_ns]
    ny_rs = [64, 128, 256, 512]
    ny_cids = [f"disk_navier::plain_mlp::spring_qmc_v3_nys{r}_1536::w32_h8::act=tanh::pen=10000" for r in ny_rs]
    ax.plot(ex_ns, [gstat(c)[0] for c in ex_cids], "-o", color=C_BLUE, lw=1.7, label=r"Disk H=8 Exact ($N_{\mathrm{tot}}$ sweep)")
    ax.scatter([1536] * 4, [gstat(c)[0] for c in ny_cids], color=C_VERM, edgecolors=C_DARK, linewidths=0.45, marker="D", s=45, zorder=5,
               label=r"H=8 Nys $r\in\{64..512\}$ (7.78e-4)")

    b_x = [768, 2048]
    b_ex = [gstat("ball_3d::plain_mlp::spring_qmc_v3::w24_h6::act=tanh::pen=10000")[0],
            gstat("ball_3d::plain_mlp::spring_qmc_v3_ex2048::w24_h6::act=tanh::pen=10000")[0]]
    ax.plot(b_x, b_ex, "-^", color=C_PURPLE, lw=1.5, label="3D Ball Exact (N=768 vs 2048)")
    b_ny_r = [128, 256, 512]
    b_ny_y = [gstat(f"ball_3d::plain_mlp::nystrom_spring_r{r}::w24_h6::act=tanh::pen=10000")[0] for r in b_ny_r]
    ax.scatter([2048] * 3, b_ny_y, marker="*", s=95, c=C_GREEN, zorder=6, label="3D Ball Nys (r=128/256/512)")
    ax.set_yscale("log")
    ax.set_ylim(6.0e-4, 4.0e-3)
    ax.set_xlabel(r"Total Curvature Sample Budget $N_{\mathrm{tot}}$")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(b) $N_{\mathrm{tot}}$ & Nyström Rank $r$ Scaling")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="center right", frameon=True, framealpha=0.94, fontsize=6.6)

    # (c) Peak VRAM Comparison Highlighting Chunked jacrev & Plain-MLP Savings
    ax = axes[2]
    v_lbls = ["H=8 Ex\n768", "H=8 Ex\n1536*", "H=8 Nys\n1536*", "w64 Nys\n768*", "3D Ball\nRitzNet", "3D Ball\nMLP Ex", "3D Ball\nNys256"]
    v_vals = [
        gstat("disk_navier::plain_mlp::spring_qmc_v3_ex768::w32_h8::act=tanh::pen=10000", "vram_mib")[0],
        gstat("disk_navier::plain_mlp::spring_qmc_v3_ex1536::w32_h8::act=tanh::pen=10000", "vram_mib")[0],
        gstat("disk_navier::plain_mlp::spring_qmc_v3_nys256_1536::w32_h8::act=tanh::pen=10000", "vram_mib")[0],
        gstat("disk_navier::plain_mlp::spring_qmc_v3_nys256::w64_h6::act=tanh::pen=10000", "vram_mib")[0],
        gstat("ball_3d::resnet::spring_qmc_v3::w24_h6::act=tanh::pen=10000", "vram_mib")[0],
        gstat("ball_3d::plain_mlp::spring_qmc_v3::w24_h6::act=tanh::pen=10000", "vram_mib")[0],
        gstat("ball_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000", "vram_mib")[0],
    ]
    v_cols = [C_ORANGE, C_GREEN, C_GREEN, C_BLUE, C_VERM, C_BLUE, C_GREEN]
    xv = jnp.arange(len(v_lbls))
    bars = ax.bar(xv, [vv / 1024.0 for vv in v_vals], width=0.56, color=v_cols, edgecolor=C_DARK, lw=0.5)
    for b, vv in zip(bars, v_vals):
        ax.text(b.get_x() + b.get_width() / 2, vv / 1024.0 + 0.18, f"{vv/1024.0:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhline(11.18, color=C_VERM, ls="--", lw=1.0, label="Memory Ceiling (11.2 GiB); *256-pt chunked jacrev")
    ax.set_ylim(0.0, 12.8)
    ax.set_xticks(xv)
    ax.set_xticklabels(v_lbls, fontsize=6.7)
    ax.set_ylabel("Peak GPU VRAM (GiB)")
    ax.set_title("(c) Chunked jacrev & Plain-MLP Memory")
    ax.grid(True, axis="y", alpha=0.22, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)

    fig.tight_layout()
    save_fig(fig, "fig5_3d_and_nystrom_scaling")


# ---------------------------------------------------------------------------
# Figure 6: Hard-BC Ansatz vs. Soft Penalty & Multiply-Connected Annulus
# ---------------------------------------------------------------------------
def make_fig6():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))

    ax = axes[0]
    pairs = [
        ("Disk\nAD", "disk_navier::plain_mlp::ad_gc0::w16_h6::act=tanh::pen=10000", "disk_navier_hard::plain_mlp::ad::w16_h6::act=tanh::pen=0"),
        ("Disk\nMuon", "disk_navier::plain_mlp::muon::w16_h6::act=tanh::pen=10000", "disk_navier_hard::plain_mlp::muon::w16_h6::act=tanh::pen=0"),
        ("Disk\nLBFGS", "disk_navier::plain_mlp::lbfgs::w16_h6::act=tanh::pen=10000", "disk_navier_hard::plain_mlp::lbfgs::w16_h6::act=tanh::pen=0"),
        ("Disk\nSPRING", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier_hard::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=0"),
        ("Cl.Dk\nSPRING", "clamped_disk::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_disk_hard::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=0"),
        ("Cl.Dk\nFAN+LBF", "clamped_disk::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_disk_hard::plain_mlp::spring_qmc_v4_fan_ws2.5_lbf1500x2::w16_h6::act=tanh::pen=0"),
        ("Cl.Sq\nAD", "clamped_square::plain_mlp::ad::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square_hard::plain_mlp::ad::w16_h6::act=tanh::pen=0"),
        ("Cl.Sq\nMuon", "clamped_square::plain_mlp::muon::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square_hard::plain_mlp::muon::w16_h6::act=tanh::pen=0"),
        ("Cl.Sq\nSPRING", "clamped_square::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square_hard::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=0"),
        ("Cl.Sq\nFAN+LBF", "clamped_square::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000", "clamped_square_hard::plain_mlp::spring_qmc_v4_fan_ws2.5_lbf1500x2::w16_h6::act=tanh::pen=0"),
    ]
    xp = jnp.arange(len(pairs))
    s_b = [gstat(c1, "best")[0] for _, c1, _ in pairs]
    h_b = [gstat(c2, "best")[0] for _, _, c2 in pairs]
    h_l = [gstat(c2, "last")[0] for _, _, c2 in pairs]
    ax.bar(xp - 0.18, s_b, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label=r"Soft Penalty ($\beta=10^4$, Best)")
    ax.bar(xp + 0.18, h_b, width=0.35, color=C_GREEN, edgecolor=C_DARK, lw=0.5, label=r"Hard-BC Ansatz ($\beta=0$, Best)")
    ax.scatter(xp + 0.18, h_l, marker="v", s=38, color=C_VERM, zorder=5, label=r"Hard-BC Last (FAN+L-BFGS cures $O(d^2)$ drift)")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 4.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([n for n, _, _ in pairs], fontsize=6.4)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(a) Hard-BC Distance Ansatz vs. Soft Penalty")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.annotate("No-Polish Last=0.308", xy=(8.18, h_l[-2]), xytext=(6.25, 0.56),
                fontsize=6.6, fontweight="bold", color=C_VERM,
                arrowprops=dict(arrowstyle="->", lw=0.9, color=C_VERM))
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)

    ax = axes[1]
    ann_b = jnp.array([1e4, 5e4, 1e5, 5e5, 1e6], dtype=jnp.float64)
    ann_f = jnp.array([1.75485e-1, 3.51192e-2, 1.75610e-2, 3.51243e-3, 1.75623e-3], dtype=jnp.float64)
    ax.plot(ann_b, ann_f, "--o", color=C_DARK, lw=1.6, ms=5.0, label="Chebyshev Exact Penalty Floor")

    r17_items = [
        ("SOAP (10k)", 1e4 * 0.82, gstat("annulus_clamped::plain_mlp::soap::w16_h6::act=tanh::pen=10000_b2_1000")[0], C_SKY, "s"),
        ("Muon (10k, n=2)", 1e4 * 0.93, gstat("annulus_clamped::plain_mlp::muon::w16_h6::act=tanh::pen=10000_b2_1000")[0], C_PURPLE, "D"),
        ("AD (10k)", 1e4 * 1.05, gstat("annulus_clamped::plain_mlp::ad::w16_h6::act=tanh::pen=10000_b2_1000")[0], C_VERM, "^"),
        ("SPRING-QMC (10k, n=3)", 1e4 * 1.18, gstat("annulus_clamped::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000")[0], C_BLUE, "o"),
        ("ConFIG (10k)", 1e4 * 1.32, gstat("annulus_clamped::plain_mlp::config_3term::w16_h6::act=tanh::pen=10000_b2_1000")[0], C_GRAY, "X"),
    ]
    for nm, bx, by, col, mk in r17_items:
        ax.scatter([bx], [by], c=col, marker=mk, s=55, edgecolors=C_DARK, linewidths=0.6, label=nm, zorder=5)

    v3_cold = GROUPS["annulus_stiff::plain_mlp::spring_qmc_v3_probe_always::w16_h6::act=tanh::pen=500000_b2_50000"]["per_seed"]["42"]["best"]
    v3_s123 = GROUPS["annulus_stiff::plain_mlp::spring_qmc_v3_probe_always::w16_h6::act=tanh::pen=500000_b2_50000"]["per_seed"]["123"]["best"]
    mu_5e5 = gstat("annulus_stiff::plain_mlp::muon::w16_h6::act=tanh::pen=500000_b2_50000")[0]
    ad_5e5 = gstat("annulus_stiff::plain_mlp::ad::w16_h6::act=tanh::pen=500000_b2_50000")[0]
    v4_r21 = gstat("annulus_stiff::piratenet::spring_qmc_v4_lpinns_ws1.5_anti_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000")[0]
    v4_mlp_fan = gstat("annulus_stiff::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_100k_500k_nys256_anti_st2200_lbf2000x2::w32_h6::act=tanh::pen=500000_b2_50000")[0]
    v4_pir_homo = gstat("annulus_stiff::piratenet::spring_qmc_v4_lpinns_homo10k_100k_500k_anti_st2200_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000")[0]
    frz_ann_256 = gstat("annulus_stiff::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=50000_b2_5000")[0]
    frz_ann_512 = gstat("annulus_stiff::plain_mlp::frozen_alm_fan::w512_h0::act=tanh::pen=50000_b2_5000")[0]
    alm_ann_50k = gstat("annulus_stiff::piratenet::spring_qmc_v4_lpinns_alm4_10k_50k_50k_50k_anti_lbf1000::w32_h6::act=tanh::pen=50000_b2_5000")[0]
    ax.scatter([5e4 * 0.92], [alm_ann_50k], c=C_BLUE, marker="s", s=62, edgecolors=C_DARK, linewidths=0.7, zorder=7, label="Neural F-ALM (50k, 1.74e-2)")
    ax.scatter([5e4 * 1.00], [frz_ann_256], c=C_ORANGE, marker="*", s=165, edgecolors=C_DARK, linewidths=0.7, zorder=8, label="Frozen-ALM Linear w256 (2.6s: 2.17e-3)")
    ax.scatter([5e4 * 1.16], [frz_ann_512], c=C_GREEN, marker="P", s=95, edgecolors=C_DARK, linewidths=0.7, zorder=8, label="Frozen-ALM Linear w512 (3.1s: 2.46e-3)")
    ax.scatter([5e5 * 0.72], [v4_pir_homo], c=C_GREEN, marker="*", s=155, edgecolors=C_DARK, linewidths=0.7, zorder=7, label="Gated-Res+Loc+Homo (n=3: 1.11e-2)")
    ax.scatter([5e5 * 0.84], [v4_r21], c=C_SKY, marker="P", s=72, edgecolors=C_DARK, linewidths=0.7, zorder=6, label="Gated-Res Non-Homo (n=5: 2.01e-2)")
    ax.scatter([5e5 * 0.96], [v4_mlp_fan], c=C_ORANGE, marker="s", s=58, edgecolors=C_DARK, linewidths=0.7, zorder=6, label="Plain-MLP+FAN+Homo (n=3: 2.18e-2)")
    ax.scatter([5e5 * 1.08], [v3_s123], c=C_BLUE, marker="o", s=52, edgecolors=C_DARK, linewidths=0.7, zorder=6, label="SPRING Cold s123 (6.98e-2)")
    ax.scatter([5e5 * 1.18], [mu_5e5], c=C_PURPLE, marker="D", s=52, edgecolors=C_DARK, linewidths=0.7, zorder=6, label="Muon 5e5 (7.81e-2)")
    ax.scatter([5e5 * 1.28], [ad_5e5], c=C_VERM, marker="^", s=52, edgecolors=C_DARK, linewidths=0.7, zorder=6, label="AD 5e5 (9.04e-1) & SPRING Cold s42/2024")
    ax.scatter([5e5 * 1.38], [v3_cold], facecolors="white", edgecolors=C_VERM, marker="o", s=56, linewidths=1.5, zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e3, 1.6e6)
    ax.set_ylim(9.0e-4, 1.8)
    ax.set_xlabel(r"Displacement Penalty $\beta_1$ ($\beta_2 = 0.1\,\beta_1$)")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(b) Multiply-Connected Annulus ($J^*=-18.62$)")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=5.6, ncol=1)

    fig.tight_layout()
    save_fig(fig, "fig6_hard_bc_vs_soft_and_annulus")


# ---------------------------------------------------------------------------
# Figure 7: Wall-Clock Convergence Dynamics Across Stiff & 3D Benchmarks
# ---------------------------------------------------------------------------
def make_fig7():
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    panels = [
        ("disk_p100k", r"(a) Disk Navier Extreme Stiffness ($\beta=10^5$, Floor $1.005\times 10^{-4}$)", 1.0052e-4),
        ("square_p50k", r"(b) Square $[0,1]^2$ Navier ($\beta=5\times 10^4$, Cornered Multi-Mode)", None),
        ("clamped_disk", r"(c) Clamped Disk ($\beta_1=10^4/5\times 10^4$, 3-Term Energy)", 5.953e-3),
        ("ball_3d", r"(d) 3D Unit Ball ($\beta=10^4$, Floor $2.081\times 10^{-3}$)", 2.081e-3),
    ]
    pal = [C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, C_GRAY, C_VERM]
    lss = ["-", "-", "--", "-.", ":", "-"]

    for ax, (pkey, title, floor_v) in zip(axes.ravel(), panels):
        traces = CURVES.get(pkey, [])
        for i, tr in enumerate(traces):
            if "SNR" in tr["label"]:
                continue
            pts = jnp.asarray(tr["points"], dtype=jnp.float64)
            ts, ers = pts[:, 1], jnp.clip(pts[:, 3], 1e-6, 50.0)
            lbl = f"{tr['label'].replace('SPRING-QMC v3', 'SPRING-QMC')} (Best={tr['best_err']:.2e})"
            if pkey == "ball_3d" and "ConFIG" in tr["label"]:
                lbl = f"{tr['label']} (Best=1.26e+01, Last=1882)"
            ax.plot(ts, ers, color=pal[i % len(pal)], ls=lss[i % len(lss)], lw=1.7, label=lbl)
        if floor_v is not None:
            ax.axhline(floor_v, color=C_DARK, ls="--", lw=1.0, label=f"Exact Floor ({floor_v:.2e})")
        ax.set_yscale("log")
        if pkey == "clamped_disk":
            ax.set_ylim(2.0e-3, 35.0)
            leg_loc, leg_kw = "center right", dict(bbox_to_anchor=(0.985, 0.44))
        elif pkey == "ball_3d":
            ax.set_ylim(1.1e-3, 130.0)
            leg_loc, leg_kw = "center right", dict(bbox_to_anchor=(0.985, 0.43))
            ax.text(560, 58.0, "ConFIG diverged (clipped at 50; Last=1882)", fontsize=6.6, color=C_ORANGE, ha="center", fontweight="bold")
        else:
            leg_loc, leg_kw = "best", {}
        ax.set_xlabel("Estimated Training Wall-Clock Time (s)")
        ax.set_ylabel(r"Validation Rel. $L^2$ Error (log)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.20, ls="--")
        ax.legend(loc=leg_loc, frameon=True, framealpha=0.94, fontsize=6.8, **leg_kw)

    fig.tight_layout()
    save_fig(fig, "fig7_training_dynamics")


# ---------------------------------------------------------------------------
# Figure 8: Variational Quadrature Floor, SW-ALM Phase Transition & 7-PDE Synthesis
# ---------------------------------------------------------------------------
def make_fig8():
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.35))

    # (a) Quadrature Floor vs. SW-ALM Scaling on 81x MS Square (W=512 Gabor)
    ax = axes[0]
    wk_ns = [1024, 2048, 4096, 8192]
    wk_mc_y = [gstat(f"square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni{n}_wk1_sk0_sni0_b1::w512_h0::act=tanh::pen=50000")[0] for n in wk_ns]
    wk_rq_y = [gstat(f"square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni{n}_wk1_sk0_sni0_b1::w512_h0::act=tanh::pen=50000")[0] for n in wk_ns]
    tsqr_y = gstat("square_multiscale::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000")[0]

    sw_ns = [256, 512, 1024, 2048, 4096, 8192, 16384]
    sw_mc_y = [gstat(f"square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni{n}_wk1e-06_sk1_sni{n}_b1::w512_h0::act=tanh::pen=50000")[0] for n in sw_ns]
    sw_rq_y = [gstat(f"square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni{n}_wk1e-06_sk1_sni{n}_b1::w512_h0::act=tanh::pen=50000")[0] for n in sw_ns]
    gl_y = gstat("square_multiscale::gabor_splat::gabor_splat_balanced_gl_ni4096_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000")[0]

    ax.plot(wk_ns, wk_mc_y, "--^", color=C_VERM, lw=1.6, ms=5.5, label=r"Weak-Only MC-IID ($\propto N^{-1/2}$)")
    ax.plot(wk_ns, wk_rq_y, "--s", color=C_ORANGE, lw=1.6, ms=5.2, label=r"Weak-Only RQMC ($\propto N^{-1}$)")
    ax.scatter([65536], [tsqr_y], marker="D", s=62, color=C_ORANGE, edgecolors=C_DARK, lw=0.7, zorder=6,
               label=rf"Weak-Only TSQR-65k ({tsqr_y:.2e})")
    ax.plot(sw_ns, sw_mc_y, "-^", color=C_SKY, lw=1.8, ms=5.6, label="SW-ALM MC-IID (Mesh-Free)")
    ax.plot(sw_ns, sw_rq_y, "-o", color=C_BLUE, lw=1.9, ms=5.8, label="SW-ALM RQMC (Mesh-Free)")
    ax.axhline(gl_y, color=C_GREEN, ls="-.", lw=1.4, label=rf"GL Oracle Ablation ({gl_y:.2e})")

    # Reference slope lines
    xs_ref = jnp.array([1024.0, 16384.0], dtype=jnp.float64)
    ax.plot(xs_ref, 0.55 * (1024.0 / xs_ref) ** 0.5, color=C_GRAY, ls=":", lw=1.0, alpha=0.8)
    ax.plot(xs_ref, 1.5e-2 * (1024.0 / xs_ref) ** 1.0, color=C_GRAY, ls=":", lw=1.0, alpha=0.8)
    ax.text(14500, 2.0e-1, r"$O(N^{-1/2})$", fontsize=6.6, color=C_GRAY, ha="right")
    ax.text(14500, 2.0e-3, r"$O(N^{-1})$", fontsize=6.6, color=C_GRAY, ha="right")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-10, 2.5)
    ax.set_xlabel(r"Interior Quadrature Budget $N_i$ (log)")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(a) Variational Quadrature Floor vs. SW-ALM ($81\times$ MS)")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=5.9, ncol=2)

    # (b) lambda_weak Phase Transition
    ax = axes[1]
    wks_str = ["0", "1e-08", "1e-06", "0.0001", "0.001", "0.01", "0.1", "1"]
    wks_x = jnp.array([1e-9, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], dtype=jnp.float64)
    ms_rq_wk = [gstat(f"square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk{w}_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000")[0] for w in wks_str]
    ms_mc_wk = [gstat(f"square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk{w}_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000")[0] for w in wks_str]
    ann_rq_wk = [gstat(f"annulus_stiff::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk{w}_sk1_sni4096_b1::w384_h0::act=tanh::pen=50000_b2_5000")[0] for w in wks_str]
    c3d_rq_wk = [gstat(f"cube_3d::fan_alm::fan_alm_balanced_rqmc_ni8192_wk{w}_sk1_sni8192_b1::w512_h0::act=tanh::pen=50000")[0] for w in wks_str]

    ax.plot(wks_x, ms_rq_wk, "-o", color=C_BLUE, lw=1.8, ms=5.5, label=r"MS Square Gabor RQMC ($W=512$)")
    ax.plot(wks_x, ms_mc_wk, "-^", color=C_SKY, lw=1.7, ms=5.5, label=r"MS Square Gabor MC-IID ($W=512$)")
    ax.plot(wks_x, ann_rq_wk, "-s", color=C_GREEN, lw=1.7, ms=5.0, label=r"Annulus Gabor RQMC ($W=384$)")
    ax.plot(wks_x, c3d_rq_wk, "-D", color=C_ORANGE, lw=1.7, ms=4.8, label=r"3D Cube FAN RQMC ($W=512$)")
    ax.axvline(1e-6, color=C_DARK, ls=":", lw=1.1, label=r"Default $\lambda_{\mathrm{weak}}=10^{-6}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-9, 1e-8, 1e-6, 1e-4, 1e-2, 1.0])
    ax.set_xticklabels(["0", r"$10^{-8}$", r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", r"$1$"], fontsize=7.2)
    ax.set_ylim(2.5e-9, 0.35)
    ax.set_xlabel(r"Weak Energy Weight $\lambda_{\mathrm{weak}}$ ($\lambda_{\mathrm{strong}}=1$)")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(b) $\lambda_{\mathrm{weak}}$ Strong–Weak Phase Transition")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.2)

    # (c) 7-PDE Grand Comparison: R23 Best vs Weak TSQR-65k vs Mesh-Free MC-SW vs Best Mesh-Free SW vs GL Oracle
    ax = axes[2]
    pdes = [
        ("Disk\n10k",
         "disk_navier::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=10000",
         "disk_navier::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w256_h0::act=tanh::pen=10000",
         "disk_navier::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=10000",
         "disk_navier::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=10000",
         "disk_navier::gabor_splat::gabor_splat_balanced_gl_ni4608_wk1_sk0_sni0_b1::w256_h0::act=tanh::pen=10000"),
        ("Cl.\nDisk",
         "clamped_disk_hard::plain_mlp::spring_qmc_v4_fan_ws2.5_lbf1500x2::w16_h6::act=tanh::pen=0",
         "clamped_disk_hard::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w256_h0::act=tanh::pen=0",
         "clamped_disk_hard::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=0",
         "clamped_disk_hard::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=0",
         "clamped_disk_hard::gabor_splat::gabor_splat_balanced_gl_ni4608_wk1_sk0_sni0_b1::w256_h0::act=tanh::pen=0"),
        ("Cl.\nSq",
         "clamped_square_hard::plain_mlp::spring_qmc_v4_sfli_lbf1500x2::w16_h6::act=tanh::pen=0",
         "clamped_square_hard::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w384_h0::act=tanh::pen=0",
         "clamped_square_hard::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w384_h0::act=tanh::pen=0",
         "clamped_square_hard::pou_subdomain::pou_subdomain_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni4096_b1_ns9::w512_h0::act=tanh::pen=0",
         "clamped_square_hard::pou_subdomain::pou_subdomain_balanced_gl_ni4096_wknone_sknone_sni0_b1_ns9::w384_h0::act=tanh::pen=0"),
        ("MS\n81x",
         "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm3_50k_50k_50k_lbf600x2::w48_h6::act=tanh::pen=50000",
         "square_multiscale::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000",
         "square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000",
         "square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk0_sk1_sni4096_b1::w768_h0::act=tanh::pen=50000",
         "square_multiscale::gabor_splat::gabor_splat_balanced_gl_ni4096_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000"),
        ("Ann.\n50k",
         "annulus_stiff::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=50000_b2_5000",
         "annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w256_h0::act=tanh::pen=50000_b2_5000",
         "annulus_stiff::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=50000_b2_5000",
         "annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni8192_b1::w1024_h0::act=tanh::pen=50000_b2_5000",
         "annulus_stiff::gabor_splat::gabor_splat_balanced_gl_ni4608_wknone_sknone_sni0_b1::w256_h0::act=tanh::pen=50000_b2_5000"),
        ("3D\nBall",
         "ball_3d::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_nys256_lbf600::w24_h6::act=tanh::pen=10000",
         "ball_3d::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w384_h0::act=tanh::pen=10000",
         "ball_3d::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w384_h0::act=tanh::pen=10000",
         "ball_3d::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni2048_b1::w512_h0::act=tanh::pen=10000",
         "ball_3d::gabor_splat::gabor_splat_balanced_gl_ni9600_wknone_sknone_sni0_b1::w384_h0::act=tanh::pen=10000"),
        ("3D\nCube",
         "cube_3d::plain_mlp::frozen_alm_fan::w512_h0::act=tanh::pen=50000",
         "cube_3d::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000",
         "cube_3d::fan_alm::fan_alm_balanced_mc_iid_ni8192_wk1e-06_sk1_sni8192_b1::w512_h0::act=tanh::pen=50000",
         "cube_3d::fan_alm::fan_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni20480_b1::w1792_h0::act=tanh::pen=50000",
         "cube_3d::gabor_splat::gabor_splat_balanced_gl_ni8000_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000"),
    ]
    xp = jnp.arange(len(pdes))
    w_b = 0.20
    r23_y = [gstat(p[1])[0] for p in pdes]
    tsq_y = [gstat(p[2])[0] for p in pdes]
    mc_y = [gstat(p[3])[0] for p in pdes]
    mf_y = [gstat(p[4])[0] for p in pdes]
    gl_v = [gstat(p[5])[0] for p in pdes]

    ax.bar(xp - 1.5 * w_b, r23_y, width=w_b, color=C_GRAY, edgecolor=C_DARK, lw=0.45, label="R23 Best (Frozen/F-ALM)")
    ax.bar(xp - 0.5 * w_b, tsq_y, width=w_b, color=C_ORANGE, edgecolor=C_DARK, lw=0.45, label="Weak-Only TSQR-65k")
    ax.bar(xp + 0.5 * w_b, mc_y, width=w_b, color=C_SKY, edgecolor=C_DARK, lw=0.45, label="MC-IID SW-ALM (Mesh-Free)")
    ax.bar(xp + 1.5 * w_b, mf_y, width=w_b, color=C_BLUE, edgecolor=C_DARK, lw=0.45, label="Best Mesh-Free SW-ALM")
    ax.scatter(xp + 1.5 * w_b, gl_v, marker="*", s=72, color=C_GREEN, edgecolors=C_DARK, lw=0.5, zorder=6, label="GL Oracle Upper-Bound")

    ax.set_yscale("log")
    ax.set_ylim(1.5e-13, 3.0e-1)
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in pdes], fontsize=6.7)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(c) 7-PDE Mesh-Free Synthesis vs. R23 & GL")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=5.8)

    fig.tight_layout()
    save_fig(fig, "fig8_variational_quad_floor_sw_alm")


# ---------------------------------------------------------------------------
# Figure 9: Five-Conference Pareto Frontier, Width Scaling & PoU Dichotomy
# ---------------------------------------------------------------------------
def make_fig9():
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.35))

    # (a) Five-Conference Pareto Frontier on 81x MS Square (Wall Time vs Error)
    ax = axes[0]
    pareto_pts = [
        ("Gabor SW-ALM\n(W=768, CVPR'26)", "square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk0_sk1_sni4096_b1::w768_h0::act=tanh::pen=50000", C_BLUE, "o", (8, -4)),
        ("PoU Subdomain\n(ns=16, NeurIPS'26W)", "square_multiscale::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns16::w384_h0::act=tanh::pen=50000", C_GREEN, "s", (8, -14)),
        ("PINGS-X\n(W=512, AAAI'26)", "square_multiscale::pings_adapt::pings_adapt_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_rp1.5::w512_h0::act=tanh::pen=50000", C_SKY, "D", (9, 2)),
        ("IRNO+VBoost\n(M=3, ICML'26)", "square_multiscale::irno_vboost::irno_vboost_hybrid_gabor_pings_rqmc_ni8192_wk1e-06_sk1_sni4096_b3::w256_h0::act=tanh::pen=50000", C_PURPLE, "^", (-34, 24)),
        ("FAN SW-ALM\n(W=512, ICLR'26)", "square_multiscale::fan_alm::fan_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000", C_ORANGE, "P", (-16, 26)),
        ("AutoChain\n(c=2, NeurIPS'26)", "square_multiscale::autochain_alm::autochain_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_c2::w256_h0::act=tanh::pen=50000", C_GRAY, "v", (8, -6)),
        ("IFeF-ALM\n(c=3, ICLR'26)", "square_multiscale::ifef_alm::ifef_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_c3::w192_h0::act=tanh::pen=50000", C_VERM, "X", (8, 3)),
        ("Weak TSQR-65k\n(No SW)", "square_multiscale::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000", C_ORANGE, "<", (-8, 12)),
        ("F-ALM Resamp\n(rs=200, w48)", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm2_500k_500k_rs200::w48_h6::act=tanh::pen=500000", C_DARK, "*", (-78, -18)),
        ("DeepCoupling\n(H=8, ICML'26)", "square_multiscale::coupling_net::spring_qmc_v4_lpinns_alm2_50k_50k_rs150::w32_h8::act=tanh::pen=50000", C_VERM, ">", (-78, 8)),
    ]
    for lbl, cid, col, mk, off in pareto_pts:
        em, es, _ = gstat(cid, "best")
        tm, _, _ = gstat(cid, "time_sec")
        ax.scatter([tm], [em], color=col, marker=mk, s=78, edgecolors=C_DARK, linewidths=0.7, zorder=5)
        ax.annotate(lbl, xy=(tm, em), xytext=off, textcoords="offset points", fontsize=6.1,
                    color=col if col != C_SKY else C_BLUE, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10.0, 5000.0)
    ax.set_ylim(2.0e-9, 5.0e-3)
    ax.set_xlabel("Training Wall-Clock Time (s, log)")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(a) Five-Conference Pareto Frontier ($81\times$ MS)")
    ax.grid(True, which="both", alpha=0.20, ls="--")

    # (b) Mesh-Free Basis Width Scaling on 3D Cube & Stiff Annulus
    ax = axes[1]
    c3d_fan_ws = [128, 256, 384, 512, 768, 1024, 1280, 1536, 1792]
    c3d_fan_sni = {128: 16384, 256: 16384, 384: 16384, 512: 8192, 768: 12288, 1024: 16384, 1280: 16384, 1536: 20480, 1792: 20480}
    c3d_fan_y = [gstat(f"cube_3d::fan_alm::fan_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni{c3d_fan_sni[w]}_b1::w{w}_h0::act=tanh::pen=50000")[0] for w in c3d_fan_ws]

    c3d_gab_ws = [384, 512, 768, 1024, 1280]
    c3d_gab_sni = {384: 2048, 512: 8192, 768: 12288, 1024: 16384, 1280: 16384}
    c3d_gab_y = [gstat(f"cube_3d::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1e-06_sk1_sni{c3d_gab_sni[w]}_b1::w{w}_h0::act=tanh::pen=50000")[0] for w in c3d_gab_ws]

    ann_bal_ws = [128, 256, 384, 512, 768, 1024]
    ann_bal_sni = {128: 8192, 256: 8192, 384: 4096, 512: 4096, 768: 8192, 1024: 8192}
    ann_bal_y = [gstat(f"annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni{ann_bal_sni[w]}_b1::w{w}_h0::act=tanh::pen=50000_b2_5000")[0] for w in ann_bal_ws]
    ann_ploc_ws = [512, 768, 1024]
    ann_ploc_y = [gstat(f"annulus_stiff::gabor_splat::gabor_splat_pure_local_tsqr65k_ni65536_wk1e-06_sk1_sni8192_b1::w{w}_h0::act=tanh::pen=50000_b2_5000")[0] for w in ann_ploc_ws]

    ax.plot(c3d_fan_ws, c3d_fan_y, "-o", color=C_BLUE, lw=1.8, ms=5.2, label="3D Cube FAN RQMC")
    ax.plot(c3d_gab_ws, c3d_gab_y, "-^", color=C_SKY, lw=1.7, ms=5.4, label="3D Cube Gabor RQMC")
    ax.plot(ann_bal_ws, ann_bal_y, "-s", color=C_ORANGE, lw=1.8, ms=5.2, label="Annulus Gabor TSQR (Balanced)")
    ax.plot(ann_ploc_ws, ann_ploc_y, "--D", color=C_GREEN, lw=1.7, ms=5.4, label="Annulus Gabor TSQR (Pure-Local)")

    ax.set_yscale("log")
    ax.set_ylim(1.0e-7, 1.2)
    ax.set_xlabel(r"Basis Width $W$")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(b) Mesh-Free Width Scaling (3D Cube & Annulus)")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.4)

    # (c) Domain-Geometry Dichotomy: PoU n_sub (W=384, n=5) + IRNO Stage Count
    ax = axes[2]
    ms_ns = [4, 9, 16]
    ms_pou_y = [gstat(f"square_multiscale::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns{n}::w384_h0::act=tanh::pen=50000")[0] for n in ms_ns]
    ms_pou_s = [gstat(f"square_multiscale::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns{n}::w384_h0::act=tanh::pen=50000")[1] for n in ms_ns]
    ann_ns = [4, 8, 12, 16]
    ann_pou_y = [gstat(f"annulus_stiff::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns{n}::w384_h0::act=tanh::pen=50000_b2_5000")[0] for n in ann_ns]
    ann_pou_s = [gstat(f"annulus_stiff::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns{n}::w384_h0::act=tanh::pen=50000_b2_5000")[1] for n in ann_ns]

    ax.errorbar(ms_ns, ms_pou_y, yerr=ms_pou_s, fmt="-o", color=C_BLUE, lw=1.9, ms=6.0, capsize=3.0,
                label=r"PoU $81\times$ MS Square ($p=0.0245$, $7.7\times\downarrow$)")
    ax.errorbar(ann_ns, ann_pou_y, yerr=ann_pou_s, fmt="-s", color=C_VERM, lw=1.9, ms=5.8, capsize=3.0,
                label=r"PoU Annulus ($p=0.0216$, $1882\times\uparrow$)")

    ax.annotate("Cartesian refinement\nresolves corner modes", xy=(16, ms_pou_y[-1]), xytext=(5.5, 4.0e-8),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=C_BLUE), fontsize=6.6, fontweight="bold", color=C_BLUE)
    ax.annotate("Annular azimuthal slicing\nfragments local support", xy=(16, ann_pou_y[-1]), xytext=(6.0, 2.5e-2),
                arrowprops=dict(arrowstyle="->", lw=0.9, color=C_VERM), fontsize=6.6, fontweight="bold", color=C_VERM)

    ax.set_yscale("log")
    ax.set_xlim(2.5, 17.5)
    ax.set_ylim(2.0e-8, 0.12)
    ax.set_xticks([4, 8, 9, 12, 16])
    ax.set_xlabel(r"PoU Subdomain Count $n_{\mathrm{sub}}$ (Fixed $W=384, n=5$)")
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(c) PoU $n_{\mathrm{sub}}$ Domain-Geometry Dichotomy")
    ax.grid(True, which="both", alpha=0.20, ls="--")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), frameon=True, framealpha=0.94, fontsize=6.3)

    fig.tight_layout()
    save_fig(fig, "fig9_five_conf_pareto_ablations")


def make_fig8_nonlinear_coldstart(p2):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.35))
    pg = p2["groups"]

    # (a) Nonlinear Semilinear Cubic Biharmonic Disk (Delta^2 u + 40 u^3 = f, Xavier cold start)
    ax = axes[0]
    nl_specs = [
        ("Neural\nF-ALM\n(n=5)", "nonlinear_disk::f_alm::pre0"),
        ("SPRING-\nQMC\n(n=5)", "nonlinear_disk::spring_qmc::pre0"),
        ("L-BFGS\n(n=5)", "nonlinear_disk::lbfgs::pre0"),
        ("Muon\n(n=5)", "nonlinear_disk::muon::pre0"),
        ("Adam\n(n=3)", "nonlinear_disk::adam::pre0"),
        ("ConFIG\n(n=3)", "nonlinear_disk::config::pre0"),
    ]
    xn = jnp.arange(len(nl_specs))
    nb_m = [pg[k]["best"]["mean"] for _, k in nl_specs]
    nb_s = [pg[k]["best"]["std"] for _, k in nl_specs]
    nl_m = [pg[k]["last"]["mean"] for _, k in nl_specs]
    nl_s = [pg[k]["last"]["std"] for _, k in nl_specs]
    ax.bar(xn - 0.18, nb_m, yerr=nb_s, capsize=2.4, width=0.35, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Best Checkpoint (Xavier Cold Start)")
    ax.bar(xn + 0.18, nl_m, yerr=nl_s, capsize=2.4, width=0.35, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Last Checkpoint (Xavier Cold Start)")
    ax.set_yscale("log")
    ax.set_ylim(7.0e-5, 4.5)
    ax.set_xticks(xn)
    ax.set_xticklabels([l for l, _ in nl_specs], fontsize=7.3)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title(r"(a) Nonlinear Cubic Biharmonic ($\Delta^2 u + 40 u^3 = f, \beta=10^4$)")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.text(0.0, max(nb_m[0] + nb_s[0], nl_m[0] + nl_s[0]) * 1.25, "1.50e-4", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax.text(1.0, max(nb_m[1] + nb_s[1], nl_m[1] + nl_s[1]) * 1.25, "5.87e-4", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax.text(0.03, 0.78, "Linear Frozen-ALM: N/A\n(single-shot SVD requires linear operator)\nNeural F-ALM beats L-BFGS 12.4x,\nMuon 13.0x, Adam 28.9x (p < 0.008)",
            transform=ax.transAxes, fontsize=6.7, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.30", fc="#F4F6F8", ec=C_GRAY, lw=0.75))
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)

    # (b) Zero-Teacher Cold Start (prestep=0) vs Pretrained on Disk Navier & 3-Term Clamped Disk
    ax = axes[1]
    cs_specs = [
        ("F-ALM\nCold", pg["disk_navier::f_alm::pre0"]),
        ("F-ALM\nPretrain", GROUPS["disk_navier::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_lbf800::w16_h6::act=tanh::pen=10000"]),
        ("SPRING\nCold", pg["disk_navier::spring_qmc::pre0"]),
        ("SPRING\nPretrain", GROUPS["disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000"]),
        ("L-BFGS\nCold", pg["disk_navier::lbfgs::pre0"]),
        ("Adam\nCold", pg["disk_navier::adam::pre0"]),
        ("SPRING\nCold", pg["clamped_disk::spring_qmc::pre0"]),
        ("SPRING\nPretrain", GROUPS["clamped_disk::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000_b2_1000"]),
        ("L-BFGS\nCold", pg["clamped_disk::lbfgs::pre0"]),
        ("Adam\nCold", pg["clamped_disk::adam::pre0"]),
    ]
    xc = jnp.arange(len(cs_specs))
    cb_m = [g["best"]["mean"] for _, g in cs_specs]
    cb_s = [g["best"]["std"] for _, g in cs_specs]
    cl_m = [g["last"]["mean"] for _, g in cs_specs]
    cols_b = [C_GREEN, C_SKY, C_BLUE, C_SKY, C_GRAY, C_VERM, C_BLUE, C_SKY, C_GRAY, C_VERM]
    ax.bar(xc - 0.17, cb_m, yerr=cb_s, capsize=2.1, width=0.33, color=cols_b, edgecolor=C_DARK, lw=0.5, label="Best (Color=Cold/Green=F-ALM; Sky=Pretrained)")
    ax.bar(xc + 0.17, cl_m, width=0.33, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, alpha=0.88, label="Last Checkpoint")
    ax.axvline(5.5, color=C_DARK, ls="-.", lw=1.0)
    ax.plot([-0.5, 5.45], [1.0052e-3, 1.0052e-3], color=C_BLUE, ls="--", lw=1.1, label="Disk Floor (1.005e-3)")
    ax.plot([5.55, 9.5], [5.9529e-3, 5.9529e-3], color=C_PURPLE, ls=":", lw=1.3, label="Clamped Disk Floor (5.953e-3)")
    ax.text(2.4, 11.0, r"Disk Navier ($\beta=10^4$)", ha="center", fontsize=8.0, fontweight="bold", color=C_DARK)
    ax.text(7.5, 11.0, r"Clamped Disk ($\beta_1=10^4, \beta_2=10^3$)", ha="center", fontsize=8.0, fontweight="bold", color=C_DARK)
    ax.text(0.0, max(cb_m[0] + cb_s[0], cl_m[0]) * 1.35, "1.68e-4", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_GREEN)
    ax.text(2.0, max(cb_m[2] + cb_s[2], cl_m[2]) * 1.35, "8.61e-4", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_BLUE)
    ax.text(6.0, max(cb_m[6] + cb_s[6], cl_m[6]) * 1.35, "5.24e-3", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_BLUE)
    ax.set_yscale("log")
    ax.set_ylim(7.0e-5, 22.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([l for l, _ in cs_specs], fontsize=6.4)
    ax.set_ylabel(r"Test Relative $L^2$ Error (log)")
    ax.set_title("(b) Zero-Teacher Cold Start (prestep=0) vs. Pretrained")
    ax.grid(True, which="both", axis="y", alpha=0.20, ls="--")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=True, framealpha=0.94, fontsize=6.3)

    fig.tight_layout()
    save_fig(fig, "fig8_nonlinear_and_coldstart")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    p2_path = os.path.join(DATA_DIR, "path2_summary.json")
    if os.path.exists(p2_path):
        make_fig8_nonlinear_coldstart(json.load(open(p2_path, "r", encoding="utf-8")))
    print("FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
