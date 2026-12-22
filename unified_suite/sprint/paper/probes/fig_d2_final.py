"""fig_d2_circle_crowding, final state (sec5, 19 Dec). Same method and style as
make_paper_figures_v3.plot_latent_pca_and_d2_crowding, with the masked set flow-matching autoencoder at D=2
(msajm_ptw_d2_s0_dzip2, no projection head) added as panel (c) and as a line in the angle panel (d).
erank and linear accuracy from sec5_data.probes() (converged refit, as tab:probes / tab:seed_lpft).
Usage: fig_d2_final.py [out_dir]   (default overleaf_6aed/images/; PNG to sec5/png/)"""
import gc, json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
V3 = ROOT / "results/v4_vq6_inputs/embeddings_v3"; V5 = ROOT / "results/v5_sprint/embeddings"
SEC5 = Path(__file__).resolve().parent
NEW = "msajm_ptw_d2_s0_dzip2"; N_PAPER = 1_693_962
sys.path.insert(0, str(SEC5))
from sec5_data import probes  # noqa: E402
P = probes().set_index("model")  # erank_SM as in the tables; linear accuracy from the converged refit


def stat(m):
    r = P.loc[m]; assert np.isfinite(r["sm3_linear_acc"]), f"no refit for {m}"
    return float(r["erank_sm"]), 100 * float(r["sm3_linear_acc"])


def load(m):
    d = np.load((V5 if m == NEW else V3) / f"{m}.npz", mmap_mode="r"); return d, np.array(d["labels"])[:N_PAPER]


rng = np.random.default_rng(42)
er_tp2, acc_tp2 = stat("ssl_tokens_d2_proj2"); er_t64, acc_t64 = stat("ssl_tokens_d2")
er_kp2, _ = stat("ssl_kinematic_d2_proj2"); er_k64, _ = stat("ssl_kinematic_d2"); er_n, acc_n = stat(NEW)
# 19 Dec: drawn at the printed width (6.3 in) so 8 pt here is 8 pt on the page; legends below the panels; (d) on a log y axis
plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})
fig, axes = plt.subplots(1, 4, figsize=(6.3, 3.0))
panels = [("ssl_tokens_d2_proj2", f"(a) Contrastive, tokens,\nhead to $S^1$\n$\\mathrm{{erank}}_{{\\mathrm{{SM}}}}={er_tp2:.2f}$\nacc. ${acc_tp2:.1f}\\%$"),
          ("ssl_tokens_d2", f"(b) Contrastive, tokens,\nhead to $S^{{63}}$\n$\\mathrm{{erank}}_{{\\mathrm{{SM}}}}={er_t64:.2f}$\nacc. ${acc_t64:.1f}\\%$"),
          (NEW, f"(c) Masked set flow\nmatching, no head\n$\\mathrm{{erank}}_{{\\mathrm{{SM}}}}={er_n:.2f}$\nacc. ${acc_n:.1f}\\%$")]
cls = [(0, "$t\\bar{t}$", "#0072B2"), (1, "ggF $H$", "#009E73"), (2, "$HH$", "#E69F00")]
for ax, (m, title) in zip(axes[:3], panels):
    d, labels = load(m)
    sm = np.where(labels < 3)[0]; sub = np.sort(rng.choice(sm, size=12_000, replace=False))
    z = np.array(d["z"][sub], dtype=np.float32); mu, sd = z.mean(0), np.maximum(z.std(0), 1e-6)
    for c, cl, col in cls:
        ic = np.sort(rng.choice(np.where(labels == c)[0], size=1_800, replace=False))
        zc = (np.array(d["z"][ic], dtype=np.float32) - mu) / sd
        ax.scatter(zc[:, 0], zc[:, 1], s=0.8, c=col, alpha=0.3, label=cl, rasterized=True)
    lo, hi = np.percentile((z - mu) / sd, [1.0, 99.0], axis=0); lim = max(abs(lo).max(), abs(hi).max()) + 0.35
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Standardised $z_1$", fontsize=8, labelpad=1); ax.set_ylabel("Standardised $z_2$", fontsize=8, labelpad=0)
    ax.set_title(title, fontsize=8, fontweight="bold", pad=3); ax.grid(True, alpha=0.3, lw=0.4); ax.tick_params(length=2, pad=1.5); del d; gc.collect()
ax = axes[3]
for m, lbl, col, ls in [("ssl_kinematic_d2_proj2", f"Contrastive, continuous, $S^1$ ({er_kp2:.2f})", "#009E73", "--"),
                        ("ssl_kinematic_d2", f"Contrastive, continuous, $S^{{63}}$ ({er_k64:.2f})", "#009E73", "-"),
                        ("ssl_tokens_d2_proj2", f"Contrastive, tokens, $S^1$ ({er_tp2:.2f})", "#E69F00", "--"),
                        ("ssl_tokens_d2", f"Contrastive, tokens, $S^{{63}}$ ({er_t64:.2f})", "#E69F00", "-"),
                        (NEW, f"Masked set flow matching ({er_n:.2f})", "#7570b3", "-")]:
    d, labels = load(m)
    sub = np.sort(rng.choice(np.where(labels < 3)[0], size=30_000, replace=False))
    z = np.array(d["z"][sub], dtype=np.float32); z = z - z.mean(0, keepdims=True)
    ax.hist(np.arctan2(z[:, 1], z[:, 0]), bins=72, range=(-np.pi, np.pi), density=True, histtype="step", lw=1.1, color=col, ls=ls, label=lbl)
    del d
ax.axhline(1.0 / (2.0 * np.pi), color="#666666", ls=":", lw=1.0, label="Isotropic ($1/2\\pi$)")
ax.set_yscale("log"); ax.set_ylim(5e-3, 20)
ax.set_xlabel(r"Angle $\theta$ [rad]", fontsize=8, labelpad=1); ax.set_ylabel("Density", fontsize=8, labelpad=0); ax.set_xticks([-3, 0, 3])
ax.set_title("(d) Angle about\nthe SM mean\n\n", fontsize=8, fontweight="bold", pad=3)
ax.grid(True, alpha=0.3, lw=0.4); ax.tick_params(length=2, pad=1.5)
fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.6)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=3.5, color=col, label=cl) for _, cl, col in cls], title="(a)-(c)", title_fontsize=8,
           loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1, frameon=False, fontsize=8, handletextpad=0.2, labelspacing=0.2, borderaxespad=0.2)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, title="(d), with $\\mathrm{erank}_{\\mathrm{SM}}$", title_fontsize=8, loc="lower left", bbox_to_anchor=(0.16, 0.0), ncol=2, frameon=False, fontsize=8,
           handlelength=1.8, columnspacing=1.0, labelspacing=0.2, borderaxespad=0.2)
fig.savefig(OUT / "fig_d2_circle_crowding.pdf", dpi=300); fig.savefig(SEC5 / "png/fig_d2_circle_crowding.png", dpi=80, bbox_inches="tight")
print("erank/acc", dict(tp2=(er_tp2, acc_tp2), t64=(er_t64, acc_t64), kp2=er_kp2, k64=er_k64, new=(er_n, acc_n)))
