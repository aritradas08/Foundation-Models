#!/usr/bin/env python3
"""
make_paper_figures_v3.py: Generate all publication-ready figures and LaTeX tables
for the v3 unified benchmark on Aritra's canonical disjoint split:
  - Pretraining: 1,499,999 SM events (training_pu0.parquet, label < 3, p <= 7 TeV beam cap)
  - Evaluation:  1,693,962 disjoint SM+BSM events (evaluation_pu0.parquet, labels 0..4)
  - Dimensions:  D in {2, 4, 8, 16, 32, 64}
"""
from __future__ import annotations

import argparse
import ast
import gc
import glob
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA


for _f in glob.glob(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "STIX*.ttf")):
    matplotlib.font_manager.fontManager.addfont(_f)

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "grid.color": "#e2e2e2",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_LABELS = {
    "supcon": "Supervised Contrastive (SupCon)",
    "supervised_e2e": "Direct Supervised (vq6, D=64)",
    "supervised_ze_e2e": "Direct Pre-VQ Latent (z_e, D=64)",
    "supervised_tokens_e2e": "Direct Token Classifier (K=8192)",
    "supervised_scratch": "From-Scratch Continuous (vq6)",
    "supervised_tokens_scratch": "From-Scratch Discrete Tokens",
    "ssl_kinematic": "Continuous SSL (Kinematic, Frozen)",
    "ssl_kinematic_lpft": "Continuous SSL + LP-FT (Unfrozen)",
    "ssl_kinematic_drop": "Continuous SSL + 10% Track Drop",
    "ssl_tokens": "Tokenised SSL (VQ K=8192, Frozen)",
    "ssl_tokens_lpft": "Tokenised SSL + LP-FT (Unfrozen)",
    "ae_transformer": "Transformer Summary AE (Pre-LN)",
    "ae_mlp": "MLP Summary Autoencoder",
    "vqvae_encoder": "VQ-VAE Pre-VQ Encoder (D=128)",
    "vqvae_code": "VQ-VAE Pre-VQ Pool (D=8)",
    "vqvae_quant": "VQ-VAE Post-VQ Pool (D=8)",
    "raw_summary": "Direct 24-D Track Summary (No NN)",
    "pca_summary": "PCA-8 of 24-D Summary (No NN)",
    "phys_handcrafted": "6-D Physics Observables (No NN)",
    "mult_only": "Track Multiplicity Only (D=1)",
    "random_init": "Random Frozen Set Transformer",
}

MODEL_COLORS = {
    "supcon": "#0072B2",
    "supervised_e2e": "#003f5c",
    "supervised_tokens_e2e": "#cc79a7",
    "supervised_scratch": "#CC79A7",
    "supervised_tokens_scratch": "#d95f02",
    "ssl_kinematic": "#009E73",
    "ssl_kinematic_lpft": "#006d4f",
    "ssl_kinematic_drop": "#56B4E9",
    "ssl_tokens": "#E69F00",
    "ssl_tokens_lpft": "#b37700",
    "ae_transformer": "#7570b3",
    "ae_mlp": "#D55E00",
    "vqvae_code": "#8c564b",
    "vqvae_quant": "#a6761d",
    "raw_summary": "#1a1a1a",
    "pca_summary": "#666666",
    "phys_handcrafted": "#bc5090",
    "mult_only": "#999999",
    "random_init": "#7f7f7f",
}


def parse_family(model_name: str) -> str:
    for sfx in ("_s1", "_s2", "_proj2", "_boost", "_postproj", "_mseed"):
        if model_name.endswith(sfx):
            return model_name
    if "_d" in model_name:
        return model_name.rsplit("_d", 1)[0]
    return model_name


def save_all(fig, stem: str, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path, pdf_dpi: int = 240):
    fig_dir.mkdir(parents=True, exist_ok=True)
    paper_img_dir.mkdir(parents=True, exist_ok=True)
    overleaf_img_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = fig_dir / f"{stem}.{ext}"
        fig.savefig(out, dpi=(pdf_dpi if ext == "pdf" else 220), bbox_inches="tight")
        shutil.copy2(out, paper_img_dir / f"{stem}.{ext}")
        if ext == "pdf":
            shutil.copy2(out, overleaf_img_dir / f"{stem}.pdf")
    print(f"[figures_v3] Saved {stem}.pdf and {stem}.png")


def build_architecture_diagrams(fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    import subprocess
    script = Path(__file__).resolve().parent / "architecture_diagrams" / "build_diagrams.sh"
    subprocess.run(
        [str(script), str(fig_dir), str(paper_img_dir), str(overleaf_img_dir)],
        check=True,
    )


def _symlog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def plot_dataset_distributions(cache_dir: Path, eval_parquet: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    import pyarrow.parquet as pq
    rng = np.random.default_rng(42)
    pf = pq.ParquetFile(eval_parquet)
    d0_by_group = {"sm": [], "hp": [], "hv": []}
    ntrk_by_group = {"sm": [], "hp": [], "hv": []}
    cap_ev = {"sm": 24_000, "hp": 18_000, "hv": 18_000}

    for batch in pf.iter_batches(batch_size=32768, columns=["label", "d0"]):
        lb = batch.column("label").to_numpy(zero_copy_only=False)
        d0_col = batch.column("d0")
        for grp, valid_lbls in [("sm", [0, 1, 2]), ("hp", [3]), ("hv", [4])]:
            need = cap_ev[grp] - len(ntrk_by_group[grp])
            if need <= 0:
                continue
            idx = np.where(np.isin(lb, valid_lbls))[0]
            if len(idx) == 0:
                continue
            if len(idx) > min(need, 3500):
                idx = rng.choice(idx, size=min(need, 3500), replace=False)
            for i in idx:
                arr = d0_col[int(i)].values.to_numpy(zero_copy_only=False)
                ntrk_by_group[grp].append(len(arr))
                if len(d0_by_group[grp]) < 1_500_000 and len(arr) > 0:
                    d0_by_group[grp].append(_symlog(arr.astype(np.float32)))
        if all(len(ntrk_by_group[g]) >= cap_ev[g] for g in cap_ev):
            break

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.35))
    channel_specs = [
        ("sm", "SM Combined ($t\\bar{t}$, ggF $H$, $HH$)", "#1a1a1a", "-", 1.9),
        ("hp", "Higgs Portal ($m_{A_0}=55$ GeV, $c\\tau_0=100$ mm)", "#0072B2", "-", 2.2),
        ("hv", "Hidden Valley (dark shower, $\\Lambda_v=40$ GeV)", "#009E73", "--", 2.0),
    ]

    for grp, cname, color, ls, lw in channel_specs:
        d0_symlog = np.concatenate(d0_by_group[grp]) if d0_by_group[grp] else np.zeros(1, dtype=np.float32)
        n_trks = np.asarray(ntrk_by_group[grp], dtype=np.int32)

        axes[0].hist(d0_symlog, bins=80, range=(-3.6, 3.6), density=True, histtype="step",
                     color=color, ls=ls, lw=lw, label=cname)
        axes[1].hist(np.abs(d0_symlog), bins=60, range=(0.0, 3.6), density=True, histtype="step",
                     color=color, ls=ls, lw=lw, label=cname)
        axes[2].hist(n_trks, bins=52, range=(0, 160), density=True, histtype="step",
                     color=color, ls=ls, lw=lw, label=cname)
    del d0_by_group, ntrk_by_group
    gc.collect()

    mm_signed = [-30, -10, -3, -1, 0, 1, 3, 10, 30]
    axes[0].set_yscale("log")
    axes[0].set_xlim(-3.6, 3.6)
    axes[0].set_xticks([float(_symlog(np.array(v))) for v in mm_signed])
    axes[0].set_xticklabels([f"{v:d}" for v in mm_signed], fontsize=9.2)
    axes[0].set_xlabel(r"Transverse Impact Parameter $d_0$ [mm] (symlog scale)", fontsize=10.8)
    axes[0].set_ylabel("Track Probability Density", fontsize=10.8)
    axes[0].set_title(r"(a) Signed Perigee Impact Parameter $d_0$", fontsize=11.0, pad=18)
    axes[0].grid(True, alpha=0.35)
    sec0 = axes[0].secondary_xaxis("top")
    sec0.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    sec0.set_xticklabels(["-3", "-2", "-1", "0", "1", "2", "3"], fontsize=8.0, color="#555555")
    sec0.set_xlabel(r"$\mathrm{symlog}(d_0/\mathrm{mm})$", fontsize=8.5, color="#555555")

    mm_abs = [0, 0.5, 1, 2, 5, 10, 20, 35]
    axes[1].set_yscale("log")
    axes[1].set_xlim(0.0, 3.6)
    axes[1].set_xticks([float(_symlog(np.array(v))) for v in mm_abs])
    axes[1].set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20", "35"], fontsize=9.2)
    axes[1].axvline(float(_symlog(np.array(1.0))), color="#888888", ls=":", lw=1.1)
    axes[1].axvline(float(_symlog(np.array(10.0))), color="#888888", ls=":", lw=1.1)
    axes[1].set_xlabel(r"Transverse Displacement $|d_0|$ [mm] (symlog scale)", fontsize=10.8)
    axes[1].set_ylabel("Track Probability Density", fontsize=10.8)
    axes[1].set_title(r"(b) Displaced-Track Tail $|d_0|$", fontsize=11.0, pad=18)
    axes[1].grid(True, alpha=0.35)
    sec1 = axes[1].secondary_xaxis("top")
    sec1.set_xticks([0, 1, 2, 3])
    sec1.set_xticklabels(["0", "1", "2", "3"], fontsize=8.0, color="#555555")
    sec1.set_xlabel(r"$|\mathrm{symlog}(d_0/\mathrm{mm})|$", fontsize=8.5, color="#555555")

    axes[2].set_xlabel(r"Reconstructed Track Multiplicity $N_{\mathrm{tracks}}$", fontsize=10.8)
    axes[2].set_ylabel("Event Probability Density", fontsize=10.8)
    axes[2].set_title(r"(c) Event Track Multiplicity", fontsize=11.0, pad=10)
    axes[2].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4, loc="upper right")
    axes[2].grid(True, alpha=0.35)

    fig.tight_layout()
    save_all(fig, "fig_dataset_distributions", fig_dir, paper_img_dir, overleaf_img_dir)
    plt.close(fig)


def _draw_kde_contour(ax, pts: np.ndarray, xlim: tuple[float, float], ylim: tuple[float, float],
                      color: str, ls: str = "-", lw: float = 1.5, fill: bool = False):
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=64, range=[xlim, ylim], density=True)
    Hs = gaussian_filter(H.T, sigma=1.6)
    if Hs.max() <= 0:
        return
    flat = np.sort(Hs.ravel())[::-1]
    csum = np.cumsum(flat)
    csum /= max(csum[-1], 1e-12)
    lvl_80 = flat[min(np.searchsorted(csum, 0.80), len(flat) - 1)]
    lvl_45 = flat[min(np.searchsorted(csum, 0.45), len(flat) - 1)]
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    levels = sorted({float(lvl_80), float(lvl_45)})
    if len(levels) >= 1 and levels[0] > 0:
        if fill:
            ax.contourf(xc, yc, Hs, levels=[levels[0], Hs.max() * 1.05], colors=[color], alpha=0.12)
        ax.contour(xc, yc, Hs, levels=levels, colors=[color], linestyles=ls, linewidths=lw)


def plot_latent_pca_and_d2_crowding(embed_dir: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    models_to_plot = [
        ("supcon_d64", "(a) Supervised Contrastive (SupCon, D=64)"),
        ("ssl_kinematic_d64", "(b) Continuous SSL (Kinematic, D=64)"),
        ("ssl_tokens_d64", "(c) Tokenised SSL (VQ-VAE K=8192, D=64)"),
        ("ae_transformer_d64", "(d) Transformer Summary AE (D=64)"),
        ("vqvae_quant_d8", "(e) VQ-VAE Post-VQ Pool (D=8)"),
        ("raw_summary_d24", "(f) Direct 24-D Track Summary (No NN)"),
    ]
    available = [(m, t) for m, t in models_to_plot if (embed_dir / f"{m}.npz").exists()]
    rng = np.random.default_rng(42)

    if available:
        fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.6))
        class_specs = [
            (0, "$t\\bar{t}$ (SM)", "#0072B2", "-", False),
            (1, "ggF $H$ (SM)", "#009E73", "-", False),
            (2, "DiHiggs $HH$ (SM)", "#E69F00", "-", False),
            (4, "Hidden Valley (BSM)", "#7570b3", "--", True),
            (3, "Higgs Portal (BSM)", "#D55E00", "-", True),
        ]

        for ax, (mname, title) in zip(axes.flat, available):
            d = np.load(embed_dir / f"{mname}.npz", mmap_mode="r")
            labels = np.array(d["labels"])
            sm_idx = np.where(labels < 3)[0]
            sm_fit = np.sort(rng.choice(sm_idx, size=min(20_000, len(sm_idx)), replace=False))
            z_fit = np.array(d["z"][sm_fit], dtype=np.float32)

            cov = np.cov(z_fit, rowvar=False)
            ev = np.clip(np.linalg.eigvalsh(cov), 1e-12, None)
            p = ev / ev.sum()
            erank = float(np.exp(-np.sum(p * np.log(p))))

            z_mean = z_fit.mean(axis=0, keepdims=True)
            z_std = np.maximum(z_fit.std(axis=0, keepdims=True), 1e-6)
            pca = PCA(n_components=2, random_state=42)
            pts_sm_all = pca.fit_transform((z_fit - z_mean) / z_std)
            var_exp = pca.explained_variance_ratio_ * 100.0
            q_lo, q_hi = np.percentile(pts_sm_all, [1.0, 99.0], axis=0)
            pad_x = 0.22 * (q_hi[0] - q_lo[0])
            pad_y = 0.22 * (q_hi[1] - q_lo[1])
            xlim = (float(q_lo[0] - pad_x), float(q_hi[0] + pad_x))
            ylim = (float(q_lo[1] - pad_y), float(q_hi[1] + pad_y))

            for lbl, cname, color, ls, is_bsm in class_specs:
                idx_c = np.where(labels == lbl)[0]
                sub_c = np.sort(rng.choice(idx_c, size=min(4_000, len(idx_c)), replace=False))
                zc = np.array(d["z"][sub_c], dtype=np.float32)
                pts = pca.transform((zc - z_mean) / z_std)
                pts_sub = pts[:900]
                ax.scatter(pts_sub[:, 0], pts_sub[:, 1], s=(7 if is_bsm else 4), c=color,
                           alpha=(0.24 if is_bsm else 0.12), edgecolors="none", rasterized=True)
                _draw_kde_contour(ax, pts, xlim, ylim, color, ls=ls, lw=(1.8 if is_bsm else 1.35), fill=is_bsm)
                ax.plot([], [], color=color, ls=ls, lw=2.0, label=cname)

            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_title(title, fontsize=10.6, fontweight="bold")
            ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% SM var.)", fontsize=9.6)
            ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% SM var.)", fontsize=9.6)
            ax.text(0.03, 0.95, f"$\\mathrm{{erank}}_{{\\mathrm{{SM}}}} = {erank:.1f}$",
                    transform=ax.transAxes, ha="left", va="top", fontsize=9.0,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.9))
            ax.grid(True, alpha=0.3)
            del d
            gc.collect()

        axes.flat[0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="lower right")
        fig.tight_layout()
        save_all(fig, "fig_latent_pca_grid", fig_dir, paper_img_dir, overleaf_img_dir, pdf_dpi=180)
        plt.close(fig)

    d2_pairs = [
        ("ssl_kinematic_d2_proj2", "ssl_kinematic_d2"),
        ("ssl_tokens_d2_proj2", "ssl_tokens_d2"),
    ]
    if all((embed_dir / f"{a}.npz").exists() and (embed_dir / f"{b}.npz").exists() for a, b in d2_pairs):
        probe_csv = embed_dir.parent / "probes_v3" / "probe_summary_v3.csv"
        p_lookup = pd.read_csv(probe_csv).set_index("model") if probe_csv.exists() else None

        def _d2_stat(m: str, default_er: float, default_acc: float) -> tuple[float, float]:
            if p_lookup is not None and m in p_lookup.index:
                r = p_lookup.loc[m]
                return float(r["erank_sm"]), 100.0 * float(r["sm3_linear_acc"])
            return default_er, default_acc

        er_tp2, acc_tp2 = _d2_stat("ssl_tokens_d2_proj2", 1.02, 50.6)
        er_t64, acc_t64 = _d2_stat("ssl_tokens_d2", 1.87, 60.7)
        er_kp2, _ = _d2_stat("ssl_kinematic_d2_proj2", 1.01, 33.5)
        er_k64, _ = _d2_stat("ssl_kinematic_d2", 1.97, 34.5)

        fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35))
        panel_cfgs = [
            ("ssl_tokens_d2_proj2", f"(a) Pre-Projection $\\mathbf{{z}}$ ($D=2$, $g: \\mathbb{{R}}^2 \\to S^1$)\nCircle-Crowded ($\\mathrm{{erank}}_{{\\mathrm{{SM}}}}={er_tp2:.2f}$, Acc ${acc_tp2:.1f}\\%$)"),
            ("ssl_tokens_d2", f"(b) Pre-Projection $\\mathbf{{z}}$ ($D=2$, $g: \\mathbb{{R}}^2 \\to S^{{63}}$)\nUncrowded 2-D Plane ($\\mathrm{{erank}}_{{\\mathrm{{SM}}}}={er_t64:.2f}$, Acc ${acc_t64:.1f}\\%$)"),
        ]
        cls_d2 = [(0, "$t\\bar{t}$", "#0072B2"), (1, "ggF $H$", "#009E73"), (2, "$HH$", "#E69F00")]
        for ax, (mname, title) in zip(axes[:2], panel_cfgs):
            d = np.load(embed_dir / f"{mname}.npz", mmap_mode="r")
            labels = np.array(d["labels"])
            sm_idx = np.where(labels < 3)[0]
            sub_sm = np.sort(rng.choice(sm_idx, size=12_000, replace=False))
            z_sm = np.array(d["z"][sub_sm], dtype=np.float32)
            mu, sd = z_sm.mean(axis=0), np.maximum(z_sm.std(axis=0), 1e-6)
            for c_id, clbl, col in cls_d2:
                ic = np.sort(rng.choice(np.where(labels == c_id)[0], size=1_800, replace=False))
                zc = (np.array(d["z"][ic], dtype=np.float32) - mu) / sd
                ax.scatter(zc[:, 0], zc[:, 1], s=5, c=col, alpha=0.25, label=clbl, rasterized=True)
            qlo, qhi = np.percentile((z_sm - mu) / sd, [1.0, 99.0], axis=0)
            lim = max(abs(qlo[0]), abs(qhi[0]), abs(qlo[1]), abs(qhi[1])) + 0.35
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Standardised $z_1$ (Pre-Projection, No PCA)", fontsize=10.0)
            ax.set_ylabel("Standardised $z_2$ (Pre-Projection, No PCA)", fontsize=10.0)
            ax.set_title(title, fontsize=9.6, fontweight="bold")
            ax.grid(True, alpha=0.3)
            del d
            gc.collect()
        axes[0].legend(frameon=True, facecolor="white", fontsize=8.3, loc="upper right", markerscale=2.0)

        ax2 = axes[2]
        for mname, lbl, col, ls in [
            ("ssl_kinematic_d2_proj2", f"Kinematic SSL ($g \\to S^1$, erank {er_kp2:.2f})", "#009E73", "--"),
            ("ssl_kinematic_d2", f"Kinematic SSL ($g \\to S^{{63}}$, erank {er_k64:.2f})", "#009E73", "-"),
            ("ssl_tokens_d2_proj2", f"Token SSL ($g \\to S^1$, erank {er_tp2:.2f})", "#E69F00", "--"),
            ("ssl_tokens_d2", f"Token SSL ($g \\to S^{{63}}$, erank {er_t64:.2f})", "#E69F00", "-"),
        ]:
            d = np.load(embed_dir / f"{mname}.npz", mmap_mode="r")
            labels = np.array(d["labels"])
            sub = np.sort(rng.choice(np.where(labels < 3)[0], size=30_000, replace=False))
            z = np.array(d["z"][sub], dtype=np.float32)
            z = z - z.mean(axis=0, keepdims=True)
            ang = np.arctan2(z[:, 1], z[:, 0])
            ax2.hist(ang, bins=72, range=(-np.pi, np.pi), density=True, histtype="step", lw=1.9, color=col, ls=ls, label=lbl)
            del d
        ax2.axhline(1.0 / (2.0 * np.pi), color="#666666", ls=":", lw=1.1, label="Isotropic 2-D ($1/2\\pi$)")
        ax2.set_ylim(0.0, ax2.get_ylim()[1] * 1.32)
        ax2.set_xlabel(r"Mean-Centred Angle $\theta = \mathrm{atan2}(z_2, z_1)$ [rad]", fontsize=10.0)
        ax2.set_ylabel("Angular Density", fontsize=10.0)
        ax2.set_title("(c) Pre-Projection Polar Angle ($S^1$ vs $S^{63}$ Head)", fontsize=9.6, fontweight="bold")
        ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3, loc="upper left")
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        save_all(fig, "fig_d2_circle_crowding", fig_dir, paper_img_dir, overleaf_img_dir, pdf_dpi=180)
        plt.close(fig)


def plot_probe_scaling_and_label_efficiency(probe_dir: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    csv_path = probe_dir / "probe_summary_v3.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    df["family"] = [parse_family(m) for m in df["model"]]

    dims = [2, 4, 8, 16, 32, 64]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.55))
    metrics = [
        ("sm3_linear_auc", "(a) 3-Class SM Linear Probe Macro-AUC"),
        ("ood_hp_v2_auc", "(b) Transfer Linear Probe AUC: Higgs Portal"),
        ("ood_hv_auc", "(c) Transfer Linear Probe AUC: Hidden Valley"),
    ]
    plot_fams = ["supcon", "ssl_tokens", "ssl_kinematic", "ae_transformer", "ae_mlp", "random_init"]

    for ax, (col, title) in zip(axes, metrics):
        for fam in plot_fams:
            sub = df[(df["family"] == fam) & (df["latent_dim"].isin(dims))].sort_values("latent_dim")
            if sub.empty:
                continue
            ax.plot(
                sub["latent_dim"], sub[col],
                marker="o", ms=5.0, lw=2.0,
                color=MODEL_COLORS.get(fam, "black"),
                ls=("--" if fam == "random_init" else "-"),
                label=MODEL_LABELS.get(fam, fam),
            )
            seed_rows = df[df["model"].isin([f"{fam}_d64", f"{fam}_d64_s1", f"{fam}_d64_s2"])]
            if len(seed_rows) >= 2:
                ax.errorbar([64], [seed_rows[col].mean()], yerr=[seed_rows[col].std(ddof=1)],
                            fmt="D", ms=4.2, mfc="white", mec=MODEL_COLORS.get(fam, "black"),
                            ecolor=MODEL_COLORS.get(fam, "black"), elinewidth=1.6, capsize=3.5, zorder=6)

        for ref_m, ref_lbl, ref_col, ref_ls in [
            ("supervised_e2e_d64", "Direct Supervised (D=64)", "#003f5c", ":"),
            ("raw_summary_d24", "Direct 24-D Summary (No NN)", "#1a1a1a", "-."),
            ("phys_handcrafted_d6", "6-D Physics Obs. (No NN)", "#bc5090", ":"),
        ]:
            rm = df[df["model"] == ref_m]
            if not rm.empty:
                ax.axhline(float(rm[col].iloc[0]), color=ref_col, ls=ref_ls, lw=1.4, label=ref_lbl)

        ax.set_xscale("log", base=2)
        ax.set_xticks(dims)
        ax.set_xticklabels([str(d) for d in dims])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Latent Embedding Dimension $D$", fontsize=10.8)
        ax.set_ylabel("Paired Test ROC-AUC", fontsize=10.8)
        ax.set_title(title, fontsize=10.6, fontweight="bold")
        ax.grid(True, alpha=0.35)

    axes[0].legend(frameon=True, facecolor="white", framealpha=0.93, fontsize=7.6, loc="lower right")
    fig.tight_layout()
    save_all(fig, "fig_probe_scaling", fig_dir, paper_img_dir, overleaf_img_dir)
    plt.close(fig)

    le_path = probe_dir / "label_efficiency_v3.csv"
    if le_path.exists():
        df_le = pd.read_csv(le_path)
        extra_rows = []
        for extra_csv, ptypes in [
            ("lpft_curves_v3.csv", ["linear"]),
            ("supervised_scratch_d64_curves_v3.csv", ["linear", "mlp"]),
            ("supervised_tokens_scratch_d64_curves_v3.csv", ["linear", "mlp"]),
        ]:
            ep = probe_dir / extra_csv
            if ep.exists():
                dfe = pd.read_csv(ep)
                grp = dfe.groupby(["model", "n_labeled"]).agg(
                    acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                    auc_mean=("macro_auc", "mean"), auc_std=("macro_auc", "std"),
                ).reset_index()
                for pt in ptypes:
                    g2 = grp.copy()
                    g2["probe_type"] = pt
                    extra_rows.append(g2)
        if extra_rows:
            df_le = pd.concat([df_le, *extra_rows], ignore_index=True)
        df_le["family"] = [parse_family(m) for m in df_le["model"]]

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), sharey=True)
        fams_curve = [
            "supcon", "ssl_kinematic_lpft", "ssl_tokens_lpft",
            "ssl_kinematic_drop", "ssl_kinematic", "ssl_tokens",
            "ae_transformer", "raw_summary", "supervised_scratch", "supervised_tokens_scratch", "random_init",
        ]
        for ax, (ptype, ptitle) in zip(axes, [
            ("linear", "(a) Frozen Linear Probes, LP-FT Fine-Tuning & Scratch"),
            ("mlp", "(b) Frozen 2-Layer MLP Probes & Scratch Baselines"),
        ]):
            sub_p = df_le[df_le["probe_type"] == ptype]
            for fam in fams_curve:
                sub_f = sub_p[sub_p["family"] == fam].sort_values("n_labeled")
                if sub_f.empty:
                    continue
                if "scratch" in fam or fam == "random_init":
                    ls, mk, lw = "--", ("s" if "scratch" in fam else "o"), 1.9
                elif fam.endswith("_lpft"):
                    ls, mk, lw = "-", "^", 2.2
                elif fam == "raw_summary":
                    ls, mk, lw = "-.", "o", 1.8
                else:
                    ls, mk, lw = "-", "o", 1.85
                col_c = MODEL_COLORS.get(fam, "black")
                ax.plot(sub_f["n_labeled"], sub_f["auc_mean"], marker=mk, ms=5.0, lw=lw, ls=ls,
                        color=col_c, label=MODEL_LABELS.get(fam, fam))
                ax.fill_between(sub_f["n_labeled"], sub_f["auc_mean"] - sub_f["auc_std"],
                                sub_f["auc_mean"] + sub_f["auc_std"], color=col_c, alpha=0.12)
            ax.set_xscale("log")
            ax.set_xlabel("Labelled SM Events $N_{\\mathrm{labelled}}$ (80% Train / 20% Val)", fontsize=10.6)
            ax.set_ylabel("3-Class SM Test Macro ROC-AUC", fontsize=10.6)
            ax.set_title(ptitle, fontsize=10.8, fontweight="bold")
            ax.grid(True, alpha=0.35)
        axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2, loc="lower right")
        fig.tight_layout()
        save_all(fig, "fig_label_efficiency", fig_dir, paper_img_dir, overleaf_img_dir)
        plt.close(fig)


def _parse_ci(val, center: float) -> tuple[float, float]:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return float(val[0]), float(val[1])
    if isinstance(val, str) and val.startswith("["):
        try:
            lo, hi = ast.literal_eval(val)
            return float(lo), float(hi)
        except Exception:
            pass
    return center, center


def plot_nplm_figures(nplm_dir: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    hs_csv = nplm_dir / "highstats_10k" / "highstats_10k_summary_v3.csv"
    sh_csv = nplm_dir / "all_models_shape" / "nplm_shape_summary_v3.csv"
    ad_csv = nplm_dir / "checks" / "nplm_additive_v3.csv"
    cal_npz = nplm_dir / "checks" / "ae_transformer_d32_cal_arrays_v3.npz"

    if hs_csv.exists():
        df_hs = pd.read_csv(hs_csv)
        null_stats = {}
        for jp in sorted((nplm_dir / "highstats_10k").glob("*_highstats_10k.json")):
            jd = json.loads(jp.read_text())
            m = jd["model"]
            if "null_calibration_10k" in jd:
                null_stats[m] = (float(jd["null_calibration_10k"]["mean"]), float(jd["null_calibration_10k"]["std"]))
            elif "null_calibration" in jd:
                null_stats[m] = (float(jd["null_calibration"]["mean"]), float(jd["null_calibration"]["std"]))
            elif "cal_mean" in jd:
                null_stats[m] = (float(jd["cal_mean"]), float(jd["cal_std"]))

        fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.3), sharex=True)
        plot_models = [
            ("phys_handcrafted_d6", "6-D Physics Obs. (No NN)", "#bc5090", ":", "v"),
            ("vqvae_quant_d8", "VQ-VAE Post-VQ Pool (D=8)", "#a6761d", "-", "D"),
            ("ae_transformer_d32", "Transformer Summary AE (D=32)", "#7570b3", "-", "^"),
            ("ae_mlp_d32", "MLP Summary AE (D=32)", "#D55E00", "-", "o"),
            ("raw_summary_d24", "Direct 24-D Summary (No NN)", "#1a1a1a", "-.", "s"),
            ("ssl_tokens_d8", "Tokenised SSL (D=8)", "#E69F00", "-", "o"),
            ("ssl_tokens_d64", "Tokenised SSL (D=64)", "#b37700", "--", "o"),
            ("ssl_kinematic_d64", "Continuous SSL Kinematic (D=64)", "#009E73", "-", "o"),
            ("supcon_d64", "SupCon (D=64)", "#0072B2", "-", "o"),
            ("supervised_e2e_d64", "Direct Supervised (D=64)", "#003f5c", "--", "s"),
            ("supervised_tokens_e2e_d64", "Direct Token Classifier (D=64)", "#cc79a7", ":", "x"),
        ]

        for col_idx, (sig_name, sig_title) in enumerate([
            ("higgs_portal_v2", "Higgs Portal (Displaced LLP)"),
            ("hidden_valley", "Hidden Valley (Dark Shower)"),
        ]):
            ax_pow = axes[0, col_idx]
            ax_snr = axes[1, col_idx]
            sub_s = df_hs[df_hs["signal"] == sig_name]

            for mname, mlbl, col, ls, mk in plot_models:
                mdf = sub_s[sub_s["model"] == mname].sort_values("frac")
                if mdf.empty:
                    continue
                x = mdf["frac"].values * 100.0
                y_pow = mdf["power_1e2"].values
                cis = [_parse_ci(v, p) for v, p in zip(mdf["power_1e2_ci95"], y_pow)]
                y_lo = np.array([c[0] for c in cis])
                y_hi = np.array([c[1] for c in cis])
                ax_pow.plot(x, y_pow, marker=mk, ms=4.8, lw=1.85, ls=ls, color=col, label=mlbl)
                ax_pow.fill_between(x, y_lo, y_hi, color=col, alpha=0.11)

                snr_med = mdf["snr"].values
                ax_snr.plot(x, snr_med, marker=mk, ms=4.8, lw=1.85, ls=ls, color=col, label=mlbl)
                if mname in null_stats:
                    mu0, sd0 = null_stats[mname]
                    q16 = (mdf["t_q16"].values - mu0) / max(sd0, 1e-6)
                    q84 = (mdf["t_q84"].values - mu0) / max(sd0, 1e-6)
                    ax_snr.fill_between(x, q16, q84, color=col, alpha=0.10)

            ax_pow.axhline(0.01, color="#666666", ls=":", lw=1.0)
            ax_pow.set_ylim(-0.03, 1.04)
            ax_pow.set_ylabel("Empirical Power at $\\alpha = 10^{-2}$", fontsize=10.5)
            ax_pow.set_title(f"({'a' if col_idx == 0 else 'b'}) {sig_title}: Calibrated Power ($10^4$ Nulls)", fontsize=10.8, fontweight="bold")
            ax_pow.grid(True, alpha=0.35)

            ax_snr.set_xlabel("Injected Signal Fraction $f = N_S / N_D$ [%] (Fixed $N_D = 100\\mathrm{k}$)", fontsize=10.5)
            ax_snr.set_ylabel("Standardised Shift $\\mathrm{SNR}$ ($[q_{16}, q_{84}]$)", fontsize=10.5)
            ax_snr.set_title(f"({'c' if col_idx == 0 else 'd'}) {sig_title}: Distribution-Free $\\mathrm{{SNR}}$", fontsize=10.8, fontweight="bold")
            ax_snr.grid(True, alpha=0.35)

        axes[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1, loc="lower right", ncol=2)
        fig.tight_layout()
        save_all(fig, "fig_nplm_significance_curves", fig_dir, paper_img_dir, overleaf_img_dir)
        plt.close(fig)

    if sh_csv.exists():
        df_sh = pd.read_csv(sh_csv)
        df_sh["family"] = [parse_family(m) for m in df_sh["model"]]
        dims = [2, 4, 8, 16, 32, 64]
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
        fams = ["supcon", "ssl_tokens", "ssl_kinematic", "ae_transformer", "ae_mlp", "random_init"]
        for ax, (sname, stitle) in zip(axes, [
            ("higgs_portal_v2", "(a) Higgs Portal (1% Fixed-$N_D$ Injection): $\\mathrm{SNR}$ vs $D$"),
            ("hidden_valley", "(b) Hidden Valley (1% Fixed-$N_D$ Injection): $\\mathrm{SNR}$ vs $D$"),
        ]):
            sub_s = df_sh[(df_sh["signal"] == sname) & (np.isclose(df_sh["frac"], 0.01))]
            for fam in fams:
                sf = sub_s[(sub_s["family"] == fam) & (sub_s["latent_dim"].isin(dims))].sort_values("latent_dim")
                if sf.empty:
                    continue
                ax.plot(sf["latent_dim"], sf["snr"], marker="o", ms=5.0, lw=2.0,
                        ls=("--" if fam == "random_init" else "-"),
                        color=MODEL_COLORS.get(fam, "black"), label=MODEL_LABELS.get(fam, fam))
            for ref_m, ref_lbl, ref_col, ref_ls in [
                ("vqvae_quant_d8", "VQ-VAE Post-VQ Pool (D=8)", "#a6761d", "-."),
                ("raw_summary_d24", "Direct 24-D Summary (No NN)", "#1a1a1a", "-."),
                ("phys_handcrafted_d6", "6-D Physics Obs. (No NN)", "#bc5090", ":"),
            ]:
                rm = sub_s[sub_s["model"] == ref_m]
                if not rm.empty:
                    ax.axhline(float(rm["snr"].iloc[0]), color=ref_col, ls=ref_ls, lw=1.4, label=ref_lbl)
            ax.set_xscale("log", base=2)
            ax.set_xticks(dims)
            ax.set_xticklabels([str(d) for d in dims])
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.set_xlabel("Latent Embedding Dimension $D$", fontsize=10.6)
            ax.set_ylabel("Shape-Only NPLM $\\mathrm{SNR}$ at $1\\%$", fontsize=10.6)
            ax.set_title(stitle, fontsize=10.8, fontweight="bold")
            ax.grid(True, alpha=0.35)
        axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6, loc="upper right")
        fig.tight_layout()
        save_all(fig, "fig_nplm_dim_scaling", fig_dir, paper_img_dir, overleaf_img_dir)
        plt.close(fig)

    if cal_npz.exists() and sh_csv.exists() and ad_csv.exists():
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.55))
        d_cal = np.load(cal_npz)
        t_cal = d_cal["t_cal"]
        t_val = d_cal["t_val"]
        ax0 = axes[0]
        ax0.hist(t_cal, bins=45, density=True, alpha=0.45, color="#0072B2", label=f"Calibration Nulls ($N={len(t_cal):,d}$)")
        ax0.hist(t_val, bins=45, density=True, histtype="step", lw=1.8, color="#1a1a1a", label=f"Independent Val Nulls ($N={len(t_val):,d}$)")
        thr_1e2 = float(np.sort(t_cal)[int(np.ceil((len(t_cal) + 1) * 0.99)) - 1])
        thr_1e3 = float(np.sort(t_cal)[int(np.ceil((len(t_cal) + 1) * 0.999)) - 1])
        ax0.axvline(thr_1e2, color="#E69F00", ls="--", lw=1.7, label=f"$\\alpha=10^{{-2}}$ ($t={thr_1e2:.1f}$)")
        ax0.axvline(thr_1e3, color="#D55E00", ls=":", lw=1.7, label=f"$\\alpha=10^{{-3}}$ ($t={thr_1e3:.1f}$)")
        for fk, col_k, lbl_k in [
            ("higgs_portal_v2_f0p005", "#009E73", "0.5% Higgs Portal ($H_1$)"),
            ("higgs_portal_v2_f0p01", "#7570b3", "1.0% Higgs Portal ($H_1$)"),
        ]:
            if fk in d_cal.files:
                ax0.hist(d_cal[fk], bins=24, density=True, alpha=0.38, color=col_k, label=lbl_k)
        ax0.set_xlabel("NPLM Test Statistic $t$", fontsize=10.8)
        ax0.set_ylabel("Probability Density", fontsize=10.8)
        ax0.set_title("(a) $10{,}000$-Null Empirical Calibration (ae_transformer_d32)", fontsize=10.6, fontweight="bold")
        ax0.legend(frameon=True, facecolor="white", fontsize=7.8, loc="upper right")
        ax0.grid(True, alpha=0.35)

        ax1 = axes[1]
        df_sh = pd.read_csv(sh_csv)
        df_ad = pd.read_csv(ad_csv)
        for mname, col, lbl in [
            ("ae_transformer_d64", "#7570b3", "Transformer Summary AE (D=64)"),
            ("raw_summary_d24", "#1a1a1a", "Direct 24-D Summary (No NN)"),
            ("ssl_kinematic_d64", "#009E73", "Continuous SSL Kinematic (D=64)"),
            ("supcon_d64", "#0072B2", "SupCon (D=64)"),
            ("random_init_d64", "#7f7f7f", "Random Transformer (D=64)"),
        ]:
            s1 = df_sh[(df_sh["model"] == mname) & (df_sh["signal"] == "higgs_portal_v2")].sort_values("frac")
            a1 = df_ad[(df_ad["model"] == mname) & (df_ad["signal"] == "higgs_portal_v2")].sort_values("frac")
            if not s1.empty:
                ax1.plot(s1["frac"] * 100.0, np.maximum(s1["t_median"] - s1["null_mean"], 1.0),
                         marker="o", ms=4.8, lw=1.9, ls="-", color=col, label=f"{lbl} [Fixed $N_D$]")
            if not a1.empty:
                ax1.plot(a1["frac"] * 100.0, np.maximum(a1["t_median"] - a1["null_mean"], 1.0),
                         marker="s", ms=4.4, lw=1.5, ls="--", color=col)
        fracs = np.array([0.005, 0.01, 0.025, 0.05])
        n_b = 100_000.0
        n_s = fracs * n_b
        t_rate = 2.0 * ((n_b + n_s) * np.log(1.0 + n_s / n_b) - n_s)
        ax1.plot(fracs * 100.0, t_rate, color="crimson", ls=":", lw=2.2, label="Pure Rate Excess $t_{\\mathrm{rate}} \\approx N_S^2 / N_B$")
        ax1.set_yscale("log")
        ax1.set_xlabel("Injected Signal Fraction $f$ [%]", fontsize=10.8)
        ax1.set_ylabel("Excess Test Statistic $\\Delta t = t_{\\mathrm{med}} - \\mu_{\\mathrm{null}}$", fontsize=10.8)
        ax1.set_title("(b) Fixed-$N_D$ Shape (solid) vs Additive $N_B+N_S$ (dashed)", fontsize=10.6, fontweight="bold")
        ax1.legend(frameon=True, facecolor="white", fontsize=7.4, loc="upper left")
        ax1.grid(True, alpha=0.35)

        fig.tight_layout()
        save_all(fig, "fig_nplm_calibration_and_rate", fig_dir, paper_img_dir, overleaf_img_dir)
        plt.close(fig)


def plot_physics_controls_v3(res_dir: Path, nplm_dir: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    eff_json = res_dir / "controls_v2" / "hp_2x2_truth_efficiency.json"
    ctrl_csv = nplm_dir / "checks" / "physics_controls_v3.csv"
    zca1_csv = nplm_dir / "checks" / "zca_whitening_v3.csv"
    zca2_csv = nplm_dir / "checks" / "zca_whitening_ext_v3.csv"
    if not ctrl_csv.exists():
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ax0 = axes[0]
    bin_keys = ["[0,1)", "[1,30)", "[30,70)", "[70,150)", "[150,500)", "[500,100000)"]
    bin_labels = ["<1", "1-30", "30-70", "70-150", "150-500", ">500"]
    x_pos = np.arange(len(bin_labels))
    if eff_json.exists():
        eff_data = json.loads(eff_json.read_text())
        if "v2_displaced_3T" in eff_data:
            bdict = eff_data["v2_displaced_3T"]["eff_vs_r_perp_all_charged_pt1GeV"]
            ys, errs = [], []
            for bk in bin_keys:
                if bk in bdict and bdict[bk]["n_truth"] >= 20:
                    p = bdict[bk]["eff"]
                    n = bdict[bk]["n_truth"]
                    ys.append(p)
                    errs.append(np.sqrt(max(p * (1.0 - p) / n, 0.0)))
                else:
                    ys.append(np.nan)
                    errs.append(0.0)
            ax0.errorbar(x_pos, ys, yerr=errs, marker="o", ms=6.0, lw=2.2, capsize=3.5,
                         color="#0072B2", label="Higgs Portal ($m_{A_0}=55$ GeV, $c\\tau_0=100$ mm)")
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(bin_labels, rotation=20, fontsize=8.8)
    ax0.set_ylim(-0.03, 0.70)
    ax0.set_xlabel("Truth Decay Radius $r_{xy} = \\sqrt{v_x^2 + v_y^2}$ [mm]", fontsize=10.2)
    ax0.set_ylabel("Charged Track Finding Efficiency ($p_T > 1$ GeV)", fontsize=10.2)
    ax0.set_title("(a) ACTS Inside-Out Efficiency vs Decay Radius", fontsize=10.5, fontweight="bold")
    ax0.legend(frameon=True, facecolor="white", fontsize=7.8, loc="upper right")
    ax0.grid(True, alpha=0.35)

    df_c = pd.read_csv(ctrl_csv)
    ax1 = axes[1]
    rep_m = [
        ("phys_handcrafted_d6", "6-D Phys."),
        ("vqvae_quant_d8", "VQ Pool-8"),
        ("raw_summary_d24", "Direct 24D"),
        ("ae_transformer_d32", "Transf. AE"),
        ("ae_mlp_d32", "MLP AE"),
        ("ssl_tokens_d8", "SSL Tok-8"),
        ("ssl_kinematic_d64", "SSL Kin-64"),
        ("supcon_d64", "SupCon-64"),
    ]
    rep_m = [(m, l) for m, l in rep_m if m in set(df_c["model"])]
    xm = np.arange(len(rep_m))
    w = 0.26
    u_v = [float(df_c[df_c["model"] == m]["snr_unmodified"].iloc[0]) for m, _ in rep_m]
    n_v = [float(df_c[df_c["model"] == m]["snr_ntrk_matched"].iloc[0]) for m, _ in rep_m]
    d_v = [float(df_c[df_c["model"] == m]["snr_d0z0_masked"].iloc[0]) for m, _ in rep_m]
    ax1.bar(xm - w, u_v, width=w, color="#0072B2", alpha=0.90, label="Unmodified Higgs Portal")
    ax1.bar(xm, n_v, width=w, color="#009E73", alpha=0.88, label="$N_{\\mathrm{trk}}$-Matched to SM")
    ax1.bar(xm + w, d_v, width=w, color="#E69F00", alpha=0.88, label="Impact Params Masked ($d_0,z_0=0$)")
    ax1.set_xticks(xm)
    ax1.set_xticklabels([l for _, l in rep_m], rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Shape-Only NPLM $\\mathrm{SNR}$ at $1\\%$", fontsize=10.2)
    ax1.set_title("(b) Multiplicity vs Impact-Parameter Controls", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", fontsize=7.5, loc="upper right")
    ax1.grid(True, axis="y", alpha=0.35)

    ax2 = axes[2]
    zdfs = [pd.read_csv(p) for p in (zca1_csv, zca2_csv) if p.exists()]
    if zdfs:
        df_z = pd.concat(zdfs, ignore_index=True)
        df_z = df_z[df_z["signal"] == "higgs_portal_v2"].drop_duplicates(subset=["model", "transform"], keep="last")
        zcands = [
            ("phys_handcrafted_d6", "6-D Phys."),
            ("vqvae_quant_d8", "VQ Pool-8"),
            ("raw_summary_d24", "Direct 24D"),
            ("ae_transformer_d32", "Transf. AE"),
            ("ssl_tokens_d64", "SSL Tok-64"),
            ("ssl_kinematic_d64", "SSL Kin-64"),
            ("supcon_d64", "SupCon-64"),
        ]
        zcands = [(m, l) for m, l in zcands if m in set(df_z["model"])]
        xg = np.arange(len(zcands))
        wg = 0.34
        vs, vz = [], []
        for m, _ in zcands:
            rs = df_z[(df_z["model"] == m) & (df_z["transform"] == "standard")]
            rz = df_z[(df_z["model"] == m) & (df_z["transform"] == "zca")]
            vs.append(float(rs["snr_1pct"].iloc[0]) if not rs.empty else 0.0)
            vz.append(float(rz["snr_1pct"].iloc[0]) if not rz.empty else 0.0)
        ax2.bar(xg - wg / 2, vs, width=wg, color="#0072B2", alpha=0.88, label="Diagonal StandardScaler on $\\mathcal{R}$")
        ax2.bar(xg + wg / 2, vz, width=wg, color="#7570b3", alpha=0.88, label="Shrinkage ZCA Whitening on $\\mathcal{R}$")
        ax2.set_xticks(xg)
        ax2.set_xticklabels([l for _, l in zcands], rotation=22, ha="right", fontsize=8.5)
        ax2.set_ylabel("Higgs Portal Shape-Only $\\mathrm{SNR}$ at $1\\%$", fontsize=10.2)
        ax2.set_title("(c) Isotropic vs ZCA-Whitened Kernel Geometry", fontsize=10.5, fontweight="bold")
        ax2.legend(frameon=True, facecolor="white", fontsize=7.5, loc="upper right")
        ax2.grid(True, axis="y", alpha=0.35)

    fig.tight_layout()
    save_all(fig, "fig_physics_controls", fig_dir, paper_img_dir, overleaf_img_dir)
    plt.close(fig)


def plot_nd_scaling_v3(nplm_dir: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    nd_json = nplm_dir / "nd_scaling" / "nd_scaling_v3.json"
    if not nd_json.exists():
        return
    res = json.loads(nd_json.read_text())
    nds = [25_000, 50_000, 100_000, 250_000, 480_000]

    plot_models = [
        ("phys_handcrafted_d6", "6-D Physics Obs. (No NN)", "#bc5090", ":", "v"),
        ("vqvae_quant_d8", "VQ-VAE Post-VQ Pool (D=8)", "#a6761d", "-", "D"),
        ("ae_transformer_d32", "Transformer Summary AE (D=32)", "#7570b3", "-", "^"),
        ("raw_summary_d24", "Direct 24-D Summary (No NN)", "#1a1a1a", "-.", "s"),
        ("ssl_tokens_d8", "Tokenised SSL (D=8)", "#E69F00", "-", "o"),
        ("ssl_tokens_d64", "Tokenised SSL (D=64)", "#b37700", "--", "o"),
        ("ssl_kinematic_d64", "Continuous SSL Kinematic (D=64)", "#009E73", "-", "o"),
        ("supcon_d64", "SupCon (D=64)", "#0072B2", "-", "o"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.2), sharex=True)

    for col, (sname, stitle) in enumerate([
        ("higgs_portal_v2", "Higgs Portal (Displaced LLP)"),
        ("hidden_valley", "Hidden Valley (Dark Shower)"),
    ]):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.axhline(0.01, color="#666666", ls=":", lw=1.0)
        ax_bot.axhline(0.0, color="#666666", ls="--", lw=1.0)
        ax_bot.axhspan(-1.0, 1.0, color="#e8e8e8", alpha=0.6, label="Null $H_0$ ($\\pm 1$ SD)")
        ax_bot.axhline(3.0, color="#333333", ls=":", lw=1.2, label="Three null SDs ($\\mathrm{SNR}=3$)")

        for mname, mlbl, color, ls, mk in plot_models:
            if mname not in res:
                continue
            valid_nds = [nd for nd in nds if str(nd) in res[mname]]
            xs_m = [nd / 1e3 for nd in valid_nds]
            p_050 = [res[mname][str(nd)]["signals"][sname]["0.0050"]["power_1e2"] for nd in valid_nds]
            ci_050 = [res[mname][str(nd)]["signals"][sname]["0.0050"].get("power_1e2_ci95", [p, p]) for nd, p in zip(valid_nds, p_050)]
            p_lo = [c[0] for c in ci_050]
            p_hi = [c[1] for c in ci_050]
            ax_top.plot(xs_m, p_050, color=color, ls=ls, marker=mk, ms=5.2, lw=1.95, label=mlbl)
            ax_top.fill_between(xs_m, p_lo, p_hi, color=color, alpha=0.10)

            snr_025 = [res[mname][str(nd)]["signals"][sname]["0.0025"]["snr"] for nd in nds if str(nd) in res[mname]]
            q16_025 = [res[mname][str(nd)]["signals"][sname]["0.0025"]["snr_q16"] for nd in nds if str(nd) in res[mname]]
            q84_025 = [res[mname][str(nd)]["signals"][sname]["0.0025"]["snr_q84"] for nd in nds if str(nd) in res[mname]]
            ax_bot.plot(xs_m, snr_025, color=color, ls=ls, marker=mk, ms=5.2, lw=1.95, label=mlbl)
            ax_bot.fill_between(xs_m, q16_025, q84_025, color=color, alpha=0.10)

        ax_top.set_ylim(-0.03, 1.04)
        ax_top.set_title(f"({'a' if col == 0 else 'b'}) {stitle}: Calibrated Power vs $N_D$ ($f = 0.50\\%$)", fontsize=10.6, fontweight="bold")
        ax_top.grid(True, alpha=0.35)

        ax_bot.set_xscale("log")
        ax_bot.set_xticks([25, 50, 100, 250, 480])
        ax_bot.set_xticklabels(["25k", "50k", "100k", "250k", "480k"])
        ax_bot.xaxis.set_minor_locator(mticker.NullLocator())
        ax_bot.set_xlabel("Experimental Dataset Size $N_D$ (Unified $N_R = 10^6$ Reference)", fontsize=10.5)
        ax_bot.set_title(f"({'c' if col == 0 else 'd'}) {stitle}: Sub-Percent $\\mathrm{{SNR}}$ Scaling ($f = 0.25\\%$)", fontsize=10.6, fontweight="bold")
        ax_bot.grid(True, alpha=0.35)

    axes[0, 0].set_ylabel("Calibrated Power at $\\alpha = 10^{-2}$", fontsize=10.5)
    axes[1, 0].set_ylabel("Standardised Shift $\\mathrm{SNR}$ ($[q_{16}, q_{84}]$)", fontsize=10.5)
    axes[0, 0].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    save_all(fig, "fig_exclusion_and_nd_scaling", fig_dir, paper_img_dir, overleaf_img_dir)
    plt.close(fig)


def plot_vqvae_fidelity_v3(fid_dir: Path, fig_dir: Path, paper_img_dir: Path, overleaf_img_dir: Path):
    npz_p = fid_dir / "vqvae_plot_arrays_v3.npz"
    sum_p = fid_dir / "vqvae_fidelity_summary_v3.json"
    if not (npz_p.exists() and sum_p.exists()):
        return
    d = np.load(npz_p)
    s = json.loads(sum_p.read_text())
    tm = s["track_metrics_sm"]
    em = s["event_metrics_sm"]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.9))
    panels = [
        (d["t_sm_symlog_d0"], d["r_sm_symlog_d0"], r"Modelled Track $\mathrm{symlog}(d_0/\mathrm{mm})$", (-2.2, 2.2), False, tm["symlog_d0"], "(a)"),
        (d["t_sm_eta"], d["r_sm_eta"], r"Modelled Track $\eta$", (-3.6, 3.6), False, tm["eta"], "(b)"),
        (d["t_sm_dphi"], d["r_sm_dphi"], r"Derived $\Delta\phi = \mathrm{atan2}(\sin\Delta\phi, \cos\Delta\phi)$ [rad]", (-np.pi, np.pi), False, tm["derived_dphi_atan2"], "(c)"),
        (d["ht_t"], d["ht_r"], r"Derived Event $H_T = \sum p_T$ [GeV]", (0, 600), True, em["HT_GeV"], "(d)"),
        (d["lpt_t"], d["lpt_r"], r"Derived Event Leading Track $p_T$ [GeV]", (0, 180), True, em["lead_pT_GeV"], "(e)"),
        (d["met_t"], d["met_r"], r"Derived Track $|\vec{p}_T^{\mathrm{miss}}|$ [GeV]", (0, 160), True, em["track_MET_GeV"], "(f)"),
    ]

    for ax, (arr_t, arr_r, xlabel, rng_x, logy, m, tag) in zip(axes.flat, panels):
        ax.hist(arr_t, bins=60, range=rng_x, density=True, histtype="step", lw=1.8, color="#1a1a1a", label="Ground Truth")
        ax.hist(arr_r, bins=60, range=rng_x, density=True, alpha=0.45, color="#0072B2", label="VQ-VAE ($K=8192$)")
        ax.set_xlabel(xlabel, fontsize=10.2)
        ax.set_ylabel("Probability Density", fontsize=10.0)
        ax.set_title(f"{tag} $R^2 = {m['r2']:.3f}$, $W_1/\\mathrm{{IQR}} = {m['w1_over_iqr']:.3f}$", fontsize=10.2, fontweight="bold")
        if logy:
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=8.4)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_all(fig, "fig_vqvae_fidelity", fig_dir, paper_img_dir, overleaf_img_dir)
    plt.close(fig)


def generate_latex_tables(res_dir: Path, fig_dir: Path, paper_dir: Path):
    t3_csv = res_dir / "probes_v3" / "three_level_classification_v3.csv"
    carb_json = res_dir / "carbon_v3" / "carbon_full_reproduction_v3.json"

    lines = ["% Auto-generated v3 benchmark tables from make_paper_figures_v3.py\n"]
    if t3_csv.exists():
        df3 = pd.read_csv(t3_csv)
        lines.append("% === TABLE 1: 3-LEVEL CLASSIFICATION BENCHMARK ===")
        lines.append("\\begin{tabular}{llcccccc}")
        lines.append("\\toprule")
        lines.append("\\textbf{Level / Model} & $D$ & $\\text{erank}_{\\text{SM}}$ & \\textbf{Direct Head Acc} & \\textbf{Linear Probe Acc} & \\textbf{MLP Probe Acc} & \\textbf{HP AUC} & \\textbf{HV AUC} \\\\")
        lines.append("\\midrule")
        for _, r in df3.iterrows():
            e2e = f"{r['e2e_head_acc']:.4f}" if pd.notna(r["e2e_head_acc"]) else "---"
            lines.append(
                f"\\texttt{{{r['model'].replace('_', '\\_')}}} & {int(r['dim'])} & {r['erank_sm']:.2f} & {e2e} & "
                f"{r['linear_probe_acc']:.4f} & {r['mlp_probe_acc']:.4f} & {r['ood_hp_v2_auc']:.4f} & {r['ood_hv_auc']:.4f} \\\\"
            )
        lines.append("\\bottomrule\n\\end{tabular}\n")

    if carb_json.exists():
        cj = json.loads(carb_json.read_text())
        lines.append("% === CARBON FOOTPRINT BREAKDOWN TABLE ===")
        lines.append("\\begin{tabular}{lccccc}")
        lines.append("\\toprule")
        lines.append("\\textbf{Pipeline Stage} & \\textbf{GPU-h} & \\textbf{Mean GPU W} & \\textbf{Facility kWh (PUE 1.08)} & $\\textbf{kg CO}_2\\textbf{e}$ \\textbf{(LBNL)} & $\\textbf{kg CO}_2\\textbf{e}$ \\textbf{(CAMX)} \\\\")
        lines.append("\\midrule")
        for st in cj["stages"]:
            lines.append(
                f"{st['stage'].replace('&', '\\&')} & {st['gpu_hours']:.2f} & {st['avg_gpu_watts']:.0f} & "
                f"{st['facility_kwh_pue1p08']:.2f} & {st['co2e_kg_nersc_lbnl']:.2f} & {st['co2e_kg_camx_cc']:.2f} \\\\"
            )
        tot = cj["totals"]
        lines.append("\\midrule")
        lines.append(
            f"\\textbf{{Total Single Reproduction}} & \\textbf{{{tot['total_gpu_hours']:.2f}}} & \\textbf{{{tot['mean_gpu_power_watts']:.0f}}} & "
            f"\\textbf{{{tot['total_facility_kwh_nersc_pue1p08']:.2f}}} & \\textbf{{{tot['total_co2e_kg_nersc_lbnl_0p21']:.2f}}} & \\textbf{{{tot['total_co2e_kg_camx_cc_0p24']:.2f}}} \\\\"
        )
        lines.append("\\bottomrule\n\\end{tabular}\n")

    out_tex = fig_dir / "tables_v3.tex"
    out_tex.write_text("\n".join(lines))
    if paper_dir.exists():
        shutil.copy2(out_tex, paper_dir / "tables_v3.tex")
    print(f"[tables_v3] Saved {out_tex}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True,
                    help="results root to plot, e.g. .../results/v4_vq6_inputs (no default: the old roots carry feat7 numbers)")
    ap.add_argument("--cache-dir", type=Path, default=Path("/pscratch/sd/d/danieltm/fm_cache_v3"))
    ap.add_argument("--eval-parquet", type=Path, default=Path("/global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/evaluation_pu0.parquet"))
    ap.add_argument("--paper-dir", type=Path, default=Path("/pscratch/sd/d/danieltm/fm_sprint_v3/Foundation-Models/paper"))
    ap.add_argument("--overleaf-dir", type=Path, default=Path("/pscratch/sd/d/danieltm/fm_sprint_v3/overleaf_6aed"))
    args = ap.parse_args()

    res_dir = args.results_dir
    fig_dir = res_dir / "figures_v3"
    paper_img_dir = args.paper_dir / "images"
    overleaf_img_dir = args.overleaf_dir / "images"

    build_architecture_diagrams(fig_dir, paper_img_dir, overleaf_img_dir)
    plot_dataset_distributions(args.cache_dir, args.eval_parquet, fig_dir, paper_img_dir, overleaf_img_dir)
    plot_latent_pca_and_d2_crowding(res_dir / "embeddings_v3", fig_dir, paper_img_dir, overleaf_img_dir)
    plot_probe_scaling_and_label_efficiency(res_dir / "probes_v3", fig_dir, paper_img_dir, overleaf_img_dir)
    plot_nplm_figures(res_dir / "nplm_v3", fig_dir, paper_img_dir, overleaf_img_dir)
    plot_physics_controls_v3(res_dir, res_dir / "nplm_v3", fig_dir, paper_img_dir, overleaf_img_dir)
    plot_nd_scaling_v3(res_dir / "nplm_v3", fig_dir, paper_img_dir, overleaf_img_dir)
    plot_vqvae_fidelity_v3(res_dir / "vqvae_fidelity_v3", fig_dir, paper_img_dir, overleaf_img_dir)
    generate_latex_tables(res_dir, fig_dir, args.paper_dir)


if __name__ == "__main__":
    main()
