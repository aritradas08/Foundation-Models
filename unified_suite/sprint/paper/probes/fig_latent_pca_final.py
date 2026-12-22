"""Final fig_latent_pca_grid (sec5, 19 Dec): 3x3 grid, the six panels of the earlier figure plus three new ones.
Based on consolidate_1219/figs/fig_latent_pca_v5.py. Candidate update of fig_latent_pca_grid: same method and style as make_paper_figures_v3.plot_latent_pca_and_d2_crowding
(PCA fit on 20k coordinate-standardised SM events, 45%/80% density contours, unstandardised SM effective rank), with
panels (d)-(f) replaced by the eight hand-built observables, masked set diffusion and the masked set flow-matching
autoencoder. Output: overleaf_6aed/images/fig_latent_pca_grid_v5.pdf (new file; the paper's fig_latent_pca_grid.pdf is untouched)."""
import sys, gc, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
V4 = "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v4_vq6_inputs/embeddings_v3/"
PNG = __file__.rsplit("/", 1)[0] + "/png/"
V5 = "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/embeddings/"
models = [(V4 + "supcon_d64.npz", "(a) Supervised contrastive,\nD=64"), (V4 + "ssl_kinematic_d64.npz", "(b) Contrastive, continuous,\nD=64"),
          (V4 + "ssl_tokens_d64.npz", "(c) Contrastive, tokens,\nD=64"), (V4 + "ae_transformer_d64.npz", "(d) Summary autoencoder,\nset transformer, D=64"),
          (V4 + "vqvae_quant_d8.npz", "(e) Mean-pooled codebook\nvectors, D=8"), (V4 + "raw_summary_d24.npz", "(f) 24-number summary\n"),
          (V5 + "base_hb6dz_d8.npz", "(g) Eight hand-built\nobservables"), (V5 + "msdw_ptw_d8_s0_dzc4.npz", "(h) Masked set diffusion,\nD=8"),
          (V5 + "msajm_ptw_d8_s0_dzip2.npz", "(i) Masked set flow-matching\nautoencoder, D=8")]
N_PAPER = 1_693_962  # rows of the paper evaluation set; v5 files append extra samples after them


def erank100k(z):  # as the paper tables: Roy-Vetterli rank of the unstandardised covariance on 100k SM events (rng 42)
    if len(z) > 100_000:
        z = z[np.random.default_rng(42).choice(len(z), size=100_000, replace=False)]
    zc = z.astype(np.float64) - z.mean(0, dtype=np.float64); p = np.linalg.svd(zc, full_matrices=False, compute_uv=False) ** 2
    p = p / p.sum(); p = p[p > 0]; return float(np.exp(-(p * np.log(p)).sum()))


def contour(ax, pts, xlim, ylim, color, ls="-", lw=1.5, fill=False):
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=64, range=[xlim, ylim], density=True)
    Hs = gaussian_filter(H.T, sigma=1.6)
    if Hs.max() <= 0: return
    flat = np.sort(Hs.ravel())[::-1]; csum = np.cumsum(flat); csum /= max(csum[-1], 1e-12)
    l80 = flat[min(np.searchsorted(csum, 0.80), len(flat) - 1)]; l45 = flat[min(np.searchsorted(csum, 0.45), len(flat) - 1)]
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]); levels = sorted({float(l80), float(l45)})
    if levels and levels[0] > 0:
        if fill: ax.contourf(xc, yc, Hs, levels=[levels[0], Hs.max() * 1.05], colors=[color], alpha=0.12)
        ax.contour(xc, yc, Hs, levels=levels, colors=[color], linestyles=ls, linewidths=lw)


rng = np.random.default_rng(42)
# 19 Dec: drawn at the printed width (6.3 in) so 8 pt here is 8 pt on the page; shared legend above the grid
plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})
fig, axes = plt.subplots(3, 3, figsize=(6.3, 6.9))
spec = [(0, "$t\\bar{t}$ (SM)", "#0072B2", "-", False), (1, "ggF $H$ (SM)", "#009E73", "-", False), (2, "$HH$ (SM)", "#E69F00", "-", False),
        (4, "Hidden Valley (BSM)", "#7570b3", "--", True), (3, "Higgs Portal (BSM)", "#D55E00", "-", True)]
for ax, (path, title) in zip(axes.flat, models):
    d = np.load(path, mmap_mode="r"); labels = np.array(d["labels"])[:N_PAPER]
    sm = np.where(labels < 3)[0]; fit = np.sort(rng.choice(sm, size=min(20_000, len(sm)), replace=False))
    z = np.array(d["z"][fit], dtype=np.float64)
    ev = np.clip(np.linalg.eigvalsh(np.cov(z, rowvar=False)), 1e-12, None); p = ev / ev.sum(); er = erank100k(np.array(d["z"][:N_PAPER])[sm])
    mu, sd = z.mean(0, keepdims=True), np.maximum(z.std(0, keepdims=True), 1e-6)
    pca = PCA(n_components=2, random_state=42); P = pca.fit_transform((z - mu) / sd); ve = pca.explained_variance_ratio_ * 100
    lo, hi = np.percentile(P, [1.0, 99.0], axis=0); px, py = 0.22 * (hi - lo)
    xlim, ylim = (float(lo[0] - px), float(hi[0] + px)), (float(lo[1] - py), float(hi[1] + py))
    for lbl, name, c, ls, bsm in spec:
        idx = np.where(labels == lbl)[0]; sub = np.sort(rng.choice(idx, size=min(4_000, len(idx)), replace=False))
        pts = pca.transform((np.array(d["z"][sub], dtype=np.float64) - mu) / sd)
        ax.scatter(pts[:900, 0], pts[:900, 1], s=(1.6 if bsm else 0.9), c=c, alpha=(0.3 if bsm else 0.16), edgecolors="none", rasterized=True)
        contour(ax, pts, xlim, ylim, c, ls=ls, lw=(1.0 if bsm else 0.75), fill=bsm); ax.plot([], [], color=c, ls=ls, lw=1.4, label=name)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_title(title, fontsize=8, fontweight="bold", pad=3)
    ax.set_xlabel(f"PC1 ({ve[0]:.1f}% SM var.)", fontsize=8, labelpad=1); ax.set_ylabel(f"PC2 ({ve[1]:.1f}% SM var.)", fontsize=8, labelpad=1)
    ax.text(0.03, 0.95, f"$\\mathrm{{erank}}_{{\\mathrm{{SM}}}} = {er:.1f}$", transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cccccc", alpha=0.9))
    ax.grid(True, alpha=0.3, lw=0.4); ax.tick_params(length=2, pad=1.5); print(title.replace("\n", " "), "erank", round(er, 2), "n_rows", len(labels)); del d; gc.collect()
h, l = axes.flat[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6, w_pad=0.4)
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.0)
fig.savefig(OUT + "fig_latent_pca_grid.pdf", dpi=300); fig.savefig(PNG + "fig_latent_pca_grid.png", dpi=90, bbox_inches="tight")
