"""fig_dataset_distributions, print-size redraw (19 Dec).
Data selection copied verbatim from Foundation-Models-sprint/unified_suite/make_paper_figures_v3.py
(plot_dataset_distributions, the script that wrote results/v4_vq6_inputs/figures_v3/fig_dataset_distributions.pdf,
md5-identical to the paper's copy): same parquet, same rng(42) sampling, same symlog = sign(x) ln(1+|x|/mm).
Changes: drawn at the printed width (6.3 in) with >= 8 pt text; panel (c) uses integer-aligned bins
(edges at k - 0.5, width 3 tracks) instead of 52 bins of width 160/52 over [0, 160], which gave aliasing spikes;
shared legend below the panels; all three titles at one height.
Needs pyarrow: run with /global/common/software/nersc9/pytorch/2.13.0/bin/python.
Usage: fig_dataset_distributions_1219.py OUT_PDF [PNG]"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EVAL = "/global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/evaluation_pu0.parquet"
CACHE = Path(__file__).resolve().parent / "fig_dataset_distributions_cache.npz"
OUT = Path(sys.argv[1]); PNG = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT.with_suffix(".png")


def _symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load():
    if CACHE.exists():
        c = np.load(CACHE); return {g: c[f"d0_{g}"] for g in ("sm", "hp", "hv")}, {g: c[f"n_{g}"] for g in ("sm", "hp", "hv")}
    import pyarrow.parquet as pq
    rng = np.random.default_rng(42)
    pf = pq.ParquetFile(EVAL)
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
    d0 = {g: np.concatenate(v) for g, v in d0_by_group.items()}
    n = {g: np.asarray(v, dtype=np.int32) for g, v in ntrk_by_group.items()}
    np.savez(CACHE, **{f"d0_{g}": d0[g] for g in d0}, **{f"n_{g}": n[g] for g in n})
    return d0, n


d0, ntrk = load()
for g in d0:
    print(g, "events", len(ntrk[g]), "tracks", len(d0[g]), "max N", ntrk[g].max())

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
                     "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#333333", "grid.color": "#e2e2e2", "grid.linewidth": 0.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
spec = [("sm", r"SM ($t\bar{t}$, ggF $H$, $HH$)", "#1a1a1a", "-", 1.2),
        ("hp", "Higgs Portal", "#0072B2", "-", 1.3),
        ("hv", "Hidden Valley", "#009E73", "--", 1.25)]
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
nbins = np.arange(-0.5, 161.5 + 1e-9, 3.0)  # integer-aligned: each bin holds exactly 3 integer counts
for g, name, c, ls, lw in spec:
    axes[0].hist(d0[g], bins=80, range=(-3.6, 3.6), density=True, histtype="step", color=c, ls=ls, lw=lw)
    axes[1].hist(np.abs(d0[g]), bins=60, range=(0.0, 3.6), density=True, histtype="step", color=c, ls=ls, lw=lw)
    axes[2].hist(ntrk[g], bins=nbins, density=True, histtype="step", color=c, ls=ls, lw=lw)

mm_signed = [-30, -10, -3, -1, 0, 1, 3, 10, 30]
ax = axes[0]
ax.set_yscale("log"); ax.set_xlim(-3.6, 3.6)
ax.set_xticks([float(_symlog(np.array(v))) for v in mm_signed]); ax.set_xticklabels([f"{v:d}" for v in mm_signed])
ax.set_xlabel("Transverse impact parameter\n" + r"$d_0$ [mm] (symlog scale)")
ax.set_ylabel("Track probability density")
sec0 = ax.secondary_xaxis("top"); sec0.set_xticks([-3, -2, -1, 0, 1, 2, 3])
sec0.set_xticklabels(["-3", "-2", "-1", "0", "1", "2", "3"], color="#555555")
sec0.set_xlabel(r"$\mathrm{symlog}(d_0/\mathrm{mm})$", color="#555555", labelpad=1)

mm_abs = [0, 1, 2, 5, 10, 20, 35]
ax = axes[1]
ax.set_yscale("log"); ax.set_xlim(0.0, 3.6)
ax.set_xticks([float(_symlog(np.array(v))) for v in mm_abs]); ax.set_xticklabels(["0", "1", "2", "5", "10", "20", "35"])
ax.axvline(float(_symlog(np.array(1.0))), color="#888888", ls=":", lw=0.9)
ax.axvline(float(_symlog(np.array(10.0))), color="#888888", ls=":", lw=0.9)
ax.set_xlabel("Unsigned transverse impact\n" + r"parameter $|d_0|$ [mm] (symlog scale)")
ax.set_ylabel("Track probability density")
sec1 = ax.secondary_xaxis("top"); sec1.set_xticks([0, 1, 2, 3]); sec1.set_xticklabels(["0", "1", "2", "3"], color="#555555")
sec1.set_xlabel(r"$|\mathrm{symlog}(d_0/\mathrm{mm})|$", color="#555555", labelpad=2)

ax = axes[2]
ax.set_xlim(-0.5, 161.5)
ax.set_xlabel("Reconstructed track\n" + r"multiplicity $N_{\mathrm{tracks}}$")
ax.set_ylabel("Event probability density")
for a in axes:
    a.grid(True, alpha=0.35)
fig.tight_layout(rect=(0, 0.075, 1, 0.93), w_pad=0.8, h_pad=0)
# titles at one common height above the secondary axes
for a, t in zip(axes, [r"(a) Signed $d_0$", r"(b) Tail of $|d_0|$", r"(c) Track multiplicity"]):
    bb = a.get_position(); fig.text(0.5 * (bb.x0 + bb.x1), 0.985, t, ha="center", va="top", fontsize=9)
fig.legend(handles=[Line2D([], [], color=c, ls=ls, lw=lw + 0.3, label=name) for _, name, c, ls, lw in spec],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.5, labelspacing=0.25)
fig.savefig(OUT, dpi=240)
fig.savefig(PNG, dpi=150)
print("wrote", OUT)
