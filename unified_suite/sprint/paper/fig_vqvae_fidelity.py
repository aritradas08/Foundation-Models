"""Fig. 15 (fig_vqvae_fidelity) redraw, presentation only, 19 Dec 2026.
Same arrays and metrics as make_paper_figures_v3.plot_vqvae_fidelity_v3
(results/vqvae_fidelity_v3/vqvae_plot_arrays_v3.npz + vqvae_fidelity_summary_v3.json),
same bins (60) and ranges. Changes: 'Ground Truth' -> 'Input tracks', one shared
legend above the panels, figure drawn at printed size (0.96 x 6.5 in) with fonts >= 8 pt."""
import glob, json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for _f in glob.glob(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "STIX*.ttf")):
    matplotlib.font_manager.fontManager.addfont(_f)
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
    "grid.color": "#e2e2e2", "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 8.5,
})
fid = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/vqvae_fidelity_v3")
out = Path(sys.argv[1])
d = np.load(fid / "vqvae_plot_arrays_v3.npz")
s = json.loads((fid / "vqvae_fidelity_summary_v3.json").read_text())
tm, em = s["track_metrics_sm"], s["event_metrics_sm"]
panels = [
    (d["t_sm_symlog_d0"], d["r_sm_symlog_d0"], r"Track $\mathrm{symlog}(d_0/\mathrm{mm})$", (-2.2, 2.2), False, tm["symlog_d0"], "(a)"),
    (d["t_sm_eta"], d["r_sm_eta"], r"Track $\eta$", (-3.6, 3.6), False, tm["eta"], "(b)"),
    (d["t_sm_dphi"], d["r_sm_dphi"], r"Track $\Delta\phi$ [rad]", (-np.pi, np.pi), False, tm["derived_dphi_atan2"], "(c)"),
    (d["ht_t"], d["ht_r"], r"Event $H_T = \sum p_T$ [GeV]", (0, 600), True, em["HT_GeV"], "(d)"),
    (d["lpt_t"], d["lpt_r"], r"Leading track $p_T$ [GeV]", (0, 180), True, em["lead_pT_GeV"], "(e)"),
    (d["met_t"], d["met_r"], r"Track $|\vec{p}_T^{\,\mathrm{miss}}|$ [GeV]", (0, 160), True, em["track_MET_GeV"], "(f)"),
]
fig, axes = plt.subplots(2, 3, figsize=(6.24, 4.1))
for i, (ax, (t, r, xl, rng, logy, m, tag)) in enumerate(zip(axes.flat, panels)):
    ax.hist(t, bins=60, range=rng, density=True, histtype="step", lw=1.1, color="#1a1a1a", label="Input tracks")
    ax.hist(r, bins=60, range=rng, density=True, alpha=0.45, color="#0072B2", label="VQ-VAE reconstruction ($K=8192$)")
    ax.set_xlabel(xl)
    if i % 3 == 0:
        ax.set_ylabel("Probability density")
    ax.set_title(f"{tag} $R^2 = {m['r2']:.3f}$, $W_1/\\mathrm{{IQR}} = {m['w1_over_iqr']:.3f}$", loc="left")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix("." + ext), dpi=240, bbox_inches="tight")
print("saved", out)
