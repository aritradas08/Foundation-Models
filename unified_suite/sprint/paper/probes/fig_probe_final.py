"""fig_probe_scaling and fig_label_efficiency, final state (sec5, 19 Dec). Same layout and style as
make_paper_figures_v3.plot_probe_scaling_and_label_efficiency, plus the masked set flow-matching autoencoder
(two scales): its D-scan (seed 0; open marker with +-1 SD over three pretraining seeds at D=8), its frozen probes,
LP-FT and the same encoder trained from scratch on the labelled events. The eight hand-built observables replace the
six-observable reference line. Frozen-probe numbers for every model: converged refit (probe_refit.py, via sec5_data). Usage: fig_probe_final.py [out_dir] (default overleaf_6aed/images/; PNGs to sec5/png/)."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as mticker
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sec5_data import DIMS, BEST, HB8, probes, best_scan, label_curves, SEC5, ROOT  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
NEWC = "#2f7f6f"
LAB = {"supcon": "Supervised contrastive", "ssl_tokens": "Contrastive, tokens", "ssl_kinematic": "Contrastive, continuous",
       "ae_transformer": "Summary AE, set transformer", "ae_mlp": "Summary AE, MLP", "random_init": "Untrained set transformer",
       "best": "Masked set flow-matching AE"}
COL = {"supcon": "#0072B2", "ssl_tokens": "#E69F00", "ssl_kinematic": "#009E73", "ae_transformer": "#7570b3", "ae_mlp": "#D55E00",
       "random_init": "#7f7f7f", "best": NEWC}

df = probes()
fam = lambda m: m.rsplit("_d", 1)[0] if "_d" in m else m  # noqa: E731
# 19 Dec: both figures drawn at the printed width (6.3 in) so 8 pt here is 8 pt on the page; shared legends below the panels
plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.95))
for ax, (col, title) in zip(axes, [("sm3_linear_auc", "(a) Three SM processes"),
                                   ("ood_hp_v2_auc", "(b) SM versus Higgs Portal"),
                                   ("ood_hv_auc", "(c) SM versus Hidden Valley")]):
    for f in ["supcon", "ssl_tokens", "ssl_kinematic", "ae_transformer", "ae_mlp", "random_init"]:
        sub = df[df["model"].isin([f"{f}_d{D}" for D in DIMS])].copy(); sub["D"] = sub["latent_dim"]; sub = sub.sort_values("D")
        ax.plot(sub["D"], sub[col], marker="o", ms=2.6, lw=1.0, color=COL[f], ls="--" if f == "random_init" else "-", label=LAB[f], alpha=0.9)
        seeds = df[df["model"].isin([f"{f}_d64", f"{f}_d64_s1", f"{f}_d64_s2"])]
        if len(seeds) >= 2:
            ax.errorbar([64], [seeds[col].mean()], yerr=[seeds[col].std(ddof=1)], fmt="D", ms=3.0, mfc="white", mec=COL[f],
                        ecolor=COL[f], elinewidth=1.0, capsize=2.0, zorder=6)
    line, seeds = best_scan(df)
    if len(line):
        ax.plot(line["latent_dim"], line[col], marker="o", ms=3.2, lw=1.5, color=NEWC, label=LAB["best"], zorder=7)
    if len(seeds) >= 2:
        ax.errorbar([8 * 1.12], [seeds[col].mean()], yerr=[seeds[col].std(ddof=1)], fmt="D", ms=3.2, mfc="white", mec=NEWC,
                    ecolor=NEWC, elinewidth=1.0, capsize=2.2, zorder=8)
    for m, lbl, c, ls in [("supervised_e2e_d64", "Supervised classifier, $D=64$", "#003f5c", ":"),
                          ("raw_summary_d24", "24-number summary", "#1a1a1a", "-."), (HB8, "Eight hand-built observables", "#c07a2f", (0, (5, 2)))]:
        r = df[df["model"] == m]
        if len(r):
            ax.axhline(float(r[col].iloc[0]), color=c, ls=ls, lw=1.0, label=lbl)
    ax.set_xscale("log", base=2); ax.set_xticks(DIMS); ax.set_xticklabels([str(d) for d in DIMS]); ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Embedding dimension $D$", fontsize=8, labelpad=1); ax.set_ylabel("Test ROC-AUC", fontsize=8, labelpad=1)
    ax.set_title(title, fontsize=8, fontweight="bold", pad=3); ax.grid(True, alpha=0.35, lw=0.4); ax.tick_params(length=2, pad=1.5)
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.235, 1, 1), w_pad=0.6)
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=0.8, labelspacing=0.2, borderaxespad=0.1)
fig.savefig(OUT / "fig_probe_scaling.pdf", dpi=240); fig.savefig(SEC5 / "png/fig_probe_scaling.png", dpi=80, bbox_inches="tight")
plt.close(fig)

le = label_curves()
B0 = BEST.format(D=8, s=0)
curves = [  # (model key in le, label, colour, ls, marker, lw)
    ("supcon_d64", "Supervised contrastive, frozen", "#0072B2", "-", "o", 1.7),
    ("ssl_kinematic_lpft_d64", "Contrastive, continuous, LP-FT", "#66c2a5", "-", "^", 1.9),
    ("ssl_tokens_lpft_d64", "Contrastive, tokens, LP-FT", "#b37700", "-", "^", 1.9),
    ("ssl_kinematic_d64", "Contrastive, continuous, frozen", "#009E73", "-", "o", 1.5),
    ("ssl_tokens_d64", "Contrastive, tokens, frozen", "#E69F00", "-", "o", 1.5),
    ("ae_transformer_d64", "Summary autoencoder, set transformer, frozen", "#7570b3", "-", "o", 1.5),
    ("raw_summary_d24", "24-number summary", "#1a1a1a", "-.", "o", 1.5),
    (HB8, "Eight hand-built observables", "#c07a2f", (0, (5, 2)), "o", 1.5),
    ("supervised_scratch_d64", "From scratch, continuous tracks", "#CC79A7", "--", "s", 1.7),
    ("supervised_tokens_scratch_d64", "From scratch, tokens", "#d95f02", "--", "s", 1.7),
    ("random_init_d64", "Untrained set transformer, frozen", "#7f7f7f", "--", "o", 1.4),
    (B0, "Masked set flow-matching AE, frozen", NEWC, "-", "o", 2.3),
    (f"{B0}_lpft", "Masked set flow-matching AE, LP-FT", NEWC, "-", "^", 2.3),
    (f"{B0}_scratch", "Masked set flow-matching encoder, from scratch", NEWC, "--", "s", 2.0),
]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.75), sharey=True)
for ax, (pt, title) in zip(axes, [("linear", "(a) Linear probes, LP-FT, from scratch"),
                                  ("mlp", "(b) Two-layer MLP probes, from scratch")]):
    sp = le[le["probe_type"] == pt]
    for m, lbl, c, ls, mk, lw in curves:
        s = sp[sp["model"] == m].sort_values("n_labeled")
        if s.empty:
            continue
        ax.plot(s["n_labeled"], s["auc_mean"], marker=mk, ms=3.0, lw=0.6 * lw, ls=ls, color=c, label=lbl)
        ax.fill_between(s["n_labeled"], s["auc_mean"] - s["auc_std"], s["auc_mean"] + s["auc_std"], color=c, alpha=0.10)
    ax.set_xscale("log"); ax.set_xlabel("Labelled SM events $N_{\\mathrm{labelled}}$", fontsize=8.5, labelpad=1)
    ax.set_title(title, fontsize=8, fontweight="bold", pad=3); ax.grid(True, alpha=0.35, lw=0.4); ax.tick_params(length=2, pad=1.5)
axes[0].set_ylabel("Test macro ROC-AUC", fontsize=8.5, labelpad=1)
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.31, 1, 1), w_pad=0.8)
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.2, labelspacing=0.2, borderaxespad=0.1)
fig.savefig(OUT / "fig_label_efficiency.pdf", dpi=240); fig.savefig(SEC5 / "png/fig_label_efficiency.png", dpi=80, bbox_inches="tight")
print("best-model D available:", sorted(best_scan(df)[0]["latent_dim"].tolist()), "| seeds at D=8:", len(best_scan(df)[1]))
