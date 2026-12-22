"""Appendix figure: joint-test f50 on HP and HV against the embedding size D in {2, 4, 8, 16, 32, 64} for the masked
two-scale set flow-matching autoencoder (pretraining seed 0, embeddings msajm_ptw_d{D}_s0_dzip2), five reference/test
splits (dots) and their mean (line); dotted: eight hand-built observables (mean over the same five splits).
Inputs: score files via figs/load_v5.joint. Outputs: overleaf_6aed/images/fig_f50_vs_D_v5.pdf, png here, dscan_v5.csv.
Only D values with all five splits are drawn (others are listed as incomplete)."""
import csv, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "../f50"))
from load_v5 import joint
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
Ds = [2, 4, 8, 16, 32, 64]; rows = []; inc = []
for D in Ds:
    J = joint(f"msajm_ptw_d{D}_s0_dzip2")
    if len(J) < 5: inc.append(f"D={D}: {len(J)} splits"); continue
    for d, v in J.items():
        for s in ("HP", "HV"): rows.append(dict(D=D, draw=d, signal=s, f50=round(v[s], 4)))
if inc: print("incomplete:", "; ".join(inc))
if not rows: sys.exit("no complete D yet")
with open(os.path.join(H, "dscan_v5.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
B = joint("base_hb6dz_d8")
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
for ax, s, title in ((axs[0], "HP", "Higgs Portal"), (axs[1], "HV", "Hidden Valley")):
    dd = sorted({r["D"] for r in rows}); m = []
    for D in dd:
        v = [r["f50"] for r in rows if r["D"] == D and r["signal"] == s]; m.append(np.mean(v))
        ax.plot([D] * len(v), v, "o", ms=3, color="#2f7f6f", alpha=0.6)
        print(f"{s} D={D}: mean f50 {np.mean(v):.3f}% splits {sorted(v)}")
    ax.plot(dd, m, "-", color="#2f7f6f", lw=1.5, label="Masked set flow matching, two scales")
    ax.axhline(np.mean([B[d][s] for d in range(5)]), color="#c07a2f", lw=0.8, ls=":", label="Eight hand-built observables")
    ax.set_xscale("log", base=2); ax.set_xticks(Ds); ax.set_xticklabels([str(D) for D in Ds]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yscale("log"); ax.set_yticks([0.2, 0.3, 0.5, 0.7, 1]); ax.set_ylim(0.15, 1.0); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(title, fontsize=9); ax.set_xlabel("Embedding size $D$", fontsize=8.5); ax.tick_params(labelsize=8); ax.grid(which="both", alpha=0.2)
axs[0].set_ylabel("$f_{50}$ (% injected signal)", fontsize=8.5); axs[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "fig_f50_vs_D_v5.pdf"); os.makedirs(os.path.join(H, "png"), exist_ok=True)
fig.savefig(os.path.join(H, "png/fig_f50_vs_D_v5.png"), dpi=170); print(OUT + "fig_f50_vs_D_v5.pdf")
