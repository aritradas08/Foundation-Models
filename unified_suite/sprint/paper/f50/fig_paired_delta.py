"""Figure: paired difference in joint-test f50 (model minus eight hand-built observables, percentage points of injected
signal) per data draw, for HP and HV, and the difference in the mean over the nine quirk points. Lower = the model needs
less signal. Small markers: one pretraining seed on one draw; large markers: mean over seeds per draw (quirk panel: one
marker per seed); bar: mean. Output: overleaf_6aed/images/fig_paired_delta.pdf (+ png copy here). Also prints the numbers."""
import sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from load_v5 import joint, quirk, family, mean
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
B, BQ = joint("base_hb6dz_d8"), quirk("base_hb6dz_d8")
models = [("msajm_ptw_d8_s*_dzip2", "Masked set flow-matching\nautoencoder, two scales"),
          ("msajh_ptw_d8_s*_dzip2", "Set flow-matching\nautoencoder, two scales"),
          ("msajh_ptw_d8_s*_dznc", "Set flow-matching\nautoencoder, 1 mm")]
C = "#2f7f6f"
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
for i, (fam, lab) in enumerate(models):
    es = [e for e in family(fam) if len(joint(e)) == 5]
    J = {e: joint(e) for e in es}
    for ax, k in zip(axs[:2], ["HP", "HV"]):
        per_draw = []
        for d in range(5):
            ds = [J[e][d][k] - B[d][k] for e in es]
            if len(es) > 1: ax.plot(ds, [i + 0.18] * len(ds), "o", ms=2.5, color=C, alpha=0.35, mec="none")
            per_draw.append(mean(ds))
        ax.plot(per_draw, [i] * 5, "o", ms=4.5, color=C, alpha=0.9)
        m = mean(per_draw); ax.plot([m, m], [i - 0.3, i + 0.3], "-", color=C, lw=2)
        print(f"{fam:24s} {k}: per-draw delta {' '.join(f'{x:+.3f}' for x in per_draw)}  mean {m:+.3f}  better on {sum(x < 0 for x in per_draw)}/5 draws  seeds={len(es)}")
    qd = []
    for e in es:
        Q = quirk(e); ks = [s for s in Q if s in BQ]
        if len(ks) == 9: qd.append(mean(Q[s] - BQ[s] for s in ks))
    axs[2].plot(qd, [i] * len(qd), "o", ms=4.5, color=C, alpha=0.9)
    if qd:
        m = mean(qd); axs[2].plot([m, m], [i - 0.3, i + 0.3], "-", color=C, lw=2)
        print(f"{fam:24s} quirk: per-seed delta {' '.join(f'{x:+.3f}' for x in qd)}  mean {m:+.3f}")
for ax, name in zip(axs, ["Higgs Portal", "Hidden Valley", "Quirks, mean of nine points"]):
    ax.axvline(0, color="#c07a2f", lw=0.8, ls=":"); ax.set_title(name, fontsize=9.5); ax.grid(axis="x", alpha=0.2); ax.tick_params(labelsize=8.5)
    ax.set_xlim(-0.2, 0.2); ax.set_xticks([-0.1, 0, 0.1])
axs[1].set_xlabel("$\\Delta f_{50}$ relative to the eight hand-built observables (% injected signal)", fontsize=8.5)
axs[0].set_yticks(range(len(models))); axs[0].set_yticklabels([l for _, l in models], fontsize=8.5); axs[0].invert_yaxis(); axs[0].set_ylim(2.6, -0.6)
fig.tight_layout(); fig.subplots_adjust(wspace=0.08)
import os; os.makedirs("png", exist_ok=True)
fig.savefig(OUT + "fig_paired_delta.pdf"); fig.savefig("png/fig_paired_delta.png", dpi=170); print(OUT + "fig_paired_delta.pdf")
