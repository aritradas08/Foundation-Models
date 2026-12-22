"""Figure: joint-test f50 (% injected signal) on the three pre-registered fresh BSM samples (sprint/PREREG_fresh_bsm_1219.md),
for every pre-registered representation. One marker per data draw (for the trained and untrained encoders, the mean over pretraining seeds
on that draw), bar at the mean over draws; dotted line = mean of the eight hand-built observables. Rows whose score files are
not all present yet are left out (rerun when they land). Style follows consolidate_1219/figs/fig_sprint_v5.py.
Output: overleaf_6aed/images/fig_fresh_f50.pdf (+ png copy in ./png)."""
import os, sys, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fresh_results import load, CH  # noqa: E402
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
ROWS = [(["base_hb6dz_d8"], "Eight hand-built observables", "#c07a2f"),
        (["base_handbuilt_mt128_d6"], "Six hand-built observables", "#c07a2f"),
        (["base_htz_d2"], "$H_T$, $\\langle \\ln(1+|\\Delta z_0|) \\rangle_{p_T}$", "#c07a2f"),
        ([f"msajm_ptw_d8_s{s}_dzip2" for s in range(3)], "Masked set flow matching, two scales", "#2f7f6f"),
        ([f"msajh_ptw_d8_s{s}_dzip2" for s in range(3)], "Leading-track set flow matching, two scales", "#2f7f6f"),
        ([f"msajh_ptw_d8_s{s}_dznc" for s in range(3)], "Leading-track set flow matching, 1 mm", "#2f7f6f"),
        ([f"untrained_ptw_d8_s{s}_dz" for s in range(4)], "Untrained encoder, $D=8$", "#999999"),
        (["comb:base8"], "Combined test, eight observables", "#c07a2f"),
        (["comb:ms2s0"], "Combined test, set flow matching", "#2f7f6f")]
TITLES = {"fresh_zprime_ssm1tev": "$Z'$, 1 TeV", "fresh_gluino2200": "Gluino pair, 2.2 TeV",
          "fresh_wino600_1ns": "Wino, 600 GeV, 1 ns"}
XL = {"fresh_zprime_ssm1tev": ((0.4, 1.7), [0.5, 0.7, 1]), "fresh_gluino2200": ((0.05, 0.42), [0.06, 0.1, 0.2, 0.3]),
      "fresh_wino600_1ns": ((0.12, 0.8), [0.2, 0.3, 0.5])}


def per_draw(embs, c):
    """f50 per draw (mean over the listed embeddings); None if any of the 5 x len(embs) score files is missing."""
    out = []
    for d in range(5):
        v = []
        for e in embs:
            x = load(e, d)
            if x is None or c not in x[0]: return None
            v.append(x[0][c][0])
        out.append(sum(v) / len(v))
    return out


def fmt(x):
    return f"{x:g}"


# rows with no scores yet (combined test still running) are dropped; they appear when the files land
ROWS = [r for r in ROWS if any(per_draw(r[0], c) is not None for c in CH)]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 0.34 * len(ROWS) + 0.9), sharey=True)
for ax, c in zip(axs, CH):
    for i, (embs, lab, col) in enumerate(ROWS):
        v = per_draw(embs, c)
        if v is None: continue
        ax.plot(v, [i] * len(v), "o", ms=3.5, color=col, alpha=0.8)
        ax.plot([sum(v) / len(v)] * 2, [i - 0.3, i + 0.3], "-", color=col, lw=2)
    ref = per_draw(ROWS[0][0], c); ax.axvline(sum(ref) / len(ref), color="#c07a2f", lw=0.7, ls=":")
    (lo, hi), ticks = XL[c]
    ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_xticks(ticks); ax.set_xticklabels([fmt(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(TITLES[c], fontsize=9.5); ax.grid(axis="x", which="both", alpha=0.2); ax.tick_params(labelsize=8.5)
    for y in (2.5, 6.5) if len(ROWS) > 7 else (2.5,):
        ax.axhline(y, color="#dddddd", lw=0.6)
axs[1].set_xlabel("$f_{50}$ (% injected signal)", fontsize=8.5)
axs[0].set_yticks(range(len(ROWS))); axs[0].set_yticklabels([l for _, l, _ in ROWS], fontsize=8.5)
axs[0].set_ylim(len(ROWS) - 0.5, -0.5)
fig.tight_layout(); fig.subplots_adjust(wspace=0.08)
os.makedirs(os.path.join(HERE, "png"), exist_ok=True)
fig.savefig(OUT + "fig_fresh_f50.pdf"); fig.savefig(os.path.join(HERE, "png", "fig_fresh_f50.png"), dpi=170)
print(OUT + "fig_fresh_f50.pdf")
