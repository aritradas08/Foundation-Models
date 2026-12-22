"""Calibration of the joint kernel test (CPU only, from the saved null statistics).
(a) Null distribution of t for the masked two-scale set flow-matching autoencoder (pretraining seed 0) and the eight
    hand-built observables on split 0, with a gamma fit and the 1% threshold (order statistic of the 1000 nulls).
(b) False-alarm rate achieved on held-out nulls: for every joint-test score file (file order of figs/load_v5.joint) of the
    representations in the paper tables, the threshold is taken from the first 500 nulls exactly as in sp_minp.py and the
    rate is measured on the other 500 (independent SM datasets); grey: expectation for exchangeable nulls (beta-binomial: the
    exceedance probability of the threshold order statistic is Beta(n-k+1, k)).
Outputs: overleaf_6aed/images/fig_nplm_calibration_v5.pdf, png/ copy here, calibration_v5.csv."""
import csv, glob, json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); S = "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/scores"
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
embs = sorted({r["emb"] for r in csv.DictReader(open(os.path.join(H, "../f50/per_emb_v5.csv")))})


def joint_file(e, d):  # same file order as consolidate_1219/figs/load_v5.joint
    c = [f"{e}__minp_gj_so{d}.json", f"{e}__minp_so{d}.json", f"{e}__minp_g1_so{d}.json", f"{e}__minp_g3_so{d}.json"]
    if d == 0: c += [f"{e}__minp_gj.json", f"{e}__minp_g1.json", f"{e}__minp.json", f"{e}__minp_g3.json"]
    for f in c:
        if os.path.exists(f"{S}/{f}"): return f"{S}/{f}"


def thr_of(x):  # as in sp_minp.py
    s = np.sort(x); return float(s[min(int(np.ceil((len(x) + 1) * 0.99)), len(x)) - 1])


rng = np.random.default_rng(0); rows = []
for e in embs:
    for k in range(5):
        p = joint_file(e, k)
        if p is None: continue
        t = np.asarray(json.load(open(p))["null_t"][-1])
        h = len(t) // 2; a, b = t[:h], t[h:]
        rows.append(dict(emb=e, draw=k, n_null=len(t), far_heldout=float((b > thr_of(a)).mean())))
with open(os.path.join(H, "calibration_v5.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
far = np.array([r["far_heldout"] for r in rows])
print(f"{len(rows)} files, {len({r['emb'] for r in rows})} representations: held-out false-alarm rate mean {far.mean():.4f}, "
      f"median {np.median(far):.4f}, 5-95% [{np.quantile(far, .05):.4f}, {np.quantile(far, .95):.4f}]")

fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
ax = axs[0]
for e, lab, c in (("msajm_ptw_d8_s0_dzip2", "Masked set flow matching, two scales", "#2f7f6f"), ("base_hb6dz_d8", "Eight hand-built observables", "#c07a2f")):
    t = np.asarray(json.load(open(joint_file(e, 0)))["null_t"][-1])
    ax.hist(t, bins=40, density=True, histtype="step", color=c, lw=1.3, label=lab)
    g = stats.gamma.fit(t); xs = np.linspace(t.min(), t.max(), 300); ax.plot(xs, stats.gamma.pdf(xs, *g), color=c, lw=0.8, ls="--")
    ax.axvline(thr_of(t), color=c, lw=0.8, ls=":")
    print(f"{e}: null mean {t.mean():.1f} sd {t.std():.1f} 1% threshold {thr_of(t):.1f}")
ax.set_xlabel("Null test statistic $t_{\\mathbf{w}}$", fontsize=8.5); ax.set_ylabel("Density", fontsize=8.5); ax.set_ylim(0, 0.036); ax.legend(fontsize=7, frameon=True, framealpha=1, edgecolor="none", loc="upper center")
ax.set_title("(a) Null distributions", fontsize=9); ax.tick_params(labelsize=8)
ax = axs[1]
bins = (np.arange(0, 21) - 0.5) / 500 * 100
ax.hist(100 * far, bins=bins, color="#4a6fa5", alpha=0.8, label="Observed")
n = 500; k = min(int(np.ceil((n + 1) * 0.99)), n); kk = np.arange(0, 20)
ax.plot(kk / n * 100, len(far) * stats.betabinom.pmf(kk, n, n - k + 1, k), "o-", color="#777777", ms=2.5, lw=0.8, label="Expected for\nexchangeable nulls")
ax.legend(fontsize=7, frameon=False)
ax.axvline(1.0, color="#333333", lw=0.8, ls=":")
ax.set_xlabel("False-alarm rate on 500 held-out nulls (%)", fontsize=8.5); ax.set_ylabel("Embeddings $\\times$ splits", fontsize=8.5)
ax.set_title("(b) Achieved false-alarm rate, nominal $1\\%$", fontsize=9); ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(OUT + "fig_nplm_calibration_v5.pdf"); os.makedirs(os.path.join(H, "png"), exist_ok=True); fig.savefig(os.path.join(H, "png/fig_nplm_calibration_v5.png"), dpi=170)
print(OUT + "fig_nplm_calibration_v5.pdf")
