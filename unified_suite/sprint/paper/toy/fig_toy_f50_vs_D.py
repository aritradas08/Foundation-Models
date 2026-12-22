"""Fig. 18 (fig_toy_f50_vs_D) redraw, presentation only, 19 Dec 2026.
Data and computation as results/v5_sprint/consolidate_1218/toy/plot_f50.py: results.json,
results_lamscan.json, results_sigfixed.json; f50 and the 16-84% bootstrap interval (400 resamples
of nulls and toys, seed 0) computed by the same code. Changes: printed size (0.7 x 6.5 in), fonts
>= 8 pt, plain y tick labels, lambda as 10^{-k}, 'constant coordinate', plain axis labels.
Does not write summary.json."""
import glob, json, os, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sp_score import f50

for _f in glob.glob(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "STIX*.ttf")):
    matplotlib.font_manager.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.size": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
H = Path(__file__).resolve().parent
out = Path(sys.argv[1])
R = {k: v for f in ("results.json", "results_lamscan.json", "results_sigfixed.json") if (H / f).exists() for k, v in json.load(open(H / f)).items() if not k.startswith("_")}
for v in R.values(): v.setdefault("sigma_rule", "q90")


def thr_of(x):
    s = np.sort(x); return float(s[min(int(np.ceil((len(x) + 1) * 0.99)), len(x)) - 1])


def boot(v, B=400, seed=0):
    rng = np.random.default_rng(seed); n0 = np.array(v["null_t"]); fr = sorted(v["toy_t"], key=float); o = []
    for _ in range(B):
        th = thr_of(rng.choice(n0, len(n0)))
        pw = [float((rng.choice(np.array(v["toy_t"][f]), len(v["toy_t"][f])) > th).mean()) for f in fr]
        o.append(f50([float(f) for f in fr], pw)["f50"])
    return np.percentile(o, [16, 84]).tolist()


for v in R.values(): v["f50_ci68"] = boot(v)
# check against the summary written with the old figure
S = json.load(open(H / "summary.json"))
dmax = max(abs(S[k]["f50"] - R[k]["f50"]) + max(abs(a - b) for a, b in zip(S[k]["f50_ci68"], R[k]["f50_ci68"])) for k in R)
print("max |diff| vs summary.json:", dmax)
FIX = {k: v for k, v in R.items() if v["sigma_rule"] == "fixed"}; R = {k: v for k, v in R.items() if v["sigma_rule"] != "fixed"}

fig, ax = plt.subplots(figsize=(4.55, 3.1))
lams = sorted({v["lam"] for v in R.values()})
cols = {1e-7: "#9aa5b1", 1e-6: "#1f4e9c", 1e-5: "#6aa0d8", 1e-4: "#d1495b", 1e-3: "#edae49"}
for lam in lams:
    main = lam in (1e-6, 1e-4)
    vs = sorted((v for v in R.values() if v["lam"] == lam and v["kind"] == "noise"), key=lambda v: v["D"])
    x = np.array([v["D"] for v in vs]); y = np.array([v["f50"] * 100 for v in vs])
    lo = y - np.array([v["f50_ci68"][0] * 100 for v in vs]); hi = np.array([v["f50_ci68"][1] * 100 for v in vs]) - y
    k = int(round(-np.log10(lam)))
    ax.errorbar(x, y, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="o-" if main else "s--", color=cols.get(lam, "k"),
                lw=1.6 if main else 0.9, ms=4.5 if main else 3.2, capsize=2, elinewidth=0.9, label=f"$\\lambda = 10^{{-{k}}}$")
    for v in (v for v in R.values() if v["lam"] == lam and v["kind"] == "zero"):
        ax.plot([v["D"] + 0.12], [v["f50"] * 100], marker="x", color=cols.get(lam, "k"), ms=6, ls="none")
for v in FIX.values():
    ax.plot([v["D"] - 0.12], [v["f50"] * 100], marker="^", mfc="none", color=cols.get(v["lam"], "k"), ms=5.5, ls="none")
ax.plot([], [], "kx", ls="none", label="$D=3$, constant coordinate")
if FIX: ax.plot([], [], "k^", mfc="none", ls="none", label="fixed $\\sigma$")
ax.set_xlabel("Number of coordinates $D$"); ax.set_ylabel("$f_{50}$ [%]")
ax.set_yscale("log")
ax.yaxis.set_major_locator(mt.FixedLocator([0.6, 0.8, 1.0, 1.2, 1.6]))
ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%.1f")); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_ylim(0.5, 1.8); ax.set_xticks(range(2, 9))
ax.grid(alpha=0.3, which="major")
h, l = ax.get_legend_handles_labels()
order = sorted(range(len(l)), key=lambda i: (0, -int(l[i].split("-")[1].rstrip("}$"))) if "lambda" in l[i] else (1, i))
ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.0)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(out.with_suffix("." + ext), dpi=240, bbox_inches="tight")
print("saved", out)
