"""fig_exclusion_and_nd_scaling under the joint-test f50 protocol: f50 on HP and HV against N_D in {25k, 50k, 100k,
250k, 480k} (N_R = 5e5, reference/test split 0) for the masked two-scale set flow-matching autoencoder (pretraining
seed 0) and the eight hand-built observables. Inputs sec6/scores/nd_<rep>_n<N>_so0.json (minp_ctl.py --n-d N).
Dashed: f50 proportional to N_D^-1/2 through the 100k point. Outputs: overleaf_6aed/images/fig_exclusion_and_nd_scaling.pdf
(old file copied to figs/old/ first), png here, nd_v5.csv."""
import csv, json, os, shutil, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
REPS = [("msajm0", "Masked set flow matching, two scales", "#2f7f6f", "o"), ("base8", "Eight hand-built observables", "#c07a2f", "s")]
NS = [25000, 50000, 100000, 250000, 480000]
rows = []
for short, *_ in REPS:
    for n in NS:
        p = os.path.join(H, "scores", f"nd_{short}_n{n}_so0.json")
        if not os.path.exists(p): print("missing", p); continue
        r = json.load(open(p))["single"][0]
        for s, v in r.items():
            rows.append(dict(rep=short, n_d=n, signal="HP" if s == "higgs_portal" else "HV", f50=round(100 * v["f50"]["f50"], 4), bound=v["f50"]["bound"],
                             power_0p5=v["power"].get("0.0050")))
if not rows: sys.exit("no results yet")
with open(os.path.join(H, "nd_v5.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
if (len(rows) < 20) and OUT.endswith("images/"):
    OUT = os.path.join(H, "out/"); os.makedirs(OUT, exist_ok=True); print("incomplete: writing to", OUT, "not to the paper")
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
for ax, s, title in ((axs[0], "HP", "Higgs Portal"), (axs[1], "HV", "Hidden Valley")):
    for short, lab, c, m in REPS:
        rr = sorted([r for r in rows if r["rep"] == short and r["signal"] == s], key=lambda r: r["n_d"])
        if not rr: continue
        x = np.array([r["n_d"] for r in rr]); y = np.array([r["f50"] for r in rr]); bd = [r["bound"] for r in rr]
        ax.plot(x, y, "-", marker=m, ms=4, color=c, lw=1.2, label=lab)
        for xi, yi, b in zip(x, y, bd):
            if b != "none": ax.annotate("<" if b == "upper" else ">", (xi, yi), fontsize=7, color=c, xytext=(3, 3), textcoords="offset points")
        ref = [r for r in rr if r["n_d"] == 100000]
        if ref:
            xs = np.array([2e4, 6e5]); ax.plot(xs, ref[0]["f50"] * np.sqrt(1e5 / xs), ls="--", lw=0.7, color=c, alpha=0.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, fontsize=9)
    ax.set_xticks(NS); ax.set_xticklabels(["25k", "50k", "100k", "250k", "480k"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1]); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("$N_D$", fontsize=8.5); ax.tick_params(labelsize=8); ax.grid(which="both", alpha=0.2)
axs[0].set_ylabel("$f_{50}$ (% injected signal)", fontsize=8.5); axs[0].legend(fontsize=7, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT + "fig_exclusion_and_nd_scaling.pdf"); os.makedirs(os.path.join(H, "png"), exist_ok=True)
fig.savefig(os.path.join(H, "png/fig_exclusion_and_nd_scaling.png"), dpi=170); print(OUT + "fig_exclusion_and_nd_scaling.pdf")
