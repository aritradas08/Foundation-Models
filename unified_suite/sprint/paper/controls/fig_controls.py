"""fig_physics_controls under the joint-test f50 protocol (replaces the SNR-based version).
(a) Truth-matched track-finding efficiency of all charged particles (pT > 1 GeV, |eta| < 3) in HP events versus their production radius
    (results/controls_v2/hp_2x2_truth_efficiency.json, unchanged dataset-level input).
(b, c) Joint-test f50 on HP and HV, five reference/test splits, for the masked two-scale set flow-matching autoencoder
    (pretraining seed 0) and the eight hand-built observables: unmodified (score files of Table tab:f50), signal events
    reweighted to the SM track multiplicity (sec6/scores/ctl_ntrk_*), and d0 = z0 = 0 on every track (ctl_ipmask_*).
    Dots: splits; bar: mean. A split that never reaches 50% power at 20% injection is drawn at 20% (open marker).
Outputs: overleaf_6aed/images/fig_physics_controls.pdf (old file copied to figs/old/ first), png here, controls_v5.csv.
Draws missing on disk are left out and listed; rerun when all 20 control files exist."""
import csv, json, os, shutil, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "../f50"))
from load_v5 import joint
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
REPS = [("msajm_ptw_d8_s0_dzip2", "msajm0", "Masked set\nflow matching,\ntwo scales", "#2f7f6f"), ("base_hb6dz_d8", "base8", "Eight\nobservables", "#c07a2f")]
CONDS = [("nominal", "Unmodified"), ("ntrk", "SM track multiplicity"), ("ipmask", "$d_0 = z_0 = 0$")]


def ctl(kind, short, d):
    p = os.path.join(H, "scores", f"ctl_{kind}_{short}_so{d}.json")
    if not os.path.exists(p): return None
    r = json.load(open(p))["single"][0]
    return {("HP" if s == "higgs_portal" else "HV"): (100 * v["f50"]["f50"], v["f50"]["bound"]) for s, v in r.items()}


rows, missing = [], []
for emb, short, lab, c in REPS:
    J = joint(emb)
    for d in range(5):
        for kind, _ in CONDS:
            v = {s: (J[d][s], "none") for s in ("HP", "HV")} if kind == "nominal" and d in J else (ctl(kind, short, d) if kind != "nominal" else None)
            if v is None: missing.append(f"{short}/{kind}/so{d}"); continue
            for s in ("HP", "HV"):
                rows.append(dict(rep=short, cond=kind, draw=d, signal=s, f50=round(v[s][0], 4), bound=v[s][1]))
with open(os.path.join(H, "controls_v5.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for short in ("msajm0", "base8"):
    for kind, _ in CONDS:
        for s in ("HP", "HV"):
            v = [r["f50"] for r in rows if r["rep"] == short and r["cond"] == kind and r["signal"] == s]
            if v: print(f"{short:7s} {kind:8s} {s}: mean f50 {np.mean(v):.3f}% over {len(v)} splits {sorted(v)}")
if missing: print("missing:", " ".join(missing))
if (missing) and OUT.endswith("images/"):
    OUT = os.path.join(H, "out/"); os.makedirs(OUT, exist_ok=True); print("incomplete: writing to", OUT, "not to the paper")

fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9))
axs[2].sharey(axs[1])
ax = axs[0]
b = json.load(open(os.path.join(H, "hp_2x2_truth_efficiency.json")))["v2_displaced_3T"]["eff_vs_r_perp_all_charged_pt1GeV"]
keys = ["[0,1)", "[1,30)", "[30,70)", "[70,150)", "[150,500)", "[500,100000)"]; labs = ["<1", "1-30", "30-70", "70-150", "150-500", ">500"]
y = np.array([b[k]["eff"] for k in keys]); n = np.array([b[k]["n_truth"] for k in keys]); e = np.sqrt(y * (1 - y) / n)
ax.errorbar(range(6), y, yerr=e, marker="o", ms=3.5, lw=1.2, color="#4a6fa5", capsize=2)
ax.set_xticks(range(6)); ax.set_xticklabels(labs, rotation=30, fontsize=7.5); ax.set_ylim(-0.02, 0.7)
ax.set_xlabel("Transverse production radius $r_{xy}$ (mm)", fontsize=8.5); ax.set_ylabel("Track-finding efficiency", fontsize=8.5)
ax.set_title("(a) Charged particles in HP events", fontsize=9); ax.tick_params(labelsize=8); ax.grid(alpha=0.2)
mk = {"nominal": "o", "ntrk": "s", "ipmask": "^"}; alpha = {"nominal": 1.0, "ntrk": 0.75, "ipmask": 0.5}
for ax, s, title in ((axs[1], "HP", "(b) Higgs Portal"), (axs[2], "HV", "(c) Hidden Valley")):
    for i, (emb, short, lab, c) in enumerate(REPS):
        for j, (kind, klab) in enumerate(CONDS):
            x = i * 3.6 + j
            rr = [r for r in rows if r["rep"] == short and r["cond"] == kind and r["signal"] == s]
            if not rr: continue
            v = np.array([r["f50"] for r in rr]); lo = np.array([r["bound"] == "lower" for r in rr])
            ax.scatter(np.full(len(v), x)[~lo], v[~lo], s=9, marker=mk[kind], color=c, alpha=0.8, zorder=3)
            if lo.any(): ax.scatter(np.full(lo.sum(), x), v[lo], s=12, marker=mk[kind], facecolors="none", edgecolors=c, zorder=3)
            ax.plot([x - 0.35, x + 0.35], [v.mean()] * 2, color=c, lw=2, alpha=alpha[kind])
    ax.set_yscale("log"); ax.set_xticks([1, 4.6]); ax.set_xticklabels([r[2] for r in REPS], fontsize=7.5)
    ax.set_title(title, fontsize=9); ax.tick_params(labelsize=8); ax.grid(axis="y", which="both", alpha=0.2)
    ax.set_yticks([0.2, 0.3, 0.5, 1, 2, 5, 10, 20]); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlim(-0.8, 6.4)
axs[1].set_ylabel("$f_{50}$ (% injected signal)", fontsize=8.5)
hs = [plt.Line2D([], [], ls="none", marker=mk[k], color="#555555", ms=4, label=l) for k, l in CONDS]
axs[1].legend(handles=hs, fontsize=7, frameon=False, loc="upper left")
lo_y = min(r["f50"] for r in rows); hi_y = max(r["f50"] for r in rows); axs[1].set_ylim(lo_y / 1.25, hi_y * 2.2)
fig.tight_layout()
fig.savefig(OUT + "fig_physics_controls.pdf"); os.makedirs(os.path.join(H, "png"), exist_ok=True)
fig.savefig(os.path.join(H, "png/fig_physics_controls.png"), dpi=170); print(OUT + "fig_physics_controls.pdf")
