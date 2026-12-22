"""Figure: joint-test f50 (%) on HP, HV and the mean over the nine quirk points, per representation. One marker per
pretraining seed (mean over data draws), bar at the mean over seeds; dotted line = eight hand-built observables.
Style follows consolidate_1218/registry/fig_sprint.py. Output: overleaf_6aed/images/fig_sprint_f50.pdf (+ png copy here)."""
import csv, math, sys, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
E = list(csv.DictReader(open("per_emb_v5.csv")))
fams = [("base_hb6dz_d8", "Eight hand-built observables"), ("base_handbuilt_mt128_d6", "Six hand-built observables"),
        ("base_hbonly1_d1", "$H_T$"), ("base_htz_d2", "$H_T$, $\\langle \\ln(1+|\\Delta z_0|) \\rangle_{p_T}$"),
        ("msajm_ptw_d8_s*_dzip2", "Masked set flow matching, two scales"),
        ("msajh_ptw_d8_s*_dzip2", "Set flow matching, two scales"),
        ("msajh_ptw_d8_s*_dznc", "Set flow matching, 1 mm"),
        ("msajh_ptw_d8_s*_dzip", "Set flow matching, 10 $\\mu$m"),
        ("msdw_ptw_d8_s*_dzc4", "Masked set diffusion"), ("msdw_ptw_d8_s*_dz", "Masked set diffusion, equal channel weights"),
        ("jepa2_ptw_d8_s*_dz", "JEPA, disjoint halves"), ("cst2_ptw_d8_s*_dz", "Contrastive, disjoint halves"),
        ("supcon_d64", "Supervised contrastive, $D=64$"), ("supervised_e2e_d64", "Supervised classifier, $D=64$"),
        ("ae_transformer_d32", "Summary autoencoder, set transformer, $D=32$"), ("ssl_tokens_d8", "Contrastive, tokens, $D=8$"),
        ("untrained_ptw_d8_s*_dz", "Untrained encoder, $D=8$")]


def colour(f):
    if f.startswith("msaj"): return "#2f7f6f"
    if f.startswith(("msdw", "jepa", "cst2", "ssl_", "ae_")): return "#4a6fa5"
    if f.startswith("untrained"): return "#999999"
    if f.startswith("sup"): return "#7a4a8f"
    return "#c07a2f"


def vals(f, k):
    # per-seed values; seeds with fewer data draws than the family maximum are left out (as in the table)
    rows = [r for r in E if r["family"] == f]
    if not rows: return []
    if k != "quirk":
        n = max(int(r["draws"]) for r in rows); rows = [r for r in rows if int(r["draws"]) == n]
    v = [float(r[k]) for r in rows if r[k] not in ("", "nan")]
    return [x for x in v if not math.isnan(x)]


fig, axs = plt.subplots(1, 3, figsize=(7.4, 4.6), sharey=True)
for ax, k, name in zip(axs, ["HP", "HV", "quirk"], ["Higgs Portal", "Hidden Valley", "Quirks, mean of nine"]):
    for i, (f, lab) in enumerate(fams):
        v = vals(f, k)
        if not v: continue
        c = colour(f)
        ax.plot(v, [i] * len(v), "o", ms=3.5, color=c, alpha=0.8); ax.plot([sum(v) / len(v)] * 2, [i - 0.3, i + 0.3], "-", color=c, lw=2)
    ax.set_xscale("log"); ax.set_xticks([0.2, 0.3, 0.5, 1]); ax.set_xticklabels(["0.2", "0.3", "0.5", "1"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlim(0.17, 1.6); ax.set_title(name, fontsize=9.5)
    ax.set_xlabel("$f_{50}$ (% injected signal)", fontsize=8.5)
    ax.axvline(sum(vals("base_hb6dz_d8", k)) / len(vals("base_hb6dz_d8", k)), color="#c07a2f", lw=0.7, ls=":")
    ax.grid(axis="x", which="both", alpha=0.2); ax.tick_params(labelsize=8.5)
    for y in (3.5, 7.5):
        ax.axhline(y, color="#dddddd", lw=0.6)
axs[0].set_yticks(range(len(fams))); axs[0].set_yticklabels([l for _, l in fams], fontsize=8.5); axs[0].invert_yaxis()
fig.tight_layout(); fig.subplots_adjust(wspace=0.08)
import os; os.makedirs("png", exist_ok=True)
fig.savefig(OUT + "fig_sprint_f50.pdf"); fig.savefig("png/fig_sprint_f50.png", dpi=170); print(OUT + "fig_sprint_f50.pdf")
