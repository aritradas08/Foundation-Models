"""RESULTS.md for the pre-registered fresh-BSM scoring (sprint/PREREG_fresh_bsm_1219.md). Reads scores/<emb>__minp_fresh_so<k>.json
(joint test = last entry of "single") and scores/comb_<name>_fresh_so<k>.json ("comb"). Lower f50 is better; f50 in percent."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../f50"))
from scores import S, has, read
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULTS.md")
CH = ["fresh_zprime_ssm1tev", "fresh_gluino2200", "fresh_wino600_1ns"]; DR = range(5)
REF = "base_hb6dz_d8"
REPS = [("1. eight observables (base_hb6dz_d8)", ["base_hb6dz_d8"]), ("2. six observables (base_handbuilt_mt128_d6)", ["base_handbuilt_mt128_d6"]),
        ("3. HT + pT-weighted <ln(1+|dz0|)> (base_htz_d2)", ["base_htz_d2"]),
        ("4. msajm two-scale, mean of s0-s2", [f"msajm_ptw_d8_s{s}_dzip2" for s in range(3)]),
] + [(f"4-s{s} (single seed)", [f"msajm_ptw_d8_s{s}_dzip2"]) for s in range(3)] + [
        ("5. msajh two-scale, mean of s0-s2", [f"msajh_ptw_d8_s{s}_dzip2" for s in range(3)])] + [(f"5-s{s} (single seed)", [f"msajh_ptw_d8_s{s}_dzip2"]) for s in range(3)] + [

        ("6. msajh 1 mm (msajh_ptw_d8_s0_dznc)", ["msajh_ptw_d8_s0_dznc"]), ("7. untrained encoder (untrained_ptw_d8_s0_dz)", ["untrained_ptw_d8_s0_dz"]),
        ("8a. comb msajh {dznc, dzip} x 4 widths", ["comb:ms2s0"]), ("8b. comb eight observables x 4 widths", ["comb:base8"])]


def load(emb, d):
    p = f"{S}/comb_{emb[5:]}_fresh_so{d}.json" if emb.startswith("comb:") else f"{S}/{emb}__minp_fresh_so{d}.json"
    if not has(p): return None
    j = read(p); r = j["comb"] if emb.startswith("comb:") else j["single"][-1]
    nc = None if emb.startswith("comb:") else (j["n_not_converged"], j["n_fits"])
    return {c: (100 * r[c]["f50"]["f50"], r[c]["f50"]["bound"], r[c]["power"]) for c in CH if c in r}, nc


def main():
    L = ["# Fresh BSM samples: pre-registered scoring (PREREG_fresh_bsm_1219.md, commit 8f452ca)", "",
         "f50 = injected signal fraction (%) at which the joint test reaches 50% power at 1% false-alarm rate; lower is better.",
         "Paired difference = representation minus eight observables on the same draw (same reference, null and toy event draws).",
         "Bounds: 'upper' = power already >= 0.5 at the smallest fraction (0.02%, true f50 is at or below it); 'lower' = power < 0.5 at 20% (true f50 above it).",
         "'-' = not scored yet.",
         "Null statistics of every fresh joint test equal those of the existing joint test of the same embedding and draw (null_check.py).", ""]
    ref = {d: load(REF, d) for d in DR}; flags = []
    for c in CH:
        L += [f"## {c}", "", "| representation | f50 per draw (so0..so4) | mean | paired diff per draw | mean diff | draws better |", "|---|---|---|---|---|---|"]
        for lab, embs in REPS:
            per = {}
            for d in DR:
                vals = []
                for e in embs:
                    x = load(e, d)
                    if x is None or c not in x[0]: vals = None; break
                    f, b, pw = x[0][c]; vals.append(f)
                    if b != "none": flags.append(f"{e} so{d} {c}: f50 at grid {'floor' if b == 'upper' else 'ceiling'} ({b} bound, {f:.3g}%)")
                    if x[1] and x[1][0] > 0: flags.append(f"{e} so{d}: {x[1][0]}/{x[1][1]} fits not converged")
                if vals is not None: per[d] = float(np.mean(vals))
            rf = {d: ref[d][0][c][0] for d in DR if ref[d] is not None and c in ref[d][0]}
            diffs = {d: per[d] - rf[d] for d in per if d in rf}
            fs = " / ".join(f"{per[d]:.3g}" if d in per else "-" for d in DR)
            ds = " / ".join(f"{diffs[d]:+.3g}" if d in diffs else "-" for d in DR)
            mn = f"{np.mean(list(per.values())):.3g}" if per else "-"
            md = f"{np.mean(list(diffs.values())):+.3g}" if diffs else "-"
            nb = f"{sum(v < 0 for v in diffs.values())}/{len(diffs)}" if diffs else "-"
            L.append(f"| {lab} | {fs} | {mn} | {ds} | {md} | {nb} |")
        L.append("")
    L += ["## Flags (grid bounds, non-converged fits)", ""] + ([f"- {f}" for f in sorted(set(flags))] or ["- none"]) + [""]
    open(OUT, "w").write("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
