"""One calibration for every per-output result file: recompute the gamma-calibrated combined test from the saved null and toy
statistics (older files store a rank version under 'minp'). Optional --keep a,b,c picks a subset of the tests ('j' = joint).
Prints HP / HV / mean f50 in % per (embedding, draw) and the per-embedding mean over draws."""
import argparse, glob, json, os, re, numpy as np
from scipy import stats
from sp_score import f50
O = "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/scores"
S = ["higgs_portal", "hidden_valley"]

def comb(d, keep=None):
    T0 = [np.asarray(t) for t in d["null_t"]]; T1 = d["toy_t"]; K = list(range(len(T0)))
    if keep is not None: K = [k for k in K if (k in keep) or (k == len(T0) - 1 and "j" in keep)]
    gf = {k: stats.gamma.fit(T0[k]) for k in K}; lp = lambda k, x: -stats.gamma.logsf(np.asarray(x), *gf[k])
    null = np.max([lp(k, T0[k]) for k in K], 0); s = np.sort(null); th = s[min(int(np.ceil((len(s) + 1) * 0.99)), len(s)) - 1]
    out = []
    for nm in S:
        fr = sorted(T1[0][nm], key=float); pw = [float((np.max([lp(k, T1[k][nm][f]) for k in K], 0) > th).mean()) for f in fr]
        out.append(100 * f50([float(f) for f in fr], pw)["f50"])
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pat", default="*"); ap.add_argument("--keep", default="")
    a = ap.parse_args(); keep = None if not a.keep else {("j" if x == "j" else int(x)) for x in a.keep.split(",")}
    tab = {}
    for f in sorted(glob.glob(f"{O}/{a.pat}__minp*.json")):
        b = os.path.basename(f)[:-5]; e, suf = b.split("__minp"); m = re.search(r"_so(\d+)", suf); dr = int(m.group(1)) if m else 0
        var = re.sub(r"_so\d+", "", suf)
        if var not in ("", "_g1", "_g2", "_g3", "_g4", "_g1p"): continue
        d = json.load(open(f))
        if "null_t" not in d: continue
        tab.setdefault(e + var, {})[dr] = comb(d, keep)
    for e, r in tab.items():
        v = np.array([r[k] for k in sorted(r)])
        print("%-30s n=%d HP %.3f HV %.3f mean %.3f | %s" % (e, len(v), *v.mean(0), v.mean(), " ".join("%d:%.2f/%.2f" % (k, *r[k]) for k in sorted(r))))
