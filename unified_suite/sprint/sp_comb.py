"""Combined kernel test over several embeddings and kernel widths, fixed in advance (Grosso & Letizia 2408.12296;
AutoSciDACT 2510.21935; MMD-FUSE 2306.08777). Each member is a joint kernel test (all coordinates, each standardised on the SM
reference) of one embedding at one kernel width. All members use the SAME reference, null and toy event draws (the
embeddings are event-aligned). Each member statistic is turned into a continuous null p-value by a gamma fit to its own
nulls; the combined statistic is the smallest p-value; its 1% false-alarm threshold comes from the null distribution of
that minimum, so the number of members is paid for. Same seeds as sp_minp.py, so draws match the single tests.
"""
import argparse, json, time
import numpy as np, torch
from scipy import stats
from sp_common import EMB, SCORES, SM_LABELS, DEV_SIGNALS, label_names
from sp_score import newton, rbf, f50
from sp_minp import append_extra


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--embs", required=True, help="comma-separated embedding names")
    ap.add_argument("--sigma-qs", default="0.25,0.5,0.9,0.99", help="kernel widths as quantiles of pairwise reference distances")
    ap.add_argument("--name", required=True); ap.add_argument("--nulls", type=int, default=1000); ap.add_argument("--toys", type=int, default=100)
    ap.add_argument("--fracs", default="0.001,0.0015,0.0025,0.005,0.01,0.02"); ap.add_argument("--lam", type=float, default=1e-6)
    ap.add_argument("--seed-offset", type=int, default=0); ap.add_argument("--signals", default=""); ap.add_argument("--out-suffix", default="")
    ap.add_argument("--extra-npz-dir", default="", help="as in sp_minp.py: append rows of samples added after the cache was frozen")
    a = ap.parse_args(); dev = torch.device("cuda"); n_r, n_d, M = 500_000, 100_000, 708
    fracs = [float(v) for v in a.fracs.split(",")]; embs = a.embs.split(","); sqs = [float(v) for v in a.sigma_qs.split(",")]
    key = f"comb_{a.name}{a.out_suffix}"; jp = SCORES / f"{key}.json"
    if jp.exists(): print(f"[{key}] exists, skipping"); return
    names = label_names(); base_names = dict(names); t0 = time.time(); lab0 = None
    T0, T1, members = [], [], []
    for e in embs:
        d = np.load(EMB / f"{e}.npz"); z = d["z"].astype(np.float32); lab = d["labels"]
        if a.extra_npz_dir: nm = dict(base_names); z, lab = append_extra(a.extra_npz_dir, e, z, lab, nm); names = nm  # same new labels for every member
        if lab0 is None: lab0 = lab
        assert np.array_equal(lab, lab0), f"{e} is not event-aligned with {embs[0]}"
        sig = dict(DEV_SIGNALS)
        if a.signals:
            want = a.signals.split(","); sig = {l: nm for l, nm in names.items() if nm in want}
            assert len(sig) == len(want), f"unknown signal names: {set(want) - set(sig.values())}"
        zb = z[np.isin(lab, SM_LABELS)]
        rng = np.random.default_rng(42 + a.seed_offset); perm = rng.permutation(len(zb)); ir, ip = perm[:n_r], perm[n_r:]
        mu, sd = zb[ir].mean(0), zb[ir].std(0); sd[sd < 1e-8] = 1.0
        tf = lambda v: ((v - mu) / sd).astype(np.float32)
        ref = tf(zb[ir]); pool = tf(zb[ip]); n_pool = len(pool)
        cen = ref[rng.choice(n_r, size=M, replace=False)].copy(); sub = torch.from_numpy(ref[rng.choice(n_r, size=2500, replace=False)]).to(dev)
        dd = torch.cdist(sub, sub); dpos = dd[dd > 0][::2]
        ref_t = torch.from_numpy(ref).to(dev); pool_t = torch.from_numpy(pool).to(dev); c32 = torch.from_numpy(cen).to(dev); c64 = c32.double()
        sig_t = {l: torch.from_numpy(tf(z[lab == l])).to(dev) for l in sig if (lab == l).any()}
        for q in sqs:
            sigma = max(float(torch.quantile(dpos, q)), 1e-3)
            kmm = torch.exp(-torch.cdist(c64, c64).pow(2) / (2 * sigma ** 2)) + 1e-6 * torch.eye(M, device=dev, dtype=torch.float64)
            phi_r = rbf(ref_t, c32, sigma); phi_p = rbf(pool_t, c32, sigma); phi_s = {l: rbf(v, c32, sigma) for l, v in sig_t.items()}
            fit = lambda pd: newton(phi_r, pd, kmm, n_d, n_r, lam=a.lam)[0]
            rn = np.random.default_rng(50_000 + a.seed_offset)
            T0.append(np.array([fit(phi_p[torch.from_numpy(rn.choice(n_pool, n_d, replace=False)).to(dev)]) for _ in range(a.nulls)]))
            res = {}
            for l, nm in sig.items():
                if l not in phi_s: continue
                ps = phi_s[l]; res[nm] = {}
                for fr in fracs:
                    ns = max(int(round(fr * n_d)), 1); rs = np.random.default_rng(70_000 + 7919 * a.seed_offset + l * 1000 + int(round(fr * 100_000))); ts = np.empty(a.toys)
                    for i in range(a.toys):
                        ib = rs.choice(n_pool, size=n_d - ns, replace=False); isg = rs.choice(len(ps), size=ns, replace=(ns > len(ps)))
                        ts[i] = fit(torch.cat([phi_p[torch.from_numpy(ib).to(dev)], ps[torch.from_numpy(isg).to(dev)]]))
                    res[nm][f"{fr:.4f}"] = ts
            T1.append(res); members.append(f"{e}@q{q}"); del phi_r, phi_p, phi_s; torch.cuda.empty_cache()
            print(f"[{key}] member {members[-1]} done ({time.time() - t0:.0f}s)", flush=True)

    def thr_of(x): s = np.sort(x); return float(s[min(int(np.ceil((len(x) + 1) * 0.99)), len(x)) - 1])
    def summarise(null_stat, toy_stat):
        th = thr_of(null_stat); out = {}
        for nm, r in toy_stat.items():
            pw = {f: float((v > th).mean()) for f, v in r.items()}; out[nm] = {"power": pw, "f50": f50([float(f) for f in pw], list(pw.values()))}
        return out
    K = len(members); gf = [stats.gamma.fit(t) for t in T0]; lp = lambda k, x: -stats.gamma.logsf(x, *gf[k])
    out = {"embs": embs, "sigma_qs": sqs, "members": members, "seed_offset": a.seed_offset, "n_nulls": a.nulls, "n_toys": a.toys,
           "single": {members[k]: summarise(T0[k], T1[k]) for k in range(K)},
           "comb": summarise(np.max([lp(k, T0[k]) for k in range(K)], 0),
                             {nm: {f: np.max([lp(k, T1[k][nm][f]) for k in range(K)], 0) for f in T1[0][nm]} for nm in T1[0]}),
           "elapsed_sec": time.time() - t0}
    json.dump(out, open(jp, "w"))
    def line(s): return " | ".join(f"{nm}: f50={r['f50']['f50'] * 100:.2f}%" for nm, r in s.items())
    for m, s in out["single"].items(): print(f"[{key}] {m} {line(s)}", flush=True)
    print(f"[{key}] K={K} COMB {line(out['comb'])} ({out['elapsed_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
