"""Joint kernel test (same code path, seeds and settings as sp_minp.py --group 1 --joint-only) with two options for the
controls and the sample-size scan of Section 6:
  --n-d N        dataset size N_D (default 100000; reference N_R = 500000 as in the paper protocol)
  --ntrk-match   signal events are drawn with weights p_SM(n)/p_sig(n) in the track count n, so that the injected signal
                 has the SM track-multiplicity distribution
Only HP and HV are injected (no practice signals). With --n-d 100000, the default fractions and no --ntrk-match the
statistics equal sp_minp.py's joint test for the same seed offset.
Output: controls/scores/<name>.json (skips if it exists). Usage:
  python minp_ctl.py --emb <emb> --name <name> [--seed-offset k] [--n-d N] [--ntrk-match] [--fracs ...]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sp_common import EMB, OLD_EMB, SM_LABELS, DEV_SIGNALS
from sp_score import newton, rbf, f50

OUTD = Path(__file__).resolve().parent / "scores"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--nulls", type=int, default=1000); ap.add_argument("--toys", type=int, default=100)
    ap.add_argument("--fracs", default="0.001,0.0015,0.0025,0.005,0.01,0.02"); ap.add_argument("--sigma-q", type=float, default=0.90)
    ap.add_argument("--lam", type=float, default=1e-6); ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--n-d", type=int, default=100_000); ap.add_argument("--ntrk-match", action="store_true"); ap.add_argument("--norep", action="store_true", help="with --ntrk-match: weighted draw without repeated events")
    a = ap.parse_args(); dev = torch.device("cuda"); n_r, n_d, M = 500_000, a.n_d, 708
    OUTD.mkdir(exist_ok=True); jp = OUTD / f"{a.name}.json"
    if jp.exists(): print(f"[{a.name}] exists, skipping"); return
    fracs = [float(v) for v in a.fracs.split(",")]
    p = EMB / f"{a.emb}.npz"; d = np.load(p if p.exists() else OLD_EMB / f"{a.emb}.npz")
    z = d["z"].astype(np.float32); lab = d["labels"]; ntrk = d["n_tracks"]; D = z.shape[1]
    t0 = time.time(); sm = np.isin(lab, SM_LABELS); zb = z[sm]; nonconv = 0; nfit = 0
    rng = np.random.default_rng(42 + a.seed_offset); perm = rng.permutation(len(zb)); ir, ip = perm[:n_r], perm[n_r:]
    assert len(ip) >= n_d, f"pool {len(ip)} < N_D {n_d}"
    mu, sd = zb[ir].mean(0), zb[ir].std(0); sd[sd < 1e-8] = 1.0
    tf = lambda v: ((v - mu) / sd).astype(np.float32)
    ref = tf(zb[ir]); pool = tf(zb[ip]); n_pool = len(pool)
    cen = ref[rng.choice(n_r, size=M, replace=False)].copy(); sub = torch.from_numpy(ref[rng.choice(n_r, size=2500, replace=False)]).to(dev)
    dd = torch.cdist(sub, sub); sigma = max(float(torch.quantile(dd[dd > 0][:: 2], a.sigma_q)), 1e-3)
    c32 = torch.from_numpy(cen).to(dev); c64 = c32.double()
    kmm = torch.exp(-torch.cdist(c64, c64).pow(2) / (2 * sigma ** 2)) + 1e-6 * torch.eye(M, device=dev, dtype=torch.float64)
    phi_r = rbf(torch.from_numpy(ref).to(dev), c32, sigma); phi_p = rbf(torch.from_numpy(pool).to(dev), c32, sigma)
    phi_s = {l: rbf(torch.from_numpy(tf(z[lab == l])).to(dev), c32, sigma) for l in DEV_SIGNALS}
    # multiplicity weights: SM track-count histogram over the SM pool events, divided by the signal histogram
    n_sm = ntrk[sm][ip]; h_sm = np.bincount(n_sm, minlength=200)[:200] / len(n_sm)
    wsig = {}
    for l in DEV_SIGNALS:
        ns_ = ntrk[lab == l]; h = np.bincount(ns_, minlength=200)[:200] / len(ns_)
        w = np.where(h[ns_] > 0, h_sm[ns_] / np.maximum(h[ns_], 1e-12), 0.0); wsig[l] = w / w.sum()

    def fit(pd):
        nonlocal nonconv, nfit
        t, g, it = newton(phi_r, pd, kmm, n_d, n_r, lam=a.lam); nfit += 1; nonconv += int(g > 1e-6); return t

    rn = np.random.default_rng(50_000 + a.seed_offset)
    T0 = np.array([fit(phi_p[torch.from_numpy(rn.choice(n_pool, n_d, replace=False)).to(dev)]) for _ in range(a.nulls)])
    print(f"[{a.name}] nulls done ({time.time() - t0:.0f}s)", flush=True)
    T1 = {}
    for l, nm in DEV_SIGNALS.items():
        ps = phi_s[l]; T1[nm] = {}
        for fr in fracs:
            ns = max(int(round(fr * n_d)), 1); rs = np.random.default_rng(70_000 + 7919 * a.seed_offset + l * 1000 + int(round(fr * 100_000))); ts = np.empty(a.toys)
            for i in range(a.toys):
                ib = rs.choice(n_pool, size=n_d - ns, replace=False)
                isg = rs.choice(len(ps), size=ns, replace=not a.norep, p=wsig[l]) if a.ntrk_match else rs.choice(len(ps), size=ns, replace=(ns > len(ps)))
                ts[i] = fit(torch.cat([phi_p[torch.from_numpy(ib).to(dev)], ps[torch.from_numpy(isg).to(dev)]]))
            T1[nm][f"{fr:.4f}"] = ts
    s = np.sort(T0); th = float(s[min(int(np.ceil((len(T0) + 1) * 0.99)), len(T0)) - 1])
    res = {}
    for nm, r in T1.items():
        pw = {f: float((v > th).mean()) for f, v in r.items()}; res[nm] = {"power": pw, "f50": f50([float(f) for f in pw], list(pw.values()))}
    out = {"emb": a.emb, "name": a.name, "dim": D, "n_r": n_r, "n_d": n_d, "ntrk_match": a.ntrk_match, "norep": a.norep, "seed_offset": a.seed_offset,
           "sigma": sigma, "lam": a.lam, "n_nulls": a.nulls, "n_toys": a.toys, "threshold_1pct": th, "single": [res],
           "n_fits": nfit, "n_not_converged": nonconv, "elapsed_sec": time.time() - t0, "null_t": T0.tolist(),
           "toy_t": {nm: {f: v.tolist() for f, v in r.items()} for nm, r in T1.items()}}
    json.dump(out, open(jp, "w"))
    print(f"[{a.name}] nonconv={nonconv}/{nfit} " + " | ".join(f"{nm}: f50={r['f50']['f50'] * 100:.3f}% ({r['f50']['bound']})" for nm, r in res.items())
          + f" ({out['elapsed_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
