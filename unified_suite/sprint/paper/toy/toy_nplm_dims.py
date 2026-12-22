"""Toy: does the kernel NPLM test lose power when uninformative dimensions are added, and does that depend on lambda?

Background: D-dim standard Gaussian. Signal: same, with the first two coordinates shifted by (s/sqrt2, s/sqrt2).
Variants: D=2; D=3 with a constant-zero third column; D=3,4,6,8 with extra N(0,1) noise columns (same in signal and background).
Same test as the paper (sp_score.newton / rbf / f50, imported unchanged): per-coordinate standardisation on the reference
(sd < 1e-8 set to 1, so a zero column stays zero), M Gaussian centres drawn from the reference, sigma = 90th percentile
of pairwise distances on a 2,500-event reference subsample, joint test over all coordinates, 1% false-alarm threshold
from the empirical nulls, f50 = injected fraction at 50% power.
The first two coordinates use the same random numbers in every variant (paired comparison); extra columns come from a
separate generator. Reference, pool, centres, null and toy draws use fixed seeds shared by all variants and lambdas.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sp_score import newton, rbf, f50  # noqa: E402

OUTDIR = Path(__file__).resolve().parent


def thr_of(x):  # same 1% false-alarm threshold rule as sp_minp.py
    s = np.sort(x); return float(s[min(int(np.ceil((len(x) + 1) * 0.99)), len(x)) - 1])


def make(n, D, kind, seed, shift):
    """kind: 'noise' (extra N(0,1) columns) or 'zero' (extra constant-zero columns). shift: 0 for background."""
    base = np.random.default_rng(seed).standard_normal((n, 2))
    base += shift / np.sqrt(2.0)
    if D == 2: return base.astype(np.float32)
    extra = np.random.default_rng(seed + 10_000_000).standard_normal((n, D - 2)) if kind == "noise" else np.zeros((n, D - 2))
    return np.hstack([base, extra]).astype(np.float32)


def run_variant(name, D, kind, lams, a, dev, out):
    t0 = time.time(); n_r, n_d, M = a.n_r, a.n_d, a.M
    ref_raw = make(n_r, D, kind, 1, 0.0); pool_raw = make(a.n_pool, D, kind, 2, 0.0); sig_raw = make(a.n_sig, D, kind, 3, a.shift)
    mu, sd = ref_raw.mean(0), ref_raw.std(0); sd[sd < 1e-8] = 1.0
    tf = lambda v: ((v - mu) / sd).astype(np.float32)
    ref, pool, sig = tf(ref_raw), tf(pool_raw), tf(sig_raw)
    rng = np.random.default_rng(42)
    cen = ref[rng.choice(n_r, size=M, replace=False)].copy(); sub = torch.from_numpy(ref[rng.choice(n_r, size=2500, replace=False)]).to(dev)
    dd = torch.cdist(sub, sub); sigma = max(float(torch.quantile(dd[dd > 0][::2], a.sigma_q)), 1e-3)
    if a.sigma_fixed > 0: sigma = a.sigma_fixed; name = f"{name}_sig{a.sigma_fixed:g}"  # diagnostic: hold the width at its D=2 value
    c32 = torch.from_numpy(cen).to(dev); c64 = c32.double()
    kmm = torch.exp(-torch.cdist(c64, c64).pow(2) / (2 * sigma ** 2)) + 1e-6 * torch.eye(M, device=dev, dtype=torch.float64)
    phi_r = rbf(torch.from_numpy(ref).to(dev), c32, sigma); phi_p = rbf(torch.from_numpy(pool).to(dev), c32, sigma)
    phi_s = rbf(torch.from_numpy(sig).to(dev), c32, sigma)
    fracs = [float(v) for v in a.fracs.split(",")]
    for lam in lams:
        key = f"{name}__lam{lam:g}"
        if key in out: continue
        nonconv = 0; nfit = 0; tl = time.time()

        def fit(pd):
            nonlocal nonconv, nfit
            t, g, _ = newton(phi_r, pd, kmm, n_d, n_r, lam=lam); nfit += 1; nonconv += int(g > 1e-6); return t

        rn = np.random.default_rng(50_000)
        T0 = np.array([fit(phi_p[torch.from_numpy(rn.choice(a.n_pool, n_d, replace=False)).to(dev)]) for _ in range(a.nulls)])
        th = thr_of(T0); pw = {}; toys = {}
        for fr in fracs:
            ns = max(int(round(fr * n_d)), 1); rs = np.random.default_rng(70_000 + int(round(fr * 100_000))); ts = np.empty(a.toys)
            for i in range(a.toys):
                ib = rs.choice(a.n_pool, size=n_d - ns, replace=False); isg = rs.choice(a.n_sig, size=ns, replace=False)
                ts[i] = fit(torch.cat([phi_p[torch.from_numpy(ib).to(dev)], phi_s[torch.from_numpy(isg).to(dev)]]))
            pw[f"{fr:.4f}"] = float((ts > th).mean()); toys[f"{fr:.4f}"] = ts.tolist()
        r = f50(fracs, list(pw.values()))
        out[key] = {"variant": name, "D": D, "kind": kind, "lam": lam, "sigma": sigma, "sigma_rule": "fixed" if a.sigma_fixed > 0 else "q90", "threshold_1pct": th,
                    "null_mean": float(T0.mean()), "null_std": float(T0.std()), "power": pw, "f50": r["f50"], "f50_bound": r["bound"],
                    "n_fits": nfit, "n_not_converged": nonconv, "sec": time.time() - tl, "null_t": T0.tolist(), "toy_t": toys}
        print(f"[{key}] sigma={sigma:.3f} null={T0.mean():.1f}+-{T0.std():.1f} thr={th:.1f} power={pw} f50={r['f50']*100:.3f}% ({r['bound']}) "
              f"nonconv={nonconv}/{nfit} {time.time() - tl:.0f}s", flush=True)
        json.dump(out, open(a.out, "w"))
    del phi_r, phi_p, phi_s; torch.cuda.empty_cache()
    print(f"[{name}] done {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-r", type=int, default=200_000); ap.add_argument("--n-d", type=int, default=40_000)
    ap.add_argument("--n-pool", type=int, default=400_000); ap.add_argument("--n-sig", type=int, default=20_000)
    ap.add_argument("--M", type=int, default=708); ap.add_argument("--sigma-q", type=float, default=0.90)
    ap.add_argument("--nulls", type=int, default=300); ap.add_argument("--toys", type=int, default=100)
    ap.add_argument("--fracs", default="0.0025,0.005,0.01,0.02,0.04,0.08"); ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--lams", default="1e-6,1e-4"); ap.add_argument("--variants", default="D2,D3zero,D3,D4,D6,D8")
    ap.add_argument("--sigma-fixed", type=float, default=0.0)
    ap.add_argument("--out", default=str(OUTDIR / "results.json"))
    a = ap.parse_args(); dev = torch.device("cuda")
    lams = [float(v) for v in a.lams.split(",")]
    out = json.load(open(a.out)) if Path(a.out).exists() else {}
    out["_config"] = {k: v for k, v in vars(a).items()}
    for v in a.variants.split(","):
        kind = "zero" if v.endswith("zero") else "noise"; D = int(v[1:].replace("zero", ""))
        run_variant(v, D, kind, lams, a, dev, out)


if __name__ == "__main__":
    main()
