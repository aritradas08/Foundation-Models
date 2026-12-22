"""Marginal-plus-joint test (suggested by the Astra review, 11 Dec): one kernel test per embedding coordinate and one on
all coordinates, on the SAME reference, null and toy draws (same seeds as sp_score.py). Each statistic is converted to an
empirical null p-value (rank among the nulls; leave-one-out for the nulls themselves) and the event-sample statistic is the
minimum p-value over tests. Its threshold at 1% false-alarm rate comes from the null distribution of that minimum, so the
number of tests is paid for. The same rule is applied to every representation. Also reports each single test.
"""
import argparse, json, math, time
import numpy as np, torch
from sp_common import EMB, SCORES, SM_LABELS, DEV_SIGNALS, EXTRA_BASE, label_names
from sp_score import newton, rbf, f50, PRACTICE


def append_extra(dirname, emb, z, lab, names):
    """Append the rows of samples added after the cache was frozen (sp_fresh_prep.py / sp_fresh_embed.py). Their labels must be new;
    the SM rows and their order are unchanged, so reference, null and background draws are identical to a run without this option."""
    from pathlib import Path
    dd = Path(dirname); e = np.load(dd / f"{emb}.npz"); new = {int(k): v for k, v in json.loads((dd / "names.json").read_text()).items()}
    assert not (set(np.unique(e["labels"]).tolist()) & set(np.unique(lab).tolist())), "extra rows reuse existing labels"
    assert not (set(new) & set(names)) and set(np.unique(e["labels"]).tolist()) <= set(new), "extra labels clash with or are missing from names.json"
    assert e["z"].shape[1] == z.shape[1], "extra rows have a different dimension"
    names.update(new)
    return np.concatenate([z, e["z"].astype(np.float32)]), np.concatenate([lab, e["labels"]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", required=True)
    ap.add_argument("--nulls", type=int, default=1000); ap.add_argument("--toys", type=int, default=100)
    ap.add_argument("--fracs", default="0.001,0.0015,0.0025,0.005,0.01,0.02"); ap.add_argument("--sigma-q", type=float, default=0.90)
    ap.add_argument("--lam", type=float, default=1e-6); ap.add_argument("--joint-only", action="store_true"); ap.add_argument("--pca", action="store_true"); ap.add_argument("--out-suffix", default=""); ap.add_argument("--seed-offset", type=int, default=0); ap.add_argument("--group", type=int, default=1); ap.add_argument("--pca-k", type=int, default=0); ap.add_argument("--ref-gauss", action="store_true", help="per-coordinate rank-Gauss transform fitted on the SM reference sample of each draw")
    ap.add_argument("--signals", default="", help="comma-separated sample names to inject instead of the development signals (full fraction grid each)")
    ap.add_argument("--extra-npz-dir", default="", help="directory with <emb>.npz (rows of samples added after the cache was frozen) and names.json; appended after the stored rows")
    ap.add_argument("--emb-dir", default="", help="read <emb>.npz from this directory (e.g. embeddings_v3full: older encoders with the extra samples appended)")
    a = ap.parse_args(); dev = torch.device("cuda"); n_r, n_d, M = 500_000, 100_000, 708
    fracs = [float(v) for v in a.fracs.split(",")]
    key = f"{a.emb}__minp{a.out_suffix}"; jp = SCORES / f"{key}.json"
    if jp.exists(): print(f"[{key}] exists, skipping"); return
    from sp_common import OLD_EMB
    from pathlib import Path; d = np.load(Path(a.emb_dir) / f"{a.emb}.npz" if a.emb_dir else (EMB / f"{a.emb}.npz" if (EMB / f"{a.emb}.npz").exists() else OLD_EMB / f"{a.emb}.npz")); z = d["z"].astype(np.float32); lab = d["labels"]; names = label_names(); D = z.shape[1]
    if a.extra_npz_dir: z, lab = append_extra(a.extra_npz_dir, a.emb, z, lab, names)
    sig = dict(DEV_SIGNALS); one_frac = {}
    if a.signals:  # e.g. held-back quirk points; no development or practice signals in this run
        want = a.signals.split(","); sig = {l: nm for l, nm in names.items() if nm in want}
        assert len(sig) == len(want), f"unknown signal names: {set(want) - set(sig.values())}"
        assert all((lab == l).any() for l in sig), "a requested signal has no events in this embedding file"
    else:
        for l in np.unique(lab[lab >= EXTRA_BASE]):
            if names[int(l)] in PRACTICE: sig[int(l)] = names[int(l)]; one_frac[int(l)] = True
    t0 = time.time(); zb = z[np.isin(lab, SM_LABELS)]; nonconv = 0; nfit = 0
    if a.pca:  # rotate to principal axes of the reference sample (label-free), whitened; then test per axis as usual
        ir0 = np.random.default_rng(42 + a.seed_offset).permutation(len(zb))[:500_000]; r = zb[ir0].astype(np.float64)
        mu0 = r.mean(0); ev, V = np.linalg.eigh(np.cov((r - mu0).T)); o = np.argsort(ev)[::-1]; V = V[:, o] / np.sqrt(np.clip(ev[o], 1e-12, None))
        if a.pca_k: V = V[:, : a.pca_k]  # keep the top-k principal axes of the SM reference (label-free compression)
        z = ((z - mu0) @ V).astype(np.float32); zb = z[np.isin(lab, SM_LABELS)]; D = z.shape[1]
    tests = ([] if (a.joint_only or D == 1) else [list(range(j, min(j + a.group, D))) for j in range(0, D, a.group)]) + [list(range(D))]
    T0, T1 = [], []   # per test: null statistics, {signal: {frac: toy statistics}}
    for cols in tests:
        rng = np.random.default_rng(42 + a.seed_offset); perm = rng.permutation(len(zb)); ir, ip = perm[:n_r], perm[n_r:]
        mu, sd = zb[ir].mean(0), zb[ir].std(0); sd[sd < 1e-8] = 1.0
        tf = lambda v: ((v - mu) / sd)[:, cols].astype(np.float32)
        if a.ref_gauss:  # rank-Gauss each coordinate on the SM reference sample only; linear continuation beyond its 0.01%/99.99% quantiles
            from scipy.stats import norm
            pq = np.linspace(1e-4, 1 - 1e-4, 2001); gq = norm.ppf(pq); kn = np.quantile(zb[ir], pq, axis=0)
            def tf(v, kn=kn, gq=gq):
                v = v[:, cols].astype(np.float64); out = np.empty_like(v)
                for j, c in enumerate(cols):
                    k = np.maximum.accumulate(kn[:, c] + 1e-12 * np.arange(len(gq))); x = v[:, j]
                    lo_s = (gq[20] - gq[0]) / max(k[20] - k[0], 1e-12); hi_s = (gq[-1] - gq[-21]) / max(k[-1] - k[-21], 1e-12)
                    out[:, j] = np.where(x < k[0], gq[0] + (x - k[0]) * lo_s, np.where(x > k[-1], gq[-1] + (x - k[-1]) * hi_s, np.interp(x, k, gq)))
                return out.astype(np.float32)
        ref = tf(zb[ir]); pool = tf(zb[ip]); n_pool = len(pool)
        cen = ref[rng.choice(n_r, size=M, replace=False)].copy(); sub = torch.from_numpy(ref[rng.choice(n_r, size=2500, replace=False)]).to(dev)
        dd = torch.cdist(sub, sub); sigma = max(float(torch.quantile(dd[dd > 0][:: 2], a.sigma_q)), 1e-3)
        c32 = torch.from_numpy(cen).to(dev); c64 = c32.double()
        kmm = torch.exp(-torch.cdist(c64, c64).pow(2) / (2 * sigma ** 2)) + 1e-6 * torch.eye(M, device=dev, dtype=torch.float64)
        phi_r = rbf(torch.from_numpy(ref).to(dev), c32, sigma); phi_p = rbf(torch.from_numpy(pool).to(dev), c32, sigma)
        phi_s = {l: rbf(torch.from_numpy(tf(z[lab == l])).to(dev), c32, sigma) for l in sig if (lab == l).any()}

        def fit(pd):
            nonlocal nonconv, nfit
            t, g, it = newton(phi_r, pd, kmm, n_d, n_r, lam=a.lam); nfit += 1; nonconv += int(g > 1e-6); return t

        rn = np.random.default_rng(50_000 + a.seed_offset)
        T0.append(np.array([fit(phi_p[torch.from_numpy(rn.choice(n_pool, n_d, replace=False)).to(dev)]) for _ in range(a.nulls)]))
        res = {}
        for l, nm in sig.items():
            if l not in phi_s: continue
            ps = phi_s[l]; res[nm] = {}
            for fr in ([0.01] if one_frac.get(l) else fracs):
                ns = max(int(round(fr * n_d)), 1); rs = np.random.default_rng(70_000 + 7919 * a.seed_offset + l * 1000 + int(round(fr * 100_000))); ts = np.empty(a.toys)
                for i in range(a.toys):
                    ib = rs.choice(n_pool, size=n_d - ns, replace=False); isg = rs.choice(len(ps), size=ns, replace=(ns > len(ps)))
                    ts[i] = fit(torch.cat([phi_p[torch.from_numpy(ib).to(dev)], ps[torch.from_numpy(isg).to(dev)]]))
                res[nm][f"{fr:.4f}"] = ts
        T1.append(res); del phi_r, phi_p, phi_s; torch.cuda.empty_cache()
        print(f"[{key}] test cols={cols} done ({time.time() - t0:.0f}s)", flush=True)

    N = a.nulls
    def thr_of(x):  # 1% false-alarm threshold for a 'larger is more signal-like' statistic
        s = np.sort(x); return float(s[min(int(np.ceil((len(x) + 1) * 0.99)), len(x)) - 1])
    def summarise(null_stat, toy_stat):
        th = thr_of(null_stat); out = {}
        for nm, r in toy_stat.items():
            pw = {f: float((v > th).mean()) for f, v in r.items()}; out[nm] = {"power": pw}
            if len(pw) > 1: out[nm]["f50"] = f50([float(f) for f in pw], list(pw.values()))
        return out
    out = {"emb": a.emb, "dim": D, "lam": a.lam, "sigma_q": a.sigma_q, "n_nulls": N, "n_toys": a.toys, "tests": [str(c) for c in tests],
           "single": [summarise(T0[k], T1[k]) for k in range(len(tests))]}
    # empirical null p-values; nulls are ranked against the other nulls (leave-one-out), toys against all nulls
    s0 = [np.sort(t) for t in T0]
    p_null = np.stack([(N - np.searchsorted(s0[k], T0[k], side="right") + 1) / N for k in range(len(tests))])          # (K, N), self counted once
    comb_null = -np.log(p_null.min(0))
    comb_toy = {nm: {f: -np.log(np.stack([(N - np.searchsorted(s0[k], T1[k][nm][f], side="right") + 1) / (N + 1) for k in range(len(tests))]).min(0))
                     for f in T1[0][nm]} for nm in T1[0]}
    out["minp_rank"] = summarise(comb_null, comb_toy)   # first version; rank ties make its false-alarm rate about 1.5%, kept for reference only
    # calibrated version: gamma fit to each test's null statistics gives continuous p-values; threshold from the null distribution of the best one
    from scipy import stats
    gf = [stats.gamma.fit(t) for t in T0]; lp = lambda k, x: -stats.gamma.logsf(x, *gf[k])
    out["minp"] = summarise(np.max([lp(k, T0[k]) for k in range(len(tests))], 0),
                            {nm: {f: np.max([lp(k, T1[k][nm][f]) for k in range(len(tests))], 0) for f in T1[0][nm]} for nm in T1[0]})
    out["seed_offset"] = a.seed_offset
    out |= {"n_fits": nfit, "n_not_converged": nonconv, "elapsed_sec": time.time() - t0, "null_t": [t.tolist() for t in T0],
            "toy_t": [{nm: {f: v.tolist() for f, v in r.items()} for nm, r in T1[k].items()} for k in range(len(tests))]}
    json.dump(out, open(jp, "w"))
    def line(s): return " | ".join(f"{nm}: " + (f"f50={r['f50']['f50'] * 100:.2f}%" if "f50" in r else f"pow1%={r['power']['0.0100']:.2f}") for nm, r in s.items())
    print(f"[{key}] D={D} nonconv={nonconv}/{nfit} JOINT {line(out['single'][-1])}", flush=True)
    print(f"[{key}] D={D} MINP  {line(out['minp'])} ({out['elapsed_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
