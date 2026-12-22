"""Development scoring with the kernel NPLM test (same protocol as the paper: N_R=500k, N_D=100k, M=708, one Gaussian width
at the 90th percentile of pairwise distance, per-coordinate standardisation on the reference sample).

Changes with respect to v3_eval_suite.run_nplm_highstats_v3, following the Astra and Neon reviews of 11 Dec 2026:
  - the Newton fit uses float64 products throughout and reports its final gradient norm (non-converged fits are counted);
  - optional PCA to k dimensions, fitted on the standardised reference sample only, without re-standardising afterwards;
  - headline numbers are the power at a 1% false-positive rate and f50, the injected fraction at which that power is 50%;
    3 sigma claims are left to the confirmation run with 5,000+ nulls;
  - reference, null and toy draws use fixed seeds, so every representation sees the same events (paired comparison).
Held-back samples (labels >= 100 that are not tth/diphoton) are refused unless --confirm is given.
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from sp_common import DEV_SIGNALS, EMB, EXTRA_BASE, OLD_EMB, SCORES, SM_LABELS, label_names

PRACTICE = ("tth", "diphoton")


def newton(phi_r, phi_d, kmm, n_d, n_r, lam=1e-6, max_iter=12, grad_tol=1e-7, chunk=250_000):
    dev = phi_r.device; M = phi_r.shape[1]; w = torch.zeros(M, dtype=torch.float64, device=dev)
    a1 = n_r / n_d; den = float(n_r + n_d); reg = 2.0 * lam * kmm + 1e-10 * torch.eye(M, dtype=torch.float64, device=dev)

    def loss(wv):
        s = 0.0
        for st in range(0, len(phi_r), chunk):
            s += float(F.softplus((phi_r[st:st + chunk].double() @ wv).clamp(-30, 30)).sum())
        d = 0.0
        for st in range(0, len(phi_d), chunk):
            d += float(F.softplus(-(phi_d[st:st + chunk].double() @ wv).clamp(-30, 30)).sum())
        return (s + a1 * d) / den + float(lam * (wv @ (kmm @ wv)))

    def grad_hess(wv, hess=True):
        g = 2.0 * lam * (kmm @ wv); H = reg.clone() if hess else None
        for st in range(0, len(phi_r), chunk):
            b = phi_r[st:st + chunk].double(); p = torch.sigmoid((b @ wv).clamp(-30, 30)); g += (b.T @ p) / den
            if hess: H += (b.T @ (b * (p * (1 - p)).clamp(min=1e-12)[:, None])) / den
        for st in range(0, len(phi_d), chunk):
            b = phi_d[st:st + chunk].double(); p = torch.sigmoid(-(b @ wv).clamp(-30, 30)); g -= (a1 / den) * (b.T @ p)
            if hess: H += (a1 / den) * (b.T @ (b * (p * (1 - p)).clamp(min=1e-12)[:, None]))
        return g, H

    with torch.no_grad():
        cur = loss(w); gmax = float("inf"); it = 0
        for it in range(1, max_iter + 1):
            g, H = grad_hess(w); gmax = float(g.abs().max())
            if gmax <= grad_tol: break
            try: dw = torch.linalg.solve(H, -g)
            except RuntimeError: dw = torch.linalg.lstsq(H, -g).solution
            step = 1.0
            for _ in range(8):
                c = loss(w + step * dw)
                if c <= cur + 1e-12: w = w + step * dw; cur = c; break
                step *= 0.5
            else:
                break  # no descent step found: stop here and report the gradient norm
        else:
            gmax = float(grad_hess(w, hess=False)[0].abs().max())
        sr = sum(float((1.0 - torch.exp((phi_r[st:st + chunk].double() @ w).clamp(-30, 30))).sum()) for st in range(0, len(phi_r), chunk))
        sd = sum(float((phi_d[st:st + chunk].double() @ w).clamp(-30, 30).sum()) for st in range(0, len(phi_d), chunk))
        return 2.0 * ((n_d / n_r) * sr + sd), gmax, it


def rbf(x, c, sigma, chunk=131072):
    out = torch.empty((len(x), len(c)), dtype=torch.float32, device=x.device)
    for s in range(0, len(x), chunk):
        out[s:s + chunk] = torch.exp(torch.cdist(x[s:s + chunk], c).pow_(2).mul_(-1.0 / (2.0 * sigma ** 2)))
    return out


def f50(fracs, powers):
    """Injected fraction at which the power crosses 0.5 (log-linear interpolation); bounds when not bracketed."""
    f = np.asarray(fracs); p = np.asarray(powers)
    if p[0] >= 0.5: return {"f50": float(f[0]), "bound": "upper"}
    if p.max() < 0.5: return {"f50": float(f[-1]), "bound": "lower"}
    i = int(np.argmax(p >= 0.5)); x0, x1 = math.log(f[i - 1]), math.log(f[i])
    return {"f50": float(math.exp(x0 + (0.5 - p[i - 1]) / max(p[i] - p[i - 1], 1e-9) * (x1 - x0))), "bound": "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--nulls", type=int, default=1000); ap.add_argument("--toys", type=int, default=100)
    ap.add_argument("--fracs", default="0.0025,0.005,0.01,0.02"); ap.add_argument("--sigma-q", type=float, default=0.90)
    ap.add_argument("--confirm", default="", help="comma list of held-back sample names to score (counted as a confirmation round)")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    dev = torch.device("cuda"); n_r, n_d, M = 500_000, 100_000, 708
    fracs = [float(v) for v in a.fracs.split(",")]
    key = f"{a.emb}__pca{a.pca}{a.out_suffix}"; SCORES.mkdir(parents=True, exist_ok=True); jp = SCORES / f"{key}.json"
    if jp.exists():
        print(f"[{key}] exists, skipping"); return
    path = EMB / f"{a.emb}.npz" if (EMB / f"{a.emb}.npz").exists() else OLD_EMB / f"{a.emb}.npz"
    d = np.load(path); z = d["z"].astype(np.float32); lab = d["labels"]; names = label_names()
    sig = dict(DEV_SIGNALS); one_frac = {}
    for l in np.unique(lab[lab >= EXTRA_BASE]):
        nm = names[int(l)]
        if nm in PRACTICE: sig[int(l)] = nm; one_frac[int(l)] = True
        elif nm in a.confirm.split(","): sig[int(l)] = nm
    t0 = time.time()
    zb = z[np.isin(lab, SM_LABELS)]; rng = np.random.default_rng(42); perm = rng.permutation(len(zb)); ir, ip = perm[:n_r], perm[n_r:]
    mu, sd = zb[ir].mean(0), zb[ir].std(0); sd[sd < 1e-8] = 1.0
    tf = lambda v: (v - mu) / sd
    if a.pca:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=min(a.pca, z.shape[1]), random_state=0).fit(tf(zb[ir])[:: 2]); base = tf
        tf = lambda v: pca.transform(base(v)).astype(np.float32)
    ref = tf(zb[ir]).astype(np.float32); pool = tf(zb[ip]).astype(np.float32)
    cen = ref[rng.choice(n_r, size=M, replace=False)].copy(); sub = torch.from_numpy(ref[rng.choice(n_r, size=2500, replace=False)]).to(dev)
    dd = torch.cdist(sub, sub); sigma = max(float(torch.quantile(dd[dd > 0][:: 2], a.sigma_q)), 1e-3)
    c32 = torch.from_numpy(cen).to(dev); c64 = c32.double()
    kmm = torch.exp(-torch.cdist(c64, c64).pow(2) / (2 * sigma ** 2)) + 1e-6 * torch.eye(M, device=dev, dtype=torch.float64)
    phi_r = rbf(torch.from_numpy(ref).to(dev), c32, sigma); phi_p = rbf(torch.from_numpy(pool).to(dev), c32, sigma); n_pool = len(pool)
    phi_s = {l: rbf(torch.from_numpy(tf(z[lab == l]).astype(np.float32)).to(dev), c32, sigma) for l in sig if (lab == l).any()}
    gm, nit = [], []

    def fit(pd):
        t, g, it = newton(phi_r, pd, kmm, n_d, n_r); gm.append(g); nit.append(it); return t

    rn = np.random.default_rng(50_000)
    t_null = np.array([fit(phi_p[torch.from_numpy(rn.choice(n_pool, n_d, replace=False)).to(dev)]) for _ in range(a.nulls)])
    # split-half: threshold from the first half, false-positive rate checked on the second half
    h = a.nulls // 2; srt = np.sort(t_null[:h]); thr_half = float(srt[min(int(np.ceil((h + 1) * 0.99)), h) - 1]); fpr_check = float((t_null[h:] > thr_half).mean())
    srt = np.sort(t_null); thr = float(srt[min(int(np.ceil((a.nulls + 1) * 0.99)), a.nulls) - 1])
    out = {"emb": a.emb, "pca": a.pca, "dim": int(ref.shape[1]), "sigma": sigma, "n_nulls": a.nulls, "n_toys": a.toys, "null_mean": float(t_null.mean()),
           "null_std": float(t_null.std()), "thr_1e2": thr, "fpr_check_split_half": fpr_check, "signals": {}}
    for l, nm in sig.items():
        if l not in phi_s: continue
        ps = phi_s[l]; res = {}; fl = [0.01] if one_frac.get(l) else fracs
        for fr in fl:
            ns = max(int(round(fr * n_d)), 1); rs = np.random.default_rng(70_000 + l * 1000 + int(round(fr * 100_000))); ts = np.empty(a.toys)
            for i in range(a.toys):
                ib = rs.choice(n_pool, size=n_d - ns, replace=False); isg = rs.choice(len(ps), size=ns, replace=(ns > len(ps)))
                ts[i] = fit(torch.cat([phi_p[torch.from_numpy(ib).to(dev)], ps[torch.from_numpy(isg).to(dev)]]))
            k = int((ts > thr).sum())
            res[f"{fr:.4f}"] = {"t_median": float(np.median(ts)), "snr": float((np.median(ts) - t_null.mean()) / max(t_null.std(), 1e-6)), "power_1e2": k / a.toys}
        out["signals"][nm] = res | ({} if one_frac.get(l) else {"f50": f50(fl, [res[f"{fr:.4f}"]["power_1e2"] for fr in fl])})
    g = np.array(gm)
    out |= {"n_fits": len(g), "n_not_converged": int((g > 1e-6).sum()), "grad_max_worst": float(g.max()), "newton_iters_mean": float(np.mean(nit)), "elapsed_sec": time.time() - t0,
            "null_t": t_null.tolist()}
    json.dump(out, open(jp, "w"))
    s = " | ".join(f"{nm}: snr1%={r['0.0100']['snr']:.1f} pow={r['0.0100']['power_1e2']:.2f}" + (f" f50={r['f50']['f50'] * 100:.2f}%" if "f50" in r else "") for nm, r in out["signals"].items())
    print(f"[{key}] D={out['dim']} fpr_check={fpr_check:.3f} nonconv={out['n_not_converged']}/{len(g)} | {s} ({out['elapsed_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
