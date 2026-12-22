"""Learned two-sample test (NPLM loss with a small neural network instead of a fixed Gaussian kernel).

Same reference / pool split, standardisation, null draws and toy draws as sp_minp.py (same seeds), so the two tests are
comparable row by row. For each observed sample of n_d events, a 2-layer MLP f is fit to minimise
    L = (n_d / n_ref) * sum_ref (exp f - 1) - sum_data f,
and the statistic is t = -2 L at the end of a fixed training schedule (NPLM, D'Agnolo & Wulzer). Capacity is fixed by
width, steps and an L2 penalty; the 1% false-alarm threshold comes from the empirical null distribution, as in sp_minp.
Many fits run at once as a batch of independent networks (batched matrix products).

--nulls-only: fit null samples only, report the out-of-sample false-alarm rate (threshold from one half of the nulls,
rate on the other half) and nothing about signals.
"""
import argparse, json, time
import numpy as np, torch
from sp_common import EMB, SCORES, SM_LABELS, DEV_SIGNALS, EXTRA_BASE, label_names
from sp_score import f50, PRACTICE


def fit_batch(ref, datas, w_ref, hid=32, steps=300, lr=3e-3, l2=1e-3, gen=None):
    """ref (n_ref, D); datas (B, n_d, D). Returns t = -2 L for each of the B fits."""
    B, n_d, D = datas.shape; dev = ref.device
    W1 = (torch.randn(B, D, hid, device=dev, generator=gen) / D ** 0.5).requires_grad_()
    b1 = torch.zeros(B, 1, hid, device=dev, requires_grad=True)
    W2 = (torch.randn(B, hid, 1, device=dev, generator=gen) * 0.01).requires_grad_()
    b2 = torch.zeros(B, 1, 1, device=dev, requires_grad=True)
    ps = [W1, b1, W2, b2]; opt = torch.optim.Adam(ps, lr=lr)
    R = ref[None].expand(B, -1, -1)

    def f(x):
        return (torch.tanh(torch.bmm(x, W1) + b1) @ W2 + b2).squeeze(-1)

    for _ in range(steps):
        opt.zero_grad()
        L = w_ref * (torch.exp(f(R).clamp(max=30.0)) - 1).sum(1) - f(datas).sum(1)
        (L.sum() + l2 * (W1.pow(2).sum() + W2.pow(2).sum())).backward(); opt.step()
    with torch.no_grad():
        L = w_ref * (torch.exp(f(R).clamp(max=30.0)) - 1).sum(1) - f(datas).sum(1)
    return (-2 * L).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", required=True)
    ap.add_argument("--nulls", type=int, default=1000); ap.add_argument("--toys", type=int, default=100)
    ap.add_argument("--fracs", default="0.001,0.0015,0.0025,0.005,0.01,0.02"); ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--n-ref-fit", type=int, default=100_000, help="reference events used in each fit (subset of the 500k reference)")
    ap.add_argument("--batch", type=int, default=25); ap.add_argument("--hid", type=int, default=32); ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--nulls-only", action="store_true"); ap.add_argument("--signals", default=""); ap.add_argument("--out-suffix", default="")
    a = ap.parse_args(); dev = torch.device("cuda"); n_r, n_d = 500_000, 100_000
    fracs = [float(v) for v in a.fracs.split(",")]
    key = f"{a.emb}__c2st{a.out_suffix}"; jp = SCORES / f"{key}.json"
    if jp.exists(): print(f"[{key}] exists, skipping"); return
    from sp_common import OLD_EMB
    cand = [EMB / f"{a.emb}.npz", EMB.parent / "embeddings_v3full" / f"{a.emb}.npz", OLD_EMB / f"{a.emb}.npz"]
    d = np.load(next(p for p in cand if p.exists())); z = d["z"].astype(np.float32); lab = d["labels"]; names = label_names(); D = z.shape[1]
    t0 = time.time(); zb = z[np.isin(lab, SM_LABELS)]
    rng = np.random.default_rng(42 + a.seed_offset); perm = rng.permutation(len(zb)); ir, ip = perm[:n_r], perm[n_r:]
    mu, sd = zb[ir].mean(0), zb[ir].std(0); sd[sd < 1e-8] = 1.0
    tf = lambda v: ((v - mu) / sd).astype(np.float32)
    ref_all = torch.from_numpy(tf(zb[ir])).to(dev); pool = torch.from_numpy(tf(zb[ip])).to(dev); n_pool = len(pool)
    ref = ref_all[torch.from_numpy(np.random.default_rng(7 + a.seed_offset).choice(n_r, a.n_ref_fit, replace=False)).to(dev)]
    w_ref = n_d / a.n_ref_fit; g = torch.Generator(device=dev); g.manual_seed(1234 + a.seed_offset)

    def run(samples):  # list of index-builders -> statistics, in batches
        out = []
        for s in range(0, len(samples), a.batch):
            out.append(fit_batch(ref, torch.stack([b() for b in samples[s:s + a.batch]]), w_ref, a.hid, a.steps, gen=g))
        return np.concatenate(out)

    rn = np.random.default_rng(50_000 + a.seed_offset)
    null_idx = [torch.from_numpy(rn.choice(n_pool, n_d, replace=False)).to(dev) for _ in range(a.nulls)]
    T0 = run([lambda i=i: pool[i] for i in null_idx])
    print(f"[{key}] {a.nulls} nulls done ({time.time() - t0:.0f}s)", flush=True)

    def thr_of(x):
        s = np.sort(x); return float(s[min(int(np.ceil((len(x) + 1) * 0.99)), len(x)) - 1])
    h = a.nulls // 2; fpr = 0.5 * (float((T0[h:] > thr_of(T0[:h])).mean()) + float((T0[:h] > thr_of(T0[h:])).mean()))
    out = {"emb": a.emb, "dim": D, "n_nulls": a.nulls, "hid": a.hid, "steps": a.steps, "n_ref_fit": a.n_ref_fit, "seed_offset": a.seed_offset,
           "fpr_split_half": fpr, "null_t": T0.tolist()}
    if not a.nulls_only:
        sig = dict(DEV_SIGNALS); one_frac = {}
        if a.signals:
            want = a.signals.split(","); sig = {l: nm for l, nm in names.items() if nm in want}; assert len(sig) == len(want)
        else:
            for l in np.unique(lab[lab >= EXTRA_BASE]):
                if names[int(l)] in PRACTICE: sig[int(l)] = names[int(l)]; one_frac[int(l)] = True
        th = thr_of(T0); res = {}
        for l, nm in sig.items():
            if not (lab == l).any(): continue
            ps = torch.from_numpy(tf(z[lab == l])).to(dev); res[nm] = {"power": {}}; toy = {}
            for fr in ([0.01] if one_frac.get(l) else fracs):
                ns = max(int(round(fr * n_d)), 1); rs = np.random.default_rng(70_000 + 7919 * a.seed_offset + l * 1000 + int(round(fr * 100_000)))
                builders = []
                for _ in range(a.toys):
                    ib = torch.from_numpy(rs.choice(n_pool, size=n_d - ns, replace=False)).to(dev); isg = torch.from_numpy(rs.choice(len(ps), size=ns, replace=(ns > len(ps)))).to(dev)
                    builders.append(lambda ib=ib, isg=isg: torch.cat([pool[ib], ps[isg]]))
                ts = run(builders); toy[f"{fr:.4f}"] = ts.tolist(); res[nm]["power"][f"{fr:.4f}"] = float((ts > th).mean())
            pw = res[nm]["power"]
            if len(pw) > 1: res[nm]["f50"] = f50([float(f) for f in pw], list(pw.values()))
            res[nm]["toy_t"] = toy
        out["single"] = res
    out["elapsed_sec"] = time.time() - t0
    json.dump(out, open(jp, "w"))
    msg = f"[{key}] D={D} false-alarm rate (split-half, nominal 1%) = {fpr * 100:.2f}%"
    if "single" in out:
        msg += " | " + " | ".join(f"{nm}: " + (f"f50={r['f50']['f50'] * 100:.2f}%" if "f50" in r else f"pow1%={r['power'].get('0.0100', float('nan')):.2f}") for nm, r in out["single"].items())
    print(msg + f" ({out['elapsed_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
