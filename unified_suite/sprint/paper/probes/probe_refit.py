"""Converged frozen-embedding probes for EVERY model of Section 5 (fixes the step-limited Adam fits of train_probe_v2).
Same splits as the paper protocol (v3_eval_suite.run_paired_probes_v3 / evaluate_probes.make_stratified_split):
  SM-3: stratified 70/10/20 split of the SM events, seed 42; 5-class: same recipe on labels 0-4;
  transfer: 90k SM events (rng 42) + all HP (resp. HV) events, split seed 42+label.
Linear probes: multinomial logistic regression, inverse-frequency class weights, inputs standardised on the train split,
  fitted to convergence by full-batch L-BFGS (strong Wolfe; float64) on mean weighted cross-entropy + ||W||^2 / (2 n)
  (the sklearn C=1 objective divided by n). No early stopping.
MLP probe (SM-3): evaluate_probes.NonlinearMLPProbe (hidden 64, dropout 0.1), Adam lr 1e-3, wd 1e-4, batch 2048, early
  stopping on the validation split (patience 10 epochs, max 300 epochs), best epoch kept.
Label-budget curves (N in {100,1e3,1e4,1e5} x 5 draws, StratifiedShuffleSplit train_size=N, rs 1000+s):
  linear: the same L-BFGS fit on all N labelled events; MLP: same network, batch min(256, n), early stopping on a 20%
  split of the labelled events (rs 2000+s, as LP-FT and training from scratch), patience 30 epochs, max 2000 epochs / 200k steps.
  Every method then uses only the N labelled events.
Metrics on the same test sets; bootstrap SE (100 resamples) for the full-data probes.
Usage: probe_refit.py [--device cpu|cuda] [--curves] <model> [...]; model = v5 name or v3 name (looked up in that order).
Output: sec5/refit/<model>.json (skips existing; --curves adds the curves to an existing json)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evaluate_probes import make_stratified_split, NonlinearMLPProbe  # noqa: E402
from phase2_probes_and_scratch import bootstrap_se  # noqa: E402

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
V3 = ROOT / "results/v4_vq6_inputs/embeddings_v3"; V5 = ROOT / "results/v5_sprint/embeddings"
OUT = ROOT / "results/v5_sprint/consolidate_1219/sec5/refit"; OUT.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--curves", action="store_true")
ap.add_argument("--threads", type=int, default=8); ap.add_argument("models", nargs="+"); a = ap.parse_args()
torch.set_num_threads(a.threads); dev = torch.device(a.device)


def stdz(ztr, *others):
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-8
    return [torch.as_tensor((x - mu) / sd, dtype=torch.float64, device=dev) for x in (ztr, *others)]


def cw(y, k):
    c = np.bincount(y, minlength=k).astype(np.float64); return torch.as_tensor(c.sum() / (k * np.maximum(c, 1)), device=dev)


def fit_linear(Xtr, ytr, k):
    """Full-batch L-BFGS to convergence; returns a predict-proba function."""
    n, d = Xtr.shape; y = torch.as_tensor(ytr, device=dev); w = cw(ytr, k)
    W = torch.zeros(d, k, dtype=torch.float64, device=dev, requires_grad=True); b = torch.zeros(k, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=5000, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=50, line_search_fn="strong_wolfe")
    wsum = w[y].sum()

    def closure():
        opt.zero_grad(); loss = (F.cross_entropy(Xtr @ W + b, y, weight=w, reduction="sum") / wsum) + (W ** 2).sum() / (2 * n); loss.backward(); return loss
    opt.step(closure)
    st = opt.state[opt._params[0]]; it = int(st.get("n_iter", -1)); gmax = float(max(W.grad.abs().max(), b.grad.abs().max()))
    return (lambda X: torch.softmax(X @ W.detach() + b.detach(), -1).cpu().numpy()), {"lbfgs_iter": it, "grad_max": gmax}


def fit_mlp(Xtr, ytr, Xva, yva, bs, patience, max_ep, max_steps, seed):
    torch.manual_seed(seed); k = 3
    net = NonlinearMLPProbe(Xtr.shape[1], k).to(dev).double(); w = cw(ytr, k)
    crit = nn.CrossEntropyLoss(weight=w); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    ya, yb = torch.as_tensor(ytr, device=dev), torch.as_tensor(yva, device=dev)
    nb = (len(ya) + bs - 1) // bs; best, bst, bad, steps, ep = float("inf"), None, 0, 0, 0
    while ep < max_ep and steps < max_steps and bad < patience:
        net.train(); perm = torch.randperm(len(ya), device=dev)
        for i in range(nb):
            ib = perm[i * bs:(i + 1) * bs]; opt.zero_grad(); crit(net(Xtr[ib]), ya[ib]).backward(); opt.step(); steps += 1
        net.eval()
        with torch.no_grad():
            vl = float(crit(net(Xva), yb))
        if vl < best - 1e-6:
            best, bad, bst = vl, 0, {kk: v.clone() for kk, v in net.state_dict().items()}
        else:
            bad += 1
        ep += 1
    net.load_state_dict(bst); net.eval()
    return (lambda X: torch.softmax(net(X), -1).detach().cpu().numpy()), {"epochs": ep, "steps": steps, "stopped": "patience" if bad >= patience else "cap"}


def score(y, pr, k, boot):
    yb = label_binarize(y, classes=list(range(k)))
    auc = roc_auc_score(y, pr[:, 1]) if k == 2 else roc_auc_score(yb, pr, average="macro", multi_class="ovr")
    r = {"accuracy": float(accuracy_score(y, pr.argmax(1))), "macro_auc": float(auc)}
    if boot:
        r["accuracy_se"], r["macro_auc_se"] = bootstrap_se(y, pr, pr.argmax(1), k)
    return r


lab = np.load(ROOT / "results/v5_sprint/cache/eval_labels.npy"); n = len(lab)
sm = np.where(np.isin(lab, [0, 1, 2]))[0]; ys = lab[sm]; tr, va, te = make_stratified_split(ys, 0.70, 0.10, seed=42)
c5 = np.where(np.isin(lab, [0, 1, 2, 3, 4]))[0]; y5 = lab[c5]; t5, v5, e5 = make_stratified_split(y5, 0.70, 0.10, seed=42)
sub90 = np.random.default_rng(42).choice(sm, size=90_000, replace=False); bt = {}
for bl, bn in [(3, "hp"), (4, "hv")]:
    bi = np.where(lab == bl)[0]; ia = np.concatenate([sub90, bi]); yy = np.concatenate([np.zeros(len(sub90), np.int64), np.ones(len(bi), np.int64)])
    bt[bn] = (ia, yy, *make_stratified_split(yy, 0.70, 0.10, seed=42 + bl))

for m in a.models:
    oj = OUT / f"{m}.json"; res = json.loads(oj.read_text()) if oj.exists() else None
    if res is not None and (not a.curves or "label_curves" in res):
        print("exists", m, flush=True); continue
    p = (V5 / f"{m}.npz") if (V5 / f"{m}.npz").exists() else (V3 / f"{m}.npz")
    t0 = time.time(); e = np.load(p); assert (e["labels"][:n] == lab).all(), m
    z = e["z"][:n].astype(np.float64); zs = z[sm]
    if res is None:
        res = {"model": m, "latent_dim": int(z.shape[1]), "device": dev.type}
        Xtr, Xva, Xte = stdz(zs[tr], zs[va], zs[te])
        f, info = fit_linear(Xtr, ys[tr], 3); res["sm3_linear"] = score(ys[te], f(Xte), 3, True) | info
        f, info = fit_mlp(Xtr, ys[tr], Xva, ys[va], 2048, 10, 300, 10 ** 9, 42); res["sm3_mlp"] = score(ys[te], f(Xte), 3, True) | info
        X5tr, X5te = stdz(z[c5][t5], z[c5][e5]); f, info = fit_linear(X5tr, y5[t5], 5); res["c5_linear"] = score(y5[e5], f(X5te), 5, False) | info
        for bn, (ia, yy, btr, bva, bte) in bt.items():
            zb = z[ia]; Xa, Xc = stdz(zb[btr], zb[bte]); f, info = fit_linear(Xa, yy[btr], 2); res[f"transfer_{bn}"] = score(yy[bte], f(Xc), 2, True) | info
        oj.write_text(json.dumps(res, indent=1, default=float))
        print(f"[refit] {m} lin={res['sm3_linear']['accuracy']:.4f}/{res['sm3_linear']['macro_auc']:.4f} (it {res['sm3_linear']['lbfgs_iter']}) "
              f"mlp={res['sm3_mlp']['accuracy']:.4f} ({res['sm3_mlp']['epochs']} ep) HP={res['transfer_hp']['macro_auc']:.4f} "
              f"HV={res['transfer_hv']['macro_auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if a.curves:
        cur, ypool = [], ys[tr]; Xte_c = None
        for nl in [100, 1_000, 10_000, 100_000]:
            for pt in ["linear", "mlp"]:
                acc, auc, inf = [], [], []
                for s in range(5):
                    si = tr[next(StratifiedShuffleSplit(n_splits=1, train_size=nl, random_state=1000 + s).split(np.zeros(len(ypool)), ypool))[0]]
                    if pt == "linear":
                        Xa, Xc = stdz(zs[si], zs[te]); f, info = fit_linear(Xa, ys[si], 3)
                    else:
                        i1, i2 = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2000 + s).split(np.zeros(len(si)), ys[si]))
                        Xa, Xb, Xc = stdz(zs[si[i1]], zs[si[i2]], zs[te])
                        f, info = fit_mlp(Xa, ys[si[i1]], Xb, ys[si[i2]], min(256, len(i1)), 30, 2000, 200_000, 42 + s)
                    r = score(ys[te], f(Xc), 3, False); acc.append(r["accuracy"]); auc.append(r["macro_auc"]); inf.append(info)
                cur.append({"probe_type": pt, "n_labeled": nl, "acc": acc, "auc": auc, "fit": inf})
                print(f"[curve] {m} {pt} N={nl} acc={np.mean(acc):.4f} ({time.time()-t0:.0f}s)", flush=True)
        res["label_curves"] = cur; oj.write_text(json.dumps(res, indent=1, default=float))
    print(f"[refit] {m} done ({time.time()-t0:.0f}s)", flush=True)
