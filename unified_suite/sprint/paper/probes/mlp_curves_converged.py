"""Frozen two-layer MLP label-budget curves trained to convergence (fixes the step-limited protocol of train_probe_v2).
Same probe network (evaluate_probes.NonlinearMLPProbe, hidden 64, dropout 0.1), same labelled subsets
(StratifiedShuffleSplit train_size=N, rs 1000+s, s=0..4) and the same inner 80/20 train/val split of the labelled events
as LP-FT and training from scratch (rs 2000+s), so every method sees only the N labelled events.
Standardisation and inverse-frequency class weights from the 80% part; Adam lr 1e-3, weight decay 1e-4, batch min(256, n);
up to 2000 epochs and 60k steps, early stopping on the validation loss with patience 30 epochs; best epoch kept.
Test: the 300,001 SM test events. CPU. Usage: mlp_curves_converged.py <model> [...]  -> sec5/mlp_converged/<model>.csv"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, label_binarize
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evaluate_probes import make_stratified_split, NonlinearMLPProbe  # noqa: E402

torch.set_num_threads(4)
ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
V3 = ROOT / "results/v4_vq6_inputs/embeddings_v3"; V5 = ROOT / "results/v5_sprint/embeddings"
OUT = ROOT / "results/v5_sprint/consolidate_1219/sec5/mlp_converged"; OUT.mkdir(exist_ok=True)
lab = np.load(ROOT / "results/v5_sprint/cache/eval_labels.npy"); n = len(lab)
sm = np.where(lab < 3)[0]; y = lab[sm]; tr, va, te = make_stratified_split(y, 0.70, 0.10, seed=42)
for m in sys.argv[1:]:
    oc = OUT / f"{m}.csv"
    rows = pd.read_csv(oc).to_dict("records") if oc.exists() else []
    done = {(int(r["n_labeled"]), int(r["seed"])) for r in rows}
    p = (V5 if (V5 / f"{m}.npz").exists() else V3) / f"{m}.npz"
    z = np.load(p)["z"][:n][sm].astype(np.float32)
    for nl in [100, 1_000, 10_000, 100_000]:
        for s in range(5):
            if (nl, s) in done:
                continue
            t0 = time.time()
            sub, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=nl, random_state=1000 + s).split(np.zeros(len(tr)), y[tr]))
            si = tr[sub]
            itr, iva = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2000 + s).split(np.zeros(len(si)), y[si]))
            a, b = si[itr], si[iva]
            sc = StandardScaler().fit(z[a])
            xa, xb, xt = (torch.from_numpy(sc.transform(z[i]).astype(np.float32)) for i in (a, b, te))
            ya, yb = torch.from_numpy(y[a].astype(np.int64)), torch.from_numpy(y[b].astype(np.int64))
            torch.manual_seed(42 + s)
            net = NonlinearMLPProbe(z.shape[1], 3)
            cnt = np.bincount(y[a], minlength=3).astype(np.float32)
            crit = nn.CrossEntropyLoss(weight=torch.from_numpy(cnt.sum() / (3 * np.maximum(cnt, 1))))
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
            bs = min(256, len(ya)); nb = (len(ya) + bs - 1) // bs
            best, best_st, bad, steps, ep = float("inf"), None, 0, 0, 0
            while ep < 2000 and steps < 60_000 and bad < 30:
                net.train(); perm = torch.randperm(len(ya))
                for k in range(nb):
                    ib = perm[k * bs:(k + 1) * bs]; opt.zero_grad(); crit(net(xa[ib]), ya[ib]).backward(); opt.step(); steps += 1
                net.eval()
                with torch.no_grad():
                    vl = float(crit(net(xb), yb))
                if vl < best - 1e-5:
                    best, bad = vl, 0; best_st = {k_: v.clone() for k_, v in net.state_dict().items()}
                else:
                    bad += 1
                ep += 1
            net.load_state_dict(best_st); net.eval()
            with torch.no_grad():
                pr = torch.softmax(net(xt), -1).numpy()
            rows.append({"model": m, "n_labeled": nl, "seed": s, "accuracy": float(accuracy_score(y[te], pr.argmax(1))),
                         "macro_auc": float(roc_auc_score(label_binarize(y[te], classes=[0, 1, 2]), pr, average="macro", multi_class="ovr")),
                         "epochs": ep, "steps": steps, "stopped": "patience" if bad >= 30 else "cap"})
            pd.DataFrame(rows).to_csv(oc, index=False)
            print(m, nl, s, round(rows[-1]["accuracy"], 4), ep, steps, rows[-1]["stopped"], f"{time.time() - t0:.0f}s", flush=True)
