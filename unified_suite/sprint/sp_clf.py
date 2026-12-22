"""Difficulty scan: a supervised two-way classifier (same set transformer, mean/max/count read-out) of one signal sample
against the Standard Model mix. Trained on 70% of the signal sample and SM training events; the AUC is measured on the other
30% and on SM evaluation events. The AUC is used only to choose which samples are a fair test (neither trivial nor hopeless)."""
from __future__ import annotations
import argparse, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sp_common import CACHE, OUT, SM_LABELS, label_names
from sp_train import Enc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", default="0/1"); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--only", default=""); a = ap.parse_args()
    dev = torch.device("cuda"); k, n = map(int, a.shard.split("/")); out = OUT / "difficulty"; out.mkdir(parents=True, exist_ok=True)
    sc = np.load(CACHE / "scaler.npz"); mean = torch.from_numpy(sc["mean"]).to(dev); std = torch.from_numpy(sc["std"]).to(dev)
    rng = np.random.default_rng(7)
    xtr = np.load(CACHE / "train_x.npy", mmap_mode="r"); ltr = np.load(CACHE / "train_len.npy"); itr = np.sort(rng.choice(len(ltr), 300_000, replace=False))
    sm_tr = (torch.from_numpy(xtr[itr]).to(dev), torch.from_numpy(ltr[itr].astype(np.int64)).to(dev))
    xe = np.load(CACHE / "eval_x.npy", mmap_mode="r"); le = np.load(CACHE / "eval_len.npy"); labe = np.load(CACHE / "eval_labels.npy")
    ism = np.sort(rng.choice(np.flatnonzero(np.isin(labe, SM_LABELS)), 100_000, replace=False))
    sm_te = (torch.from_numpy(xe[ism]).to(dev), torch.from_numpy(le[ism].astype(np.int64)).to(dev))
    xx = np.load(CACHE / "extras_x.npy", mmap_mode="r"); lx = np.load(CACHE / "extras_len.npy"); labx = np.load(CACHE / "extras_labels.npy")
    names = label_names(); todo = [l for l in sorted(names) if l not in SM_LABELS]
    if a.only: todo = [l for l in todo if names[l] in a.only.split(",")]
    todo = todo[k::n]

    def prep(x, l, idx):
        mt = max(int(l[idx].max()), 1); xb = x[idx, :mt]; m = torch.arange(mt, device=dev)[None] < l[idx][:, None]
        return ((xb - mean) / std) * m[..., None], m

    for lab in todo:
        nm = names[lab]; jp = out / f"{nm}.json"
        if jp.exists(): continue
        if lab < 100: idx = np.flatnonzero(labe == lab); xs_np, ls_np = xe[idx], le[idx]
        else: idx = np.flatnonzero(labx == lab); xs_np, ls_np = xx[idx[0]:idx[-1] + 1], lx[idx[0]:idx[-1] + 1]
        p = np.random.default_rng(lab).permutation(len(ls_np)); ntr = int(0.7 * len(p))
        xs = torch.from_numpy(np.ascontiguousarray(xs_np)).to(dev); ls = torch.from_numpy(ls_np.astype(np.int64)).to(dev)
        tr_i = torch.from_numpy(p[:ntr]).to(dev); te_i = torch.from_numpy(np.sort(p[ntr:])).to(dev)
        torch.manual_seed(lab); enc = Enc(1, "mmc").to(dev); opt = torch.optim.AdamW(enc.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=a.steps, pct_start=0.1)
        enc.train(); hist = []
        for s in range(a.steps):
            ib = torch.randint(len(sm_tr[1]), (256,), device=dev); isg = tr_i[torch.randint(len(tr_i), (256,), device=dev)]
            loss = 0.0
            for (x, l, i, y) in ((sm_tr[0], sm_tr[1], ib, 0.0), (xs, ls, isg, 1.0)):
                xb, m = prep(x, l, i)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16): o = enc(xb, m)
                loss = loss + F.binary_cross_entropy_with_logits(o.float().squeeze(-1), torch.full((len(i),), y, device=dev))
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sched.step()
            if s % 100 == 0: hist.append(float(loss) / 2)
        enc.eval(); sc_ = []
        with torch.no_grad():
            for (x, l, i) in ((sm_te[0], sm_te[1], torch.arange(len(sm_te[1]), device=dev)), (xs, ls, te_i), (xs, ls, tr_i[: len(te_i)])):
                o = []
                for b in range(0, len(i), 4096):
                    xb, m = prep(x, l, i[b:b + 4096])
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16): o.append(enc(xb, m).float().squeeze(-1).cpu().numpy())
                sc_.append(np.concatenate(o))
        y = np.r_[np.zeros(len(sc_[0])), np.ones(len(sc_[1]))]
        auc = float(roc_auc_score(y, np.r_[sc_[0], sc_[1]])); auc_tr = float(roc_auc_score(np.r_[np.zeros(len(sc_[0])), np.ones(len(sc_[2]))], np.r_[sc_[0], sc_[2]]))
        thr = np.quantile(sc_[0], 0.99); eff = float((sc_[1] > thr).mean())
        json.dump({"sample": nm, "auc_test": auc, "auc_train_signal": auc_tr, "sig_eff_at_1pct_fpr": eff, "n_sig_train": ntr, "n_sig_test": len(te_i), "train_loss": hist}, open(jp, "w"))
        print(f"[clf] {nm:28s} AUC={auc:.4f} (train-signal {auc_tr:.4f}) eff@1%={eff:.3f}", flush=True)
        del xs, ls, enc; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
