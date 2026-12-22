"""Low-label SM-3 fine-tuning of a v5 sprint encoder, with the settings of the paper's LP-FT and scratch curves
(Foundation-Models-sprint/unified_suite/v3_eval_suite.py run_lpft_curves_v3 / run_scratch_curves_v3), so rows are
comparable with ssl_*_lpft_d64 and supervised_scratch_d64 in tab:seed_lpft and fig_label_efficiency:
  - same SM split (make_stratified_split 70/10/20, seed 42), same labelled subsets (StratifiedShuffleSplit train_size=N,
    rs 1000+s) and inner 80/20 train/val split (rs 2000+s), N in {100, 1e3, 1e4, 1e5} x 5 draws, test = the 300,001 SM test events
  - lpft:    25 full-batch head-only steps (AdamW 2e-3), then unfrozen fine-tuning: bs 32/64/256/512, epochs 30/30/20/12,
             encoder lr 5e-5 (N<=1e3) else 2e-4, head lr 5x, cosine, best epoch by val loss (including the warm-up head)
  - scratch: the same encoder architecture from random init, epochs 80/60/35/20, bs 32/64/256/512, lr 5e-4 (N<=1e3) else 1e-3,
             cosine, best epoch by val loss
Input: the same per-track features the encoder was pretrained on (sp_train.make_targets + the stored target standardisation),
128 pT-leading tracks (cache/eval_x.npy).
Usage: lpft_v5.py <checkpoint tag> <lpft|scratch>. Appends to sec5/lpft/<tag>_<mode>.csv; skips (N, seed) already there.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize

SP = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, SP); sys.path.insert(0, str(Path(SP).parent))
import sp_train  # noqa: E402
from evaluate_probes import make_stratified_split  # noqa: E402

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint")
OUT = ROOT / "consolidate_1219/sec5/lpft"; OUT.mkdir(parents=True, exist_ok=True)


def set_seed(s):
    torch.manual_seed(s); np.random.seed(s); torch.cuda.manual_seed_all(s)


def main():
    tag, mode = sys.argv[1], sys.argv[2]; assert mode in ("lpft", "scratch")
    dev = torch.device("cuda"); ck = ROOT / "checkpoints" / tag
    cfg = json.loads((ck / "config.json").read_text())
    assert cfg.get("dzin"), "only --dzin encoders are handled"
    sp_train.IPS = cfg.get("ips", 0.0); sp_train.IPS2 = cfg.get("ips2", 0.0); sp_train.NF = 8 if sp_train.IPS2 > 0 else 6
    sp_train.ETAC = cfg.get("etac", False); assert not cfg.get("qg") and not cfg.get("ple"), "qg/ple not handled"
    st = torch.load(ck / "resume.pt", map_location="cpu")["model"]
    t_mu, t_sd = st["t_mu"].to(dev), st["t_sd"].to(dev)
    enc_sd = torch.load(ck / "encoder.pt", map_location="cpu")
    D = int(cfg["dim"])

    def new_encoder(pretrained):
        e = sp_train.Enc(D, cfg["readout"], in_dim=sp_train.NF).to(dev)
        if pretrained:
            e.load_state_dict(enc_sd)
        else:  # random init, but the fixed input constants (pT recovery for the ptw readout) from the pretrained run
            e.pt_mu.copy_(enc_sd["pt_mu"]); e.pt_sd.copy_(enc_sd["pt_sd"])
        return e

    def prep(xb, m):
        return torch.nan_to_num((sp_train.make_targets(xb, m) - t_mu) / t_sd) * m[..., None]

    out_csv = OUT / f"{tag}_{mode}.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(int(r["n_labeled"]), int(r["seed"])) for r in rows}

    lab = np.load(ROOT / "cache/eval_labels.npy"); ln_all = np.load(ROOT / "cache/eval_len.npy").astype(np.int64)
    X = np.load(ROOT / "cache/eval_x.npy", mmap_mode="r")
    sm_idx = np.where(np.isin(lab, [0, 1, 2]))[0]; sm_y = lab[sm_idx]
    sm_tr, _, sm_te = make_stratified_split(sm_y, 0.70, 0.10, seed=42)
    ypool = sm_y[sm_tr]; y_te = sm_y[sm_te]
    te_rows = sm_idx[sm_te]
    import os
    SMOKE = os.environ.get("SMOKE")
    if SMOKE:  # login-node check: 5k test events, N=100 and 1000, seed 0 only, separate output
        te_rows, y_te = te_rows[:5000], y_te[:5000]; out_csv = OUT / f"smoke_{tag}_{mode}.csv"; rows, done = [], set()
    x_te = torch.from_numpy(np.asarray(X[te_rows])); l_te = torch.from_numpy(ln_all[te_rows])

    def to_dev(rows_):
        return torch.from_numpy(np.asarray(X[np.sort(rows_)])).to(dev), torch.from_numpy(ln_all[np.sort(rows_)]).to(dev), np.sort(rows_)

    def fwd(enc, xb, lb):
        mt = max(int(lb.max()), 1); m = torch.arange(mt, device=dev)[None] < lb[:, None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return enc(prep(xb[:, :mt], m), m).float()

    def chunked(enc, xg, lg, bs=2048, cpu=False):
        outs = []
        for s in range(0, len(lg), bs):
            xb = xg[s:s + bs]; lb = lg[s:s + bs]
            if cpu:
                xb, lb = xb.to(dev), lb.to(dev)
            outs.append(fwd(enc, xb, lb))
        return torch.cat(outs)

    for nl in [100, 1_000, 10_000, 100_000]:
        for s in range(5):
            if SMOKE and (nl > 1000 or s > 0):
                continue
            if (nl, s) in done:
                continue
            t0 = time.time()
            sub_rel, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=nl, random_state=1000 + s).split(np.zeros(len(ypool)), ypool))
            sub = sm_tr[sub_rel]
            itr, iva = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2000 + s).split(np.zeros(len(sub)), sm_y[sub]))
            tr_b, va_b = sub[itr], sub[iva]
            # event rows, sorted for the memory-mapped read; labels follow the same order
            xtr, ltr, rtr = to_dev(sm_idx[tr_b]); ytr = torch.from_numpy(lab[rtr].astype(np.int64)).to(dev)
            xva, lva, rva = to_dev(sm_idx[va_b]); yva = torch.from_numpy(lab[rva].astype(np.int64)).to(dev)
            head = nn.Linear(D, 3).to(dev)
            if mode == "lpft":
                set_seed(7000 + nl + s); enc = new_encoder(True); head = nn.Linear(D, 3).to(dev)
                enc.eval()
                with torch.no_grad():
                    ztr, zva = chunked(enc, xtr, ltr), chunked(enc, xva, lva)
                oh = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
                for _ in range(25):
                    oh.zero_grad(set_to_none=True); F.cross_entropy(head(ztr), ytr).backward(); oh.step()
                bs = 32 if nl <= 100 else (64 if nl <= 1000 else (256 if nl <= 10000 else 512))
                ep_n = 30 if nl <= 1000 else (20 if nl <= 10000 else 12)
                lr = 5e-5 if nl <= 1000 else 2e-4
                opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": lr, "weight_decay": 1e-5},
                                         {"params": head.parameters(), "lr": lr * 5.0, "weight_decay": 1e-4}])
                with torch.no_grad():
                    best = float(F.cross_entropy(head(zva), yva))
            else:
                set_seed(5000 + nl + s); enc = new_encoder(False); head = nn.Linear(D, 3).to(dev)
                bs = {100: 32, 1_000: 64, 10_000: 256, 100_000: 512}[nl]; ep_n = {100: 80, 1_000: 60, 10_000: 35, 100_000: 20}[nl]
                opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=5e-4 if nl <= 1000 else 1e-3, weight_decay=1e-4)
                best = float("inf")
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n)
            best_e = {k: v.detach().clone() for k, v in enc.state_dict().items()}; best_h = {k: v.detach().clone() for k, v in head.state_dict().items()}
            params = list(enc.parameters()) + list(head.parameters()); nb = max(1, (len(ytr) + bs - 1) // bs)
            for _ in range(ep_n):
                enc.train(); head.train(); perm = torch.randperm(len(ytr), device=dev)
                for b in range(nb):
                    ib = perm[b * bs:(b + 1) * bs]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(head(fwd(enc, xtr[ib], ltr[ib])), ytr[ib])
                    loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                sched.step(); enc.eval(); head.eval()
                with torch.no_grad():
                    vl = float(F.cross_entropy(head(chunked(enc, xva, lva)), yva))
                if vl < best:
                    best = vl; best_e = {k: v.detach().clone() for k, v in enc.state_dict().items()}; best_h = {k: v.detach().clone() for k, v in head.state_dict().items()}
            enc.load_state_dict(best_e); head.load_state_dict(best_h); enc.eval(); head.eval()
            with torch.no_grad():
                pr = torch.softmax(head(chunked(enc, x_te, l_te, cpu=True)), -1).cpu().numpy()
            acc = float(accuracy_score(y_te, pr.argmax(-1)))
            auc = float(roc_auc_score(label_binarize(y_te, classes=[0, 1, 2]), pr, average="macro", multi_class="ovr"))
            rows.append({"model": f"{tag}_{mode}", "n_labeled": nl, "seed": s, "accuracy": acc, "macro_auc": auc, "best_val": best})
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"[{tag} {mode}] N={nl} seed={s} acc={acc:.4f} auc={auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            del xtr, xva; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
