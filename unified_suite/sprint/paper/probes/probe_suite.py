"""Frozen-embedding downstream probes with the exact protocol of the paper's tab:probes / fig_probe_scaling
(Foundation-Models-sprint/unified_suite/v3_eval_suite.py run_paired_probes_v3):
  - SM-3 linear + MLP probes (train_probe_v2), stratified 70/10/20 split of the SM events, seed 42
  - 5-class linear probe, same split recipe
  - binary SM-vs-HP and SM-vs-HV linear transfer probes: 90k SM events (rng 42) + all signal events, splits seed 42+label
  - frozen label-efficiency curves: N in {100,1e3,1e4,1e5} x 5 draws (StratifiedShuffleSplit rs 1000+s), linear + MLP
  - erank_SM: Roy-Vetterli effective rank on 100k random SM rows (rng 42), as phase2_prepare_and_extract.compute_effective_rank
Rows 0..1,693,961 of every v5 embedding are the paper evaluation events in the same order as the v3 embeddings
(checked against cache/eval_labels.npy and, for v3 files, eval_uid of supcon_d64).
Usage: probe_suite.py <emb name> [<emb name> ...]   (v5 name, or v3:<name> for results/v4_vq6_inputs/embeddings_v3)
Writes sec5/probes/<name>.json; skips names whose json exists. Needs one GPU.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from phase2_probes_and_scratch import train_probe_v2  # noqa: E402
from evaluate_probes import make_stratified_split  # noqa: E402

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
V5 = ROOT / "results/v5_sprint/embeddings"; V3 = ROOT / "results/v4_vq6_inputs/embeddings_v3"
CACHE = ROOT / "results/v5_sprint/cache"
OUT = ROOT / "results/v5_sprint/consolidate_1219/sec5/probes"; OUT.mkdir(parents=True, exist_ok=True)
SM = [0, 1, 2]


def erank(z, max_rows=100_000):
    if len(z) > max_rows:
        z = z[np.random.default_rng(42).choice(len(z), size=max_rows, replace=False)]
    zc = z.astype(np.float64) - z.mean(0, dtype=np.float64)
    p = np.linalg.svd(zc, full_matrices=False, compute_uv=False) ** 2; p = p / p.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    import os  # PROBE_DEVICE=cpu: run on the login node CPU while the GPU queue is full (same code path, device only)
    dev = torch.device(os.environ.get("PROBE_DEVICE", "cuda"))
    if dev.type == "cpu":
        torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "8")))
    lab = np.load(CACHE / "eval_labels.npy"); n = len(lab)
    sm_idx = np.where(np.isin(lab, SM))[0]; sm_y = lab[sm_idx]
    sm_tr, sm_va, sm_te = make_stratified_split(sm_y, 0.70, 0.10, seed=42)
    c5_idx = np.where(np.isin(lab, [0, 1, 2, 3, 4]))[0]; c5_y = lab[c5_idx]
    c5_tr, c5_va, c5_te = make_stratified_split(c5_y, 0.70, 0.10, seed=42)
    sm_sub = np.random.default_rng(42).choice(sm_idx, size=90_000, replace=False)
    btasks = {}
    for bl, bn in [(3, "hp"), (4, "hv")]:
        bi = np.where(lab == bl)[0]; ia = np.concatenate([sm_sub, bi])
        yb = np.concatenate([np.zeros(len(sm_sub), np.int64), np.ones(len(bi), np.int64)])
        btasks[bn] = (ia, yb, *make_stratified_split(yb, 0.70, 0.10, seed=42 + bl))
    for name in sys.argv[1:]:
        tag = name.replace("v3:", "v3_"); oj = OUT / f"{tag}.json"
        if oj.exists():
            print("exists", oj, flush=True); continue
        p = (V3 / f"{name[3:]}.npz") if name.startswith("v3:") else (V5 / f"{name}.npz")
        if not p.exists():
            print("missing", p, flush=True); continue
        t0 = time.time(); e = np.load(p)
        assert (e["labels"][:n] == lab).all(), name
        z = e["z"][:n].astype(np.float32); D = z.shape[1]
        zs = z[sm_idx]
        res = {"model": name, "latent_dim": int(D), "erank_sm": erank(zs), "device": dev.type}
        res["sm3_linear"] = train_probe_v2(zs[sm_tr], sm_y[sm_tr], zs[sm_va], sm_y[sm_va], zs[sm_te], sm_y[sm_te], 3, dev, "linear")
        res["sm3_mlp"] = train_probe_v2(zs[sm_tr], sm_y[sm_tr], zs[sm_va], sm_y[sm_va], zs[sm_te], sm_y[sm_te], 3, dev, "mlp")
        zc = z[c5_idx]
        res["c5_linear"] = train_probe_v2(zc[c5_tr], c5_y[c5_tr], zc[c5_va], c5_y[c5_va], zc[c5_te], c5_y[c5_te], 5, dev, "linear")
        for bn, (ia, yb, btr, bva, bte) in btasks.items():
            zb = z[ia]
            res[f"transfer_{bn}"] = train_probe_v2(zb[btr], yb[btr], zb[bva], yb[bva], zb[bte], yb[bte], 2, dev, "linear", batch_size=1024)
        print(f"[probe] {name} D={D} erank={res['erank_sm']:.2f} lin={res['sm3_linear']['accuracy']:.4f}/{res['sm3_linear']['macro_auc']:.4f} "
              f"mlp={res['sm3_mlp']['accuracy']:.4f} HP={res['transfer_hp']['macro_auc']:.4f} HV={res['transfer_hv']['macro_auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        curves = []
        ypool = sm_y[sm_tr]
        for nl in [100, 1_000, 10_000, 100_000]:
            for pt in ["linear", "mlp"]:
                accs, aucs = [], []
                for s in range(5):
                    sub_rel, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=nl, random_state=1000 + s).split(np.zeros(len(ypool)), ypool))
                    si = sm_tr[sub_rel]
                    r = train_probe_v2(zs[si], sm_y[si], zs[sm_va], sm_y[sm_va], zs[sm_te], sm_y[sm_te], 3, dev, pt,
                                       epochs=60 if nl <= 1000 else 40, seed=42 + s, compute_boot=False)
                    accs.append(r["accuracy"]); aucs.append(r["macro_auc"])
                curves.append({"probe_type": pt, "n_labeled": nl, "acc": accs, "auc": aucs})
        res["label_curves"] = curves
        tmp = oj.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1, default=float)); tmp.replace(oj)
        print(f"[probe] {name} done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
