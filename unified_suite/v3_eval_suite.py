#!/usr/bin/env python3
"""
v3_eval_suite.py: Unified Wave 3 evaluation suite on evaluation_pu0.parquet (N = 1,693,962:
1,499,999 disjoint SM + 93,963 Higgs Portal v2 + 100,000 Hidden Valley):
  1. probes:
       - Paired SM-3 Linear & MLP probes, 5-Class Linear probes, Binary SM-vs-HP_v2 and SM-vs-HV
         linear transfer probes, and direct E2E head evaluation on both sm_te and all 1,499,999 eval SM events.
       - Builds the clean 3-Level Direct vs. Tokenized vs. Embedding Classification Table (three_level_table_v3.csv).
       - Runs low-label frozen probe curves across N_labeled in {100, 1000, 10000, 100000} x 5 seeds.
  2. scratch_only / tokens_scratch_only / lpft:
       - Trains supervised_scratch_d64 (continuous capped vq6) and supervised_tokens_scratch_d64 (discrete VQ tokens)
         strictly from random init on N_labeled in {100, 1k, 10k, 100k} x 5 seeds, plus two-stage LP-FT
         on pretrained ssl_kinematic_d64 and ssl_tokens_d64 on the exact same splits.
  3. nplm_sweep:
       - Exact float64 Newton-Raphson Kernel NPLM (N_R = 500,000, fixed N_D = 100,000 shape-only:
         (100,000 - N_S) SM + N_S BSM, M = ceil(sqrt(N_R)) = 708 (override --m-centers), q = 0.90, 250 paired null toys + 100 paired signal toys
         at f in {0.25%, 0.50%, 1.0%, 2.5%, 5.0%}) across ALL v3 models in results/embeddings_v3/.
  4. nplm_highstats:
       - Conditional 10,000-null calibration (5,000 cal + 5,000 independent val + 200 signal toys)
         across core representative models, verifying empirical Type-I coverage at alpha=1e-2 and 1e-3.
  5. nplm_checks:
       - Fixed-N_D vs. Poisson-fluctuated N_D check (confirming <1% difference), ZCA whitening check,
         and SupCon SM PCA subspace decomposition on the v3 split.
  6. nd_scaling:
       - Single-pool luminosity / sample-size scaling across N_D in {25k, 50k, 100k, 250k, 480k}
         at fixed N_R = 1,000,000 (leaving 499,999 disjoint held-out SM events!) with 2,000 null toys
         (1,000 cal + 1,000 val) + 200 signal toys at f in {0.07%, 0.15%, 0.25%, 0.50%}.
  7. summarize_all:
       - Consolidates probe tables, 3-seed pretraining variability, NPLM tables, and hardware carbon logs.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, label_binarize

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "Tokenization-scripts" / "scripts"))

from evaluate_probes import make_stratified_split
from nplm_runner import choose_centers_and_sigma, compute_z_scores, evaluate_null_calibration, rbf_features_gpu
from phase2_nplm_calibrated import ZCAShrinkageWhitener, clopper_pearson_ci, order_stat_threshold
from phase2_probes_and_scratch import bootstrap_se, train_probe_v2
from pretrain_ssl_contrastive_tokens import TokenSetTransformerEncoder
from v3_common import (
    CACHE_V3_DIR,
    CARBON_V3_DIR,
    CKPT_V3_DIR,
    EMBED_V3_DIR,
    EVAL_PARQUET,
    HardwareCarbonTracker,
    INPUT_FEATURE_SET,
    N_TRACK_FEATS,
    NPLM_V3_DIR,
    PROBE_V3_DIR,
    RESULTS_BASE,
    SIGNAL_NAMES_V3,
    SM_LABELS,
    SetTransformerEncoder,
    add_results_root_arg,
    require_explicit_results_root,
    fit_track_scaler,
    gpfs_lock,
    load_events_v3,
    load_set_encoder_checked,
    raw6_to_input_np,
    set_seed,
    task_tag,
)

FS = INPUT_FEATURE_SET
N_SUM = 4 * N_TRACK_FEATS
RAW_SUMMARY_NAME = f"raw_summary_d{N_SUM}"  # raw_summary_d24 for vq6cap

# ---- NPLM Nystrom centres: M = ceil(sqrt(N_R)) unless overridden (--m-centers) ----
M_CENTERS_OVERRIDE: int | None = None


def default_m_centers(n_r: int) -> int:
    """ceil(sqrt(N_R)) with integer arithmetic: 708 for N_R = 500,000 and 1000 for N_R = 1,000,000."""
    r = math.isqrt(int(n_r))
    return r if r * r == int(n_r) else r + 1


def resolve_m_centers(n_r: int) -> int:
    return int(M_CENTERS_OVERRIDE) if M_CENTERS_OVERRIDE is not None else default_m_centers(n_r)


def m_centers_meta(n_r: int, m: int) -> dict:
    return {
        "m_centers": int(m),
        "m_centers_rule": "override" if M_CENTERS_OVERRIDE is not None else "ceil(sqrt(N_R))",
        "n_r": int(n_r),
    }


def _csv_done(path: Path, m: int) -> bool:
    """True if a skip-if-exists CSV is present and was computed with the same m_centers; raises on a mismatch."""
    if not path.exists():
        return False
    df = pd.read_csv(path)
    if "m_centers" not in df.columns or (len(df) and not (df["m_centers"] == int(m)).all()):
        raise RuntimeError(f"{path} exists without m_centers == {m}. Use a new results root or remove the file.")
    return True


def _check_cached_m(path: Path, cached: dict, m: int) -> None:
    """Refuse to silently reuse an NPLM result computed with a different number of centres."""
    mc = cached.get("m_centers")
    if mc is None or int(mc) != int(m):
        raise RuntimeError(f"{path} was computed with m_centers={mc}, current run wants {m}. Use a new results root or remove the file.")


def train_newton_gpu(
    phi_ref_f32: torch.Tensor,
    phi_data_f32: torch.Tensor,
    k_mm_f64: torch.Tensor,
    n_d_expected: int,
    n_r: int,
    lam: float = 1e-6,
    max_iter: int = 12,
    grad_tol: float = 1e-7,
    chunk: int = 250_000,
) -> float:
    """Exact float64 damped Newton-Raphson solver for Kernel NPLM (chunked float32 phi storage)."""
    dev = phi_ref_f32.device
    M = phi_ref_f32.shape[1]
    w = torch.zeros(M, dtype=torch.float64, device=dev)
    a1 = float(n_r) / float(n_d_expected)
    denom = float(n_r + n_d_expected)
    reg_mat = 2.0 * lam * k_mm_f64 + 1e-10 * torch.eye(M, dtype=torch.float64, device=dev)

    def eval_loss(w_vec: torch.Tensor) -> float:
        w32 = w_vec.to(torch.float32)
        sr = 0.0
        for st in range(0, len(phi_ref_f32), chunk):
            fr = (phi_ref_f32[st : st + chunk] @ w32).to(torch.float64).clamp(-30.0, 30.0)
            sr += float(F.softplus(fr).sum().item())
        sd = 0.0
        for st in range(0, len(phi_data_f32), chunk):
            fd = (phi_data_f32[st : st + chunk] @ w32).to(torch.float64).clamp(-30.0, 30.0)
            sd += float(F.softplus(-fd).sum().item())
        reg = float((lam * (w_vec @ (k_mm_f64 @ w_vec))).item())
        return (sr + a1 * sd) / denom + reg

    with torch.no_grad():
        cur_loss = eval_loss(w)
        for _ in range(max_iter):
            g = 2.0 * lam * (k_mm_f64 @ w)
            H = reg_mat.clone()

            for st in range(0, len(phi_ref_f32), chunk):
                blk = phi_ref_f32[st : st + chunk].to(torch.float64)
                fr = (blk @ w).clamp(-30.0, 30.0)
                pr = torch.sigmoid(fr)
                wr = (pr * (1.0 - pr)).clamp(min=1e-12)
                g += (blk.T @ pr) / denom
                H += (blk.T @ (blk * wr.unsqueeze(1))) / denom

            for st in range(0, len(phi_data_f32), chunk):
                blk = phi_data_f32[st : st + chunk].to(torch.float64)
                fd = (blk @ w).clamp(-30.0, 30.0)
                pd_v = torch.sigmoid(-fd)
                wd = (pd_v * (1.0 - pd_v)).clamp(min=1e-12)
                g -= (a1 / denom) * (blk.T @ pd_v)
                H += (a1 / denom) * (blk.T @ (blk * wd.unsqueeze(1)))

            if float(g.abs().max().item()) <= grad_tol:
                break

            try:
                dw = torch.linalg.solve(H, -g)
            except RuntimeError:
                dw = torch.linalg.lstsq(H, -g).solution

            step = 1.0
            for _ in range(6):
                w_cand = w + step * dw
                cand_loss = eval_loss(w_cand)
                if cand_loss <= cur_loss + 1e-12:
                    w = w_cand
                    cur_loss = cand_loss
                    break
                step *= 0.5
            else:
                w = w + step * dw
                cur_loss = eval_loss(w)

        sum_exp_r = 0.0
        for st in range(0, len(phi_ref_f32), chunk):
            fr = (phi_ref_f32[st : st + chunk].to(torch.float64) @ w).clamp(-30.0, 30.0)
            sum_exp_r += float((1.0 - torch.exp(fr)).sum().item())
        sum_fd = 0.0
        for st in range(0, len(phi_data_f32), chunk):
            fd = (phi_data_f32[st : st + chunk].to(torch.float64) @ w).clamp(-30.0, 30.0)
            sum_fd += float(fd.sum().item())
        ratio = float(n_d_expected) / float(n_r)
        return 2.0 * (ratio * sum_exp_r + sum_fd)


def run_paired_probes_v3(device: torch.device, logical_gpu: int = 0, models_filter: list[str] | None = None):
    PROBE_V3_DIR.mkdir(parents=True, exist_ok=True)
    npz_files = sorted(glob.glob(str(EMBED_V3_DIR / "*.npz")))
    if models_filter:
        npz_files = [p for p in npz_files if Path(p).stem in models_filter]
    assert len(npz_files) > 0, f"No .npz files in {EMBED_V3_DIR}"

    ref = np.load(npz_files[0])
    ref_uid = ref["eval_uid"]
    ref_labels = ref["labels"]

    sm_indices = np.where(np.isin(ref_labels, SM_LABELS))[0]
    sm_labels = ref_labels[sm_indices]
    sm_tr, sm_va, sm_te = make_stratified_split(sm_labels, 0.70, 0.10, seed=42)

    c5_indices = np.where(np.isin(ref_labels, [0, 1, 2, 3, 4]))[0]
    c5_labels = ref_labels[c5_indices]
    c5_tr, c5_va, c5_te = make_stratified_split(c5_labels, 0.70, 0.10, seed=42)

    rng_bin = np.random.default_rng(42)
    sm_sub = rng_bin.choice(sm_indices, size=90_000, replace=False)
    binary_tasks = {}
    for bsm_lbl, bsm_name in [(3, "sm_vs_higgs_portal_v2"), (4, "sm_vs_hidden_valley")]:
        bsm_idx = np.where(ref_labels == bsm_lbl)[0]
        idx_all = np.concatenate([sm_sub, bsm_idx])
        y_bin = np.concatenate([np.zeros(len(sm_sub), dtype=np.int64), np.ones(len(bsm_idx), dtype=np.int64)])
        b_tr, b_va, b_te = make_stratified_split(y_bin, 0.70, 0.10, seed=42 + bsm_lbl)
        binary_tasks[bsm_name] = (idx_all, y_bin, b_tr, b_va, b_te)

    curve_models = {
        "supcon_d64", "supervised_e2e_d64", "supervised_tokens_e2e_d64",
        "ssl_kinematic_d64", "ssl_kinematic_drop_d64", "ssl_tokens_d64",
        "ae_transformer_d64", "ae_mlp_d64", "random_init_d64",
        RAW_SUMMARY_NAME, "phys_handcrafted_d6",
    }

    cur_csv = PROBE_V3_DIR / "label_efficiency_v3.csv"
    cached_curve_models = set()
    if cur_csv.exists():
        try:
            dfc_old = pd.read_csv(cur_csv)
            cnts = dfc_old.groupby("model").size()
            cached_curve_models = set(cnts[cnts >= 8].index.tolist())
        except Exception:
            cached_curve_models = set()

    with HardwareCarbonTracker(f"eval_probes_v3_{task_tag(None, models_filter)}", "downstream_probes", logical_gpu=logical_gpu):
        summary_rows = []
        curve_rows = []

        for fpath in npz_files:
            mname = Path(fpath).stem
            det_json = PROBE_V3_DIR / f"{mname}_probe_detail.json"
            if det_json.exists() and ((mname not in curve_models) or (mname in cached_curve_models)):
                with open(det_json) as f:
                    det = json.load(f)
                prov = det.get("provenance", {})
                e2e_te = det.get("sm3_e2e_head_sm_te")
                e2e_all = det.get("sm3_e2e_head_full_eval")
                summary_rows.append({
                    "model": mname,
                    "latent_dim": det["latent_dim"],
                    "erank_sm": prov.get("erank_sm", np.nan),
                    "sm3_linear_acc": det["sm3_linear"]["accuracy"],
                    "sm3_linear_acc_se": det["sm3_linear"]["accuracy_se"],
                    "sm3_linear_auc": det["sm3_linear"]["macro_auc"],
                    "sm3_linear_auc_se": det["sm3_linear"]["macro_auc_se"],
                    "sm3_mlp_acc": det["sm3_mlp"]["accuracy"],
                    "sm3_mlp_auc": det["sm3_mlp"]["macro_auc"],
                    "sm3_e2e_head_te_acc": e2e_te["accuracy"] if e2e_te else np.nan,
                    "sm3_e2e_head_te_auc": e2e_te["macro_auc"] if e2e_te else np.nan,
                    "sm3_e2e_head_full_acc": e2e_all["accuracy"] if e2e_all else np.nan,
                    "sm3_e2e_head_full_auc": e2e_all["macro_auc"] if e2e_all else np.nan,
                    "c5_linear_acc": det["c5_linear"]["accuracy"],
                    "c5_linear_acc_se": det["c5_linear"]["accuracy_se"],
                    "c5_linear_auc": det["c5_linear"]["macro_auc"],
                    "ood_hp_v2_auc": det["binary_ood_linear"]["sm_vs_higgs_portal_v2"]["macro_auc"],
                    "ood_hp_v2_auc_se": det["binary_ood_linear"]["sm_vs_higgs_portal_v2"]["macro_auc_se"],
                    "ood_hv_auc": det["binary_ood_linear"]["sm_vs_hidden_valley"]["macro_auc"],
                    "ood_hv_auc_se": det["binary_ood_linear"]["sm_vs_hidden_valley"]["macro_auc_se"],
                })
                continue

            t0 = time.time()
            data = np.load(fpath)
            assert np.array_equal(data["eval_uid"], ref_uid), f"eval_uid mismatch in {mname}"
            z = data["z"].astype(np.float32)
            D = int(z.shape[1])

            z_sm = z[sm_indices]
            res_sm3_lin = train_probe_v2(z_sm[sm_tr], sm_labels[sm_tr], z_sm[sm_va], sm_labels[sm_va], z_sm[sm_te], sm_labels[sm_te], 3, device, "linear")
            res_sm3_mlp = train_probe_v2(z_sm[sm_tr], sm_labels[sm_tr], z_sm[sm_va], sm_labels[sm_va], z_sm[sm_te], sm_labels[sm_te], 3, device, "mlp")

            z_c5 = z[c5_indices]
            res_c5_lin = train_probe_v2(z_c5[c5_tr], c5_labels[c5_tr], z_c5[c5_va], c5_labels[c5_va], z_c5[c5_te], c5_labels[c5_te], 5, device, "linear")

            bin_results = {}
            for bname, (idx_all, y_bin, b_tr, b_va, b_te) in binary_tasks.items():
                zb = z[idx_all]
                bin_results[bname] = train_probe_v2(zb[b_tr], y_bin[b_tr], zb[b_va], y_bin[b_va], zb[b_te], y_bin[b_te], 2, device, "linear", batch_size=1024)

            e2e_te_res, e2e_full_res = None, None
            if "sm3_logits" in data.files:
                logits_sm = data["sm3_logits"][sm_indices]
                for tag_e, sl in [("te", sm_te), ("full", np.arange(len(sm_indices)))]:
                    lg = logits_sm[sl]
                    yt = sm_labels[sl]
                    pr = torch.softmax(torch.from_numpy(lg), dim=-1).numpy()
                    pd_c = lg.argmax(axis=-1)
                    yb = label_binarize(yt, classes=[0, 1, 2])
                    acc_s, auc_s = bootstrap_se(yt, pr, pd_c, 3, n_boot=50)
                    r_d = {
                        "accuracy": float(accuracy_score(yt, pd_c)),
                        "accuracy_se": acc_s,
                        "macro_auc": float(roc_auc_score(yb, pr, average="macro", multi_class="ovr")),
                        "macro_auc_se": auc_s,
                    }
                    if tag_e == "te":
                        e2e_te_res = r_d
                    else:
                        e2e_full_res = r_d

            prov = json.loads(str(data["provenance_json"])) if "provenance_json" in data.files else {}
            detail = {
                "model": mname,
                "latent_dim": D,
                "provenance": prov,
                "sm3_linear": res_sm3_lin,
                "sm3_mlp": res_sm3_mlp,
                "sm3_e2e_head_sm_te": e2e_te_res,
                "sm3_e2e_head_full_eval": e2e_full_res,
                "c5_linear": res_c5_lin,
                "binary_ood_linear": bin_results,
            }
            with open(det_json, "w") as f:
                json.dump(detail, f, indent=2)

            summary_rows.append({
                "model": mname,
                "latent_dim": D,
                "erank_sm": prov.get("erank_sm", np.nan),
                "sm3_linear_acc": res_sm3_lin["accuracy"],
                "sm3_linear_acc_se": res_sm3_lin["accuracy_se"],
                "sm3_linear_auc": res_sm3_lin["macro_auc"],
                "sm3_linear_auc_se": res_sm3_lin["macro_auc_se"],
                "sm3_mlp_acc": res_sm3_mlp["accuracy"],
                "sm3_mlp_auc": res_sm3_mlp["macro_auc"],
                "sm3_e2e_head_te_acc": e2e_te_res["accuracy"] if e2e_te_res else np.nan,
                "sm3_e2e_head_te_auc": e2e_te_res["macro_auc"] if e2e_te_res else np.nan,
                "sm3_e2e_head_full_acc": e2e_full_res["accuracy"] if e2e_full_res else np.nan,
                "sm3_e2e_head_full_auc": e2e_full_res["macro_auc"] if e2e_full_res else np.nan,
                "c5_linear_acc": res_c5_lin["accuracy"],
                "c5_linear_acc_se": res_c5_lin["accuracy_se"],
                "c5_linear_auc": res_c5_lin["macro_auc"],
                "ood_hp_v2_auc": bin_results["sm_vs_higgs_portal_v2"]["macro_auc"],
                "ood_hp_v2_auc_se": bin_results["sm_vs_higgs_portal_v2"]["macro_auc_se"],
                "ood_hv_auc": bin_results["sm_vs_hidden_valley"]["macro_auc"],
                "ood_hv_auc_se": bin_results["sm_vs_hidden_valley"]["macro_auc_se"],
            })

            if mname in curve_models:
                y_tr_pool = sm_labels[sm_tr]
                for n_lbl in [100, 1_000, 10_000, 100_000]:
                    for ptype in ["linear", "mlp"]:
                        accs, aucs = [], []
                        for s in range(5):
                            sss = StratifiedShuffleSplit(n_splits=1, train_size=n_lbl, random_state=1000 + s)
                            sub_rel, _ = next(sss.split(np.zeros(len(y_tr_pool)), y_tr_pool))
                            sub_idx = sm_tr[sub_rel]
                            r = train_probe_v2(
                                z_sm[sub_idx], sm_labels[sub_idx], z_sm[sm_va], sm_labels[sm_va],
                                z_sm[sm_te], sm_labels[sm_te], 3, device, ptype,
                                epochs=60 if n_lbl <= 1000 else 40, seed=42 + s, compute_boot=False,
                            )
                            accs.append(r["accuracy"])
                            aucs.append(r["macro_auc"])
                        curve_rows.append({
                            "model": mname,
                            "probe_type": ptype,
                            "n_labeled": n_lbl,
                            "acc_mean": float(np.mean(accs)),
                            "acc_std": float(np.std(accs, ddof=1)),
                            "auc_mean": float(np.mean(aucs)),
                            "auc_std": float(np.std(aucs, ddof=1)),
                        })

            print(
                f"[probe_v3] {mname:30s} | SM3 Lin={res_sm3_lin['accuracy']:.4f} MLP={res_sm3_mlp['accuracy']:.4f} | "
                f"HP={bin_results['sm_vs_higgs_portal_v2']['macro_auc']:.4f} HV={bin_results['sm_vs_hidden_valley']['macro_auc']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        sum_csv = PROBE_V3_DIR / "probe_summary_v3.csv"
        with gpfs_lock(sum_csv):
            df_sum = pd.DataFrame(summary_rows)
            if sum_csv.exists():
                old = pd.read_csv(sum_csv)
                old = old[~old["model"].isin(df_sum["model"])]
                df_sum = pd.concat([old, df_sum], ignore_index=True)
            df_sum.sort_values("model").to_csv(sum_csv, index=False)

        if curve_rows:
            cur_csv = PROBE_V3_DIR / "label_efficiency_v3.csv"
            with gpfs_lock(cur_csv):
                df_c = pd.DataFrame(curve_rows)
                if cur_csv.exists():
                    old_c = pd.read_csv(cur_csv)
                    keys = set(zip(df_c["model"], df_c["probe_type"], df_c["n_labeled"]))
                    keep = [tuple(x) not in keys for x in zip(old_c["model"], old_c["probe_type"], old_c["n_labeled"])]
                    df_c = pd.concat([old_c[keep], df_c], ignore_index=True)
                df_c.to_csv(cur_csv, index=False)

        # Build the clean 3-Level Direct vs. Tokenized vs. Embedding Table
        df_all = pd.read_csv(sum_csv).set_index("model")
        level_specs = [
            ("Level 1: Direct Raw Continuous Tracks", "supervised_e2e_d64", "Direct SetTransformer (vq6, p<=7 TeV, T=128)"),
            ("Level 2: Direct VQ-VAE Track Latents/Tokens", "supervised_ze_e2e_d64", "Direct SetTransformer on pre-VQ z_e (8-D/trk)"),
            ("Level 2: Direct VQ-VAE Track Latents/Tokens", "supervised_zq_e2e_d64", "Direct SetTransformer on post-VQ z_q (8-D/trk)"),
            ("Level 2: Direct VQ-VAE Track Latents/Tokens", "supervised_tokens_e2e_d64", "Direct TokenTransformer on VQ IDs (K=8192)"),
            ("Level 3: Frozen Event Embeddings (Supervised)", "supcon_d64", "SupCon frozen event embedding (D=64)"),
            ("Level 3: Frozen Event Embeddings (SSL)", "ssl_tokens_d64", "Token SSL frozen event embedding (D=64)"),
            ("Level 3: Frozen Event Embeddings (SSL)", "ssl_kinematic_d64", "Kinematic SSL frozen event embedding (D=64)"),
            ("Level 3: Frozen Event Embeddings (AE)", "ae_transformer_d64", "Transformer Summary AE (D=64)"),
            ("Level 3: Frozen Event Embeddings (AE)", "ae_mlp_d64", "MLP Summary AE (D=64)"),
            ("Level 3: Frozen VQ-VAE Mean Poolings", "vqvae_encoder_d128", "Mean-pooled VQ-VAE encoder h_norm (D=128)"),
            ("Level 3: Frozen VQ-VAE Mean Poolings", "vqvae_code_d8", "Mean-pooled pre-VQ code z_e (D=8)"),
            ("Level 3: Frozen VQ-VAE Mean Poolings", "vqvae_quant_d8", "Mean-pooled post-VQ code z_q (D=8)"),
            ("Level 3: Deterministic Zero-NN Summaries", RAW_SUMMARY_NAME, f"{N_SUM}-feature track moment summary (D={N_SUM})"),
            ("Level 3: Deterministic Zero-NN Summaries", "phys_handcrafted_d6", "6-observable displaced/kinematic summary (D=6)"),
            ("Level 3: Untrained Control", "random_init_d64", "Random-init SetTransformer (D=64)"),
        ]
        lvl_rows = []
        for lvl, mkey, desc in level_specs:
            if mkey in df_all.index:
                r = df_all.loc[mkey]
                lvl_rows.append({
                    "level": lvl,
                    "model": mkey,
                    "description": desc,
                    "dim": int(r["latent_dim"]),
                    "erank_sm": r["erank_sm"],
                    "e2e_head_acc": r["sm3_e2e_head_full_acc"],
                    "linear_probe_acc": r["sm3_linear_acc"],
                    "linear_probe_acc_se": r["sm3_linear_acc_se"],
                    "mlp_probe_acc": r["sm3_mlp_acc"],
                    "sm3_linear_auc": r["sm3_linear_auc"],
                    "ood_hp_v2_auc": r["ood_hp_v2_auc"],
                    "ood_hv_auc": r["ood_hv_auc"],
                })
        if lvl_rows:
            pd.DataFrame(lvl_rows).to_csv(PROBE_V3_DIR / "three_level_classification_v3.csv", index=False)


def run_scratch_curves_v3(device: torch.device, logical_gpu: int = 0, token_mode: bool = False):
    PROBE_V3_DIR.mkdir(parents=True, exist_ok=True)
    mtag = "supervised_tokens_scratch_d64" if token_mode else "supervised_scratch_d64"
    out_csv = PROBE_V3_DIR / f"{mtag}_curves_v3.csv"
    existing = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(int(r["n_labeled"]), int(r["seed"])) for r in existing}

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    sm_indices = np.where(np.isin(ev_data["labels"], SM_LABELS))[0]
    sm_labels = ev_data["labels"][sm_indices]
    sm_tr, _, sm_te = make_stratified_split(sm_labels, 0.70, 0.10, seed=42)

    if token_mode:
        tc = np.load(CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz")
        x_sm = np.maximum(tc["tokens"][sm_indices], 0).astype(np.int16)
        m_sm = tc["mask"][sm_indices]
    else:
        x_sm, m_sm = raw6_to_input_np(ev_data["raw6"][sm_indices], ev_data["mask"][sm_indices], max_tracks=128)
    del ev_data

    y_te = sm_labels[sm_te]
    m_te_np = m_sm[sm_te]
    x_te_raw = x_sm[sm_te]
    y_tr_pool = sm_labels[sm_tr]

    epoch_map = {100: 80, 1_000: 60, 10_000: 35, 100_000: 20}
    bs_map = {100: 32, 1_000: 64, 10_000: 256, 100_000: 512}

    with HardwareCarbonTracker(f"eval_{mtag}", "low_label_scratch", logical_gpu=logical_gpu):
        for n_lbl in [100, 1_000, 10_000, 100_000]:
            for s in range(5):
                if (n_lbl, s) in done:
                    continue
                t0 = time.time()
                sss = StratifiedShuffleSplit(n_splits=1, train_size=n_lbl, random_state=1000 + s)
                sub_rel, _ = next(sss.split(np.zeros(len(y_tr_pool)), y_tr_pool))
                sub_idx = sm_tr[sub_rel]

                sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2000 + s)
                itr, iva = next(sss_in.split(np.zeros(len(sub_idx)), sm_labels[sub_idx]))
                tr_b, va_b = sub_idx[itr], sub_idx[iva]

                set_seed(5000 + n_lbl + s + (99 if token_mode else 0))
                if token_mode:
                    x_tr_t = torch.from_numpy(x_sm[tr_b].astype(np.int64)).to(device)
                    x_va_t = torch.from_numpy(x_sm[va_b].astype(np.int64)).to(device)
                    encoder = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=64).to(device)
                else:
                    sc = fit_track_scaler(x_sm[tr_b], m_sm[tr_b])
                    F_in = x_sm.shape[-1]
                    mean = sc.mean_.astype(np.float32).reshape(1, 1, F_in)
                    scale = sc.scale_.astype(np.float32).reshape(1, 1, F_in)
                    xtr = ((x_sm[tr_b] - mean) / scale).astype(np.float32)
                    xtr[~m_sm[tr_b]] = 0.0
                    xva = ((x_sm[va_b] - mean) / scale).astype(np.float32)
                    xva[~m_sm[va_b]] = 0.0
                    x_tr_t = torch.from_numpy(xtr).to(device)
                    x_va_t = torch.from_numpy(xva).to(device)
                    encoder = SetTransformerEncoder(in_dim=F_in, latent_dim=64, norm_first=True, activation="gelu", use_out_norm=True).to(device)

                m_tr_t = torch.from_numpy(m_sm[tr_b]).to(device)
                y_tr_t = torch.from_numpy(sm_labels[tr_b].astype(np.int64)).to(device)
                m_va_t = torch.from_numpy(m_sm[va_b]).to(device)
                y_va_t = torch.from_numpy(sm_labels[va_b].astype(np.int64)).to(device)

                head = nn.Linear(64, 3).to(device)
                params = list(encoder.parameters()) + list(head.parameters())
                opt = torch.optim.AdamW(params, lr=5e-4 if n_lbl <= 1000 else 1e-3, weight_decay=1e-4)
                epochs = epoch_map[n_lbl]
                bs = bs_map[n_lbl]
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                best_val = float("inf")
                best_enc = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
                best_hd = {k: v.detach().clone() for k, v in head.state_dict().items()}
                nbat = max(1, (len(x_tr_t) + bs - 1) // bs)

                for _ in range(epochs):
                    encoder.train()
                    head.train()
                    perm = torch.randperm(len(x_tr_t), device=device)
                    for b in range(nbat):
                        ib = perm[b * bs : (b + 1) * bs]
                        mt = max(int(m_tr_t[ib].sum(dim=1).max().item()), 1)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            xb = x_tr_t[ib, :mt] if token_mode else x_tr_t[ib, :mt, :]
                            loss = F.cross_entropy(head(encoder(xb, m_tr_t[ib, :mt])), y_tr_t[ib])
                        loss.backward()
                        nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                    sched.step()

                    encoder.eval()
                    head.eval()
                    with torch.no_grad():
                        mt_v = max(int(m_va_t.sum(dim=1).max().item()), 1)
                        xv = x_va_t[:, :mt_v] if token_mode else x_va_t[:, :mt_v, :]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vl = float(F.cross_entropy(head(encoder(xv, m_va_t[:, :mt_v])), y_va_t).item())
                    if vl < best_val:
                        best_val = vl
                        best_enc = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
                        best_hd = {k: v.detach().clone() for k, v in head.state_dict().items()}

                encoder.load_state_dict(best_enc)
                head.load_state_dict(best_hd)
                encoder.eval()
                head.eval()

                probs_list = []
                with torch.no_grad():
                    for st in range(0, len(y_te), 2048):
                        en = min(st + 2048, len(y_te))
                        mb = m_te_np[st:en]
                        mt = max(int(mb.sum(axis=1).max()), 1)
                        mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                        if token_mode:
                            xt = torch.from_numpy(x_te_raw[st:en, :mt].astype(np.int64)).to(device)
                        else:
                            xb = ((x_te_raw[st:en, :mt, :] - mean) / scale).astype(np.float32)
                            xb[~mb[:, :mt]] = 0.0
                            xt = torch.from_numpy(xb).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pr = torch.softmax(head(encoder(xt, mb_t)).float(), dim=-1)
                        probs_list.append(pr.cpu().numpy())

                probs_te = np.concatenate(probs_list, axis=0)
                preds_te = probs_te.argmax(axis=-1)
                acc = float(accuracy_score(y_te, preds_te))
                auc = float(roc_auc_score(label_binarize(y_te, classes=[0, 1, 2]), probs_te, average="macro", multi_class="ovr"))
                existing.append({"model": mtag, "n_labeled": n_lbl, "seed": s, "accuracy": acc, "macro_auc": auc})
                pd.DataFrame(existing).to_csv(out_csv, index=False)
                print(f"[{mtag}] N={n_lbl:6d} seed={s} | acc={acc:.4f} auc={auc:.4f} ({time.time()-t0:.1f}s)", flush=True)


def run_lpft_curves_v3(device: torch.device, logical_gpu: int = 0, families: list[str] | None = None):
    """Two-stage Linear-Probe-then-Fine-Tune (Kumar et al. ICLR 2022) on ssl_kinematic_d64 & ssl_tokens_d64."""
    PROBE_V3_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PROBE_V3_DIR / "lpft_curves_v3.csv"
    existing = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(r["model"], int(r["n_labeled"]), int(r["seed"])) for r in existing}

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    sm_indices = np.where(np.isin(ev_data["labels"], SM_LABELS))[0]
    sm_labels = ev_data["labels"][sm_indices]
    sm_tr, _, sm_te = make_stratified_split(sm_labels, 0.70, 0.10, seed=42)
    y_te = sm_labels[sm_te]
    y_tr_pool = sm_labels[sm_tr]

    f7_sm, m7_sm = raw6_to_input_np(ev_data["raw6"][sm_indices], ev_data["mask"][sm_indices], max_tracks=128)  # capped vq6
    tc = np.load(CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz")
    tok_sm = np.maximum(tc["tokens"][sm_indices], 0).astype(np.int16)
    mtok_sm = tc["mask"][sm_indices]
    del ev_data

    fams = families or ["ssl_kinematic", "ssl_tokens"]
    F_in = f7_sm.shape[-1]
    kin_mean = kin_scale = None
    if "ssl_kinematic" in fams:
        with open(CKPT_V3_DIR / "ssl_kinematic_d64" / "scaler.pkl", "rb") as f:
            kin_sc = pickle.load(f)
        assert len(kin_sc.mean_) == F_in, f"ssl_kinematic_d64 scaler has {len(kin_sc.mean_)} features, input has {F_in}"
        kin_mean = kin_sc.mean_.astype(np.float32).reshape(1, 1, F_in)
        kin_scale = kin_sc.scale_.astype(np.float32).reshape(1, 1, F_in)
    kin_sd = torch.load(CKPT_V3_DIR / "ssl_kinematic_d64" / "encoder.pt", map_location="cpu") if "ssl_kinematic" in fams else None
    tok_sd = torch.load(CKPT_V3_DIR / "ssl_tokens_d64" / "encoder.pt", map_location="cpu") if "ssl_tokens" in fams else None

    with HardwareCarbonTracker(f"eval_lpft_v3_{'_'.join(fams)}", "low_label_lpft", logical_gpu=logical_gpu):
        for fam in fams:
            mtag = f"{fam}_lpft_d64"
            is_tok = fam == "ssl_tokens"
            for n_lbl in [100, 1_000, 10_000, 100_000]:
                for s in range(5):
                    if (mtag, n_lbl, s) in done:
                        continue
                    t0 = time.time()
                    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_lbl, random_state=1000 + s)
                    sub_rel, _ = next(sss.split(np.zeros(len(y_tr_pool)), y_tr_pool))
                    sub_idx = sm_tr[sub_rel]

                    sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=2000 + s)
                    itr, iva = next(sss_in.split(np.zeros(len(sub_idx)), sm_labels[sub_idx]))
                    tr_b, va_b = sub_idx[itr], sub_idx[iva]

                    set_seed(7000 + n_lbl + s + (50 if is_tok else 0))
                    if is_tok:
                        encoder = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=64).to(device)
                        encoder.load_state_dict(tok_sd)
                        x_tr_t = torch.from_numpy(tok_sm[tr_b].astype(np.int64)).to(device)
                        m_tr_t = torch.from_numpy(mtok_sm[tr_b]).to(device)
                        x_va_t = torch.from_numpy(tok_sm[va_b].astype(np.int64)).to(device)
                        m_va_t = torch.from_numpy(mtok_sm[va_b]).to(device)
                    else:
                        encoder = load_set_encoder_checked(kin_sd, 64, F_in, device)
                        xtr = ((f7_sm[tr_b] - kin_mean) / kin_scale).astype(np.float32)
                        xtr[~m7_sm[tr_b]] = 0.0
                        xva = ((f7_sm[va_b] - kin_mean) / kin_scale).astype(np.float32)
                        xva[~m7_sm[va_b]] = 0.0
                        x_tr_t = torch.from_numpy(xtr).to(device)
                        m_tr_t = torch.from_numpy(m7_sm[tr_b]).to(device)
                        x_va_t = torch.from_numpy(xva).to(device)
                        m_va_t = torch.from_numpy(m7_sm[va_b]).to(device)

                    y_tr_t = torch.from_numpy(sm_labels[tr_b].astype(np.int64)).to(device)
                    y_va_t = torch.from_numpy(sm_labels[va_b].astype(np.int64)).to(device)
                    head = nn.Linear(64, 3).to(device)

                    # Stage 1: Linear probe warmup (frozen encoder, 25 epochs, chunked 2048 forward!)
                    def _enc_chunked(x_in: torch.Tensor, m_in: torch.Tensor) -> torch.Tensor:
                        zs = []
                        for st in range(0, len(x_in), 2048):
                            en = min(st + 2048, len(x_in))
                            mb_c = m_in[st:en]
                            mt_c = max(int(mb_c.sum(dim=1).max().item()), 1)
                            xc = x_in[st:en, :mt_c] if is_tok else x_in[st:en, :mt_c, :]
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                zs.append(encoder(xc, mb_c[:, :mt_c]).float())
                        return torch.cat(zs, dim=0)

                    encoder.eval()
                    with torch.no_grad():
                        z_tr_f = _enc_chunked(x_tr_t, m_tr_t)
                        z_va_f = _enc_chunked(x_va_t, m_va_t)
                    opt_hd = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
                    for _ in range(25):
                        opt_hd.zero_grad(set_to_none=True)
                        loss_h = F.cross_entropy(head(z_tr_f), y_tr_t)
                        loss_h.backward()
                        opt_hd.step()

                    # Stage 2: Unfreeze end-to-end with small backbone LR
                    bs = 32 if n_lbl <= 100 else (64 if n_lbl <= 1000 else (256 if n_lbl <= 10000 else 512))
                    ft_ep = 30 if n_lbl <= 1000 else (20 if n_lbl <= 10000 else 12)
                    enc_lr = 5e-5 if n_lbl <= 1000 else 2e-4
                    opt_ft = torch.optim.AdamW([
                        {"params": encoder.parameters(), "lr": enc_lr, "weight_decay": 1e-5},
                        {"params": head.parameters(), "lr": enc_lr * 5.0, "weight_decay": 1e-4},
                    ])
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=ft_ep)

                    best_val = float(F.cross_entropy(head(z_va_f), y_va_t).item())
                    best_enc = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
                    best_hd = {k: v.detach().clone() for k, v in head.state_dict().items()}
                    nbat = max(1, (len(x_tr_t) + bs - 1) // bs)

                    for _ in range(ft_ep):
                        encoder.train()
                        head.train()
                        perm = torch.randperm(len(x_tr_t), device=device)
                        for b in range(nbat):
                            ib = perm[b * bs : (b + 1) * bs]
                            mt = max(int(m_tr_t[ib].sum(dim=1).max().item()), 1)
                            opt_ft.zero_grad(set_to_none=True)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                xb = x_tr_t[ib, :mt] if is_tok else x_tr_t[ib, :mt, :]
                                loss = F.cross_entropy(head(encoder(xb, m_tr_t[ib, :mt])), y_tr_t[ib])
                            loss.backward()
                            nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), 1.0)
                            opt_ft.step()
                        sched.step()

                        encoder.eval()
                        head.eval()
                        with torch.no_grad():
                            vloss_s = 0.0
                            for st in range(0, len(x_va_t), 2048):
                                en = min(st + 2048, len(x_va_t))
                                mb_c = m_va_t[st:en]
                                mt_v = max(int(mb_c.sum(dim=1).max().item()), 1)
                                xv = x_va_t[st:en, :mt_v] if is_tok else x_va_t[st:en, :mt_v, :]
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                    vloss_s += float(F.cross_entropy(head(encoder(xv, mb_c[:, :mt_v])).float(), y_va_t[st:en], reduction="sum").item())
                            vl = vloss_s / max(len(y_va_t), 1)
                        if vl < best_val:
                            best_val = vl
                            best_enc = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
                            best_hd = {k: v.detach().clone() for k, v in head.state_dict().items()}

                    encoder.load_state_dict(best_enc)
                    head.load_state_dict(best_hd)
                    encoder.eval()
                    head.eval()

                    probs_list = []
                    with torch.no_grad():
                        for st in range(0, len(sm_te), 2048):
                            en = min(st + 2048, len(sm_te))
                            sl = sm_te[st:en]
                            if is_tok:
                                mb = mtok_sm[sl]
                                mt = max(int(mb.sum(axis=1).max()), 1)
                                xt = torch.from_numpy(tok_sm[sl, :mt].astype(np.int64)).to(device)
                                mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                            else:
                                mb = m7_sm[sl]
                                mt = max(int(mb.sum(axis=1).max()), 1)
                                xb = ((f7_sm[sl, :mt, :] - kin_mean) / kin_scale).astype(np.float32)
                                xb[~mb[:, :mt]] = 0.0
                                xt = torch.from_numpy(xb).to(device)
                                mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                pr = torch.softmax(head(encoder(xt, mb_t)).float(), dim=-1)
                            probs_list.append(pr.cpu().numpy())

                    probs_te = np.concatenate(probs_list, axis=0)
                    preds_te = probs_te.argmax(axis=-1)
                    acc = float(accuracy_score(y_te, preds_te))
                    auc = float(roc_auc_score(label_binarize(y_te, classes=[0, 1, 2]), probs_te, average="macro", multi_class="ovr"))
                    existing.append({"model": mtag, "n_labeled": n_lbl, "seed": s, "accuracy": acc, "macro_auc": auc})
                    pd.DataFrame(existing).to_csv(out_csv, index=False)
                    print(f"[{mtag}] N={n_lbl:6d} seed={s} | acc={acc:.4f} auc={auc:.4f} ({time.time()-t0:.1f}s)", flush=True)


def _prepare_basis_f32_gpu(
    z_all: np.ndarray,
    labels_all: np.ndarray,
    n_r: int,
    m_centers: int,
    ref_seed: int,
    device: torch.device,
    transform_mode: str = "standard",
    sigma_quantile: float = 0.90,
) -> dict:
    sm_mask = np.isin(labels_all, SM_LABELS)
    z_bkg = z_all[sm_mask]
    rng_ref = np.random.default_rng(ref_seed)
    perm_bkg = rng_ref.permutation(len(z_bkg))
    idx_ref = perm_bkg[:n_r]
    idx_pool = perm_bkg[n_r:]

    scaler = StandardScaler().fit(z_bkg[idx_ref]) if transform_mode == "standard" else ZCAShrinkageWhitener(gamma=1e-2).fit(z_bkg[idx_ref])
    ref_s = scaler.transform(z_bkg[idx_ref]).astype(np.float32)
    pool_s = scaler.transform(z_bkg[idx_pool]).astype(np.float32)

    centers, sigma = choose_centers_and_sigma(ref_s, m_centers, sigma_quantile, rng_ref, device)
    c_t32 = torch.from_numpy(centers).to(device=device, dtype=torch.float32)
    c_t64 = torch.from_numpy(centers).to(device=device, dtype=torch.float64)
    k_mm_f64 = torch.exp(-torch.cdist(c_t64, c_t64).pow(2) / (2.0 * sigma ** 2)) + 1e-6 * torch.eye(m_centers, device=device, dtype=torch.float64)

    phi_ref = rbf_features_gpu(torch.from_numpy(ref_s).to(device), c_t32, sigma, chunk=131072)
    phi_pool = rbf_features_gpu(torch.from_numpy(pool_s).to(device), c_t32, sigma, chunk=131072)

    phi_sigs = {}
    for slbl in [3, 4]:
        sm_s = labels_all == slbl
        if sm_s.any():
            ss = scaler.transform(z_all[sm_s]).astype(np.float32)
            phi_sigs[slbl] = rbf_features_gpu(torch.from_numpy(ss).to(device), c_t32, sigma, chunk=131072)

    return {
        "sigma": sigma,
        "k_mm_f64": k_mm_f64,
        "phi_ref": phi_ref,
        "phi_pool": phi_pool,
        "n_pool": len(pool_s),
        "phi_sigs": phi_sigs,
    }


def _shard_list(items: list[str], shard: str | None) -> list[str]:
    if not shard:
        return items
    idx_s, tot_s = shard.split("/")
    idx, tot = int(idx_s), int(tot_s)
    return [x for i, x in enumerate(items) if (i % tot) == idx]


def run_nplm_sweep_v3(device: torch.device, logical_gpu: int = 0, shard: str | None = None, models_filter: list[str] | None = None):
    out_dir = NPLM_V3_DIR / "all_models_shape"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_files = sorted(glob.glob(str(EMBED_V3_DIR / "*.npz")))
    if models_filter:
        npz_files = [p for p in npz_files if Path(p).stem in models_filter]
    npz_files = _shard_list(npz_files, shard)

    n_r = 500_000  # leaves 999,999 strictly disjoint SM events in evaluation_pu0!
    n_b = 100_000  # fixed N_D = 100,000 ((100k - N_S) SM + N_S BSM)
    m_centers = resolve_m_centers(n_r)
    n_null = 250
    n_sig = 100
    fracs = [0.0025, 0.005, 0.01, 0.025, 0.05]

    with HardwareCarbonTracker(f"nplm_sweep_{task_tag(shard, models_filter)}", "nplm_sweep", logical_gpu=logical_gpu, metadata={"m_centers": m_centers}):
        rows = []
        for fpath in npz_files:
            mname = Path(fpath).stem
            jpath = out_dir / f"{mname}_shape_nplm.json"
            if not jpath.exists():
                t0 = time.time()
                data = np.load(fpath)
                z, lbl = data["z"].astype(np.float32), data["labels"]
                basis = _prepare_basis_f32_gpu(z, lbl, n_r, m_centers, 42, device)

                rng_n = np.random.default_rng(10_000)
                t_null = np.empty(n_null, dtype=np.float64)
                for i in range(n_null):
                    ib = rng_n.choice(basis["n_pool"], size=n_b, replace=False)
                    t_null[i] = train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(ib).to(device)], basis["k_mm_f64"], n_b, n_r)

                cal = evaluate_null_calibration(t_null)
                thr_99 = order_stat_threshold(t_null, 0.01)
                signals_out = {}

                for slbl, sname in SIGNAL_NAMES_V3.items():
                    psig = basis["phi_sigs"][slbl]
                    ns_avail = len(psig)
                    signals_out[sname] = {}
                    for frac in fracs:
                        ns = max(int(round(frac * n_b)), 1)
                        nb_keep = n_b - ns  # STRICT FIXED N_D = 100,000!
                        rng_s = np.random.default_rng(20_000 + slbl * 1000 + int(round(frac * 100_000)))
                        t_sig = np.empty(n_sig, dtype=np.float64)
                        for i in range(n_sig):
                            ib = rng_s.choice(basis["n_pool"], size=nb_keep, replace=False)
                            isg = rng_s.choice(ns_avail, size=ns, replace=(ns > ns_avail))
                            pdata = torch.cat([basis["phi_pool"][torch.from_numpy(ib).to(device)], psig[torch.from_numpy(isg).to(device)]], dim=0)
                            t_sig[i] = train_newton_gpu(basis["phi_ref"], pdata, basis["k_mm_f64"], n_b, n_r)

                        t_med = float(np.median(t_sig))
                        zs = compute_z_scores(t_med, t_null, cal)
                        snr = float((t_med - cal["mean"]) / max(cal["std"], 1e-6))
                        k_exc = int((t_sig > thr_99).sum())
                        lo99, hi99 = clopper_pearson_ci(k_exc, n_sig)
                        signals_out[sname][f"{frac:.4f}"] = {
                            "n_sig": ns,
                            "n_bkg_keep": nb_keep,
                            "n_total_data": nb_keep + ns,
                            "t_median": t_med,
                            "t_q16": float(np.percentile(t_sig, 16)),
                            "t_q84": float(np.percentile(t_sig, 84)),
                            "snr": snr,
                            "power_alpha_1e-2": float(k_exc / n_sig),
                            "power_alpha_1e-2_ci95": [lo99, hi99],
                            **zs,
                        }

                res = {
                    "model": mname,
                    "latent_dim": int(z.shape[1]),
                    "n_r": n_r,
                    "n_d_fixed": n_b,
                    **m_centers_meta(n_r, m_centers),
                    "sigma": basis["sigma"],
                    "null_calibration": cal,
                    "thr_alpha_1e-2": thr_99,
                    "signals": signals_out,
                    "elapsed_sec": time.time() - t0,
                }
                with open(jpath, "w") as f:
                    json.dump(res, f, indent=2)
                del basis
                torch.cuda.empty_cache()
                print(
                    f"[nplm_v3] {mname:28s} | null_mu={cal['mean']:.1f} | 1% HP SNR={signals_out['higgs_portal_v2']['0.0100']['snr']:.2f} "
                    f"Pow1%={signals_out['higgs_portal_v2']['0.0100']['power_alpha_1e-2']:.2f} | 1% HV SNR={signals_out['hidden_valley']['0.0100']['snr']:.2f} ({res['elapsed_sec']:.1f}s)",
                    flush=True,
                )

            with open(jpath) as f:
                res = json.load(f)
            _check_cached_m(jpath, res, m_centers)
            cal = res["null_calibration"]
            for sname, sdict in res["signals"].items():
                for fstr, fdict in sdict.items():
                    rows.append({
                        "model": mname,
                        "latent_dim": res["latent_dim"],
                        "m_centers": res["m_centers"],
                        "signal": sname,
                        "frac": float(fstr),
                        "null_mean": cal["mean"],
                        "null_std": cal["std"],
                        "ks_pvalue": cal["ks_pvalue"],
                        "chi2_ok": cal["chi2_ok"],
                        "t_median": fdict["t_median"],
                        "t_q16": fdict["t_q16"],
                        "t_q84": fdict["t_q84"],
                        "snr": fdict["snr"],
                        "power_1e2": fdict["power_alpha_1e-2"],
                        "z_empirical": fdict["z_empirical"],
                        "z_empirical_is_lower_bound": fdict.get("z_empirical_is_lower_bound", fdict.get("p_empirical", 1.0) <= (1.0 / 251.0)),
                        "z_wilks": fdict.get("z_wilks", fdict.get("z_asymptotic", np.nan)),
                    })

        sum_csv = out_dir / "nplm_shape_summary_v3.csv"
        with gpfs_lock(sum_csv):
            df_new = pd.DataFrame(rows)
            if sum_csv.exists():
                old = pd.read_csv(sum_csv)
                old = old[~old["model"].isin(df_new["model"])]
                df_new = pd.concat([old, df_new], ignore_index=True)
            df_new.sort_values(["model", "signal", "frac"]).to_csv(sum_csv, index=False)


def run_nplm_highstats_v3(device: torch.device, logical_gpu: int = 0, shard: str | None = None, models_filter: list[str] | None = None):
    out_dir = NPLM_V3_DIR / "highstats_10k"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_models = [
        "supcon_d64", "supervised_e2e_d64", "supervised_tokens_e2e_d64",
        "ssl_kinematic_d64", "ssl_tokens_d64", "ssl_tokens_d8",
        "ae_transformer_d32", "ae_mlp_d32",
        "vqvae_code_d8", "vqvae_quant_d8",
        RAW_SUMMARY_NAME, "phys_handcrafted_d6", "random_init_d64",
    ]
    if models_filter:
        # keep the representative order, then append any extra requested models (e.g. ssl_kinematic_d64_boost)
        rep_models = [m for m in rep_models if m in models_filter] + [m for m in models_filter if m not in rep_models]
    rep_models = _shard_list(rep_models, shard)

    n_r = 500_000
    n_b = 100_000
    m_centers = resolve_m_centers(n_r)
    n_cal, n_val, n_sig = 5_000, 5_000, 200
    fracs = [0.0025, 0.005, 0.01, 0.025]

    with HardwareCarbonTracker(f"nplm_highstats_{task_tag(shard, models_filter)}", "nplm_highstats", logical_gpu=logical_gpu, metadata={"m_centers": m_centers}):
        rows = []
        for mname in rep_models:
            fpath = EMBED_V3_DIR / f"{mname}.npz"
            if not fpath.exists():
                continue
            jpath = out_dir / f"{mname}_highstats_10k.json"
            if not jpath.exists():
                t0 = time.time()
                data = np.load(fpath)
                basis = _prepare_basis_f32_gpu(data["z"].astype(np.float32), data["labels"], n_r, m_centers, 42, device)

                rng_c = np.random.default_rng(50_000)
                t_cal = np.array([
                    train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(rng_c.choice(basis["n_pool"], n_b, replace=False)).to(device)], basis["k_mm_f64"], n_b, n_r)
                    for _ in range(n_cal)
                ], dtype=np.float64)

                rng_v = np.random.default_rng(60_000)
                t_val = np.array([
                    train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(rng_v.choice(basis["n_pool"], n_b, replace=False)).to(device)], basis["k_mm_f64"], n_b, n_r)
                    for _ in range(n_val)
                ], dtype=np.float64)

                thr_1e2 = order_stat_threshold(t_cal, 1e-2)
                thr_1e3 = order_stat_threshold(t_cal, 1e-3)
                k_v1e2 = int((t_val > thr_1e2).sum())
                k_v1e3 = int((t_val > thr_1e3).sum())
                cal_full = evaluate_null_calibration(np.concatenate([t_cal, t_val]))

                signals_out = {}
                for slbl, sname in SIGNAL_NAMES_V3.items():
                    psig = basis["phi_sigs"][slbl]
                    ns_avail = len(psig)
                    signals_out[sname] = {}
                    for frac in fracs:
                        ns = max(int(round(frac * n_b)), 1)
                        nb_keep = n_b - ns
                        rng_s = np.random.default_rng(70_000 + slbl * 1000 + int(round(frac * 100_000)))
                        t_sig = np.empty(n_sig, dtype=np.float64)
                        for i in range(n_sig):
                            ib = rng_s.choice(basis["n_pool"], size=nb_keep, replace=False)
                            isg = rng_s.choice(ns_avail, size=ns, replace=(ns > ns_avail))
                            pdata = torch.cat([basis["phi_pool"][torch.from_numpy(ib).to(device)], psig[torch.from_numpy(isg).to(device)]], dim=0)
                            t_sig[i] = train_newton_gpu(basis["phi_ref"], pdata, basis["k_mm_f64"], n_b, n_r)

                        t_med = float(np.median(t_sig))
                        k1e2 = int((t_sig > thr_1e2).sum())
                        k1e3 = int((t_sig > thr_1e3).sum())
                        p_emp = float((1.0 + (np.concatenate([t_cal, t_val]) >= t_med).sum()) / 10_001.0)
                        signals_out[sname][f"{frac:.4f}"] = {
                            "n_sig": ns,
                            "t_median": t_med,
                            "t_q16": float(np.percentile(t_sig, 16)),
                            "t_q84": float(np.percentile(t_sig, 84)),
                            "snr": float((t_med - cal_full["mean"]) / max(cal_full["std"], 1e-6)),
                            "power_1e2": float(k1e2 / n_sig),
                            "power_1e2_ci95": list(clopper_pearson_ci(k1e2, n_sig)),
                            "power_1e3": float(k1e3 / n_sig),
                            "power_1e3_ci95": list(clopper_pearson_ci(k1e3, n_sig)),
                            "z_emp_10k": float(stats.norm.isf(p_emp)),
                            "z_emp_10k_is_lb": bool((np.concatenate([t_cal, t_val]) >= t_med).sum() == 0),
                        }

                res = {
                    "model": mname,
                    **m_centers_meta(n_r, m_centers),
                    "n_d_fixed": n_b,
                    "sigma": basis["sigma"],
                    "n_cal_null": n_cal,
                    "n_val_null": n_val,
                    "thr_alpha_1e-2": thr_1e2,
                    "thr_alpha_1e-3": thr_1e3,
                    "val_fpr_1e-2": float(k_v1e2 / n_val),
                    "val_fpr_1e-2_ci95": list(clopper_pearson_ci(k_v1e2, n_val)),
                    "val_fpr_1e-3": float(k_v1e3 / n_val),
                    "val_fpr_1e-3_ci95": list(clopper_pearson_ci(k_v1e3, n_val)),
                    "null_calibration_10k": cal_full,
                    "null_t_sample_10k": np.concatenate([t_cal, t_val]).tolist(),
                    "signals": signals_out,
                    "elapsed_sec": time.time() - t0,
                }
                with open(jpath, "w") as f:
                    json.dump(res, f, indent=2)
                del basis
                torch.cuda.empty_cache()
                print(
                    f"[highstats_v3] {mname:28s} | FPR(1e-2)={res['val_fpr_1e-2']:.4f} FPR(1e-3)={res['val_fpr_1e-3']:.4f} | "
                    f"1% HP Pow(1e-3)={signals_out['higgs_portal_v2']['0.0100']['power_1e3']:.2f} ({res['elapsed_sec']:.1f}s)",
                    flush=True,
                )

            with open(jpath) as f:
                res = json.load(f)
            _check_cached_m(jpath, res, m_centers)
            for sname, sdict in res["signals"].items():
                for fstr, fd in sdict.items():
                    rows.append({
                        "model": mname,
                        "m_centers": res["m_centers"],
                        "signal": sname,
                        "frac": float(fstr),
                        "val_fpr_1e2": res["val_fpr_1e-2"],
                        "val_fpr_1e3": res["val_fpr_1e-3"],
                        **fd,
                    })

        sum_csv = out_dir / "highstats_10k_summary_v3.csv"
        with gpfs_lock(sum_csv):
            df_h = pd.DataFrame(rows)
            if sum_csv.exists():
                old = pd.read_csv(sum_csv)
                old = old[~old["model"].isin(df_h["model"])]
                df_h = pd.concat([old, df_h], ignore_index=True)
            df_h.to_csv(sum_csv, index=False)


def run_nplm_checks_v3(device: torch.device, logical_gpu: int = 0):
    """
    1. Fixed-N_D vs. Poisson-fluctuated N_D check (1% injection, N_B=100k, N_R=500k)
    2. ZCA shrinkage whitening check (supcon_d64, ssl_kinematic_d64, raw_summary_d24, ssl_tokens_d64)
    Every CSV row carries m_centers.
    """
    out_dir = NPLM_V3_DIR / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_r, n_b = 500_000, 100_000
    m_centers = resolve_m_centers(n_r)

    with HardwareCarbonTracker("nplm_checks_v3", "nplm_checks", logical_gpu=logical_gpu, metadata={"m_centers": m_centers}):
        # 1. Poisson-N_D check
        pois_rows = []
        for mname in ["ssl_kinematic_d64", "phys_handcrafted_d6", "vqvae_quant_d8"]:
            fpath = EMBED_V3_DIR / f"{mname}.npz"
            if not fpath.exists():
                continue
            data = np.load(fpath)
            basis = _prepare_basis_f32_gpu(data["z"].astype(np.float32), data["labels"], n_r, m_centers, 42, device)
            for mode in ["fixed_nd", "poisson_shape"]:
                rng = np.random.default_rng(81_000)
                t_null = np.empty(300, dtype=np.float64)
                for i in range(300):
                    nd_i = n_b if mode == "fixed_nd" else int(rng.poisson(n_b))
                    ib = rng.choice(basis["n_pool"], size=nd_i, replace=False)
                    t_null[i] = train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(ib).to(device)], basis["k_mm_f64"], n_b, n_r)
                mu0, sd0 = float(t_null.mean()), float(t_null.std())
                thr = order_stat_threshold(t_null, 0.01)

                for slbl, sname in SIGNAL_NAMES_V3.items():
                    psig = basis["phi_sigs"][slbl]
                    t_sig = np.empty(100, dtype=np.float64)
                    for i in range(100):
                        if mode == "fixed_nd":
                            nb_i, ns_i = 99_000, 1_000
                        else:
                            nb_i = int(rng.poisson(99_000))
                            ns_i = int(rng.poisson(1_000))
                        ib = rng.choice(basis["n_pool"], size=nb_i, replace=False)
                        isg = rng.choice(len(psig), size=ns_i, replace=(ns_i > len(psig)))
                        pdata = torch.cat([basis["phi_pool"][torch.from_numpy(ib).to(device)], psig[torch.from_numpy(isg).to(device)]], dim=0)
                        t_sig[i] = train_newton_gpu(basis["phi_ref"], pdata, basis["k_mm_f64"], n_b, n_r)
                    pois_rows.append({
                        "model": mname, "mode": mode, "signal": sname, "m_centers": m_centers,
                        "null_mean": mu0, "null_std": sd0,
                        "t_median_1pct": float(np.median(t_sig)),
                        "snr_1pct": float((np.median(t_sig) - mu0) / max(sd0, 1e-6)),
                        "power_1e2_1pct": float((t_sig > thr).mean()),
                    })
        pd.DataFrame(pois_rows).to_csv(out_dir / "poisson_vs_fixed_nd_v3.csv", index=False)

        # 2. ZCA whitening check
        zca_rows = []
        for mname in ["supcon_d64", "supervised_e2e_d64", "ssl_kinematic_d64", "ssl_tokens_d64", RAW_SUMMARY_NAME, "phys_handcrafted_d6"]:
            fpath = EMBED_V3_DIR / f"{mname}.npz"
            if not fpath.exists():
                continue
            data = np.load(fpath)
            for tmode in ["standard", "zca"]:
                basis = _prepare_basis_f32_gpu(data["z"].astype(np.float32), data["labels"], n_r, m_centers, 42, device, transform_mode=tmode)
                rng = np.random.default_rng(85_000)
                t_null = np.array([
                    train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], n_b, replace=False)).to(device)], basis["k_mm_f64"], n_b, n_r)
                    for _ in range(250)
                ], dtype=np.float64)
                mu0, sd0 = float(t_null.mean()), float(t_null.std())
                thr = order_stat_threshold(t_null, 0.01)
                for slbl, sname in SIGNAL_NAMES_V3.items():
                    psig = basis["phi_sigs"][slbl]
                    t_sig = np.array([
                        train_newton_gpu(
                            basis["phi_ref"],
                            torch.cat([
                                basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], 99_000, replace=False)).to(device)],
                                psig[torch.from_numpy(rng.choice(len(psig), 1_000, replace=False)).to(device)],
                            ], dim=0),
                            basis["k_mm_f64"], n_b, n_r,
                        )
                        for _ in range(100)
                    ], dtype=np.float64)
                    zca_rows.append({
                        "model": mname, "transform": tmode, "signal": sname, "m_centers": m_centers,
                        "snr_1pct": float((np.median(t_sig) - mu0) / max(sd0, 1e-6)),
                        "power_1e2_1pct": float((t_sig > thr).mean()),
                    })
        pd.DataFrame(zca_rows).to_csv(out_dir / "zca_whitening_v3.csv", index=False)


def run_nd_scaling_v3(device: torch.device, logical_gpu: int = 0, models_filter: list[str] | None = None):
    """
    Clean single-pool luminosity / sample-size scaling on evaluation_pu0.parquet:
      - Fixed N_R = 1,000,000 (leaving 499,999 disjoint held-out SM events!)
      - Sweeps N_D in {25,000, 50,000, 100,000, 250,000, 480,000}
      - Jointly resamples (R, D) on EVERY toy from the full 1,499,999 SM pool so N_D = 480,000
        has ZERO elevated overlap bias!
      - 2,000 null toys (1,000 threshold calibration + 1,000 validation) + 200 signal toys
        across low injection fractions f in {0.07%, 0.15%, 0.25%, 0.50%}.
    """
    out_dir = NPLM_V3_DIR / "nd_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "nd_scaling_v3.json"

    models = [
        "phys_handcrafted_d6",
        "vqvae_quant_d8",
        "ae_transformer_d32",
        "ssl_tokens_d8",
        "ssl_tokens_d64",
        "ssl_kinematic_d64",
        "supcon_d64",
        RAW_SUMMARY_NAME,
    ]
    if models_filter:
        models = [m for m in models if m in models_filter]
    n_r = 1_000_000
    nd_grid = [25_000, 50_000, 100_000, 250_000, 480_000]
    fracs = [0.0007, 0.0015, 0.0025, 0.0050]
    m_centers = resolve_m_centers(n_r)  # 1000 for N_R = 1e6
    n_cal, n_val, n_sig = 1_000, 1_000, 200

    with HardwareCarbonTracker(f"nplm_nd_scaling_{task_tag(None, models_filter)}", "nplm_nd_scaling", logical_gpu=logical_gpu, metadata={"m_centers": m_centers}):
        for mname in models:
            fpath = EMBED_V3_DIR / f"{mname}.npz"
            if not fpath.exists():
                continue
            m_json = out_dir / f"nd_scaling_{mname}.json"
            m_res = json.load(open(m_json)) if m_json.exists() else {}
            for nd_k, v in m_res.items():
                if isinstance(v, dict):
                    _check_cached_m(m_json, v, m_centers)
            if all(str(nd) in m_res for nd in nd_grid):
                continue
            data = np.load(fpath)
            z, lbl = data["z"].astype(np.float32), data["labels"]
            z_sm = z[np.isin(lbl, SM_LABELS)]
            z_hp = z[lbl == 3]
            z_hv = z[lbl == 4]

            rng_k = np.random.default_rng(777)
            k_sub = z_sm[rng_k.choice(len(z_sm), size=250_000, replace=False)]
            sc = StandardScaler().fit(k_sub)
            sm_s = sc.transform(z_sm).astype(np.float32)
            hp_s = sc.transform(z_hp).astype(np.float32)
            hv_s = sc.transform(z_hv).astype(np.float32)

            centers, sigma = choose_centers_and_sigma(sc.transform(k_sub).astype(np.float32), m_centers, 0.90, rng_k, device)
            c_t32 = torch.from_numpy(centers).to(device, dtype=torch.float32)
            c_t64 = c_t32.to(torch.float64)
            k_mm = torch.exp(-torch.cdist(c_t64, c_t64).pow(2) / (2.0 * sigma ** 2)) + 1e-6 * torch.eye(m_centers, device=device, dtype=torch.float64)

            phi_sm = rbf_features_gpu(torch.from_numpy(sm_s).to(device), c_t32, sigma, chunk=131072)
            phi_hp = rbf_features_gpu(torch.from_numpy(hp_s).to(device), c_t32, sigma, chunk=131072)
            phi_hv = rbf_features_gpu(torch.from_numpy(hv_s).to(device), c_t32, sigma, chunk=131072)
            n_sm_tot = len(sm_s)

            for nd in nd_grid:
                nd_key = str(nd)
                if nd_key in m_res:
                    continue
                t0 = time.time()
                f_use = fracs if nd >= 100_000 else [0.0025, 0.0050]

                rng_n = np.random.default_rng(90_000 + nd)
                t_null = np.empty(n_cal + n_val, dtype=np.float64)
                for i in range(n_cal + n_val):
                    sel = rng_n.choice(n_sm_tot, size=n_r + nd, replace=False)
                    ir = torch.from_numpy(sel[:n_r]).to(device)
                    id_ = torch.from_numpy(sel[n_r:]).to(device)
                    t_null[i] = train_newton_gpu(phi_sm[ir], phi_sm[id_], k_mm, nd, n_r)

                t_c, t_v = t_null[:n_cal], t_null[n_cal:]
                thr_1e2 = order_stat_threshold(t_c, 1e-2)
                thr_1e3 = order_stat_threshold(t_c, 1e-3)
                mu0, sd0 = float(t_null.mean()), float(t_null.std())

                sig_dict = {"higgs_portal_v2": {}, "hidden_valley": {}}
                for sname, psig in [("higgs_portal_v2", phi_hp), ("hidden_valley", phi_hv)]:
                    for frac in f_use:
                        ns = max(int(round(frac * nd)), 1)
                        nb_keep = nd - ns
                        rng_s = np.random.default_rng(95_000 + nd + int(round(frac * 1_000_000)))
                        t_sig = np.empty(n_sig, dtype=np.float64)
                        for i in range(n_sig):
                            sel = rng_s.choice(n_sm_tot, size=n_r + nb_keep, replace=False)
                            ir = torch.from_numpy(sel[:n_r]).to(device)
                            ib = torch.from_numpy(sel[n_r:]).to(device)
                            isg = torch.from_numpy(rng_s.choice(len(psig), size=ns, replace=(ns > len(psig)))).to(device)
                            t_sig[i] = train_newton_gpu(phi_sm[ir], torch.cat([phi_sm[ib], psig[isg]], dim=0), k_mm, nd, n_r)

                        t_med = float(np.median(t_sig))
                        k1e2 = int((t_sig > thr_1e2).sum())
                        k1e3 = int((t_sig > thr_1e3).sum())
                        sig_dict[sname][f"{frac:.4f}"] = {
                            "n_sig": ns,
                            "t_median": t_med,
                            "snr": float((t_med - mu0) / max(sd0, 1e-6)),
                            "snr_q16": float((np.percentile(t_sig, 16) - mu0) / max(sd0, 1e-6)),
                            "snr_q84": float((np.percentile(t_sig, 84) - mu0) / max(sd0, 1e-6)),
                            "power_1e2": float(k1e2 / n_sig),
                            "power_1e2_ci95": list(clopper_pearson_ci(k1e2, n_sig)),
                            "power_1e3": float(k1e3 / n_sig),
                            "power_1e3_ci95": list(clopper_pearson_ci(k1e3, n_sig)),
                        }

                m_res[nd_key] = {
                    **m_centers_meta(n_r, m_centers),
                    "sigma": float(sigma),
                    "n_d": nd,
                    "null_mean": mu0,
                    "null_std": sd0,
                    "val_fpr_1e2": float((t_v > thr_1e2).mean()),
                    "val_fpr_1e3": float((t_v > thr_1e3).mean()),
                    "signals": sig_dict,
                    "elapsed_sec": time.time() - t0,
                }
                mtmp = m_json.with_name(f".{m_json.name}.tmp.{os.getpid()}")
                with open(mtmp, "w") as f:
                    json.dump(m_res, f, indent=2)
                os.replace(mtmp, m_json)

                with gpfs_lock(out_json):
                    merged = json.load(open(out_json)) if out_json.exists() else {}
                    merged[mname] = m_res
                    otmp = out_json.with_name(f".nd_scaling.tmp.{os.getpid()}.json")
                    with open(otmp, "w") as f:
                        json.dump(merged, f, indent=2)
                    os.replace(otmp, out_json)

                print(
                    f"[nd_scaling_v3] {mname:22s} N_D={nd:6d} | 0.25% HP SNR={sig_dict['higgs_portal_v2']['0.0025']['snr']:.2f} "
                    f"Pow(1e-2)={sig_dict['higgs_portal_v2']['0.0025']['power_1e2']:.2f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            del phi_sm, phi_hp, phi_hv
            torch.cuda.empty_cache()


def run_summarize_all_v3():
    """Aggregates carbon footprint logs + 3-seed D=64 variability + master v3 summary."""
    CARBON_V3_DIR.mkdir(parents=True, exist_ok=True)
    c_files = sorted(glob.glob(str(CARBON_V3_DIR / "*.json")))
    c_rows = []
    for cf in c_files:
        if Path(cf).name == "carbon_summary_v3.json":
            continue
        with open(cf) as f:
            c_rows.append(json.load(f))
    if c_rows:
        df_c = pd.DataFrame(c_rows).sort_values(["category", "task_id"])
        df_c.to_csv(CARBON_V3_DIR / "carbon_tasks_v3.csv", index=False)
        by_cat = df_c.groupby("category")[["gpu_hours", "gpu_energy_kwh", "total_facility_kwh", "co2e_kg_lbnl_0p21", "co2e_kg_us_camx_0p24"]].sum().reset_index()
        tot = {
            "n_logged_tasks": int(len(df_c)),
            "total_gpu_hours": float(df_c["gpu_hours"].sum()),
            "total_gpu_energy_kwh": float(df_c["gpu_energy_kwh"].sum()),
            "total_it_energy_kwh": float(df_c["it_energy_kwh"].sum()),
            "total_facility_pue1p2_kwh": float(df_c["total_facility_kwh"].sum()),
            "total_co2e_kg_lbnl_0p21": float(df_c["co2e_kg_lbnl_0p21"].sum()),
            "total_co2e_kg_us_camx_0p24": float(df_c["co2e_kg_us_camx_0p24"].sum()),
            "by_category": by_cat.to_dict("records"),
        }
        with open(CARBON_V3_DIR / "carbon_summary_v3.json", "w") as f:
            json.dump(tot, f, indent=2)
        print(f"[carbon_v3] Logged {tot['n_logged_tasks']} tasks: {tot['total_gpu_hours']:.2f} GPU-h, {tot['total_facility_pue1p2_kwh']:.3f} kWh, {tot['total_co2e_kg_lbnl_0p21']:.3f} kg CO2e (LBNL)", flush=True)


def run_figure_extras_v3(device: torch.device, logical_gpu: int = 0):
    """
    Computes 100% v3-native figure companion datasets on evaluation_pu0:
      1. Additive (N_B + N_S) rate+shape NPLM on D=64 representatives -> nplm_additive_v3.csv
      2. Calibration & signal t-distributions for ae_transformer_d32 -> ae_transformer_d32_cal_arrays_v3.npz
      3. Extended ZCA whitening on ae_mlp_d32, ae_transformer_d32, vqvae_code_d8, vqvae_quant_d8, ssl_tokens_d8
      4. Multiplicity-reweighted & (d0, z0)=0 impact-parameter masked 1% Higgs Portal NPLM controls -> physics_controls_v3.csv
    """
    from common import MLPEncoder, compute_event_summaries_np, raw6_to_vqvae6_np
    from phase2_prepare_and_extract import compute_handcrafted6_np, extract_set_transformer
    from vqvae_tracks import TrackVQVAE

    chk_dir = NPLM_V3_DIR / "checks"
    chk_dir.mkdir(parents=True, exist_ok=True)
    n_r, n_b = 500_000, 100_000
    m_centers = resolve_m_centers(n_r)

    with HardwareCarbonTracker("eval_figure_extras_v3", "nplm_controls", logical_gpu=logical_gpu, metadata={"m_centers": m_centers}):
        # 1. Additive rate+shape NPLM
        add_csv = chk_dir / "nplm_additive_v3.csv"
        if not _csv_done(add_csv, m_centers):
            add_rows = []
            for mname in ["ae_transformer_d64", RAW_SUMMARY_NAME, "ssl_kinematic_d64", "supcon_d64", "random_init_d64"]:
                fpath = EMBED_V3_DIR / f"{mname}.npz"
                if not fpath.exists():
                    continue
                data = np.load(fpath)
                basis = _prepare_basis_f32_gpu(data["z"].astype(np.float32), data["labels"], n_r, m_centers, 42, device)
                rng = np.random.default_rng(10_000)
                t_null = np.array([
                    train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], n_b, replace=False)).to(device)], basis["k_mm_f64"], n_b, n_r)
                    for _ in range(150)
                ], dtype=np.float64)
                mu0, sd0 = float(t_null.mean()), float(t_null.std())
                psig = basis["phi_sigs"][3]
                for frac in [0.005, 0.01, 0.025, 0.05]:
                    ns = int(round(frac * n_b))
                    t_sig = np.array([
                        train_newton_gpu(
                            basis["phi_ref"],
                            torch.cat([
                                basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], n_b, replace=False)).to(device)],
                                psig[torch.from_numpy(rng.choice(len(psig), ns, replace=False)).to(device)],
                            ], dim=0),
                            basis["k_mm_f64"], n_b, n_r,
                        )
                        for _ in range(80)
                    ], dtype=np.float64)
                    add_rows.append({"model": mname, "signal": "higgs_portal_v2", "frac": frac, "null_mean": mu0, "null_std": sd0, "t_median": float(np.median(t_sig)), "m_centers": m_centers})
            pd.DataFrame(add_rows).to_csv(add_csv, index=False)

        # 2. Calibration + signal t-arrays for ae_transformer_d32
        cal_npz = chk_dir / "ae_transformer_d32_cal_arrays_v3.npz"
        hs_j = NPLM_V3_DIR / "highstats_10k" / "ae_transformer_d32_highstats_10k.json"
        if cal_npz.exists() and ("m_centers" not in np.load(cal_npz).files or int(np.load(cal_npz)["m_centers"]) != m_centers):
            raise RuntimeError(f"{cal_npz} was computed with a different m_centers; use a new results root.")
        if not cal_npz.exists() and hs_j.exists():
            hs_d = json.load(open(hs_j))
            _check_cached_m(hs_j, hs_d, m_centers)
            t_10k = np.array(hs_d["null_t_sample_10k"], dtype=np.float64)
            data = np.load(EMBED_V3_DIR / "ae_transformer_d32.npz")
            basis = _prepare_basis_f32_gpu(data["z"].astype(np.float32), data["labels"], n_r, m_centers, 42, device)
            psig = basis["phi_sigs"][3]
            rng = np.random.default_rng(77_000)
            t_005 = np.array([
                train_newton_gpu(basis["phi_ref"], torch.cat([basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], 99_500, replace=False)).to(device)], psig[torch.from_numpy(rng.choice(len(psig), 500, replace=False)).to(device)]], dim=0), basis["k_mm_f64"], n_b, n_r)
                for _ in range(200)
            ])
            t_010 = np.array([
                train_newton_gpu(basis["phi_ref"], torch.cat([basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], 99_000, replace=False)).to(device)], psig[torch.from_numpy(rng.choice(len(psig), 1_000, replace=False)).to(device)]], dim=0), basis["k_mm_f64"], n_b, n_r)
                for _ in range(200)
            ])
            np.savez(cal_npz, t_cal=t_10k[:5000], t_val=t_10k[5000:], higgs_portal_v2_f0p005=t_005, higgs_portal_v2_f0p01=t_010, m_centers=np.int64(m_centers), n_r=np.int64(n_r))

        # 3. Extended ZCA whitening check
        zca_csv = chk_dir / "zca_whitening_ext_v3.csv"
        if not _csv_done(zca_csv, m_centers):
            zca_rows = []
            for mname in [RAW_SUMMARY_NAME, "phys_handcrafted_d6", "ae_mlp_d32", "ae_transformer_d32", "vqvae_code_d8", "vqvae_quant_d8", "ssl_tokens_d8", "ssl_tokens_d64", "ssl_kinematic_d64", "supcon_d64"]:
                fpath = EMBED_V3_DIR / f"{mname}.npz"
                if not fpath.exists():
                    continue
                data = np.load(fpath)
                for tmode in ["standard", "zca"]:
                    basis = _prepare_basis_f32_gpu(data["z"].astype(np.float32), data["labels"], n_r, m_centers, 42, device, transform_mode=tmode)
                    rng = np.random.default_rng(85_000)
                    t_null = np.array([train_newton_gpu(basis["phi_ref"], basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], n_b, replace=False)).to(device)], basis["k_mm_f64"], n_b, n_r) for _ in range(200)])
                    mu0, sd0 = float(t_null.mean()), float(t_null.std())
                    psig = basis["phi_sigs"][3]
                    t_sig = np.array([
                        train_newton_gpu(basis["phi_ref"], torch.cat([basis["phi_pool"][torch.from_numpy(rng.choice(basis["n_pool"], 99_000, replace=False)).to(device)], psig[torch.from_numpy(rng.choice(len(psig), 1_000, replace=False)).to(device)]], dim=0), basis["k_mm_f64"], n_b, n_r)
                        for _ in range(100)
                    ])
                    zca_rows.append({"model": mname, "transform": tmode, "signal": "higgs_portal_v2", "snr_1pct": float((np.median(t_sig) - mu0) / max(sd0, 1e-6)), "m_centers": m_centers})
            pd.DataFrame(zca_rows).to_csv(zca_csv, index=False)

        # 4. Multiplicity-reweighted & (d0, z0)=0 masked 1% Higgs Portal NPLM controls on v3 checkpoints!
        ctrl_csv = chk_dir / "physics_controls_v3.csv"
        if not _csv_done(ctrl_csv, m_centers):
            ev256 = load_events_v3(EVAL_PARQUET, max_tracks=256, sm_only=False)
            ev128 = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
            lbl = ev128["labels"]
            ntrk_all = ev256["lengths"]

            # Compute multiplicity-matching weights for HP (label==3) to match SM (labels 0,1,2) N_tracks distribution
            sm_nt = ntrk_all[np.isin(lbl, SM_LABELS)]
            hp_nt = ntrk_all[lbl == 3]
            max_nt = int(max(sm_nt.max(), hp_nt.max())) + 1
            p_sm = np.bincount(sm_nt, minlength=max_nt).astype(np.float64)
            p_hp = np.bincount(hp_nt, minlength=max_nt).astype(np.float64)
            p_sm /= p_sm.sum()
            p_hp = np.maximum(p_hp / p_hp.sum(), 1e-8)
            w_by_nt = p_sm / p_hp
            hp_weights = w_by_nt[hp_nt]
            hp_weights /= hp_weights.sum()

            # Build (d0, z0)=0 zeroed raw6 arrays for masked re-extraction & full H0 recalibration!
            raw6_256_z = ev256["raw6"].copy()
            raw6_256_z[:, :, 0:2] = 0.0
            raw6_128_z = ev128["raw6"].copy()
            raw6_128_z[:, :, 0:2] = 0.0
            del ev256

            with open(CKPT_V3_DIR / "physics_baselines" / f"scalers_{FS}.pkl", "rb") as f:
                bsc = pickle.load(f)
            assert bsc.get("feature_set") == FS, f"physics baseline scalers are for {bsc.get('feature_set')}, not {FS}"
            m256 = np.arange(256)[None, :] < ntrk_all[:, None]
            x256_z, m256 = raw6_to_input_np(raw6_256_z, m256, max_tracks=256)  # capped vq6, T=256, (d0, z0) = 0
            sum_z = bsc["sum_scaler"].transform(compute_event_summaries_np(x256_z, m256, scaler=bsc["trk_scaler_256"])).astype(np.float32)
            hc6_z = bsc["hc6_scaler"].transform(compute_handcrafted6_np(raw6_256_z, m256)).astype(np.float32)
            del raw6_256_z, x256_z, m256

            x128_z, m128 = raw6_to_input_np(raw6_128_z, ev128["mask"], max_tracks=128)  # capped vq6, T=128, (d0, z0) = 0

            masked_z_map = {
                RAW_SUMMARY_NAME: sum_z,
                "phys_handcrafted_d6": hc6_z,
            }
            mlp_enc = MLPEncoder(N_SUM, 256, 128, 32).to(device).eval()
            mlp_enc.load_state_dict(torch.load(CKPT_V3_DIR / "ae_mlp_d32" / "encoder.pt", map_location=device))
            with torch.no_grad():
                masked_z_map["ae_mlp_d32"] = mlp_enc(torch.from_numpy(sum_z).to(device)).cpu().numpy()

            for m_st, d_st in [("ae_transformer_d32", 32), ("ssl_kinematic_d64", 64), ("supcon_d64", 64)]:
                with open(CKPT_V3_DIR / m_st / "scaler.pkl", "rb") as f:
                    sc_m = pickle.load(f)
                enc = load_set_encoder_checked(torch.load(CKPT_V3_DIR / m_st / "encoder.pt", map_location=device), d_st, x128_z.shape[-1], device).eval()
                masked_z_map[m_st] = extract_set_transformer(enc, x128_z, m128, sc_m, device, max_t_cap=128)
            del x128_z

            # VQ-VAE & Token SSL on (d0, z0)=0
            vq_dir = CKPT_V3_DIR / "vqvae_v3"
            with open(vq_dir / "scaler.pkl", "rb") as f:
                vq_sc = pickle.load(f)
            vq_ck = torch.load(vq_dir / "vqvae_best.pt", map_location=device)
            vqvae = TrackVQVAE(**vq_ck["cfg"]).to(device).eval()
            vqvae.load_state_dict(vq_ck["state_dict"])
            tok_enc8 = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=8).to(device).eval()
            tok_enc8.load_state_dict(torch.load(CKPT_V3_DIR / "ssl_tokens_d8" / "encoder.pt", map_location=device))
            tok_enc64 = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=64).to(device).eval()
            tok_enc64.load_state_dict(torch.load(CKPT_V3_DIR / "ssl_tokens_d64" / "encoder.pt", map_location=device))

            vq6_z, mvq = raw6_to_vqvae6_np(raw6_128_z, m128, max_tracks_vq=128)
            vmean = vq_sc.mean_.astype(np.float32).reshape(1, 1, 6)
            vscale = vq_sc.scale_.astype(np.float32).reshape(1, 1, 6)
            zq8_l, zt8_l, zt64_l = [], [], []
            with torch.no_grad():
                for st in range(0, len(vq6_z), 2048):
                    en = min(st + 2048, len(vq6_z))
                    mb = mvq[st:en]
                    mt = max(int(mb.sum(axis=1).max()), 1)
                    xb = ((vq6_z[st:en, :mt, :] - vmean) / vscale).astype(np.float32)
                    xb[~mb[:, :mt]] = 0.0
                    xt = torch.from_numpy(xb).to(device)
                    mt_t = torch.from_numpy(mb[:, :mt]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ze = vqvae.encode(xt, mt_t).float()
                    zq, idx, _, _, _ = vqvae.vq(ze, mt_t)
                    mf = mt_t.unsqueeze(-1).float()
                    zq8_l.append(((zq * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)).cpu().numpy())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        zt8_l.append(tok_enc8(idx.clamp(min=0), mt_t).float().cpu().numpy())
                        zt64_l.append(tok_enc64(idx.clamp(min=0), mt_t).float().cpu().numpy())
            masked_z_map["vqvae_quant_d8"] = np.concatenate(zq8_l, axis=0)
            masked_z_map["ssl_tokens_d8"] = np.concatenate(zt8_l, axis=0)
            masked_z_map["ssl_tokens_d64"] = np.concatenate(zt64_l, axis=0)
            del raw6_128_z, vq6_z

            ctrl_rows = []
            for mname, z_masked in masked_z_map.items():
                z_unmod = np.load(EMBED_V3_DIR / f"{mname}.npz")["z"].astype(np.float32)
                # Unmodified + N_trk-reweighted on unmod basis
                b_u = _prepare_basis_f32_gpu(z_unmod, lbl, n_r, m_centers, 42, device)
                rng = np.random.default_rng(61_000)
                t0_u = np.array([train_newton_gpu(b_u["phi_ref"], b_u["phi_pool"][torch.from_numpy(rng.choice(b_u["n_pool"], n_b, replace=False)).to(device)], b_u["k_mm_f64"], n_b, n_r) for _ in range(200)])
                mu_u, sd_u = float(t0_u.mean()), float(t0_u.std())
                psig_u = b_u["phi_sigs"][3]
                t_unmod = np.array([
                    train_newton_gpu(b_u["phi_ref"], torch.cat([b_u["phi_pool"][torch.from_numpy(rng.choice(b_u["n_pool"], 99_000, replace=False)).to(device)], psig_u[torch.from_numpy(rng.choice(len(psig_u), 1_000, replace=False)).to(device)]], dim=0), b_u["k_mm_f64"], n_b, n_r)
                    for _ in range(100)
                ])
                t_ntrk = np.array([
                    train_newton_gpu(b_u["phi_ref"], torch.cat([b_u["phi_pool"][torch.from_numpy(rng.choice(b_u["n_pool"], 99_000, replace=False)).to(device)], psig_u[torch.from_numpy(rng.choice(len(psig_u), 1_000, replace=False, p=hp_weights)).to(device)]], dim=0), b_u["k_mm_f64"], n_b, n_r)
                    for _ in range(100)
                ])

                # Full H0 recalibration on (d0, z0)=0 masked embeddings!
                b_m = _prepare_basis_f32_gpu(z_masked, lbl, n_r, m_centers, 42, device)
                rng_m = np.random.default_rng(62_000)
                t0_m = np.array([train_newton_gpu(b_m["phi_ref"], b_m["phi_pool"][torch.from_numpy(rng_m.choice(b_m["n_pool"], n_b, replace=False)).to(device)], b_m["k_mm_f64"], n_b, n_r) for _ in range(200)])
                mu_m, sd_m = float(t0_m.mean()), float(t0_m.std())
                psig_m = b_m["phi_sigs"][3]
                t_msk = np.array([
                    train_newton_gpu(b_m["phi_ref"], torch.cat([b_m["phi_pool"][torch.from_numpy(rng_m.choice(b_m["n_pool"], 99_000, replace=False)).to(device)], psig_m[torch.from_numpy(rng_m.choice(len(psig_m), 1_000, replace=False)).to(device)]], dim=0), b_m["k_mm_f64"], n_b, n_r)
                    for _ in range(100)
                ])
                ctrl_rows.append({
                    "model": mname,
                    "m_centers": m_centers,
                    "snr_unmodified": float((np.median(t_unmod) - mu_u) / max(sd_u, 1e-6)),
                    "snr_ntrk_matched": float((np.median(t_ntrk) - mu_u) / max(sd_u, 1e-6)),
                    "snr_d0z0_masked": float((np.median(t_msk) - mu_m) / max(sd_m, 1e-6)),
                })
                print(f"[controls_v3] {mname:24s} | unmod={ctrl_rows[-1]['snr_unmodified']:.2f} | ntrk={ctrl_rows[-1]['snr_ntrk_matched']:.2f} | d0z0=0={ctrl_rows[-1]['snr_d0z0_masked']:.2f}", flush=True)
            pd.DataFrame(ctrl_rows).to_csv(ctrl_csv, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=str, required=True, choices=[
        "probes",
        "scratch_only",
        "tokens_scratch_only",
        "lpft",
        "nplm_sweep",
        "nplm_highstats",
        "nplm_checks",
        "nd_scaling",
        "figure_extras",
        "summarize_all",
    ])
    parser.add_argument("--shard", type=str, default=None, help="e.g. 0/2 or 1/2")
    parser.add_argument("--models", type=str, nargs="*", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--m-centers", type=int, default=None,
                        help="override the number of NPLM Nystrom centres (default ceil(sqrt(N_R)): 708 at N_R=500k, 1000 at N_R=1e6)")
    parser.add_argument("--lpft-families", type=str, nargs="*", default=None, choices=["ssl_kinematic", "ssl_tokens"],
                        help="LP-FT families to run (default both); ssl_tokens is unchanged by the v4 input change")
    add_results_root_arg(parser)
    args = parser.parse_args()
    require_explicit_results_root()
    global M_CENTERS_OVERRIDE
    M_CENTERS_OVERRIDE = args.m_centers
    print(f"[v4] results root = {RESULTS_BASE} | input feature set = {FS} | M = {resolve_m_centers(500_000)} at N_R=500k, "
          f"{resolve_m_centers(1_000_000)} at N_R=1e6", flush=True)

    device = torch.device(f"cuda:{args.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    if args.step == "probes":
        run_paired_probes_v3(device, logical_gpu=args.gpu, models_filter=args.models)
    elif args.step == "scratch_only":
        run_scratch_curves_v3(device, logical_gpu=args.gpu, token_mode=False)
    elif args.step == "tokens_scratch_only":
        run_scratch_curves_v3(device, logical_gpu=args.gpu, token_mode=True)
    elif args.step == "lpft":
        run_lpft_curves_v3(device, logical_gpu=args.gpu, families=args.lpft_families)
    elif args.step == "nplm_sweep":
        run_nplm_sweep_v3(device, logical_gpu=args.gpu, shard=args.shard, models_filter=args.models)
    elif args.step == "nplm_highstats":
        run_nplm_highstats_v3(device, logical_gpu=args.gpu, shard=args.shard, models_filter=args.models)
    elif args.step == "nplm_checks":
        run_nplm_checks_v3(device, logical_gpu=args.gpu)
    elif args.step == "nd_scaling":
        run_nd_scaling_v3(device, logical_gpu=args.gpu, models_filter=args.models)
    elif args.step == "figure_extras":
        run_figure_extras_v3(device, logical_gpu=args.gpu)
    elif args.step == "summarize_all":
        run_summarize_all_v3()


if __name__ == "__main__":
    main()
