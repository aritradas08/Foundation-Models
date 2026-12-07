#!/usr/bin/env python3
"""
v3_train_suite.py: Resumable, carbon-instrumented GPU pretraining & extraction suite
for the v3 unified ColliderML paper sprint across D in {2, 4, 8, 16, 32, 64} on Aritra's
1.5M SM pretraining / 1.694M evaluation split.

Tasks:
  - prepare_caches: Build streaming caches, verify 0 SM overlap, extract 4 physics baselines + random_init_d{2..64}
  - train_vqvae: Train leak-free SM-only ContextualTrackVQVAE (K=8192, model_dim=128, code_dim=8, 30 ep),
                 cache train/eval VQ tokens, extract vqvae_{encoder_d128,code_d8,quant_d8}, & run fidelity audit
  - train_supcon: Train standardized T=128 8L/8H Pre-LN SetTransformer SupCon (D in {2..64}, proj_out=64 or 2)
  - train_ssl_kinematic: Train continuous kinematic SSL (D in {2..64}, proj_out=64 or 2, drop control, extra seeds; --ssl-aug jitter|jitter_boost; default jitter_boost)
  - train_ae_transformer: Train T=128 8L/8H Pre-LN SetTransformer 24-D summary bottleneck AE (D in {2..64})
  - train_ae_mlp: Train 24-D summary MLP AE (D in {2..64})
  - train_ssl_tokens: Train T=128 8L/8H TokenSetTransformerEncoder SSL over leak-free VQ-VAE tokens (D in {2..64} + seeds)
  - train_supervised_3level: Train direct end-to-end 3-SM classifiers on {vq6 (capped), ze, tokens} under identical 8L/8H backbone

v4 input change (2026-12-04): every continuous model reads the six tokeniser features
vq6cap = [symlog d0, symlog z0, ln pT, eta, cos dphi, sin dphi] (dphi to the leading track) computed
after the 7 TeV momentum cap (common.raw6_to_input_np). Derived caches and scalers carry the feature-set
name in their file names. Pass --results-root (or FM_RESULTS_BASE) to write to a new root.
"""
from __future__ import annotations

import argparse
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
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "Tokenization-scripts" / "scripts"))

from evaluate_vqvae_fidelity import compute_codebook_stats, inv_symlog, metric_1d
from phase2_prepare_and_extract import compute_handcrafted6_np, extract_set_transformer
from pretrain_ssl_contrastive_tokens import TokenSetTransformerEncoder
from train_and_extract import simclr_nt_xent_loss
from v3_common import (
    AEDecoder,
    CACHE_V3_DIR,
    CKPT_V3_DIR,
    DIMS_V3,
    EMBED_V3_DIR,
    EVAL_PARQUET,
    FID_V3_DIR,
    HardwareCarbonTracker,
    INPUT_FEATURE_SET,
    MLPEncoder,
    N_TRACK_FEATS,
    P_CAP_GEV,
    PROCESS_NAMES_V3,
    ProjectionHead,
    SM_LABELS,
    SSL_AUG_MODES,
    SetTransformerEncoder,
    TRAIN_PARQUET,
    add_results_root_arg,
    require_explicit_results_root,
    augment_batch_vq6_torch,
    cap_raw6_beam_energy_np,
    claim_task_nonblocking,
    compute_event_summaries_np,
    feature_set_tag,
    fit_track_scaler,
    gpfs_lock,
    load_events_v3,
    raw6_to_input_np,
    raw6_to_vqvae6_np,
    save_v3_embedding,
    set_seed,
    verify_zero_sm_overlap,
)
from vqvae_tracks import TrackVQVAE


VQVAE_CFG_V3 = {
    "codebook_size": 8192,
    "code_dim": 8,
    "model_dim": 128,
    "n_heads": 8,
    "n_layers": 4,
    "ffn_dim": 512,
    "dropout": 0.0,
    "feature_weights": [2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
}


def supervised_simclr_loss_gpu(p_norm: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    B = p_norm.shape[0]
    sim = torch.matmul(p_norm, p_norm.T) / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(B, dtype=torch.bool, device=p_norm.device)
    exp_sim = torch.exp(sim).masked_fill(self_mask, 0.0)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
    lbl = labels.view(-1, 1)
    pos_mask = (lbl == lbl.T) & (~self_mask)
    n_pos = pos_mask.sum(dim=1)
    valid = n_pos > 0
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / n_pos[valid].float()
    return -mean_log_pos.mean()


# ---- v4 file names: every derived cache / scaler carries the feature-set name ----
FS = feature_set_tag()
N_SUM = 4 * N_TRACK_FEATS  # 24 for vq6cap
RAW_SUMMARY_NAME = f"raw_summary_d{N_SUM}"
PCA_SUMMARY_NAME = "pca_summary_d8"


def shared_scaler_path() -> Path:
    return CKPT_V3_DIR / f"shared_trk_scaler_mt128_{FS}.pkl"


def physics_baseline_scalers_path() -> Path:
    return CKPT_V3_DIR / "physics_baselines" / f"scalers_{FS}.pkl"


def train_sum256_cache_path() -> Path:
    return CACHE_V3_DIR / f"train_sm_mt256_sum{N_SUM}_{FS}_scaled.npz"


def train_sum128_target_cache_paths() -> tuple[Path, Path]:
    return (
        CACHE_V3_DIR / f"train_sm_mt128_sum{N_SUM}_{FS}_scaled.npz",
        CACHE_V3_DIR / f"train_sm_mt128_sum{N_SUM}_{FS}_tgt_scaler.pkl",
    )


def _atomic_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _scaled_input(x: np.ndarray, m: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """In-place standardisation of an (N, T, F) input with a per-feature scaler; padding set to 0."""
    F_in = x.shape[-1]
    assert len(scaler.mean_) == F_in, f"scaler has {len(scaler.mean_)} features, input has {F_in}"
    x -= scaler.mean_.astype(np.float32).reshape(1, 1, F_in)
    x /= scaler.scale_.astype(np.float32).reshape(1, 1, F_in)
    x[~m] = 0.0
    return x


def run_prepare_caches_and_baselines(device: torch.device, logical_gpu: int = 0, force: bool = False):
    verify_zero_sm_overlap()
    with HardwareCarbonTracker("prepare_caches_and_baselines", "data_and_baselines", logical_gpu=logical_gpu):
        # 1. Build T=128 caches (used by all set-level models & VQ-VAE) and T=256 caches (full-event physics summaries)
        tr128 = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
        ev128 = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
        del tr128

        tr256 = load_events_v3(TRAIN_PARQUET, max_tracks=256, sm_only=True)
        ev256 = load_events_v3(EVAL_PARQUET, max_tracks=256, sm_only=False)

        EMBED_V3_DIR.mkdir(parents=True, exist_ok=True)
        CKPT_V3_DIR.mkdir(parents=True, exist_ok=True)
        with gpfs_lock(EMBED_V3_DIR / f"{RAW_SUMMARY_NAME}.npz"):
            if force or not (EMBED_V3_DIR / f"{RAW_SUMMARY_NAME}.npz").exists():
                print(f"[v4] Computing deterministic zero-NN physics baselines on {FS} (T=256, fit strictly on training_pu0 SM)...", flush=True)
                x_pre256, m_pre256 = raw6_to_input_np(tr256["raw6"], tr256["mask"], max_tracks=256)
                trk_scaler_256 = fit_track_scaler(x_pre256, m_pre256)
                sum_pre = compute_event_summaries_np(x_pre256, m_pre256, scaler=trk_scaler_256)
                del x_pre256
                assert sum_pre.shape[1] == N_SUM
                sum_scaler = StandardScaler().fit(sum_pre)
                sum_pre_s = sum_scaler.transform(sum_pre).astype(np.float32)

                pca8 = PCA(n_components=8, random_state=42).fit(sum_pre_s)
                pca8_scaler = StandardScaler().fit(pca8.transform(sum_pre_s))

                # Handcrafted baselines are unchanged (raw pT, phi, d0; decision C); recomputed deterministically.
                hc6_pre = compute_handcrafted6_np(tr256["raw6"], tr256["mask"])
                hc6_scaler = StandardScaler().fit(hc6_pre)
                mult1_scaler = StandardScaler().fit(hc6_pre[:, 0:1])

                _atomic_pickle({
                    "feature_set": FS,
                    "n_track_feats": N_TRACK_FEATS,
                    "trk_scaler_256": trk_scaler_256,
                    "sum_scaler": sum_scaler,
                    "pca8": pca8,
                    "pca8_scaler": pca8_scaler,
                    "hc6_scaler": hc6_scaler,
                    "mult1_scaler": mult1_scaler,
                }, physics_baseline_scalers_path())

                _atomic_savez(train_sum256_cache_path(), sum_s=sum_pre_s, labels=tr256["labels"], feature_set=np.array(FS))
                del sum_pre, sum_pre_s, hc6_pre

                x_ev256, m_ev256 = raw6_to_input_np(ev256["raw6"], ev256["mask"], max_tracks=256)
                sum_ev_s = sum_scaler.transform(compute_event_summaries_np(x_ev256, m_ev256, scaler=trk_scaler_256)).astype(np.float32)
                del x_ev256
                pca8_ev_s = pca8_scaler.transform(pca8.transform(sum_ev_s)).astype(np.float32)

                prov_fs = {"family": "physics_baseline", "max_t": 256, "input_feature_set": FS, "p_cap_gev": P_CAP_GEV}
                save_v3_embedding(RAW_SUMMARY_NAME, sum_ev_s, ev256, dict(prov_fs))
                save_v3_embedding(PCA_SUMMARY_NAME, pca8_ev_s, ev256, {
                    **prov_fs, "pca_explained_var_sum": float(pca8.explained_variance_ratio_.sum())
                })
                hc_names = ["phys_handcrafted_d6", "mult_only_d1"]
                if force or not all((EMBED_V3_DIR / f"{n}.npz").exists() for n in hc_names):
                    hc6_ev = compute_handcrafted6_np(ev256["raw6"], ev256["mask"])
                    hc6_ev_s = hc6_scaler.transform(hc6_ev).astype(np.float32)
                    mult1_ev_s = mult1_scaler.transform(hc6_ev[:, 0:1]).astype(np.float32)
                    if force or not (EMBED_V3_DIR / "phys_handcrafted_d6.npz").exists():
                        save_v3_embedding("phys_handcrafted_d6", hc6_ev_s, ev256, {"family": "physics_baseline", "max_t": 256})
                    if force or not (EMBED_V3_DIR / "mult_only_d1.npz").exists():
                        save_v3_embedding("mult_only_d1", mult1_ev_s, ev256, {"family": "physics_baseline", "max_t": 256})

        del tr256, ev256

        # 2. Shared track scaler on capped vq6 (T=128) + random_init_d{2,4,8,16,32,64}
        with gpfs_lock(EMBED_V3_DIR / "random_init_d64.npz"):
            if force or not (EMBED_V3_DIR / "random_init_d64.npz").exists():
                tr128 = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
                trk_scaler_128 = _load_shared_trk_scaler_128(tr128, force=force)
                del tr128

                x_ev128, m_ev128 = raw6_to_input_np(ev128["raw6"], ev128["mask"], max_tracks=128)
                for d in DIMS_V3:
                    rname = f"random_init_d{d}"
                    if not force and (EMBED_V3_DIR / f"{rname}.npz").exists():
                        continue
                    set_seed(900 + d)
                    enc = SetTransformerEncoder(in_dim=N_TRACK_FEATS, latent_dim=d, norm_first=True, activation="gelu", use_out_norm=True).to(device)
                    z_rand = extract_set_transformer(enc, x_ev128, m_ev128, trk_scaler_128, device, max_t_cap=128)
                    save_v3_embedding(rname, z_rand, ev128, {"family": "random_init", "max_t": 128, "input_feature_set": FS, "p_cap_gev": P_CAP_GEV})


def _load_shared_trk_scaler_128(tr128: dict[str, np.ndarray], force: bool = False) -> StandardScaler:
    """Shared per-track scaler on capped vq6 at T=128 over all training SM tracks (supcon, ssl_kinematic, ae_transformer, random_init)."""
    p = shared_scaler_path()
    if p.exists() and not force:
        with open(p, "rb") as f:
            sc = pickle.load(f)
        assert len(sc.mean_) == N_TRACK_FEATS, f"{p} has {len(sc.mean_)} features, expected {N_TRACK_FEATS}"
        return sc
    CKPT_V3_DIR.mkdir(parents=True, exist_ok=True)
    with gpfs_lock(p):
        if p.exists() and not force:
            with open(p, "rb") as f:
                return pickle.load(f)
        x, m = raw6_to_input_np(tr128["raw6"], tr128["mask"], max_tracks=128)
        sc = fit_track_scaler(x, m)
        del x
        _atomic_pickle(sc, p)
    return sc


def run_train_vqvae(device: torch.device, logical_gpu: int = 0, epochs: int = 30, batch_size: int = 512, force: bool = False):
    save_dir = CKPT_V3_DIR / "vqvae_v3"
    save_dir.mkdir(parents=True, exist_ok=True)
    done_flag = EMBED_V3_DIR / "vqvae_quant_d8.npz"
    tok_ev_cache = CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz"
    if not force and (save_dir / "vqvae_best.pt").exists() and done_flag.exists() and tok_ev_cache.exists():
        print("[vqvae_v3] Already trained, extracted, and audited — skipping.", flush=True)
        return

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    vq6_all, mask_all = raw6_to_vqvae6_np(tr_data["raw6"], tr_data["mask"], max_tracks_vq=128)
    n_events = len(tr_data["labels"])
    del tr_data

    rng = np.random.default_rng(0)
    perm_ev = rng.permutation(n_events)
    n_val = int(0.10 * n_events)
    val_ev = np.sort(perm_ev[:n_val])
    train_ev = np.sort(perm_ev[n_val:])

    scaler_path = save_dir / "scaler.pkl"
    if scaler_path.exists() and not force:
        with open(scaler_path, "rb") as f:
            vq_scaler = pickle.load(f)
    else:
        vq_scaler = StandardScaler().fit(vq6_all[train_ev][mask_all[train_ev]])
        with open(scaler_path, "wb") as f:
            pickle.dump(vq_scaler, f)
        np.savez(save_dir / "split.npz", train_ev=train_ev, val_ev=val_ev)

    mean_np = vq_scaler.mean_.astype(np.float32).reshape(1, 1, 6)
    scale_np = vq_scaler.scale_.astype(np.float32).reshape(1, 1, 6)

    if force or not (save_dir / "vqvae_best.pt").exists():
        set_seed(0)
        x_scaled = ((vq6_all - mean_np) / scale_np).astype(np.float32)
        x_scaled[~mask_all] = 0.0

        x_tr_gpu = torch.from_numpy(x_scaled[train_ev]).to(device)
        m_tr_gpu = torch.from_numpy(mask_all[train_ev]).to(device)
        len_tr_gpu = m_tr_gpu.sum(dim=1)

        x_va_gpu = torch.from_numpy(x_scaled[val_ev]).to(device)
        m_va_gpu = torch.from_numpy(mask_all[val_ev]).to(device)
        len_va_gpu = m_va_gpu.sum(dim=1)
        del x_scaled

        vqvae = TrackVQVAE(**VQVAE_CFG_V3).to(device)
        opt = torch.optim.AdamW([p for p in vqvae.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-5)
        steps_per_ep = len(train_ev) // batch_size
        total_steps = epochs * steps_per_ep
        warmup_steps = 500
        lr_fn = lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(total_steps, 1))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        resume_path = save_dir / "resume_ckpt.pt"
        start_ep = 1
        best_val = float("inf")
        best_sd = None
        history = []
        prior_sec, prior_j = 0.0, 0.0
        if resume_path.exists() and not force:
            rc = torch.load(resume_path, map_location=device)
            vqvae.load_state_dict(rc["model"])
            opt.load_state_dict(rc["opt"])
            sched.load_state_dict(rc["sched"])
            start_ep = int(rc["epoch"]) + 1
            best_val = float(rc["best_val"])
            best_sd = rc["best_sd"]
            history = rc["history"]
            prior_sec = float(rc.get("wall_sec", 0.0))
            prior_j = float(rc.get("gpu_joules", 0.0))
            print(f"[vqvae_v3] Resuming from epoch {start_ep}/{epochs}...", flush=True)

        with HardwareCarbonTracker(
            "train_vqvae_k8192", "pretrain_tokenizer", logical_gpu=logical_gpu,
            metadata={"epochs": epochs, "codebook_size": 8192, "n_train_sm": int(len(train_ev))},
            prior_wall_sec=prior_sec, prior_gpu_joules=prior_j,
        ) as tracker:
            for epoch in range(start_ep, epochs + 1):
                t0 = time.time()
                vqvae.train()
                vqvae.vq.allow_replace = epoch <= int(0.7 * epochs)
                perm = torch.randperm(len(train_ev), device=device)
                sum_rec, sum_com, sum_ppl = 0.0, 0.0, 0.0

                for step in range(steps_per_ep):
                    idx = perm[step * batch_size : (step + 1) * batch_size]
                    mt = max(int(len_tr_gpu[idx].max().item()), 1)
                    xb = x_tr_gpu[idx, :mt, :]
                    mb = m_tr_gpu[idx, :mt]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = vqvae.encoder(vqvae.enc_in(xb), src_key_padding_mask=~mb)
                        ze = vqvae.enc_out(h)
                    zq, _, commit, _, ppl = vqvae.vq(ze.float(), mb)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        xr = vqvae.decode(zq.to(xb.dtype), mb)
                        recon = vqvae.recon_error(xr.float(), xb)[mb].mean()
                    loss = recon + 1.0 * commit

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(vqvae.parameters(), 1.0)
                    opt.step()
                    sched.step()

                    sum_rec += float(recon.item())
                    sum_com += float(commit.item())
                    sum_ppl += float(ppl.item())

                # Validation pass
                vqvae.eval()
                val_rec_sum, val_n = 0.0, 0
                with torch.no_grad():
                    for st in range(0, len(val_ev), 1024):
                        en = min(st + 1024, len(val_ev))
                        mt = max(int(len_va_gpu[st:en].max().item()), 1)
                        xb = x_va_gpu[st:en, :mt, :]
                        mb = m_va_gpu[st:en, :mt]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ze = vqvae.encode(xb, mb)
                        zq, _, _, _, _ = vqvae.vq(ze.float(), mb)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            xr = vqvae.decode(zq.to(xb.dtype), mb)
                        r_err = vqvae.recon_error(xr.float(), xb)[mb]
                        val_rec_sum += float(r_err.sum().item())
                        val_n += int(r_err.numel())
                val_loss = val_rec_sum / max(val_n, 1)
                dt = time.time() - t0
                history.append({
                    "epoch": epoch,
                    "train_recon": sum_rec / steps_per_ep,
                    "train_commit": sum_com / steps_per_ep,
                    "train_ppl": sum_ppl / steps_per_ep,
                    "val_recon": val_loss,
                    "sec": dt,
                })
                if val_loss < best_val:
                    best_val = val_loss
                    best_sd = {k: v.detach().cpu().clone() for k, v in vqvae.state_dict().items()}
                    torch.save({"state_dict": best_sd, "cfg": VQVAE_CFG_V3, "epoch": epoch, "val_loss": best_val}, save_dir / "vqvae_best.pt")

                cur_sec, cur_j = tracker.snapshot_delta()
                torch.save({
                    "epoch": epoch, "model": vqvae.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best_val": best_val, "best_sd": best_sd,
                    "history": history, "wall_sec": cur_sec, "gpu_joules": cur_j,
                }, resume_path)
                print(f"[vqvae_v3] Epoch {epoch:02d}/{epochs}: train_rec={sum_rec/steps_per_ep:.5f}, val_rec={val_loss:.5f}, ppl={sum_ppl/steps_per_ep:.1f} ({dt:.1f}s)", flush=True)

            pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)
            del x_tr_gpu, m_tr_gpu, x_va_gpu, m_va_gpu
            torch.cuda.empty_cache()

    # Load best VQ-VAE & cache tokens + extract poolings + compute fidelity
    ckpt = torch.load(save_dir / "vqvae_best.pt", map_location=device)
    vqvae = TrackVQVAE(**ckpt["cfg"]).to(device)
    vqvae.load_state_dict(ckpt["state_dict"])
    vqvae.eval()

    # Cache training SM tokens (for fast TokenTransformer supervised / scratch / SSL)
    tok_tr_cache = CACHE_V3_DIR / "train_sm_vq_tokens_v3.npz"
    if force or not tok_tr_cache.exists():
        print("[vqvae_v3] Caching training_pu0 SM VQ tokens...", flush=True)
        tok_tr = np.full((n_events, 128), -1, dtype=np.int16)
        with torch.no_grad():
            for st in range(0, n_events, 2048):
                en = min(st + 2048, n_events)
                mb = mask_all[st:en]
                mt = max(int(mb.sum(axis=1).max()), 1)
                mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                xb = ((vq6_all[st:en, :mt, :] - mean_np) / scale_np).astype(np.float32)
                xb[~mb[:, :mt]] = 0.0
                xt = torch.from_numpy(xb).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ze = vqvae.encode(xt, mb_t)
                _, idx, _, _, _ = vqvae.vq(ze.float(), mb_t)
                tok_tr[st:en, :mt] = idx.cpu().numpy().astype(np.int16)
        tmp = tok_tr_cache.with_name(f".train_tok.tmp.{os.getpid()}.npz")
        np.savez(tmp, tokens=tok_tr, mask=mask_all)
        os.replace(tmp, tok_tr_cache)
    del vq6_all, mask_all

    # Extract evaluation_pu0 VQ tokens + poolings + fidelity
    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    vq6_ev, mask_ev = raw6_to_vqvae6_np(ev_data["raw6"], ev_data["mask"], max_tracks_vq=128)
    N_ev = len(ev_data["labels"])
    z_enc128, z_pre8, z_quant8 = [], [], []
    tok_ev = np.full((N_ev, 128), -1, dtype=np.int16)

    with torch.no_grad():
        for st in range(0, N_ev, 2048):
            en = min(st + 2048, N_ev)
            mb = mask_ev[st:en]
            mt = max(int(mb.sum(axis=1).max()), 1)
            mb_s = mb[:, :mt]
            xb = ((vq6_ev[st:en, :mt, :] - mean_np) / scale_np).astype(np.float32)
            xb[~mb_s] = 0.0
            xt = torch.from_numpy(xb).to(device)
            mt_t = torch.from_numpy(mb_s).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = vqvae.encoder(vqvae.enc_in(xt), src_key_padding_mask=~mt_t)
                h_norm = vqvae.enc_out[0](h).float()
                ze = vqvae.enc_out[1](h_norm.to(h.dtype)).float()
            zq, idx, _, _, _ = vqvae.vq(ze, mt_t)

            mf = mt_t.unsqueeze(-1).float()
            denom = mf.sum(dim=1).clamp(min=1.0)
            z_enc128.append(((h_norm * mf).sum(dim=1) / denom).cpu().numpy())
            z_pre8.append(((ze * mf).sum(dim=1) / denom).cpu().numpy())
            z_quant8.append(((zq * mf).sum(dim=1) / denom).cpu().numpy())
            tok_ev[st:en, :mt] = idx.cpu().numpy().astype(np.int16)

    tmp_ev = tok_ev_cache.with_name(f".eval_tok.tmp.{os.getpid()}.npz")
    np.savez(tmp_ev, tokens=tok_ev, mask=mask_ev)
    os.replace(tmp_ev, tok_ev_cache)

    save_v3_embedding("vqvae_encoder_d128", np.concatenate(z_enc128, axis=0), ev_data, {"family": "vqvae_pooling", "max_t": 128, "pooling": "h_norm"})
    save_v3_embedding("vqvae_code_d8", np.concatenate(z_pre8, axis=0), ev_data, {"family": "vqvae_pooling", "max_t": 128, "pooling": "pre_vq_ze"})
    save_v3_embedding("vqvae_quant_d8", np.concatenate(z_quant8, axis=0), ev_data, {"family": "vqvae_pooling", "max_t": 128, "pooling": "post_vq_zq"})

    # VQ-VAE Fidelity & Displaced-Tail Recall Audit on evaluation_pu0
    FID_V3_DIR.mkdir(parents=True, exist_ok=True)
    labels_ev = ev_data["labels"]
    rng_f = np.random.default_rng(42)
    sel_idx = np.sort(np.concatenate([
        rng_f.choice(np.where(labels_ev == c)[0], size=min(20_000, int((labels_ev == c).sum())), replace=False)
        for c in sorted(PROCESS_NAMES_V3.keys())
    ]))
    vq_sub_t = vq6_ev[sel_idx]
    m_sub = mask_ev[sel_idx]
    lbl_sub = labels_ev[sel_idx]
    phi_lead_sub = ev_data["raw6"][sel_idx, 0:1, 4]
    vq_sub_r = np.zeros_like(vq_sub_t)
    codes_sub = tok_ev[sel_idx].astype(np.int32)

    with torch.no_grad():
        for st in range(0, len(sel_idx), 1024):
            en = min(st + 1024, len(sel_idx))
            mb = m_sub[st:en]
            xb = ((vq_sub_t[st:en] - mean_np) / scale_np).astype(np.float32)
            xb[~mb] = 0.0
            xt = torch.from_numpy(xb).to(device)
            mt_t = torch.from_numpy(mb).to(device)
            xh_s, _, _, _, _, _ = vqvae(xt, mt_t)
            xh = xh_s.cpu().numpy() * scale_np + mean_np
            xh[~mb] = 0.0
            vq_sub_r[st:en] = xh

    sm_ev_m = np.isin(lbl_sub, SM_LABELS)
    cb_stats = {"SM_combined": compute_codebook_stats(codes_sub[sm_ev_m], m_sub[sm_ev_m], 8192)}
    for c, pname in PROCESS_NAMES_V3.items():
        cm = lbl_sub == c
        cb_stats[pname] = compute_codebook_stats(codes_sub[cm], m_sub[cm], 8192)

    t_sm = vq_sub_t[sm_ev_m][m_sub[sm_ev_m]]
    r_sm = vq_sub_r[sm_ev_m][m_sub[sm_ev_m]]
    fnames = ["symlog_d0", "symlog_z0", "log_pt", "eta", "cos_dphi", "sin_dphi"]
    trk_metrics = {fn: metric_1d(t_sm[:, i], r_sm[:, i]) for i, fn in enumerate(fnames)}
    dphi_t = np.arctan2(t_sm[:, 5], t_sm[:, 4])
    dphi_r = np.arctan2(r_sm[:, 5], r_sm[:, 4])
    trk_metrics["derived_dphi_atan2"] = metric_1d(dphi_t, dphi_r)

    # Event-level derived observables on SM
    pt_t_ev = np.where(m_sub[sm_ev_m], np.exp(np.clip(vq_sub_t[sm_ev_m, :, 2], -10, 10)), 0.0)
    pt_r_ev = np.where(m_sub[sm_ev_m], np.exp(np.clip(vq_sub_r[sm_ev_m, :, 2], -10, 10)), 0.0)
    phi_t_ev = phi_lead_sub[sm_ev_m] + np.arctan2(vq_sub_t[sm_ev_m, :, 5], vq_sub_t[sm_ev_m, :, 4])
    phi_r_ev = phi_lead_sub[sm_ev_m] + np.arctan2(vq_sub_r[sm_ev_m, :, 5], vq_sub_r[sm_ev_m, :, 4])
    ht_t, ht_r = pt_t_ev.sum(axis=1), pt_r_ev.sum(axis=1)
    lpt_t, lpt_r = pt_t_ev[:, 0], pt_r_ev[:, 0]
    met_t = np.hypot((pt_t_ev * np.cos(phi_t_ev)).sum(axis=1), (pt_t_ev * np.sin(phi_t_ev)).sum(axis=1))
    met_r = np.hypot((pt_r_ev * np.cos(phi_r_ev)).sum(axis=1), (pt_r_ev * np.sin(phi_r_ev)).sum(axis=1))
    d0mm_t = np.where(m_sub[sm_ev_m], inv_symlog(vq_sub_t[sm_ev_m, :, 0]), 0.0)
    d0mm_r = np.where(m_sub[sm_ev_m], inv_symlog(vq_sub_r[sm_ev_m, :, 0]), 0.0)
    nt_sm = np.maximum(m_sub[sm_ev_m].sum(axis=1), 1)
    rmsd0_t = np.sqrt((d0mm_t ** 2).sum(axis=1) / nt_sm)
    rmsd0_r = np.sqrt((d0mm_r ** 2).sum(axis=1) / nt_sm)

    ev_metrics = {
        "HT_GeV": metric_1d(ht_t, ht_r),
        "lead_pT_GeV": metric_1d(lpt_t, lpt_r),
        "track_MET_GeV": metric_1d(met_t, met_r),
        "RMS_d0_mm": metric_1d(rmsd0_t, rmsd0_r),
    }
    with open(FID_V3_DIR / "vqvae_fidelity_summary_v3.json", "w") as f:
        json.dump({"codebook_stats": cb_stats, "track_metrics_sm": trk_metrics, "event_metrics_sm": ev_metrics}, f, indent=2)

    # Displaced-tail fidelity across ALL 93,963 higgs_portal_v2 events in evaluation_pu0
    hp_idx = np.where(labels_ev == 3)[0]
    m_hp = mask_ev[hp_idx]
    vq_hp_t = vq6_ev[hp_idx]
    vq_hp_r = np.zeros_like(vq_hp_t)
    with torch.no_grad():
        for st in range(0, len(hp_idx), 1024):
            en = min(st + 1024, len(hp_idx))
            mb = m_hp[st:en]
            xb = ((vq_hp_t[st:en] - mean_np) / scale_np).astype(np.float32)
            xb[~mb] = 0.0
            xt = torch.from_numpy(xb).to(device)
            mt_t = torch.from_numpy(mb).to(device)
            xh_s, _, _, _, _, _ = vqvae(xt, mt_t)
            xh = xh_s.cpu().numpy() * scale_np + mean_np
            xh[~mb] = 0.0
            vq_hp_r[st:en] = xh

    sl_t = vq_hp_t[:, :, 0][m_hp]
    sl_r = vq_hp_r[:, :, 0][m_hp]
    abs_t = np.abs(inv_symlog(sl_t))
    abs_r = np.abs(inv_symlog(sl_r))
    tail_stats = {"n_hp_events": int(len(hp_idx)), "n_total_hp_v2_tracks": int(len(abs_t))}
    for thr in [0.5, 1.0, 5.0, 10.0, 20.0]:
        in_tail = abs_t > thr
        not_tail = ~in_tail
        nt = int(in_tail.sum())
        tail_stats[f"abs_d0_gt_{thr}mm"] = {
            "n_tracks": nt,
            "frac_of_hp_tracks": float(nt / len(abs_t)),
            "threshold_recall": float((abs_r[in_tail] > thr).mean()) if nt > 0 else np.nan,
            "threshold_fpr": float((abs_r[not_tail] > thr).mean()) if int(not_tail.sum()) > 0 else np.nan,
            "mae_d0_mm": float(np.mean(np.abs(abs_r[in_tail] - abs_t[in_tail]))) if nt > 0 else np.nan,
            "median_rel_abs_err": float(np.median(np.abs(abs_r[in_tail] - abs_t[in_tail]) / np.maximum(abs_t[in_tail], 1e-6))) if nt > 0 else np.nan,
        }
    with open(FID_V3_DIR / "hp_v2_displaced_tail_fidelity_v3.json", "w") as f:
        json.dump(tail_stats, f, indent=2)
    # Also save plotted subsample arrays for instant figure generation
    np.savez(
        FID_V3_DIR / "vqvae_plot_arrays_v3.npz",
        t_sm_symlog_d0=t_sm[:80000, 0], r_sm_symlog_d0=r_sm[:80000, 0],
        t_sm_eta=t_sm[:80000, 3], r_sm_eta=r_sm[:80000, 3],
        t_sm_dphi=dphi_t[:80000], r_sm_dphi=dphi_r[:80000],
        ht_t=ht_t, ht_r=ht_r, lpt_t=lpt_t, lpt_r=lpt_r, met_t=met_t, met_r=met_r,
    )
    print(f"[vqvae_v3] Completed VQ-VAE fidelity & displaced-tail audit!", flush=True)


def run_train_supcon(
    latent_dim: int,
    proj_out: int = 64,
    epochs: int = 20,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
):
    tag = f"supcon_d{latent_dim}" if proj_out == 64 else f"supcon_d{latent_dim}_proj{proj_out}"
    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping.", flush=True)
        return
    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(500 + latent_dim + proj_out)

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    scaler = _load_shared_trk_scaler_128(tr_data)
    with open(save_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    x_in, m_in = raw6_to_input_np(tr_data["raw6"], tr_data["mask"], max_tracks=128)
    x_in = _scaled_input(x_in, m_in, scaler)

    labels_np = tr_data["labels"]
    cls_idx = [torch.from_numpy(np.where(labels_np == c)[0]).to(device) for c in SM_LABELS]
    n_per_cls = 170  # 3 * 170 = 510 balanced batch
    steps_per_ep = min(len(ci) for ci in cls_idx) // n_per_cls

    x_gpu = torch.from_numpy(x_in).to(device)
    m_gpu = torch.from_numpy(m_in).to(device)
    len_gpu = torch.from_numpy(tr_data["lengths"]).to(device)
    y_gpu = torch.from_numpy(labels_np).to(device)
    del x_in, m_in, tr_data

    encoder = SetTransformerEncoder(in_dim=N_TRACK_FEATS, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True).to(device)
    proj_head = ProjectionHead(in_dim=latent_dim, hidden_dim=64, out_dim=proj_out).to(device)
    params = list(encoder.parameters()) + list(proj_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-6)
    total_steps = epochs * steps_per_ep
    warmup_steps = 500
    lr_fn = lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * max(0.0, s - warmup_steps) / max(1, total_steps - warmup_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    resume_path = save_dir / "resume_ckpt.pt"
    start_ep, history, prior_sec, prior_j = 1, [], 0.0, 0.0
    if resume_path.exists() and not force:
        rc = torch.load(resume_path, map_location=device)
        encoder.load_state_dict(rc["encoder"])
        proj_head.load_state_dict(rc["proj_head"])
        opt.load_state_dict(rc["opt"])
        sched.load_state_dict(rc["sched"])
        start_ep = int(rc["epoch"]) + 1
        history = rc["history"]
        prior_sec, prior_j = float(rc.get("wall_sec", 0.0)), float(rc.get("gpu_joules", 0.0))

    with HardwareCarbonTracker(
        f"train_{tag}", "pretrain_supcon", logical_gpu=logical_gpu,
        metadata={"latent_dim": latent_dim, "proj_out": proj_out, "epochs": epochs},
        prior_wall_sec=prior_sec, prior_gpu_joules=prior_j,
    ) as tracker:
        for epoch in range(start_ep, epochs + 1):
            t0 = time.time()
            encoder.train()
            proj_head.train()
            shuf = [ci[torch.randperm(len(ci), device=device)] for ci in cls_idx]
            ep_loss, embed_std = 0.0, 0.0

            for step in range(steps_per_ep):
                idx = torch.cat([s[step * n_per_cls : (step + 1) * n_per_cls] for s in shuf], dim=0)
                idx = idx[torch.randperm(len(idx), device=device)]
                mt = min(max(int(len_gpu[idx].max().item()), 1), 128)
                xb = x_gpu[idx, :mt, :]
                mb = m_gpu[idx, :mt]
                yb = y_gpu[idx]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = encoder(xb, mb)
                    p_hat = proj_head(z)
                loss = supervised_simclr_loss_gpu(p_hat.float(), yb, temperature=0.1)

                if step == 0:
                    embed_std = float(z.detach().float().std(dim=0).mean().item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())

            dt = time.time() - t0
            history.append({"epoch": epoch, "loss": ep_loss / steps_per_ep, "embed_std": embed_std, "sec": dt})
            c_sec, c_j = tracker.snapshot_delta()
            rtmp = resume_path.with_name(f".resume.tmp.{os.getpid()}.pt")
            torch.save({
                "epoch": epoch, "encoder": encoder.state_dict(), "proj_head": proj_head.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                "wall_sec": c_sec, "gpu_joules": c_j,
            }, rtmp)
            os.replace(rtmp, resume_path)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs}: loss={ep_loss/steps_per_ep:.4f}, std={embed_std:.4f} ({dt:.1f}s)", flush=True)

    del x_gpu, m_gpu, len_gpu, y_gpu
    torch.cuda.empty_cache()

    torch.save(encoder.state_dict(), save_dir / "encoder.pt")
    torch.save(proj_head.state_dict(), save_dir / "proj_head.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    x_ev, m_ev = raw6_to_input_np(ev_data["raw6"], ev_data["mask"], max_tracks=128)
    z_ev = extract_set_transformer(encoder, x_ev, m_ev, scaler, device, max_t_cap=128)
    save_v3_embedding(tag, z_ev, ev_data, {
        "family": "supcon", "max_t": 128, "proj_out": proj_out, "epochs": epochs,
        "input_feature_set": FS, "p_cap_gev": P_CAP_GEV,
    })


def run_train_ssl_kinematic(
    latent_dim: int,
    proj_out: int = 64,
    drop_prob: float = 0.0,
    seed_idx: int = 0,
    epochs: int = 20,
    batch_size: int = 512,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
    ssl_aug: str = "jitter_boost",
    boost_eta_max: float = 0.5,
    tag_suffix: str = "",
    eta_acceptance: float = 4.0,
):
    """
    Continuous kinematic SSL on vq6cap inputs. ssl_aug selects the view augmentation
    (common.augment_batch_vq6_torch): "jitter" or "jitter_boost" (default; jitter + common eta shift
    delta ~ U(-boost_eta_max, boost_eta_max) with |eta| > eta_acceptance tracks removed). The model name does not
    depend on ssl_aug unless tag_suffix is given (e.g. "_jitter" to train both modes side by side);
    the mode is recorded in the checkpoint dir (aug_config.json), the embedding provenance and the carbon log,
    and a resume with a different mode is refused.
    """
    if ssl_aug not in SSL_AUG_MODES:
        raise ValueError(f"ssl_aug must be one of {SSL_AUG_MODES}")
    if drop_prob > 0.0:
        tag = f"ssl_kinematic_drop_d{latent_dim}"
    elif proj_out != 64:
        tag = f"ssl_kinematic_d{latent_dim}_proj{proj_out}"
    elif seed_idx > 0:
        tag = f"ssl_kinematic_d{latent_dim}_s{seed_idx}"
    else:
        tag = f"ssl_kinematic_d{latent_dim}"
    tag = tag + tag_suffix

    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping.", flush=True)
        return

    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    aug_cfg = {
        "input_feature_set": FS, "ssl_aug": ssl_aug,
        "boost_eta_max": float(boost_eta_max) if ssl_aug == "jitter_boost" else None,
        "eta_acceptance": float(eta_acceptance) if ssl_aug == "jitter_boost" else None, "angle_noise_rad": 0.02, "p_noise_rel": 0.05,
        "d0_noise_rel": 0.10, "z0_noise_rel": 0.10, "drop_prob": float(drop_prob),
        "global_azimuthal_rotation": False, "dphi_reference": "stored rank-0 track (jittered), no re-sort",
    }
    cfg_path = save_dir / "aug_config.json"
    if cfg_path.exists() and not force:
        old_cfg = json.loads(cfg_path.read_text())
        if old_cfg != aug_cfg:
            raise RuntimeError(f"[{tag}] {cfg_path} records a different augmentation config {old_cfg}; refusing to resume with {aug_cfg}. Use --force or a new --tag-suffix.")
    else:
        cfg_path.write_text(json.dumps(aug_cfg, indent=2))
    # Seed formula as in v3 minus the legacy term; jitter_boost gets its own offset (+31), which the three D=64 seeds of 2026-12-04/06 used.
    set_seed(42 + latent_dim + 1000 * seed_idx + proj_out + (31 if ssl_aug == "jitter_boost" else 0))

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    # Same capped-vq6 scaler as supcon / ae_transformer (the cap is applied inside raw6_to_input_np).
    scaler = _load_shared_trk_scaler_128(tr_data)
    raw6_tr = cap_raw6_beam_energy_np(tr_data["raw6"], p_cap=P_CAP_GEV)
    with open(save_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    mean_t = torch.from_numpy(scaler.mean_.astype(np.float32)).to(device)
    scale_t = torch.from_numpy(scaler.scale_.astype(np.float32)).to(device)

    N = len(tr_data["labels"])
    steps_per_ep = N // batch_size
    raw6_gpu = torch.from_numpy(raw6_tr).to(device)
    mask_gpu = torch.from_numpy(tr_data["mask"]).to(device)
    len_gpu = torch.from_numpy(tr_data["lengths"]).to(device)
    del raw6_tr, tr_data

    encoder = SetTransformerEncoder(in_dim=N_TRACK_FEATS, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True).to(device)
    proj_head = ProjectionHead(in_dim=latent_dim, hidden_dim=64, out_dim=proj_out).to(device)
    params = list(encoder.parameters()) + list(proj_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-6)
    total_steps = epochs * steps_per_ep
    warmup_steps = 500
    lr_fn = lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * max(0.0, s - warmup_steps) / max(1, total_steps - warmup_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    resume_path = save_dir / "resume_ckpt.pt"
    start_ep, history, prior_sec, prior_j = 1, [], 0.0, 0.0
    if resume_path.exists() and not force:
        rc = torch.load(resume_path, map_location=device)
        encoder.load_state_dict(rc["encoder"])
        proj_head.load_state_dict(rc["proj_head"])
        opt.load_state_dict(rc["opt"])
        sched.load_state_dict(rc["sched"])
        start_ep = int(rc["epoch"]) + 1
        history = rc["history"]
        prior_sec, prior_j = float(rc.get("wall_sec", 0.0)), float(rc.get("gpu_joules", 0.0))

    with HardwareCarbonTracker(
        f"train_{tag}", "pretrain_ssl_kinematic", logical_gpu=logical_gpu,
        metadata={"latent_dim": latent_dim, "proj_out": proj_out, "drop_prob": drop_prob, "seed_idx": seed_idx, "epochs": epochs,
                  "ssl_aug": ssl_aug, "boost_eta_max": aug_cfg["boost_eta_max"], "eta_acceptance": aug_cfg["eta_acceptance"]},
        prior_wall_sec=prior_sec, prior_gpu_joules=prior_j,
    ) as tracker:
        for epoch in range(start_ep, epochs + 1):
            t0 = time.time()
            encoder.train()
            proj_head.train()
            perm = torch.randperm(N, device=device)
            ep_loss, embed_std = 0.0, 0.0

            for step in range(steps_per_ep):
                idx = perm[step * batch_size : (step + 1) * batch_size]
                mt = min(max(int(len_gpu[idx].max().item()), 1), 128)
                r6_b = raw6_gpu[idx, :mt, :]
                m_b = mask_gpu[idx, :mt]

                x1, m1 = augment_batch_vq6_torch(r6_b, m_b, mean_t, scale_t, mode=ssl_aug, drop_prob=drop_prob, boost_eta_max=boost_eta_max, eta_acceptance=eta_acceptance)
                x2, m2 = augment_batch_vq6_torch(r6_b, m_b, mean_t, scale_t, mode=ssl_aug, drop_prob=drop_prob, boost_eta_max=boost_eta_max, eta_acceptance=eta_acceptance)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z1 = encoder(x1, m1)
                    z2 = encoder(x2, m2)
                    loss = simclr_nt_xent_loss(proj_head(z1), proj_head(z2), temperature=0.5)

                if step == 0:
                    embed_std = float(z1.detach().float().std(dim=0).mean().item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())

            dt = time.time() - t0
            history.append({"epoch": epoch, "loss": ep_loss / steps_per_ep, "embed_std": embed_std, "sec": dt})
            c_sec, c_j = tracker.snapshot_delta()
            rtmp = resume_path.with_name(f".resume.tmp.{os.getpid()}.pt")
            torch.save({
                "epoch": epoch, "encoder": encoder.state_dict(), "proj_head": proj_head.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                "wall_sec": c_sec, "gpu_joules": c_j,
            }, rtmp)
            os.replace(rtmp, resume_path)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs}: loss={ep_loss/steps_per_ep:.4f}, std={embed_std:.4f} ({dt:.1f}s)", flush=True)

    del raw6_gpu, mask_gpu, len_gpu
    torch.cuda.empty_cache()

    torch.save(encoder.state_dict(), save_dir / "encoder.pt")
    torch.save(proj_head.state_dict(), save_dir / "proj_head.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    x_ev, m_ev = raw6_to_input_np(ev_data["raw6"], ev_data["mask"], max_tracks=128)
    z_ev = extract_set_transformer(encoder, x_ev, m_ev, scaler, device, max_t_cap=128)
    save_v3_embedding(tag, z_ev, ev_data, {
        "family": "ssl_kinematic", "max_t": 128, "proj_out": proj_out,
        "drop_prob": drop_prob, "seed_idx": seed_idx, "epochs": epochs, "p_cap_gev": P_CAP_GEV,
        "input_feature_set": FS, "ssl_aug": ssl_aug, "boost_eta_max": aug_cfg["boost_eta_max"],
        "eta_acceptance": aug_cfg["eta_acceptance"],
    })


def run_train_ae_transformer(
    latent_dim: int,
    epochs: int = 30,
    batch_size: int = 512,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
):
    tag = f"ae_transformer_d{latent_dim}"
    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping.", flush=True)
        return
    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(142 + latent_dim)

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    trk_scaler = _load_shared_trk_scaler_128(tr_data)
    x_in, m_in = raw6_to_input_np(tr_data["raw6"], tr_data["mask"], max_tracks=128)
    x_in = _scaled_input(x_in, m_in, trk_scaler)

    # Target: 24-D [mean, std, max, min] summary of the standardised capped vq6 tracks (T=128),
    # then standardised per column. Feature-set name in the cache file names.
    sum_cache, tgt_sc_path = train_sum128_target_cache_paths()
    with gpfs_lock(sum_cache):
        if sum_cache.exists() and tgt_sc_path.exists():
            sum_s = np.load(sum_cache)["sum_s"]
            with open(tgt_sc_path, "rb") as f:
                tgt_scaler = pickle.load(f)
        else:
            sum_raw = compute_event_summaries_np(x_in, m_in)
            tgt_scaler = StandardScaler().fit(sum_raw)
            sum_s = tgt_scaler.transform(sum_raw).astype(np.float32)
            _atomic_pickle(tgt_scaler, tgt_sc_path)
            _atomic_savez(sum_cache, sum_s=sum_s, feature_set=np.array(FS))
    assert sum_s.shape[1] == N_SUM, f"target has {sum_s.shape[1]} columns, expected {N_SUM}"

    with open(save_dir / "scaler.pkl", "wb") as f:
        pickle.dump(trk_scaler, f)
    with open(save_dir / "target_scaler.pkl", "wb") as f:
        pickle.dump(tgt_scaler, f)

    N = len(tr_data["labels"])
    steps_per_ep = N // batch_size
    x_gpu = torch.from_numpy(x_in).to(device)
    m_gpu = torch.from_numpy(m_in).to(device)
    len_gpu = torch.from_numpy(tr_data["lengths"]).to(device)
    y_gpu = torch.from_numpy(sum_s).to(device)
    del x_in, m_in, sum_s, tr_data

    encoder = SetTransformerEncoder(in_dim=N_TRACK_FEATS, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True).to(device)
    decoder = AEDecoder(latent_dim=latent_dim, out_dim=N_SUM).to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    resume_path = save_dir / "resume_ckpt.pt"
    start_ep, history, prior_sec, prior_j = 1, [], 0.0, 0.0
    if resume_path.exists() and not force:
        rc = torch.load(resume_path, map_location=device)
        encoder.load_state_dict(rc["encoder"])
        decoder.load_state_dict(rc["decoder"])
        opt.load_state_dict(rc["opt"])
        sched.load_state_dict(rc["sched"])
        start_ep = int(rc["epoch"]) + 1
        history = rc["history"]
        prior_sec, prior_j = float(rc.get("wall_sec", 0.0)), float(rc.get("gpu_joules", 0.0))

    with HardwareCarbonTracker(
        f"train_{tag}", "pretrain_ae_transformer", logical_gpu=logical_gpu,
        metadata={"latent_dim": latent_dim, "epochs": epochs},
        prior_wall_sec=prior_sec, prior_gpu_joules=prior_j,
    ) as tracker:
        for epoch in range(start_ep, epochs + 1):
            t0 = time.time()
            encoder.train()
            decoder.train()
            perm = torch.randperm(N, device=device)
            ep_loss = 0.0

            for step in range(steps_per_ep):
                idx = perm[step * batch_size : (step + 1) * batch_size]
                mt = min(max(int(len_gpu[idx].max().item()), 1), 128)
                xb = x_gpu[idx, :mt, :]
                mb = m_gpu[idx, :mt]
                yb = y_gpu[idx]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = encoder(xb, mb)
                    rec = decoder(z)
                    loss = F.mse_loss(rec, yb)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ep_loss += float(loss.item())

            sched.step()
            dt = time.time() - t0
            history.append({"epoch": epoch, "loss": ep_loss / steps_per_ep, "sec": dt})
            c_sec, c_j = tracker.snapshot_delta()
            torch.save({
                "epoch": epoch, "encoder": encoder.state_dict(), "decoder": decoder.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                "wall_sec": c_sec, "gpu_joules": c_j,
            }, resume_path)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs}: mse={ep_loss/steps_per_ep:.5f} ({dt:.1f}s)", flush=True)

    del x_gpu, m_gpu, len_gpu, y_gpu
    torch.cuda.empty_cache()

    torch.save(encoder.state_dict(), save_dir / "encoder.pt")
    torch.save(decoder.state_dict(), save_dir / "decoder.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    x_ev, m_ev = raw6_to_input_np(ev_data["raw6"], ev_data["mask"], max_tracks=128)
    z_ev = extract_set_transformer(encoder, x_ev, m_ev, trk_scaler, device, max_t_cap=128)
    save_v3_embedding(tag, z_ev, ev_data, {
        "family": "ae_transformer", "max_t": 128, "epochs": epochs,
        "input_feature_set": FS, "p_cap_gev": P_CAP_GEV, "target_dim": N_SUM,
    })


def run_train_ae_mlp(
    latent_dim: int,
    epochs: int = 40,
    batch_size: int = 512,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
):
    tag = f"ae_mlp_d{latent_dim}"
    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping.", flush=True)
        return
    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(242 + latent_dim)

    s_cache = train_sum256_cache_path()
    assert s_cache.exists(), f"Run prepare_caches first! ({s_cache} missing)"
    sum_tr = np.load(s_cache)["sum_s"]
    sum_ev_npz = np.load(EMBED_V3_DIR / f"{RAW_SUMMARY_NAME}.npz")
    sum_ev = sum_ev_npz["z"]
    assert sum_tr.shape[1] == N_SUM and sum_ev.shape[1] == N_SUM
    ev_stub = {
        "labels": sum_ev_npz["labels"],
        "event_ids": sum_ev_npz["event_ids"],
        "lengths": sum_ev_npz["n_tracks"],
    }

    N = len(sum_tr)
    steps_per_ep = N // batch_size
    x_gpu = torch.from_numpy(sum_tr).to(device)

    encoder = MLPEncoder(in_dim=N_SUM, hidden_1=256, hidden_2=128, latent_dim=latent_dim).to(device)
    decoder = AEDecoder(latent_dim=latent_dim, hidden_1=128, hidden_2=256, out_dim=N_SUM).to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    with HardwareCarbonTracker(
        f"train_{tag}", "pretrain_ae_mlp", logical_gpu=logical_gpu,
        metadata={"latent_dim": latent_dim, "epochs": epochs},
    ):
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            encoder.train()
            decoder.train()
            perm = torch.randperm(N, device=device)
            ep_loss = 0.0
            for step in range(steps_per_ep):
                xb = x_gpu[perm[step * batch_size : (step + 1) * batch_size]]
                z = encoder(xb)
                loss = F.mse_loss(decoder(z), xb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ep_loss += float(loss.item())
            sched.step()
            history.append({"epoch": epoch, "loss": ep_loss / steps_per_ep, "sec": time.time() - t0})

    torch.save(encoder.state_dict(), save_dir / "encoder.pt")
    torch.save(decoder.state_dict(), save_dir / "decoder.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    encoder.eval()
    with torch.no_grad():
        z_ev = encoder(torch.from_numpy(sum_ev).to(device)).cpu().numpy()
    save_v3_embedding(tag, z_ev, ev_stub, {"family": "ae_mlp", "max_t": 256, "epochs": epochs, "input_feature_set": FS, "input_dim": N_SUM})


def run_train_ssl_tokens(
    latent_dim: int,
    proj_out: int = 64,
    seed_idx: int = 0,
    epochs: int = 15,
    batch_size: int = 512,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
):
    tag = f"ssl_tokens_d{latent_dim}" if (proj_out == 64 and seed_idx == 0) else (
        f"ssl_tokens_d{latent_dim}_s{seed_idx}" if proj_out == 64 else f"ssl_tokens_d{latent_dim}_proj{proj_out}"
    )
    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping.", flush=True)
        return
    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(342 + latent_dim + 1000 * seed_idx + proj_out)

    vq_dir = CKPT_V3_DIR / "vqvae_v3"
    assert (vq_dir / "vqvae_best.pt").exists(), "Run train_vqvae first!"
    with open(vq_dir / "scaler.pkl", "rb") as f:
        vq_scaler = pickle.load(f)
    vq_ckpt = torch.load(vq_dir / "vqvae_best.pt", map_location=device)
    vqvae = TrackVQVAE(**vq_ckpt["cfg"]).to(device)
    vqvae.load_state_dict(vq_ckpt["state_dict"])
    vqvae.eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)

    mean_t = torch.from_numpy(vq_scaler.mean_.astype(np.float32)).to(device).view(1, 1, 6)
    scale_t = torch.from_numpy(vq_scaler.scale_.astype(np.float32)).to(device).view(1, 1, 6)
    noise_vec = torch.tensor([0.05, 0.05, 0.03, 0.0, 0.0, 0.0], dtype=torch.float32, device=device).view(1, 1, 6)

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    vq6_pre, mask_pre = raw6_to_vqvae6_np(tr_data["raw6"], tr_data["mask"], max_tracks_vq=128)
    N = len(tr_data["labels"])
    del tr_data

    vq6_gpu = torch.from_numpy(vq6_pre).to(device)
    mask_gpu = torch.from_numpy(mask_pre).to(device)
    len_gpu = mask_gpu.sum(dim=1)
    del vq6_pre, mask_pre

    encoder = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=latent_dim).to(device)
    proj_head = ProjectionHead(in_dim=latent_dim, hidden_dim=64, out_dim=proj_out).to(device)
    params = list(encoder.parameters()) + list(proj_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-6)
    steps_per_ep = N // batch_size
    total_steps = epochs * steps_per_ep
    warmup_steps = 500
    lr_fn = lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * max(0.0, s - warmup_steps) / max(1, total_steps - warmup_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    def make_tok_view(xb: torch.Tensor, mb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = xb.shape
        drop_p = 0.10 + 0.10 * torch.rand((B, 1), device=device)
        keep_r = torch.rand((B, T), device=device) >= drop_p
        keep_r[:, 0] = True
        m_aug = mb & keep_r
        x_aug = xb + torch.randn_like(xb) * noise_vec
        x_sc = ((x_aug - mean_t) / scale_t).masked_fill(~m_aug.unsqueeze(-1), 0.0)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ze = vqvae.encode(x_sc, m_aug)
            _, idx, _, _, _ = vqvae.vq(ze.float(), m_aug)
        return idx.clamp(min=0), m_aug

    resume_path = save_dir / "resume_ckpt.pt"
    start_ep, history, prior_sec, prior_j = 1, [], 0.0, 0.0
    if resume_path.exists() and not force:
        rc = torch.load(resume_path, map_location=device)
        encoder.load_state_dict(rc["encoder"])
        proj_head.load_state_dict(rc["proj_head"])
        opt.load_state_dict(rc["opt"])
        sched.load_state_dict(rc["sched"])
        start_ep = int(rc["epoch"]) + 1
        history = rc["history"]
        prior_sec, prior_j = float(rc.get("wall_sec", 0.0)), float(rc.get("gpu_joules", 0.0))

    with HardwareCarbonTracker(
        f"train_{tag}", "pretrain_ssl_tokens", logical_gpu=logical_gpu,
        metadata={"latent_dim": latent_dim, "proj_out": proj_out, "seed_idx": seed_idx, "epochs": epochs},
        prior_wall_sec=prior_sec, prior_gpu_joules=prior_j,
    ) as tracker:
        for epoch in range(start_ep, epochs + 1):
            t0 = time.time()
            encoder.train()
            proj_head.train()
            perm = torch.randperm(N, device=device)
            ep_loss, embed_std = 0.0, 0.0

            for step in range(steps_per_ep):
                idx = perm[step * batch_size : (step + 1) * batch_size]
                mt = max(int(len_gpu[idx].max().item()), 1)
                xb = vq6_gpu[idx, :mt, :]
                mb = mask_gpu[idx, :mt]

                t1, m1 = make_tok_view(xb, mb)
                t2, m2 = make_tok_view(xb, mb)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z1 = encoder(t1, m1)
                    z2 = encoder(t2, m2)
                    loss = simclr_nt_xent_loss(proj_head(z1), proj_head(z2), temperature=0.5)

                if step == 0:
                    embed_std = float(z1.detach().float().std(dim=0).mean().item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())

            dt = time.time() - t0
            history.append({"epoch": epoch, "loss": ep_loss / steps_per_ep, "embed_std": embed_std, "sec": dt})
            c_sec, c_j = tracker.snapshot_delta()
            rtmp = resume_path.with_name(f".resume.tmp.{os.getpid()}.pt")
            torch.save({
                "epoch": epoch, "encoder": encoder.state_dict(), "proj_head": proj_head.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                "wall_sec": c_sec, "gpu_joules": c_j,
            }, rtmp)
            os.replace(rtmp, resume_path)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs}: loss={ep_loss/steps_per_ep:.4f}, std={embed_std:.4f} ({dt:.1f}s)", flush=True)

    del vq6_gpu, mask_gpu, len_gpu
    torch.cuda.empty_cache()

    torch.save(encoder.state_dict(), save_dir / "encoder.pt")
    torch.save(proj_head.state_dict(), save_dir / "proj_head.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    tc = np.load(CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz")
    tok_ev, mask_ev = tc["tokens"], tc["mask"]
    encoder.eval()
    z_list = []
    with torch.no_grad():
        for st in range(0, len(tok_ev), 2048):
            en = min(st + 2048, len(tok_ev))
            mb = mask_ev[st:en]
            mt = max(int(mb.sum(axis=1).max()), 1)
            tb_t = torch.from_numpy(tok_ev[st:en, :mt].astype(np.int64)).clamp(min=0).to(device)
            mb_t = torch.from_numpy(mb[:, :mt]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_list.append(encoder(tb_t, mb_t).float().cpu().numpy())
    save_v3_embedding(tag, np.concatenate(z_list, axis=0), ev_data, {
        "family": "ssl_tokens", "max_t": 128, "proj_out": proj_out, "seed_idx": seed_idx, "epochs": epochs,
    })


def run_train_supervised_3level(
    variant: str,
    latent_dim: int = 64,
    epochs: int = 20,
    batch_size: int = 512,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
):
    """
    Trains the agreed 3-Level Direct vs. Tokenized Supervised Ceiling Suite under the
    EXACT same 8-layer, 8-head, d_model=64, d_ffn=256 Pre-LN GELU Set Transformer (T=128):
      - vq6:    supervised_e2e_d64          (capped vq6 continuous tracks; the v4 Level-1 row.
                                             Replaces both the old feat7 supervised_e2e_d64 and supervised_vq6_e2e_d64)
      - ze:     supervised_ze_e2e_d64       (frozen VQ-VAE continuous pre-VQ 8-D latents z_e; unchanged)
      - tokens: supervised_tokens_e2e_d64   (frozen VQ-VAE discrete token IDs k* in {0..8191}; unchanged)
    Uses an internal 95% train / 5% val split of training_pu0 SM for best-model selection,
    leaving evaluation_pu0 100% untouched for test evaluation!
    """
    tag_map = {
        "vq6": f"supervised_e2e_d{latent_dim}",
        "ze": f"supervised_ze_e2e_d{latent_dim}",
        "tokens": f"supervised_tokens_e2e_d{latent_dim}",
    }
    # Seed offsets kept from v3 (feat7=0, vq6=1, ze=2, tokens=3): the v4 supervised_e2e_d64 reuses the
    # seed of the v3 supervised_e2e_d64 (offset 0); ze/tokens keep theirs.
    seed_offset = {"vq6": 0, "ze": 2, "tokens": 3}
    if variant not in tag_map:
        raise ValueError(f"Unknown variant={variant} (feat7 was removed in v4; use vq6)")
    tag = tag_map[variant]
    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping.", flush=True)
        return
    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(600 + latent_dim + seed_offset[variant])

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    labels_all = tr_data["labels"]
    N_all = len(labels_all)
    rng = np.random.default_rng(42)
    perm_all = rng.permutation(N_all)
    n_val = int(0.05 * N_all)
    va_idx = np.sort(perm_all[:n_val])
    tr_idx = np.sort(perm_all[n_val:])

    if variant == "vq6":
        vq6_np, m_np = raw6_to_input_np(tr_data["raw6"], tr_data["mask"], max_tracks=128)
        scaler = StandardScaler().fit(vq6_np[tr_idx][m_np[tr_idx]])
        with open(save_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
        x_np = _scaled_input(vq6_np, m_np, scaler)
        encoder = SetTransformerEncoder(in_dim=N_TRACK_FEATS, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True).to(device)
        is_token_input = False

    elif variant == "ze":
        vq_dir = CKPT_V3_DIR / "vqvae_v3"
        with open(vq_dir / "scaler.pkl", "rb") as f:
            vq_scaler = pickle.load(f)
        vq_ckpt = torch.load(vq_dir / "vqvae_best.pt", map_location=device)
        vqvae = TrackVQVAE(**vq_ckpt["cfg"]).to(device)
        vqvae.load_state_dict(vq_ckpt["state_dict"])
        vqvae.eval()
        vq6_np, m_np = raw6_to_vqvae6_np(tr_data["raw6"], tr_data["mask"], max_tracks_vq=128)
        mean_v = vq_scaler.mean_.astype(np.float32).reshape(1, 1, 6)
        scale_v = vq_scaler.scale_.astype(np.float32).reshape(1, 1, 6)
        x_np = np.zeros((N_all, 128, 8), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, N_all, 2048):
                en = min(st + 2048, N_all)
                mb = m_np[st:en]
                mt = max(int(mb.sum(axis=1).max()), 1)
                xb = ((vq6_np[st:en, :mt, :] - mean_v) / scale_v).astype(np.float32)
                xb[~mb[:, :mt]] = 0.0
                xt = torch.from_numpy(xb).to(device)
                mt_t = torch.from_numpy(mb[:, :mt]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ze = vqvae.encode(xt, mt_t).float()
                ze[~mt_t] = 0.0
                x_np[st:en, :mt, :] = ze.cpu().numpy()
        del vq6_np
        encoder = SetTransformerEncoder(in_dim=8, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True).to(device)
        is_token_input = False

    elif variant == "tokens":
        tc = np.load(CACHE_V3_DIR / "train_sm_vq_tokens_v3.npz")
        x_np = np.maximum(tc["tokens"], 0).astype(np.int16)
        m_np = tc["mask"]
        encoder = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=latent_dim).to(device)
        is_token_input = True
    else:
        raise ValueError(f"Unknown variant={variant}")

    del tr_data
    head = nn.Linear(latent_dim, 3).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_gpu = torch.from_numpy(x_np[tr_idx]).to(device)
    m_tr_gpu = torch.from_numpy(m_np[tr_idx]).to(device)
    len_tr_gpu = m_tr_gpu.sum(dim=1)
    y_tr_gpu = torch.from_numpy(labels_all[tr_idx]).to(device)

    x_va_gpu = torch.from_numpy(x_np[va_idx]).to(device)
    m_va_gpu = torch.from_numpy(m_np[va_idx]).to(device)
    len_va_gpu = m_va_gpu.sum(dim=1)
    y_va_gpu = torch.from_numpy(labels_all[va_idx]).to(device)
    del x_np, m_np

    steps_per_ep = len(tr_idx) // batch_size
    best_val_loss = float("inf")
    best_enc = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    history = []
    start_ep, prior_sec, prior_j = 1, 0.0, 0.0
    resume_path = save_dir / "resume_ckpt.pt"
    if resume_path.exists() and not force:
        rc = torch.load(resume_path, map_location=device)
        encoder.load_state_dict(rc["encoder"])
        head.load_state_dict(rc["head"])
        opt.load_state_dict(rc["opt"])
        sched.load_state_dict(rc["sched"])
        best_val_loss = float(rc["best_val_loss"])
        best_enc = rc["best_enc"]
        best_head = rc["best_head"]
        history = rc["history"]
        start_ep = int(rc["epoch"]) + 1
        prior_sec, prior_j = float(rc.get("wall_sec", 0.0)), float(rc.get("gpu_joules", 0.0))

    with HardwareCarbonTracker(
        f"train_{tag}", "supervised_3level", logical_gpu=logical_gpu,
        metadata={"variant": variant, "latent_dim": latent_dim, "epochs": epochs},
        prior_wall_sec=prior_sec, prior_gpu_joules=prior_j,
    ) as tracker:
        for epoch in range(start_ep, epochs + 1):
            t0 = time.time()
            encoder.train()
            head.train()
            perm = torch.randperm(len(tr_idx), device=device)
            ep_loss, correct, total = 0.0, 0, 0

            for step in range(steps_per_ep):
                idx = perm[step * batch_size : (step + 1) * batch_size]
                mt = max(int(len_tr_gpu[idx].max().item()), 1)
                xb = x_tr_gpu[idx, :mt].long() if is_token_input else x_tr_gpu[idx, :mt, :]
                mb = m_tr_gpu[idx, :mt]
                yb = y_tr_gpu[idx]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = encoder(xb, mb)
                    logits = head(z)
                    loss = F.cross_entropy(logits, yb)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

                ep_loss += float(loss.item())
                correct += int((logits.argmax(dim=-1) == yb).sum().item())
                total += len(yb)

            sched.step()

            encoder.eval()
            head.eval()
            val_loss_sum, val_corr, val_tot = 0.0, 0, 0
            with torch.no_grad():
                for st in range(0, len(va_idx), 2048):
                    en = min(st + 2048, len(va_idx))
                    mt = max(int(len_va_gpu[st:en].max().item()), 1)
                    xb = x_va_gpu[st:en, :mt].long() if is_token_input else x_va_gpu[st:en, :mt, :]
                    mb = m_va_gpu[st:en, :mt]
                    yb = y_va_gpu[st:en]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = head(encoder(xb, mb))
                        vloss = F.cross_entropy(logits.float(), yb, reduction="sum")
                    val_loss_sum += float(vloss.item())
                    val_corr += int((logits.argmax(dim=-1) == yb).sum().item())
                    val_tot += len(yb)

            val_loss = val_loss_sum / max(val_tot, 1)
            val_acc = val_corr / max(val_tot, 1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_enc = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
                best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

            dt = time.time() - t0
            history.append({"epoch": epoch, "train_loss": ep_loss / steps_per_ep, "train_acc": correct / total, "val_loss": val_loss, "val_acc": val_acc, "sec": dt})
            c_sec, c_j = tracker.snapshot_delta()
            torch.save({
                "epoch": epoch, "encoder": encoder.state_dict(), "head": head.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "best_val_loss": best_val_loss, "best_enc": best_enc, "best_head": best_head,
                "history": history, "wall_sec": c_sec, "gpu_joules": c_j,
            }, resume_path)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs}: tr_acc={correct/total:.4f}, val_acc={val_acc:.4f} ({dt:.1f}s)", flush=True)

    del x_tr_gpu, m_tr_gpu, y_tr_gpu, x_va_gpu, m_va_gpu, y_va_gpu
    torch.cuda.empty_cache()

    encoder.load_state_dict(best_enc)
    head.load_state_dict(best_head)
    torch.save(best_enc, save_dir / "encoder.pt")
    torch.save(best_head, save_dir / "head.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    # Extract embeddings + end-to-end SM-3 logits on evaluation_pu0
    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    N_ev = len(ev_data["labels"])
    encoder.eval()
    head.eval()
    z_list, logits_list = [], []

    with torch.no_grad():
        if variant == "vq6":
            vq6_ev, m_ev = raw6_to_input_np(ev_data["raw6"], ev_data["mask"], max_tracks=128)
            z_ev = extract_set_transformer(encoder, vq6_ev, m_ev, scaler, device, max_t_cap=128)
            for st in range(0, N_ev, 4096):
                logits_list.append(head(torch.from_numpy(z_ev[st:st+4096]).to(device)).cpu().numpy())
            logits_ev = np.concatenate(logits_list, axis=0)

        elif variant == "ze":
            vq6_ev, m_ev = raw6_to_vqvae6_np(ev_data["raw6"], ev_data["mask"], max_tracks_vq=128)
            for st in range(0, N_ev, 2048):
                en = min(st + 2048, N_ev)
                mb = m_ev[st:en]
                mt = max(int(mb.sum(axis=1).max()), 1)
                xb = ((vq6_ev[st:en, :mt, :] - mean_v) / scale_v).astype(np.float32)
                xb[~mb[:, :mt]] = 0.0
                xt = torch.from_numpy(xb).to(device)
                mt_t = torch.from_numpy(mb[:, :mt]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ze = vqvae.encode(xt, mt_t)
                    ze = ze.masked_fill(~mt_t.unsqueeze(-1), 0.0)
                    zb = encoder(ze, mt_t)
                    lb = head(zb)
                z_list.append(zb.float().cpu().numpy())
                logits_list.append(lb.float().cpu().numpy())
            z_ev = np.concatenate(z_list, axis=0)
            logits_ev = np.concatenate(logits_list, axis=0)

        elif variant == "tokens":
            tc = np.load(CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz")
            tok_ev, m_ev = tc["tokens"], tc["mask"]
            for st in range(0, N_ev, 2048):
                en = min(st + 2048, N_ev)
                mb = m_ev[st:en]
                mt = max(int(mb.sum(axis=1).max()), 1)
                tb_t = torch.from_numpy(tok_ev[st:en, :mt].astype(np.int64)).clamp(min=0).to(device)
                mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb = encoder(tb_t, mb_t)
                    lb = head(zb)
                z_list.append(zb.float().cpu().numpy())
                logits_list.append(lb.float().cpu().numpy())
            z_ev = np.concatenate(z_list, axis=0)
            logits_ev = np.concatenate(logits_list, axis=0)

    sm_ev_mask = np.isin(ev_data["labels"], SM_LABELS)
    full_sm3_acc = float((logits_ev[sm_ev_mask].argmax(axis=-1) == ev_data["labels"][sm_ev_mask]).mean())
    print(f"[{tag}] Held-out 1.5M Eval SM Direct E2E Accuracy = {full_sm3_acc:.4f}", flush=True)
    save_v3_embedding(
        tag, z_ev, ev_data,
        {"family": "supervised_3level", "variant": variant, "max_t": 128, "epochs": epochs, "full_eval_sm3_e2e_acc": full_sm3_acc,
         **({"input_feature_set": FS, "p_cap_gev": P_CAP_GEV} if variant == "vq6" else {})},
        extra={"sm3_logits": logits_ev.astype(np.float32)},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=[
        "prepare_caches",
        "train_vqvae",
        "train_supcon",
        "train_ssl_kinematic",
        "train_ae_transformer",
        "train_ae_mlp",
        "train_ssl_tokens",
        "train_supervised_3level",
    ])
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--proj-out", type=int, default=64)
    parser.add_argument("--drop-prob", type=float, default=0.0)
    parser.add_argument("--seed-idx", type=int, default=0)
    parser.add_argument("--variant", type=str, default="vq6", choices=["vq6", "ze", "tokens"])
    parser.add_argument("--ssl-aug", type=str, default="jitter_boost", choices=list(SSL_AUG_MODES),
                        help="ssl_kinematic view augmentation: jitter_boost (default; jitter + common eta shift) or jitter")
    parser.add_argument("--boost-eta-max", type=float, default=0.5,
                        help="half-width of the uniform eta shift for --ssl-aug jitter_boost")
    parser.add_argument("--boost-eta-acceptance", type=float, default=4.0,
                        help="for --ssl-aug jitter_boost: tracks with |eta + delta| above this are removed from the view")
    parser.add_argument("--tag-suffix", type=str, default="",
                        help="optional suffix appended to the ssl_kinematic model name (e.g. _jitter)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    add_results_root_arg(parser)
    args = parser.parse_args()
    require_explicit_results_root()
    print(f"[v4] results root = {CKPT_V3_DIR.parent} | input feature set = {FS} | cache dir = {CACHE_V3_DIR}", flush=True)

    device = torch.device(f"cuda:{args.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    if args.task == "prepare_caches":
        run_prepare_caches_and_baselines(device, logical_gpu=args.gpu, force=args.force)
    elif args.task == "train_vqvae":
        with claim_task_nonblocking("vqvae_v3") as ok:
            if ok:
                run_train_vqvae(device, logical_gpu=args.gpu, epochs=args.epochs or 30, force=args.force)
            else:
                print("[vqvae_v3] Another job is actively running train_vqvae, skipping.", flush=True)
    elif args.task == "train_supcon":
        tkey = f"supcon_d{args.dim}_p{args.proj_out}"
        with claim_task_nonblocking(tkey) as ok:
            if ok:
                run_train_supcon(args.dim, proj_out=args.proj_out, epochs=args.epochs or 20, device=device, logical_gpu=args.gpu, force=args.force)
            else:
                print(f"[{tkey}] Claimed by another job, skipping.", flush=True)
    elif args.task == "train_ssl_kinematic":
        tkey = f"ssl_kin_d{args.dim}_p{args.proj_out}_dr{args.drop_prob}_s{args.seed_idx}{args.tag_suffix}"
        with claim_task_nonblocking(tkey) as ok:
            if ok:
                run_train_ssl_kinematic(
                    args.dim, proj_out=args.proj_out, drop_prob=args.drop_prob,
                    seed_idx=args.seed_idx, epochs=args.epochs or 20, device=device, logical_gpu=args.gpu, force=args.force,
                    ssl_aug=args.ssl_aug, boost_eta_max=args.boost_eta_max, tag_suffix=args.tag_suffix,
                    eta_acceptance=args.boost_eta_acceptance,
                )
            else:
                print(f"[{tkey}] Claimed by another job, skipping.", flush=True)
    elif args.task == "train_ae_transformer":
        tkey = f"ae_tr_d{args.dim}"
        with claim_task_nonblocking(tkey) as ok:
            if ok:
                run_train_ae_transformer(args.dim, epochs=args.epochs or 30, device=device, logical_gpu=args.gpu, force=args.force)
            else:
                print(f"[{tkey}] Claimed by another job, skipping.", flush=True)
    elif args.task == "train_ae_mlp":
        tkey = f"ae_mlp_d{args.dim}"
        with claim_task_nonblocking(tkey) as ok:
            if ok:
                run_train_ae_mlp(args.dim, epochs=args.epochs or 40, device=device, logical_gpu=args.gpu, force=args.force)
            else:
                print(f"[{tkey}] Claimed by another job, skipping.", flush=True)
    elif args.task == "train_ssl_tokens":
        tkey = f"ssl_tok_d{args.dim}_p{args.proj_out}_s{args.seed_idx}"
        with claim_task_nonblocking(tkey) as ok:
            if ok:
                run_train_ssl_tokens(args.dim, proj_out=args.proj_out, seed_idx=args.seed_idx, epochs=args.epochs or 15, device=device, logical_gpu=args.gpu, force=args.force)
            else:
                print(f"[{tkey}] Claimed by another job, skipping.", flush=True)
    elif args.task == "train_supervised_3level":
        tkey = f"sup3_{args.variant}_d{args.dim}"
        with claim_task_nonblocking(tkey) as ok:
            if ok:
                run_train_supervised_3level(args.variant, latent_dim=args.dim, epochs=args.epochs or 20, device=device, logical_gpu=args.gpu, force=args.force)
            else:
                print(f"[{tkey}] Claimed by another job, skipping.", flush=True)


if __name__ == "__main__":
    main()
