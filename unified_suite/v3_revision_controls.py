#!/usr/bin/env python3
"""
v3_revision_controls.py: Referee-hardening GPU controls following the Codex Astra audit:
  1. supervised_zq_e2e_d64: Direct 8-layer Pre-LN Set Transformer on fixed 8-D post-VQ codebook
     vectors z_{q,ij} = e_{k*_{ij}} in R^8, cleanly separating pure vector-quantisation rounding
     (z_e -> z_q) from replacing metric coordinates with an uninitialised 8192x64 ID lookup table.
  2. (removed in v4) supervised_e2e_capped_d64 & supcon_capped_d64: every continuous model now reads capped vq6,
     so the capped feat7 controls are obsolete (decision C, 2026-12-04).
  3. Post-projection S^63 evaluation (ssl_kinematic_d64_postproj, ssl_tokens_d64_postproj,
     supcon_d64_postproj): Downstream probes & 250-null shape-only NPLM on unit-normalised
     projection-head outputs p_hat = g(z)/||g(z)||_2 in S^63.
  4. ssl_tokens_d2_proj2_mseed: Matched-seed D=2 S^1 control (exact same RNG seed 408 as
     ssl_tokens_d2) removing RNG-seed confounding from the D=2 projection-width comparison.
  5. Manifest rebuild.
Pass --results-root (or FM_RESULTS_BASE) and optionally --m-centers (NPLM centres, default ceil(sqrt(N_R))).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "Tokenization-scripts" / "scripts"))

from phase2_prepare_and_extract import extract_set_transformer
from pretrain_ssl_contrastive_tokens import TokenSetTransformerEncoder
from train_and_extract import simclr_nt_xent_loss
from v3_common import (
    CACHE_V3_DIR,
    CKPT_V3_DIR,
    EMBED_V3_DIR,
    EVAL_PARQUET,
    NPLM_V3_DIR,
    PROBE_V3_DIR,
    HardwareCarbonTracker,
    ProjectionHead,
    SM_LABELS,
    SetTransformerEncoder,
    TRAIN_PARQUET,
    add_results_root_arg,
    require_explicit_results_root,
    claim_task_nonblocking,
    gpfs_lock,
    load_events_v3,
    raw6_to_vqvae6_np,
    save_v3_embedding,
    set_seed,
)
import v3_eval_suite
from v3_eval_suite import run_nplm_sweep_v3, run_paired_probes_v3
from v3_train_suite import supervised_simclr_loss_gpu
from vqvae_tracks import TrackVQVAE


def train_zq_e2e(
    mode: str = "zq",
    latent_dim: int = 64,
    epochs: int = 20,
    batch_size: int = 512,
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
):
    assert mode == "zq", "feat7_capped was removed in v4 (decision C)"
    tag = f"supervised_zq_e2e_d{latent_dim}"
    if not force and (EMBED_V3_DIR / f"{tag}.npz").exists():
        print(f"[{tag}] Already exists, skipping training.", flush=True)
        return tag

    save_dir = CKPT_V3_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    # Match exact seeds of ze (666) and feat7 (664)
    set_seed(600 + latent_dim + (2 if mode == "zq" else 0))

    tr_data = load_events_v3(TRAIN_PARQUET, max_tracks=128, sm_only=True)
    labels_all = tr_data["labels"]
    N_all = len(labels_all)
    rng = np.random.default_rng(42)
    perm_all = rng.permutation(N_all)
    n_val = int(0.05 * N_all)
    va_idx = np.sort(perm_all[:n_val])
    tr_idx = np.sort(perm_all[n_val:])

    if mode == "zq":
        vq_ckpt = torch.load(CKPT_V3_DIR / "vqvae_v3" / "vqvae_best.pt", map_location="cpu")
        codebook_np = vq_ckpt["state_dict"]["vq.codebook"].float().numpy()  # (8192, 8)
        tc = np.load(CACHE_V3_DIR / "train_sm_vq_tokens_v3.npz")
        tok_tr = np.maximum(tc["tokens"], 0)
        m_np = tc["mask"]
        x_np = codebook_np[tok_tr].astype(np.float32)
        x_np[~m_np] = 0.0
        del tc, tok_tr
        encoder = SetTransformerEncoder(in_dim=8, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True).to(device)
        scaler = None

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
        f"train_{tag}", "supervised_3level_ctrl", logical_gpu=logical_gpu,
        metadata={"mode": mode, "latent_dim": latent_dim, "epochs": epochs},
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
                xb = x_tr_gpu[idx, :mt, :]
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
                    xb = x_va_gpu[st:en, :mt, :]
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
            rtmp = resume_path.with_name(f".resume.tmp.{os.getpid()}.pt")
            torch.save({
                "epoch": epoch, "encoder": encoder.state_dict(), "head": head.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "best_val_loss": best_val_loss, "best_enc": best_enc, "best_head": best_head,
                "history": history, "wall_sec": c_sec, "gpu_joules": c_j,
            }, rtmp)
            os.replace(rtmp, resume_path)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs}: tr_acc={correct/total:.4f}, val_acc={val_acc:.4f} ({dt:.1f}s)", flush=True)

    del x_tr_gpu, m_tr_gpu, y_tr_gpu, x_va_gpu, m_va_gpu, y_va_gpu
    torch.cuda.empty_cache()

    encoder.load_state_dict(best_enc)
    head.load_state_dict(best_head)
    torch.save(best_enc, save_dir / "encoder.pt")
    torch.save(best_head, save_dir / "head.pt")
    pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

    ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
    N_ev = len(ev_data["labels"])
    encoder.eval()
    head.eval()
    z_list, logits_list = [], []

    with torch.no_grad():
        if mode == "zq":
            vq_ckpt = torch.load(CKPT_V3_DIR / "vqvae_v3" / "vqvae_best.pt", map_location="cpu")
            cb_gpu = vq_ckpt["state_dict"]["vq.codebook"].float().to(device)
            tc = np.load(CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz")
            tok_ev, m_ev = tc["tokens"], tc["mask"]
            for st in range(0, N_ev, 2048):
                en = min(st + 2048, N_ev)
                mb = m_ev[st:en]
                mt = max(int(mb.sum(axis=1).max()), 1)
                tb_t = torch.from_numpy(tok_ev[st:en, :mt].astype(np.int64)).clamp(min=0).to(device)
                mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                zq_b = cb_gpu[tb_t].masked_fill(~mb_t.unsqueeze(-1), 0.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb = encoder(zq_b, mb_t)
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
        {"family": "supervised_3level", "variant": mode, "max_t": 128, "epochs": epochs, "full_eval_sm3_e2e_acc": full_sm3_acc},
        extra={"sm3_logits": logits_ev.astype(np.float32)},
    )
    return tag


def extract_postproj_and_matched_d2(
    device: torch.device = torch.device("cuda"),
    logical_gpu: int = 0,
    force: bool = False,
) -> list[str]:
    done_models = []
    # 1. Extract unit-normalised post-projection embeddings p_hat in S^63 for d64 models
    for base_m in ["ssl_kinematic_d64", "ssl_tokens_d64", "supcon_d64"]:
        tag = f"{base_m}_postproj"
        if force or not (EMBED_V3_DIR / f"{tag}.npz").exists():
            d = np.load(EMBED_V3_DIR / f"{base_m}.npz")
            z = d["z"].astype(np.float32)
            ph = ProjectionHead(in_dim=64, hidden_dim=64, out_dim=64).to(device)
            ph.load_state_dict(torch.load(CKPT_V3_DIR / base_m / "proj_head.pt", map_location=device))
            ph.eval()
            outs = []
            with torch.no_grad():
                for st in range(0, len(z), 32768):
                    outs.append(ph(torch.from_numpy(z[st:st+32768]).to(device)).cpu().numpy())
            p_hat = np.concatenate(outs, axis=0)
            ev_stub = {
                "labels": d["labels"],
                "event_ids": d["event_ids"],
                "lengths": d["n_tracks"],
            }
            save_v3_embedding(tag, p_hat, ev_stub, {"family": "postproj_ctrl", "source_model": base_m, "space": "S63"})
        done_models.append(tag)

    # 2. Train matched-seed ssl_tokens_d2_proj2_mseed (exact RNG seed 408 = 342 + 2 + 64 as ssl_tokens_d2)
    mtag = "ssl_tokens_d2_proj2_mseed"
    if force or not (EMBED_V3_DIR / f"{mtag}.npz").exists():
        save_dir = CKPT_V3_DIR / mtag
        save_dir.mkdir(parents=True, exist_ok=True)
        set_seed(342 + 2 + 64)  # exact seed 408 matching ssl_tokens_d2!

        vq_dir = CKPT_V3_DIR / "vqvae_v3"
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

        epochs, batch_size = 15, 512
        encoder = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=2).to(device)
        proj_head = ProjectionHead(in_dim=2, hidden_dim=64, out_dim=2).to(device)
        params = list(encoder.parameters()) + list(proj_head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-6)
        steps_per_ep = N // batch_size
        total_steps = epochs * steps_per_ep
        warmup_steps = 500
        lr_fn = lambda s: min(1.0, (s + 1) / warmup_steps) * 0.5 * (1.0 + math.cos(math.pi * max(0.0, s - warmup_steps) / max(1, total_steps - warmup_steps)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        def make_tok_view(xb: torch.Tensor, mb: torch.Tensor):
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
        start_ep, history = 1, []
        if resume_path.exists() and not force:
            rc = torch.load(resume_path, map_location=device)
            encoder.load_state_dict(rc["encoder"])
            proj_head.load_state_dict(rc["proj_head"])
            opt.load_state_dict(rc["opt"])
            sched.load_state_dict(rc["sched"])
            start_ep = int(rc["epoch"]) + 1
            history = rc["history"]

        for epoch in range(start_ep, epochs + 1):
            t0 = time.time()
            encoder.train()
            proj_head.train()
            perm = torch.randperm(N, device=device)
            ep_loss = 0.0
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
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())
            dt = time.time() - t0
            history.append({"epoch": epoch, "loss": ep_loss / steps_per_ep, "sec": dt})
            rtmp = resume_path.with_name(f".resume.tmp.{os.getpid()}.pt")
            torch.save({"epoch": epoch, "encoder": encoder.state_dict(), "proj_head": proj_head.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history}, rtmp)
            os.replace(rtmp, resume_path)
            print(f"[{mtag}] Epoch {epoch:02d}/{epochs}: loss={ep_loss/steps_per_ep:.4f} ({dt:.1f}s)", flush=True)

        del vq6_gpu, mask_gpu, len_gpu
        torch.cuda.empty_cache()
        torch.save(encoder.state_dict(), save_dir / "encoder.pt")
        torch.save(proj_head.state_dict(), save_dir / "proj_head.pt")
        pd.DataFrame(history).to_csv(save_dir / "training_history.csv", index=False)

        ev_data = load_events_v3(EVAL_PARQUET, max_tracks=128, sm_only=False)
        tc = np.load(CACHE_V3_DIR / "eval_all_vq_tokens_v3.npz")
        tok_ev, m_ev = tc["tokens"], tc["mask"]
        encoder.eval()
        z_list = []
        with torch.no_grad():
            for st in range(0, len(ev_data["labels"]), 2048):
                en = min(st + 2048, len(ev_data["labels"]))
                mb = m_ev[st:en]
                mt = max(int(mb.sum(axis=1).max()), 1)
                tb_t = torch.from_numpy(tok_ev[st:en, :mt].astype(np.int64)).clamp(min=0).to(device)
                mb_t = torch.from_numpy(mb[:, :mt]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb = encoder(tb_t, mb_t)
                z_list.append(zb.float().cpu().numpy())
        save_v3_embedding(mtag, np.concatenate(z_list, axis=0), ev_data, {"family": "ssl_tokens_ctrl", "max_t": 128, "proj_out": 2, "matched_seed": 408, "epochs": epochs})

    done_models.append(mtag)
    return done_models


def rebuild_manifest():
    # Rebuild the complete manifest.json from the embedding provenance (symlinked unchanged embeddings included).
    items = []
    for fpath in sorted(glob.glob(str(EMBED_V3_DIR / "*.npz"))):
        stem = Path(fpath).stem
        d = np.load(fpath, mmap_mode="r")
        prov = json.loads(str(d["provenance_json"])) if "provenance_json" in d.files else {}
        prov["model"] = stem
        items.append(prov)
    manifest_path = EMBED_V3_DIR / "manifest.json"
    with gpfs_lock(manifest_path):
        manifest_path.write_text(json.dumps(items, indent=2))
    print(f"[manifest] Rebuilt {manifest_path} with {len(items)} models.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=[
        "zq_e2e",
        "postproj_and_d2mseed",
        "finalize_tables",
    ])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--m-centers", type=int, default=None, help="NPLM centres override (default ceil(sqrt(N_R)))")
    add_results_root_arg(ap)
    args = ap.parse_args()
    require_explicit_results_root()
    v3_eval_suite.M_CENTERS_OVERRIDE = args.m_centers

    device = torch.device(f"cuda:{args.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    if args.task == "zq_e2e":
        with claim_task_nonblocking("rev_zq_e2e") as ok:
            if ok:
                t = train_zq_e2e("zq", device=device, logical_gpu=args.gpu, force=args.force)
                run_paired_probes_v3(device, logical_gpu=args.gpu, models_filter=[t])
                run_nplm_sweep_v3(device, logical_gpu=args.gpu, models_filter=[t])
    elif args.task == "postproj_and_d2mseed":
        with claim_task_nonblocking("rev_postproj_d2mseed") as ok:
            if ok:
                ms = extract_postproj_and_matched_d2(device=device, logical_gpu=args.gpu, force=args.force)
                run_paired_probes_v3(device, logical_gpu=args.gpu, models_filter=ms)
                run_nplm_sweep_v3(device, logical_gpu=args.gpu, models_filter=ms)
    elif args.task == "finalize_tables":
        rebuild_manifest()
        run_paired_probes_v3(device, logical_gpu=args.gpu)


if __name__ == "__main__":
    main()
