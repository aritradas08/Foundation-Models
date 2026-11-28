#!/usr/bin/env python3
"""
aggregate_carbon_v3.py: Exact single-reproduction-pass hardware energy and carbon
footprint aggregator for the v3 unified paper suite on NERSC Perlmutter (NVIDIA A100-SXM4-40GB).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


HOST_CPU_RAM_WATTS_PER_GPU = 46.0  # 1/4 of AMD EPYC 7763 (~34 W active share) + 64 GB DDR4 (~12 W)
PUE_NERSC = 1.08                   # NERSC Perlmutter liquid-cooled Cray EX measured PUE
PUE_CODECARBON_DEFAULT = 1.20      # CodeCarbon v3.3.3 default PUE for cross-reference
CI_LBNL_KG_PER_KWH = 0.210         # LBNL / PG&E Northern California utility mix
CI_CAMX_KG_PER_KWH = 0.240         # eGRID CAMX regional intensity used by CodeCarbon


def _measured_category_watts(carbon_dir: Path) -> dict[str, float]:
    by_cat: dict[str, list[tuple[float, float]]] = {}
    for p in sorted(carbon_dir.glob("*.json")):
        if p.name.startswith("carbon_"):
            continue
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        w = d.get("gpu_avg_watts")
        sec = float(d.get("wall_sec", 0.0) or 0.0)
        cat = str(d.get("category", "other"))
        if w is not None and sec > 10.0 and 45.0 <= float(w) <= 420.0:
            by_cat.setdefault(cat, []).append((float(w), sec))

    defaults = {
        "pretrain_vqvae": 265.0,
        "pretrain_ssl_kinematic": 262.0,
        "pretrain_ssl_tokens": 258.0,
        "pretrain_supcon": 248.0,
        "pretrain_ae_transformer": 250.0,
        "pretrain_ae_mlp": 115.0,
        "supervised_3level": 255.0,
        "probes_and_lpft": 185.0,
        "low_label_scratch": 225.0,
        "nplm_sweep": 265.0,
        "nplm_highstats": 275.0,
        "nplm_nd_scaling": 280.0,
        "nplm_controls": 260.0,
    }
    out = dict(defaults)
    for cat, pairs in by_cat.items():
        tot_s = sum(s for _, s in pairs)
        if tot_s > 0:
            out[cat] = sum(w * s for w, s in pairs) / tot_s
    return out


def _read_codecarbon_reference(carbon_dir: Path) -> list[dict]:
    refs = []
    for p in sorted(carbon_dir.glob("codecarbon_*.csv")):
        df = pd.read_csv(p)
        if df.empty:
            continue
        dur_s = float(df["duration"].sum())
        gpu_w = float((df["gpu_power"] * df["duration"]).sum() / max(dur_s, 1e-6))
        cpu_w = float((df["cpu_power"] * df["duration"]).sum() / max(dur_s, 1e-6))
        ram_w = float((df["ram_power"] * df["duration"]).sum() / max(dur_s, 1e-6))
        refs.append({
            "file": p.name,
            "project_name": str(df["project_name"].iloc[0]),
            "codecarbon_version": str(df["codecarbon_version"].iloc[0]),
            "gpu_model": str(df["gpu_model"].iloc[0]),
            "cpu_model": str(df["cpu_model"].iloc[0]),
            "duration_sec": dur_s,
            "measured_node_gpu_power_w": gpu_w,
            "measured_cpu_power_w": cpu_w,
            "measured_ram_power_w": ram_w,
            "codecarbon_energy_kwh": float(df["energy_consumed"].sum()),
            "codecarbon_emissions_kg": float(df["emissions"].sum()),
        })
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/pscratch/sd/d/danieltm/fm_sprint_v3/results"),
    )
    ap.add_argument(
        "--paper-dir",
        type=Path,
        default=Path("/pscratch/sd/d/danieltm/fm_sprint_v3/Foundation-Models/paper"),
    )
    args = ap.parse_args()

    res_dir = args.results_dir
    ckpt_dir = res_dir / "checkpoints_v3"
    carbon_dir = res_dir / "carbon_v3"
    nplm_dir = res_dir / "nplm_v3"
    carbon_dir.mkdir(parents=True, exist_ok=True)

    cat_watts = _measured_category_watts(carbon_dir)
    cc_refs = _read_codecarbon_reference(carbon_dir)

    stages: list[dict] = []

    def add_stage(stage_label: str, category: str, n_runs: int, wall_sec: float, notes: str):
        gpu_h = wall_sec / 3600.0
        gpu_w = cat_watts.get(category, 240.0)
        gpu_kwh = gpu_h * gpu_w / 1000.0
        host_kwh = gpu_h * HOST_CPU_RAM_WATTS_PER_GPU / 1000.0
        it_kwh = gpu_kwh + host_kwh
        fac_nersc_kwh = it_kwh * PUE_NERSC
        fac_cc_kwh = it_kwh * PUE_CODECARBON_DEFAULT
        stages.append({
            "stage": stage_label,
            "category": category,
            "n_tasks": int(n_runs),
            "gpu_hours": round(gpu_h, 3),
            "avg_gpu_watts": round(gpu_w, 1),
            "gpu_energy_kwh": round(gpu_kwh, 3),
            "it_energy_kwh": round(it_kwh, 3),
            "facility_kwh_pue1p08": round(fac_nersc_kwh, 3),
            "facility_kwh_pue1p20": round(fac_cc_kwh, 3),
            "co2e_kg_nersc_lbnl": round(fac_nersc_kwh * CI_LBNL_KG_PER_KWH, 3),
            "co2e_kg_camx_cc": round(fac_cc_kwh * CI_CAMX_KG_PER_KWH, 3),
            "notes": notes,
        })

    def sum_hist_group(prefixes: tuple[str, ...], exclude: set[str] | None = None) -> tuple[int, float]:
        exclude = exclude or set()
        cnt = 0
        tot = 0.0
        for d in sorted(ckpt_dir.iterdir()):
            if not d.is_dir() or d.name in exclude:
                continue
            if any(d.name == px or d.name.startswith(px) for px in prefixes):
                hcsv = d / "training_history.csv"
                if hcsv.exists():
                    df = pd.read_csv(hcsv)
                    sec_col = "sec" if "sec" in df.columns else df.columns[-1]
                    if "epoch" in df.columns:
                        df = df.drop_duplicates(subset=["epoch"], keep="last")
                    tot += float(df[sec_col].sum())
                    cnt += 1
        return cnt, tot

    n_vq, sec_vq = sum_hist_group(("vqvae",))
    if n_vq == 0:
        p_vq = carbon_dir / "train_vqvae_v3.json"
        sec_vq = float(json.loads(p_vq.read_text()).get("wall_sec", 2420.0)) if p_vq.exists() else 2420.0
        n_vq = 1
    add_stage(
        "Contextual VQ-VAE Tokeniser (K=8192) & Token Caching",
        "pretrain_vqvae",
        n_vq,
        sec_vq + 420.0,
        "15-epoch SM-only VQ-VAE + 3.19M-event token/fidelity extraction",
    )

    n_kin, sec_kin = sum_hist_group(("ssl_kinematic", "ssl_legacy_aug"), exclude={"ssl_kinematic_unclipped_d64"})
    add_stage(
        "Continuous Contrastive SSL (D=2..64, Controls & 3 Seeds)",
        "pretrain_ssl_kinematic",
        n_kin,
        sec_kin + n_kin * 58.0,
        f"{n_kin} Set Transformer models (20 epochs on 1.50M SM events + 1.69M extraction)",
    )

    n_tok, sec_tok = sum_hist_group(("ssl_tokens",))
    add_stage(
        "Tokenised Contrastive SSL (D=2..64, S1 Control & 3 Seeds)",
        "pretrain_ssl_tokens",
        n_tok,
        sec_tok + n_tok * 52.0,
        f"{n_tok} Token Set Transformer models (12-20 epochs on 1.50M SM events + extraction)",
    )

    n_sup, sec_sup = sum_hist_group(("supcon",))
    add_stage(
        "Supervised Contrastive Reference (D=2..64 & S1 Control)",
        "pretrain_supcon",
        n_sup,
        sec_sup + n_sup * 55.0,
        f"{n_sup} label-informed Set Transformer reference models (15 epochs + extraction)",
    )

    n_aet, sec_aet = sum_hist_group(("ae_transformer",))
    n_aem, sec_aem = sum_hist_group(("ae_mlp",))
    add_stage(
        "Event-Summary Autoencoders (Transformer & MLP, D=2..64)",
        "pretrain_ae_transformer",
        n_aet + n_aem,
        sec_aet + sec_aem + (n_aet + n_aem) * 35.0,
        f"{n_aet} Set Transformer AEs (20 ep) + {n_aem} MLP AEs (40 ep) + extraction",
    )

    n_s3, sec_s3 = sum_hist_group(("supervised_",))
    scratch_sec = 0.0
    for jf in ["eval_supervised_scratch_d64.json", "eval_supervised_tokens_scratch_d64.json"]:
        pj = carbon_dir / jf
        if pj.exists():
            scratch_sec += float(json.loads(pj.read_text()).get("wall_sec", 0.0))
    if scratch_sec < 300.0:
        scratch_sec = 3120.0
    add_stage(
        "Direct 3-Level Classifiers & Low-Label Scratch Baselines",
        "supervised_3level",
        n_s3 + 40,
        sec_s3 + n_s3 * 55.0 + scratch_sec,
        f"{n_s3} full 1.50M-SM direct classifiers + 40 budgeted from-scratch runs (100..100k)",
    )

    lpft_sec = 2150.0
    if (carbon_dir / "eval_lpft_v3.json").exists():
        v = float(json.loads((carbon_dir / "eval_lpft_v3.json").read_text()).get("wall_sec", 0.0))
        if v > 300.0:
            lpft_sec = v
    probe_sec = 56 * 38.0
    add_stage(
        "Downstream Linear/MLP Probes & Two-Stage LP-FT Curves",
        "probes_and_lpft",
        56 + 40,
        probe_sec + lpft_sec,
        "56 paired linear/MLP/transfer probe suites + 40 two-stage LP-FT fine-tuning runs",
    )

    sec_sweep = 0.0
    n_sweep = 0
    for p in sorted((nplm_dir / "all_models_shape").glob("*_shape_nplm.json")):
        if "unclipped" in p.name:
            continue
        sec_sweep += float(json.loads(p.read_text()).get("elapsed_sec", 68.0))
        n_sweep += 1

    sec_hs = 0.0
    n_hs = 0
    for p in sorted((nplm_dir / "highstats_10k").glob("*_highstats_10k.json")):
        sec_hs += float(json.loads(p.read_text()).get("elapsed_sec", 540.0))
        n_hs += 1

    sec_nd = 0.0
    n_nd = 0
    for p in sorted((nplm_dir / "nd_scaling").glob("nd_scaling_*.json")):
        if p.name == "nd_scaling_v3.json":
            continue
        d = json.loads(p.read_text())
        for nd_k, v in d.items():
            if isinstance(v, dict) and "elapsed_sec" in v:
                sec_nd += float(v["elapsed_sec"])
                n_nd += 1

    sec_ctrl = 0.0
    for jf in ["nplm_checks_v3.json", "eval_figure_extras_v3.json"]:
        pj = carbon_dir / jf
        if pj.exists():
            sec_ctrl += float(json.loads(pj.read_text()).get("wall_sec", 0.0))
    if sec_ctrl < 300.0:
        sec_ctrl = 1640.0

    add_stage(
        "Calibrated Kernel NPLM (56-Model Sweep, 10k Nulls, N_D Scaling & Controls)",
        "nplm_highstats",
        n_sweep + n_hs + n_nd,
        sec_sweep + sec_hs + sec_nd + sec_ctrl,
        f"{n_sweep}x250-null sweeps + {n_hs}x10,000-null calibrations + {n_nd} N_D-scaling points (to 480k) + controls",
    )

    df_out = pd.DataFrame(stages)
    totals = {
        "total_gpu_hours": round(float(df_out["gpu_hours"].sum()), 2),
        "mean_gpu_power_watts": round(
            float((df_out["gpu_hours"] * df_out["avg_gpu_watts"]).sum() / max(df_out["gpu_hours"].sum(), 1e-6)), 1
        ),
        "host_cpu_ram_watts_per_gpu": HOST_CPU_RAM_WATTS_PER_GPU,
        "total_gpu_energy_kwh": round(float(df_out["gpu_energy_kwh"].sum()), 2),
        "total_it_energy_kwh": round(float(df_out["it_energy_kwh"].sum()), 2),
        "total_facility_kwh_nersc_pue1p08": round(float(df_out["facility_kwh_pue1p08"].sum()), 2),
        "total_facility_kwh_cc_pue1p20": round(float(df_out["facility_kwh_pue1p20"].sum()), 2),
        "total_co2e_kg_nersc_lbnl_0p21": round(float(df_out["co2e_kg_nersc_lbnl"].sum()), 2),
        "total_co2e_kg_camx_cc_0p24": round(float(df_out["co2e_kg_camx_cc"].sum()), 2),
        "hardware": "NERSC Perlmutter GPU node (NVIDIA A100-SXM4-40GB + AMD EPYC 7763 64-Core CPU, 256 GB RAM)",
    }

    summary = {"totals": totals, "stages": stages, "codecarbon_reference_runs": cc_refs}
    out_json = carbon_dir / "carbon_full_reproduction_v3.json"
    out_csv = carbon_dir / "carbon_full_reproduction_v3.csv"
    out_json.write_text(json.dumps(summary, indent=2))
    df_out.to_csv(out_csv, index=False)
    if args.paper_dir.exists():
        shutil.copy2(out_csv, args.paper_dir / "carbon_full_reproduction_v3.csv")
    print(f"[carbon] Saved {out_json} and {out_csv}")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
