#!/usr/bin/env python3
"""
v3_dispatch_node.py: Dynamic 4-GPU work-stealing dispatcher for beam-capped
ssl_kinematic retraining (fixing the 150 >7 TeV Kalman curvature-underflow outliers
in training_pu0.parquet) + downstream probe/NPLM re-evaluation & consolidation.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from multiprocessing import Process
from pathlib import Path

SUITE = Path(__file__).resolve().parent
PY = "/global/common/software/nersc9/pytorch/2.13.0/bin/python"
RES = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results")
EMB = RES / "embeddings_v3"
LOGS = RES / "logs_v3"
PROBES_DIR = RES / "probes_v3"
NPLM_SWEEP_DIR = RES / "nplm_v3" / "all_models_shape"
NPLM_HS_DIR = RES / "nplm_v3" / "highstats_10k"
NPLM_CHK_DIR = RES / "nplm_v3" / "checks"
NPLM_ND_DIR = RES / "nplm_v3" / "nd_scaling"

sys.path.insert(0, str(SUITE))
from v3_common import claim_task_nonblocking

TRAIN_QUEUE = [
    ("ssl_kinematic_d64", "train_ssl_kin_bc_d64", ["--task", "train_ssl_kinematic", "--dim", "64"]),
    ("ssl_kinematic_d32", "train_ssl_kin_bc_d32", ["--task", "train_ssl_kinematic", "--dim", "32"]),
    ("ssl_kinematic_d16", "train_ssl_kin_bc_d16", ["--task", "train_ssl_kinematic", "--dim", "16"]),
    ("ssl_kinematic_d8", "train_ssl_kin_bc_d8", ["--task", "train_ssl_kinematic", "--dim", "8"]),
    ("ssl_kinematic_d4", "train_ssl_kin_bc_d4", ["--task", "train_ssl_kinematic", "--dim", "4"]),
    ("ssl_kinematic_d2", "train_ssl_kin_bc_d2", ["--task", "train_ssl_kinematic", "--dim", "2"]),
    ("ssl_kinematic_d2_proj2", "train_ssl_kin_bc_d2_proj2", ["--task", "train_ssl_kinematic", "--dim", "2", "--proj-out", "2"]),
    ("ssl_kinematic_drop_d64", "train_ssl_kin_bc_drop_d64", ["--task", "train_ssl_kinematic", "--dim", "64", "--drop-prob", "0.10"]),
    ("ssl_legacy_aug_d64", "train_ssl_legacy_bc_d64", ["--task", "train_ssl_kinematic", "--dim", "64", "--legacy-aug"]),
    ("ssl_kinematic_d64_s1", "train_ssl_kin_bc_d64_s1", ["--task", "train_ssl_kinematic", "--dim", "64", "--seed-idx", "1"]),
    ("ssl_kinematic_d64_s2", "train_ssl_kin_bc_d64_s2", ["--task", "train_ssl_kinematic", "--dim", "64", "--seed-idx", "2"]),
]


def _run_eval_if_claimed(lock_key: str, done_path: Path | None, log_name: str, cli_args: list[str], env: dict):
    if done_path is not None and done_path.exists():
        return
    with claim_task_nonblocking(lock_key) as ok:
        if not ok:
            return
        with open(LOGS / f"{log_name}.log", "a") as lf:
            subprocess.run([PY, str(SUITE / "v3_eval_suite.py"), *cli_args, "--gpu", "0"], stdout=lf, stderr=lf, env=env)


def gpu_worker(gpu_idx: int):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    for d in [LOGS, PROBES_DIR, NPLM_SWEEP_DIR, NPLM_HS_DIR, NPLM_CHK_DIR, NPLM_ND_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    jid_num = int(os.environ.get("SLURM_JOB_ID", "0") or "0")
    time.sleep((jid_num % 5) * 2.5 + gpu_idx * 1.1)

    # 1. Drain beam-capped ssl_kinematic training models
    for npz_stem, log_name, cli_args in TRAIN_QUEUE:
        if (EMB / f"{npz_stem}.npz").exists():
            continue
        with open(LOGS / f"{log_name}.log", "a") as lf:
            subprocess.run([PY, str(SUITE / "v3_train_suite.py"), *cli_args, "--gpu", "0"], stdout=lf, stderr=lf, env=env)

    # 2. Per-model paired probes + 250-null NPLM for any newly trained embeddings
    for npz_path in sorted(EMB.glob("*.npz")):
        mname = npz_path.stem
        _run_eval_if_claimed(
            f"probe_bc_{mname}", PROBES_DIR / f"{mname}_probe_detail.json",
            f"probe_{mname}", ["--step", "probes", "--models", mname], env,
        )
        _run_eval_if_claimed(
            f"nplm250_bc_{mname}", NPLM_SWEEP_DIR / f"{mname}_shape_nplm.json",
            f"pre_nplm_{mname}", ["--step", "nplm_sweep", "--models", mname], env,
        )

    # 3. Re-run ssl_kinematic_d64 highstats_10k, nd_scaling, lpft, & figure_extras once ssl_kinematic_d64.npz exists
    if (EMB / "ssl_kinematic_d64.npz").exists():
        _run_eval_if_claimed(
            "hs10k_bc_ssl_kin_d64", NPLM_HS_DIR / "ssl_kinematic_d64_highstats_10k.json",
            "eval_hs_ssl_kinematic_d64", ["--step", "nplm_highstats", "--models", "ssl_kinematic_d64"], env,
        )
        _run_eval_if_claimed(
            "ndscale_bc_ssl_kin_d64", None,
            "eval_nd_ssl_kinematic_d64", ["--step", "nd_scaling", "--models", "ssl_kinematic_d64"], env,
        )
        _run_eval_if_claimed("lpft_bc_ssl_kin_d64", None, "eval_lpft", ["--step", "lpft"], env)
        _run_eval_if_claimed("fig_extras_bc_v3", NPLM_CHK_DIR / "physics_controls_v3.csv", "eval_fig_extras", ["--step", "figure_extras"], env)
        _run_eval_if_claimed("nplm_checks_bc_v3", NPLM_CHK_DIR / "poisson_vs_fixed_nd_v3.csv", "eval_nplm_checks", ["--step", "nplm_checks"], env)

    # 4. Consolidate all CSVs & carbon logs
    if gpu_idx == 0:
        with open(LOGS / "consolidate_all.log", "a") as lf:
            subprocess.run([PY, str(SUITE / "v3_eval_suite.py"), "--step", "probes", "--gpu", "0"], stdout=lf, stderr=lf, env=env)
            subprocess.run([PY, str(SUITE / "v3_eval_suite.py"), "--step", "nplm_sweep", "--gpu", "0"], stdout=lf, stderr=lf, env=env)
            subprocess.run([PY, str(SUITE / "v3_eval_suite.py"), "--step", "nplm_highstats", "--gpu", "0"], stdout=lf, stderr=lf, env=env)
            subprocess.run([PY, str(SUITE / "v3_eval_suite.py"), "--step", "summarize_all", "--gpu", "0"], stdout=lf, stderr=lf, env=env)


if __name__ == "__main__":
    procs = [Process(target=gpu_worker, args=(g,)) for g in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
