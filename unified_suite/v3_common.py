#!/usr/bin/env python3
"""
v3_common.py: Shared streaming low-RAM dataset caching, zero-leakage verification,
NVML hardware energy / carbon footprint tracking, and standardized embedding I/O
for the v3 unified suite on Aritra's canonical disjoint split:
  - Pretraining (SM only, label < 3): /global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/training_pu0.parquet
  - Downstream evaluation (all 5 classes): /global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/evaluation_pu0.parquet
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from common import (
    AEDecoder,
    ETA_ACCEPTANCE,
    INPUT_FEATURE_SET,
    MLPEncoder,
    N_TRACK_FEATS,
    P_CAP_GEV,
    ProjectionHead,
    SM_LABELS,
    SSL_AUG_MODES,
    SetTransformerEncoder,
    VQ6_FEAT_NAMES,
    augment_batch_kinematic_torch,
    augment_batch_vq6_torch,
    cap_raw6_beam_energy_np,
    compute_event_summaries_np,
    compute_summaries28_np,
    fit_track_scaler,
    raw6_to_feat7_np,
    raw6_to_input_np,
    raw6_to_vqvae6_np,
    symlog_np,
)


def _apply_results_root_from_argv() -> None:
    """
    Single results-root setting: `--results-root PATH` on the command line of any v3/v4 entry script
    (parsed here, before the module-level paths below are built) or the env var FM_RESULTS_BASE.
    The CLI flag wins over the env var. Every output (checkpoints, embeddings, probes, NPLM, carbon, logs)
    goes under this root.
    """
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--results-root" and i + 1 < len(argv):
            os.environ["FM_RESULTS_BASE"] = argv[i + 1]
        elif a.startswith("--results-root="):
            os.environ["FM_RESULTS_BASE"] = a.split("=", 1)[1]


_apply_results_root_from_argv()


_OLD_V3_ROOTS = {
    "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results",
    "/pscratch/sd/d/danieltm/fm_sprint_v3/results",
}


def require_explicit_results_root() -> None:
    """
    The v4 (vq6cap) code must not write into a v3 (feat7) results tree: skip-if-exists logic would silently reuse
    feat7 embeddings there. Require an explicit root (--results-root or FM_RESULTS_BASE) that is not one of the
    two v3 roots (set FM_ALLOW_V3_ROOT=1 to override on purpose).
    """
    root = os.environ.get("FM_RESULTS_BASE")
    if not root:
        raise SystemExit("[v4] Set --results-root PATH (or FM_RESULTS_BASE): refusing to default to the v3 results root.")
    if os.path.realpath(root).rstrip("/") in {os.path.realpath(r) for r in _OLD_V3_ROOTS} and os.environ.get("FM_ALLOW_V3_ROOT") != "1":
        raise SystemExit(f"[v4] {root} is a v3 (feat7) results root; use a new root (set FM_ALLOW_V3_ROOT=1 to override).")


def add_results_root_arg(parser) -> None:
    """Registers --results-root on an argparse parser (the value is already applied at import time)."""
    parser.add_argument(
        "--results-root", type=str, default=None,
        help="Results root for all outputs (overrides env FM_RESULTS_BASE). Applied at import time.",
    )

TRAIN_PARQUET_DEFAULT = Path("/global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/training_pu0.parquet")
EVAL_PARQUET_DEFAULT = Path("/global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/evaluation_pu0.parquet")

RESULTS_BASE_DEFAULT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results")
CACHE_V3_DIR = Path(os.environ.get("FM_CACHE_V3_DIR", "/pscratch/sd/d/danieltm/fm_cache_v3"))

TRAIN_PARQUET = Path(os.environ.get("FM_TRAIN_PARQUET", str(TRAIN_PARQUET_DEFAULT)))
EVAL_PARQUET = Path(os.environ.get("FM_EVAL_PARQUET", str(EVAL_PARQUET_DEFAULT)))
RESULTS_BASE = Path(os.environ.get("FM_RESULTS_BASE", str(RESULTS_BASE_DEFAULT)))

CKPT_V3_DIR = RESULTS_BASE / "checkpoints_v3"
EMBED_V3_DIR = RESULTS_BASE / "embeddings_v3"
PROBE_V3_DIR = RESULTS_BASE / "probes_v3"
NPLM_V3_DIR = RESULTS_BASE / "nplm_v3"
FID_V3_DIR = RESULTS_BASE / "vqvae_fidelity_v3"
CARBON_V3_DIR = RESULTS_BASE / "carbon_v3"
LOGS_V3_DIR = RESULTS_BASE / "logs_v3"
FIGURES_V3_DIR = RESULTS_BASE / "figures_v3"

DIMS_V3 = [2, 4, 8, 16, 32, 64]


def feature_set_tag() -> str:
    """Feature-set name embedded in every derived cache / scaler file name (never reuse caches across inputs)."""
    return INPUT_FEATURE_SET


def task_tag(shard: str | None = None, models: list[str] | None = None) -> str:
    """Unique, filesystem-safe suffix for carbon-log task ids of sharded / model-filtered eval runs."""
    parts = []
    if shard:
        parts.append(shard.replace("/", "of"))
    if models:
        ms = sorted(models)
        if len(ms) <= 2:
            parts.append("_".join(ms))
        else:
            parts.append(f"m{len(ms)}-" + hashlib.sha1(",".join(ms).encode()).hexdigest()[:8])
    return "_".join(parts) if parts else "all"

PROCESS_NAMES_V3 = {
    0: "ttbar",
    1: "ggf",
    2: "dihiggs",
    3: "higgs_portal_v2",
    4: "hidden_valley",
}
SIGNAL_NAMES_V3 = {
    3: "higgs_portal_v2",
    4: "hidden_valley",
}


@contextmanager
def gpfs_lock(lock_path: str | Path, timeout: float = 600.0):
    lp = str(lock_path) + ".dirlock"
    t0 = time.time()
    while True:
        try:
            os.mkdir(lp)
            break
        except FileExistsError:
            if time.time() - t0 > timeout:
                try:
                    os.rmdir(lp)
                except OSError:
                    pass
            time.sleep(0.1)
    try:
        yield
    finally:
        try:
            os.rmdir(lp)
        except OSError:
            pass


@contextmanager
def claim_task_nonblocking(task_key: str, stale_sec: float = 10_800.0):
    """
    Non-blocking cooperative task lock across Slurm jobs (shared / debug / preempt / regular).
    Stores SLURM_JOB_ID in owner.txt; if a prior holder job is no longer RUNNING in Slurm,
    automatically reclaims the lock so epoch-level resume_ckpt.pt continues immediately!
    """
    import subprocess
    CKPT_V3_DIR.mkdir(parents=True, exist_ok=True)
    lpath = CKPT_V3_DIR / f".claim_{task_key}.lock"
    owner_f = lpath / "owner.txt"
    my_jid = os.environ.get("SLURM_JOB_ID", f"local_{os.getpid()}")
    claimed = False

    def _try_mkdir() -> bool:
        try:
            os.mkdir(lpath)
        except FileExistsError:
            return False
        try:
            with open(owner_f, "w") as f:
                f.write(f"{my_jid}\n{socket.gethostname()}\n{time.time()}\n")
            return True
        except OSError:
            try:
                os.rmdir(lpath)
            except OSError:
                pass
            return False

    claimed = _try_mkdir()
    if not claimed:
        reclaim = False
        try:
            age = time.time() - lpath.stat().st_mtime
            if age > stale_sec:
                reclaim = True
            elif (not owner_f.exists()) and age > 15.0:
                reclaim = True
            elif owner_f.exists() and age > 5.0:
                lines = owner_f.read_text().strip().splitlines()
                old_jid = lines[0].strip() if lines else ""
                if old_jid.isdigit() and old_jid != my_jid:
                    res = subprocess.run(["squeue", "-h", "-j", old_jid, "-o", "%t"], capture_output=True, text=True, timeout=5)
                    st = res.stdout.strip()
                    if st not in {"R", "CG"}:
                        reclaim = True
        except Exception:
            reclaim = False

        if reclaim:
            try:
                if owner_f.exists():
                    owner_f.unlink()
                os.rmdir(lpath)
            except OSError:
                pass
            claimed = _try_mkdir()

    try:
        yield claimed
    finally:
        if claimed:
            try:
                if owner_f.exists():
                    owner_f.unlink()
                os.rmdir(lpath)
            except OSError:
                pass


def load_set_encoder_checked(state_dict: dict, latent_dim: int, expected_in_dim: int, device) -> SetTransformerEncoder:
    """Builds a SetTransformerEncoder with in_dim read from the checkpoint and refuses a feature-count mismatch."""
    ck_in = int(state_dict["input_proj.weight"].shape[1])
    if ck_in != expected_in_dim:
        raise ValueError(
            f"Checkpoint expects {ck_in} input features but the data has {expected_in_dim}: "
            f"refusing to mix feature sets (current set: {INPUT_FEATURE_SET})."
        )
    enc = SetTransformerEncoder(in_dim=ck_in, latent_dim=latent_dim, norm_first=True, activation="gelu", use_out_norm=True)
    enc.load_state_dict(state_dict)
    return enc.to(device)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_effective_rank(z: np.ndarray, max_rows: int = 100_000) -> float:
    """Roy & Vetterli (2007) spectral-entropy effective rank on centered SM embeddings."""
    if len(z) > max_rows:
        rng = np.random.default_rng(42)
        z = z[rng.choice(len(z), size=max_rows, replace=False)]
    zc = z.astype(np.float64) - z.mean(axis=0, dtype=np.float64)
    s = np.linalg.svd(zc, full_matrices=False, compute_uv=False)
    p = s ** 2
    tot = p.sum()
    if tot <= 1e-18:
        return 0.0
    p = p / tot
    p = p[p > 1e-18]
    return float(np.exp(-(p * np.log(p)).sum()))


def _resolve_physical_nvml_index(logical_gpu: int = 0) -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if logical_gpu < len(parts) and parts[logical_gpu].isdigit():
            return int(parts[logical_gpu])
    return logical_gpu


class HardwareCarbonTracker:
    """
    Exact NVML hardware millijoule counter + CodeCarbon-aligned Perlmutter energy/CO2e logger.
    Perlmutter GPU node constants:
      - GPU: NVIDIA A100-SXM4-40GB (exact hardware energy from nvmlDeviceGetTotalEnergyConsumption)
      - CPU: 1x AMD EPYC 7763 (64 cores, 280 W TDP; 1/4 node = 16 cores -> 70 W TDP share)
      - RAM: 256 GB DDR4 per 4-GPU node (64 GB per GPU worker * 0.375 W/GB = 24.0 W share)
      - PUE: 1.20 (NERSC liquid-cooled Cray EX)
      - Grid intensity: 0.210 kg CO2e/kWh (LBNL/PG&E clean mix) & 0.240 kg CO2e/kWh (CodeCarbon US-CAMX)
    """
    PUE_PERLMUTTER = 1.20
    CPU_WATTS_PER_GPU_SLOT = 70.0 * 0.50  # CodeCarbon 50% average load factor on allocated CPU share
    RAM_WATTS_PER_GPU_SLOT = 64.0 * 0.375
    CI_LBNL_KG_PER_KWH = 0.210
    CI_CAMX_KG_PER_KWH = 0.240

    def __init__(
        self,
        task_id: str,
        category: str,
        logical_gpu: int = 0,
        metadata: dict | None = None,
        prior_wall_sec: float = 0.0,
        prior_gpu_joules: float = 0.0,
    ):
        self.task_id = task_id
        self.category = category
        self.logical_gpu = logical_gpu
        self.phys_gpu = _resolve_physical_nvml_index(logical_gpu)
        self.metadata = metadata or {}
        self.prior_wall_sec = float(prior_wall_sec)
        self.prior_gpu_joules = float(prior_gpu_joules)
        self._t0 = 0.0
        self._e0_mj = None
        self._nvml_handle = None
        self._gpu_name = "unknown"

    def __enter__(self):
        self._t0 = time.time()
        self._cc_tracker = None
        if self.task_id in {"train_vqvae_k8192", "train_ssl_kinematic_d64", "train_supcon_d64", "nplm_nd_scaling"}:
            try:
                import sys as _sys
                if "/pscratch/sd/d/danieltm/py_pkgs_v3" not in _sys.path:
                    _sys.path.append("/pscratch/sd/d/danieltm/py_pkgs_v3")
                from codecarbon import OfflineEmissionsTracker
                CARBON_V3_DIR.mkdir(parents=True, exist_ok=True)
                self._cc_tracker = OfflineEmissionsTracker(
                    project_name=self.task_id,
                    output_dir=str(CARBON_V3_DIR),
                    output_file=f"codecarbon_{self.task_id}.csv",
                    country_iso_code="USA",
                    region="california",
                    pue=self.PUE_PERLMUTTER,
                    log_level="error",
                )
                self._cc_tracker.start()
            except Exception:
                self._cc_tracker = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.phys_gpu)
            name = pynvml.nvmlDeviceGetName(self._nvml_handle)
            self._gpu_name = name.decode() if isinstance(name, bytes) else str(name)
            self._e0_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle))
        except Exception:
            self._nvml_handle = None
            self._e0_mj = None
        return self

    def snapshot_delta(self) -> tuple[float, float]:
        dt = max(time.time() - self._t0, 0.0)
        gpu_j = 0.0
        if self._nvml_handle is not None and self._e0_mj is not None:
            try:
                import pynvml
                e1_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._nvml_handle))
                if e1_mj >= self._e0_mj:
                    gpu_j = (e1_mj - self._e0_mj) / 1000.0
            except Exception:
                gpu_j = 0.0
        if gpu_j <= 0.0:
            gpu_j = 200.0 * dt  # fallback only if NVML unavailable
        return self.prior_wall_sec + dt, self.prior_gpu_joules + gpu_j

    def __exit__(self, exc_type, exc_val, exc_tb):
        cc_kg = None
        if getattr(self, "_cc_tracker", None) is not None:
            try:
                cc_kg = float(self._cc_tracker.stop())
            except Exception:
                cc_kg = None
        if exc_type is not None:
            return False
        total_sec, gpu_joules = self.snapshot_delta()
        gpu_kwh = gpu_joules / 3_600_000.0
        cpu_kwh = (self.CPU_WATTS_PER_GPU_SLOT * total_sec) / 3_600_000.0
        ram_kwh = (self.RAM_WATTS_PER_GPU_SLOT * total_sec) / 3_600_000.0
        it_kwh = gpu_kwh + cpu_kwh + ram_kwh
        total_pue_kwh = self.PUE_PERLMUTTER * it_kwh

        CARBON_V3_DIR.mkdir(parents=True, exist_ok=True)
        out_file = CARBON_V3_DIR / f"{self.task_id}.json"
        if out_file.exists():
            # Never overwrite an earlier log (e.g. a later skip-only run of the same task): write a new file.
            jid = os.environ.get("SLURM_JOB_ID", "local")
            stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
            out_file = CARBON_V3_DIR / f"{self.task_id}__job{jid}_{stamp}_{os.getpid()}.json"
        rec = {
            "task_id": self.task_id,
            "category": self.category,
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "gpu_name": self._gpu_name,
            "physical_gpu_index": self.phys_gpu,
            "nvml_hardware_measured": bool(self._nvml_handle is not None and self._e0_mj is not None),
            "codecarbon_emissions_kg": cc_kg,
            "wall_sec": total_sec,
            "gpu_hours": total_sec / 3600.0,
            "gpu_energy_joules": gpu_joules,
            "gpu_avg_watts": gpu_joules / max(total_sec, 1e-6),
            "gpu_energy_kwh": gpu_kwh,
            "cpu_energy_kwh": cpu_kwh,
            "ram_energy_kwh": ram_kwh,
            "it_energy_kwh": it_kwh,
            "pue": self.PUE_PERLMUTTER,
            "total_facility_kwh": total_pue_kwh,
            "co2e_kg_lbnl_0p21": total_pue_kwh * self.CI_LBNL_KG_PER_KWH,
            "co2e_kg_us_camx_0p24": total_pue_kwh * self.CI_CAMX_KG_PER_KWH,
            "input_feature_set": INPUT_FEATURE_SET,
            "results_root": str(RESULTS_BASE),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **self.metadata,
        }
        tmp = out_file.with_name(f".{out_file.name}.tmp.{os.getpid()}")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=2)
        os.replace(tmp, out_file)
        return False


def load_events_v3(
    parquet_path: str | Path,
    max_tracks: int = 128,
    sm_only: bool = False,
    batch_rows: int = 65_536,
) -> dict[str, np.ndarray]:
    """
    Memory-safe streaming PyArrow loader using iter_batches() (<5 GB peak RAM).
    Caches uncompressed .npz in CACHE_V3_DIR under gpfs_lock for ~1.5s reload.
    """
    parquet_path = Path(parquet_path)
    mtime = int(parquet_path.stat().st_mtime)
    tag = "sm012" if sm_only else "all01234"
    CACHE_V3_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_V3_DIR / f"{parquet_path.stem}_{tag}_mt{max_tracks}_{mtime}.npz"

    if cache_file.exists():
        data = np.load(cache_file)
        out = {k: data[k] for k in data.files}
        if sm_only:
            assert np.all(np.isin(out["labels"], SM_LABELS)), "CRITICAL: BSM rows detected in SM-only cache!"
        return out

    with gpfs_lock(cache_file):
        if cache_file.exists():
            data = np.load(cache_file)
            out = {k: data[k] for k in data.files}
            if sm_only:
                assert np.all(np.isin(out["labels"], SM_LABELS)), "CRITICAL: BSM rows detected in SM-only cache!"
            return out

        print(f"[load_events_v3] Streaming {parquet_path} (sm_only={sm_only}, max_tracks={max_tracks})...", flush=True)
        pf = pq.ParquetFile(parquet_path)
        lbl_tbl = pq.read_table(parquet_path, columns=["label"])
        lbl_all = lbl_tbl["label"].to_numpy()
        del lbl_tbl
        n_est = int(np.isin(lbl_all, SM_LABELS).sum()) if sm_only else int(len(lbl_all))
        del lbl_all

        raw6 = np.zeros((n_est, max_tracks, 6), dtype=np.float32)
        lengths_out = np.zeros(n_est, dtype=np.int32)
        labels_out = np.zeros(n_est, dtype=np.int64)
        eids_out = np.zeros(n_est, dtype=np.int64)

        cols = ["event_id", "label", "d0", "z0", "p", "pt", "phi", "theta"]
        cursor = 0
        for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
            lbl_b = batch["label"].to_numpy()
            len_b = pc.list_value_length(batch["d0"]).to_numpy()
            keep = (len_b > 0) & (np.isin(lbl_b, SM_LABELS) if sm_only else np.ones(len(lbl_b), dtype=bool))
            if not np.any(keep):
                continue
            if not np.all(keep):
                batch = batch.filter(keep)
                len_b = len_b[keep]

            nb = batch.num_rows
            eids_b = batch["event_id"].to_numpy().astype(np.int64)
            lbl_b = batch["label"].to_numpy().astype(np.int64)

            d0_f = symlog_np(batch["d0"].values.to_numpy().astype(np.float32))
            z0_f = symlog_np(batch["z0"].values.to_numpy().astype(np.float32))
            p_f = batch["p"].values.to_numpy().astype(np.float32)
            pt_f = batch["pt"].values.to_numpy().astype(np.float32)
            phi_f = batch["phi"].values.to_numpy().astype(np.float32)
            th_f = batch["theta"].values.to_numpy().astype(np.float32)

            ev_idx = np.repeat(np.arange(nb, dtype=np.int64), len_b)
            order = np.lexsort((-pt_f, ev_idx))
            ev_s = ev_idx[order]

            starts = np.zeros(nb + 1, dtype=np.int64)
            np.cumsum(len_b, out=starts[1:])
            rank = np.arange(len(ev_s), dtype=np.int64) - starts[ev_s]

            ktrk = rank < max_tracks
            sel = order[ktrk]
            ev_sel = ev_s[ktrk] + cursor
            rk_sel = rank[ktrk]

            raw6[ev_sel, rk_sel, 0] = d0_f[sel]
            raw6[ev_sel, rk_sel, 1] = z0_f[sel]
            raw6[ev_sel, rk_sel, 2] = p_f[sel]
            raw6[ev_sel, rk_sel, 3] = pt_f[sel]
            raw6[ev_sel, rk_sel, 4] = phi_f[sel]
            raw6[ev_sel, rk_sel, 5] = th_f[sel]

            lengths_out[cursor : cursor + nb] = np.minimum(len_b, max_tracks).astype(np.int32)
            labels_out[cursor : cursor + nb] = lbl_b
            eids_out[cursor : cursor + nb] = eids_b
            cursor += nb

        raw6 = raw6[:cursor]
        lengths_out = lengths_out[:cursor]
        labels_out = labels_out[:cursor]
        eids_out = eids_out[:cursor]
        mask = np.arange(max_tracks)[None, :] < lengths_out[:, None]

        if sm_only:
            assert np.all(np.isin(labels_out, SM_LABELS)), "CRITICAL: Non-SM labels leaked into sm_only=True!"

        out = {
            "raw6": raw6,
            "mask": mask,
            "lengths": lengths_out,
            "labels": labels_out,
            "event_ids": eids_out,
        }
        tmp = cache_file.with_name(f".{cache_file.stem}.tmp.{os.getpid()}.npz")
        np.savez(tmp, **out)
        os.replace(tmp, cache_file)
        print(f"[load_events_v3] Cached {cache_file} (N={cursor:,})", flush=True)
        return out


def verify_zero_sm_overlap() -> dict:
    """Verifies composite (label, event_id) overlap between training_pu0 SM and evaluation_pu0 SM is 0."""
    audit_path = RESULTS_BASE / "v3_dataset_audit.json"
    if audit_path.exists():
        with open(audit_path) as f:
            return json.load(f)

    t_tr = pq.read_table(TRAIN_PARQUET, columns=["label", "event_id"])
    tr_lbl = t_tr["label"].to_numpy()
    tr_eid = t_tr["event_id"].to_numpy()
    tr_sm = np.isin(tr_lbl, SM_LABELS)
    tr_keys = set(zip(tr_lbl[tr_sm].tolist(), tr_eid[tr_sm].tolist()))

    t_ev = pq.read_table(EVAL_PARQUET, columns=["label", "event_id"])
    ev_lbl = t_ev["label"].to_numpy()
    ev_eid = t_ev["event_id"].to_numpy()
    ev_sm = np.isin(ev_lbl, SM_LABELS)
    ev_keys = set(zip(ev_lbl[ev_sm].tolist(), ev_eid[ev_sm].tolist()))

    sm_overlap = len(tr_keys.intersection(ev_keys))
    assert sm_overlap == 0, f"CRITICAL DATA LEAKAGE: {sm_overlap} overlapping SM events!"

    tr_counts = {int(k): int(v) for k, v in zip(*np.unique(tr_lbl, return_counts=True))}
    ev_counts = {int(k): int(v) for k, v in zip(*np.unique(ev_lbl, return_counts=True))}
    info = {
        "train_parquet": str(TRAIN_PARQUET),
        "eval_parquet": str(EVAL_PARQUET),
        "train_total_rows": int(len(tr_lbl)),
        "train_sm_used_rows": int(tr_sm.sum()),
        "eval_total_rows": int(len(ev_lbl)),
        "eval_sm_rows": int(ev_sm.sum()),
        "sm_composite_key_overlap": sm_overlap,
        "train_class_counts_raw": tr_counts,
        "eval_class_counts": ev_counts,
    }
    RESULTS_BASE.mkdir(parents=True, exist_ok=True)
    atmp = audit_path.with_name(f".audit.tmp.{os.getpid()}.json")
    with open(atmp, "w") as f:
        json.dump(info, f, indent=2)
    os.replace(atmp, audit_path)
    print(f"[audit_v3] Verified 0 SM overlap! Train SM={info['train_sm_used_rows']:,}, Eval total={info['eval_total_rows']:,}", flush=True)
    return info


def save_v3_embedding(
    name: str,
    z: np.ndarray,
    eval_data: dict[str, np.ndarray],
    provenance: dict,
    extra: dict | None = None,
) -> dict:
    EMBED_V3_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EMBED_V3_DIR / f"{name}.npz"
    labels = eval_data["labels"]
    assert len(z) == len(labels), f"Length mismatch for {name}: {len(z)} vs {len(labels)}"
    assert np.all(np.isfinite(z)), f"Non-finite values in embedding {name}!"

    sm_mask = np.isin(labels, SM_LABELS)
    erank_sm = compute_effective_rank(z[sm_mask])
    embed_std_sm = float(z[sm_mask].std(axis=0).mean())
    prov = {
        "model": name,
        "latent_dim": int(z.shape[1]),
        "n_events": int(z.shape[0]),
        "erank_sm": erank_sm,
        "embed_std_sm": embed_std_sm,
        **provenance,
    }
    payload = {
        "z": z.astype(np.float32),
        "labels": labels.astype(np.int64),
        "event_ids": eval_data["event_ids"].astype(np.int64),
        "eval_uid": np.arange(len(labels), dtype=np.int64),
        "n_tracks": eval_data["lengths"].astype(np.int32),
        "provenance_json": np.array(json.dumps(prov)),
    }
    if extra:
        payload.update(extra)
    tmp = out_path.with_name(f".{name}.tmp.{os.getpid()}.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, out_path)

    manifest_path = EMBED_V3_DIR / "manifest.json"
    with gpfs_lock(manifest_path):
        items = []
        if manifest_path.exists():
            try:
                with open(manifest_path) as f:
                    items = json.load(f)
            except Exception:
                items = []
        items = [it for it in items if it.get("model") != name]
        items.append(prov)
        items.sort(key=lambda d: d["model"])
        mtmp = manifest_path.with_name(f".manifest.tmp.{os.getpid()}.json")
        with open(mtmp, "w") as f:
            json.dump(items, f, indent=2)
        os.replace(mtmp, manifest_path)

    print(f"[save_v3] {name:30s} | shape={str(z.shape):15s} | erank_SM={erank_sm:5.2f} | std_SM={embed_std_sm:.4f}", flush=True)
    return prov
