"""Shared paths and helpers for the December 2026 sprint (results/v5_sprint). Nothing here writes to older result trees."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
OUT = Path(os.environ.get("FM_SPRINT_OUT", str(ROOT / "results/v5_sprint")))
CACHE = OUT / "cache"
EMB = OUT / "embeddings"
CKPT = OUT / "checkpoints"
SCORES = OUT / "scores"
DATASETS = OUT / "datasets"
OLD_EMB = ROOT / "results/v4_vq6_inputs/embeddings_v3"
os.environ.setdefault("FM_CACHE_V3_DIR", str(ROOT / "fm_cache_v3"))
os.environ.setdefault("FM_RESULTS_BASE", str(OUT / "_v3_compat"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MAX_T = 128
SM_LABELS = [0, 1, 2]
DEV_SIGNALS = {3: "higgs_portal", 4: "hidden_valley"}
EXTRA_BASE = 100  # labels of extra samples are EXTRA_BASE + index in cache/extras_names.json


def extras_names() -> list[str]:
    return json.loads((CACHE / "extras_names.json").read_text())


def label_names() -> dict[int, str]:
    d = {0: "ttbar", 1: "ggf", 2: "dihiggs", 3: "higgs_portal", 4: "hidden_valley"}
    if (CACHE / "extras_names.json").exists():
        d.update({EXTRA_BASE + i: n for i, n in enumerate(extras_names())})
    return d


def load_all_eval():
    """All scored events in one fixed order: the paper's evaluation set, then the extra samples."""
    x = np.concatenate([np.load(CACHE / "eval_x.npy"), np.load(CACHE / "extras_x.npy")])
    ln = np.concatenate([np.load(CACHE / "eval_len.npy"), np.load(CACHE / "extras_len.npy")])
    lab = np.concatenate([np.load(CACHE / "eval_labels.npy"), np.load(CACHE / "extras_labels.npy")])
    return x, ln, lab


def save_embedding(name: str, z: np.ndarray, labels: np.ndarray, n_tracks: np.ndarray, prov: dict):
    EMB.mkdir(parents=True, exist_ok=True)
    assert len(z) == len(labels) and np.all(np.isfinite(z)), name
    tmp = EMB / f".{name}.tmp.{os.getpid()}.npz"
    np.savez(tmp, z=z.astype(np.float32), labels=labels.astype(np.int64), n_tracks=n_tracks.astype(np.int32),
             provenance_json=np.array(json.dumps(prov)))
    os.replace(tmp, EMB / f"{name}.npz")
