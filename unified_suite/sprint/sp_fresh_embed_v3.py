"""Embed the samples added after the cache was frozen (cache/<prefix>_*, sp_fresh_prep.py) with the older v3/v4 encoders, using the
Embedder of reextract_v3_extras.py, and derive the remaining baselines from the stored fresh baselines.
Before writing, every model is checked on the stored rows of the existing 'zprime' extra sample (embeddings_v3full).
  python sp_fresh_embed_v3.py --models supcon_d64,ae_mlp_d32,...   (one GPU)
  python sp_fresh_embed_v3.py --baselines                           (CPU)"""
import argparse, json, os
import numpy as np
from sp_common import CACHE, DATASETS, EMB, EXTRA_BASE, extras_names

OD = EMB.parent / "embeddings_fresh"
BASES = {"base_hbonly1_d1": [1], "base_htd_d2": [1, 6], "base_htdz_d3": [1, 6, 7]}  # columns of base_hb6dz_d8


def save(name, z, lab, ln, src):
    assert len(z) == len(lab) and np.all(np.isfinite(z)), name
    if (OD / f"{name}.npz").exists(): print(name, "exists, skipping"); return
    tmp = OD / f".{name}.tmp.{os.getpid()}.npz"
    np.savez(tmp, z=z.astype(np.float32), labels=lab.astype(np.int64), n_tracks=ln.astype(np.int32),
             provenance_json=np.array(json.dumps({"built_by": "sp_fresh_embed_v3.py", "from": src}))); os.replace(tmp, OD / f"{name}.npz")
    print(name, z.shape, "written", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=""); ap.add_argument("--baselines", action="store_true"); a = ap.parse_args()
    lab, ln = np.load(CACHE / "fresh_labels.npy"), np.load(CACHE / "fresh_len.npy")
    if a.baselines:
        old = np.load(EMB / "base_hb6dz_d8.npz")["z"]; new = np.load(OD / "base_hb6dz_d8.npz")
        assert np.array_equal(new["labels"], lab)
        for n, c in BASES.items():
            d = np.abs(np.load(EMB / f"{n}.npz")["z"] - old[:, c]).max(); print(n, "max|diff| on all stored rows", d); assert d == 0
            save(n, new["z"][:, c], lab, ln, "columns of base_hb6dz_d8")
        return
    import torch
    from reextract_v3_extras import Embedder, read_raw6, OUT as FULL
    models = a.models.split(","); E = Embedder(models, torch.device("cuda"))
    raw6, l0, _ = read_raw6(DATASETS / "zprime_pu0.parquet", 256); res = E.embed(raw6, l0); zl = EXTRA_BASE + extras_names().index("zprime"); bad = []
    for m in models:
        d = np.load(FULL / f"{m}.npz"); zs = d["z"][d["labels"] == zl]; diff = np.abs(zs - res[m]).max(1); sc = np.abs(zs).mean()
        print(f"VALIDATE {m}: n={len(zs)} max|diff| {diff.max():.3g}, mean|z| {sc:.3g}, rows above 1% of mean|z|: {(diff > 1e-2 * sc).mean():.5f}", flush=True)
        if (diff > 1e-2 * sc).mean() > 1e-3: bad.append(m)
    if bad: raise SystemExit(f"VALIDATION FAILED: {bad}; nothing written")
    names = json.loads((CACHE / "fresh_names.json").read_text()); parts = {m: [] for m in models}; o = 0
    for k, nme in names.items():
        raw6, l = read_raw6(DATASETS / f"{nme}_pu0.parquet", 256)[:2]; n = len(l)
        assert np.all(lab[o:o + n] == int(k)) and np.array_equal(np.minimum(l, 128), ln[o:o + n]), nme; o += n
        res = E.embed(raw6, l)
        for m in models: parts[m].append(res[m])
    assert o == len(lab)
    for m in models: save(m, np.concatenate(parts[m]), lab, ln, "results/v4_vq6_inputs/checkpoints_v3")


if __name__ == "__main__":
    main()
