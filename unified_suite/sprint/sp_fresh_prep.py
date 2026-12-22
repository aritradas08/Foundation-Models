"""CPU step for samples added after the cache was frozen (first use: the fresh BSM samples of 19 Dec, PREREG_fresh_bsm_1219.md).

Writes SEPARATE files and never touches the frozen cache or embeddings:
  cache/<prefix>_x.npy, _len.npy, _labels.npy, cache/<prefix>_names.json ({label: name})
  embeddings_<prefix>/<baseline>.npz for base_handbuilt_mt128_d6, base_hb6dz_d8, base_htz_d2 (z, labels, n_tracks of the new rows only)
  embeddings_<prefix>/names.json (same label map; sp_minp.py / sp_comb.py --extra-npz-dir read it)
New labels are appended after the current maximum label (EXTRA_BASE + len(extras_names.json) - 1), in the order given.
Same track selection, cap and input transform as sp_prep.py, same observable definitions as sp_prep.py and sp_physbase.py.

--validate <name> [n]: rebuild the first n events of an EXISTING extra sample with this code path and compare with the stored
cache rows and the three stored baseline embeddings; writes nothing.
"""
import argparse, json
import numpy as np
from sp_common import CACHE, DATASETS, EMB, EXTRA_BASE, MAX_T, extras_names
from sp_prep import parquet_to_raw6
from common import P_CAP_GEV, cap_raw6_beam_energy_np, raw6_to_input_np
from phase2_prepare_and_extract import compute_handcrafted6_np

BASES = ("base_handbuilt_mt128_d6", "base_hb6dz_d8", "base_htz_d2")


def physbase_feats(x, ln):  # identical to sp_physbase.feats (that file runs on import, so the function is copied verbatim)
    T = x.shape[1]; m = np.arange(T)[None, :] < ln[:, None]
    pt = np.exp(np.clip(x[..., 2].astype(np.float64), None, 9.0)) * m; tot = np.clip(pt.sum(1), 1e-3, None)
    dt = (pt * np.abs(x[..., 0])).sum(1) / tot
    s = x[..., 1].astype(np.float64); z0 = np.sign(s) * np.expm1(np.clip(np.abs(s), None, 20.0))
    med = np.nanmedian(np.where(m, z0, np.nan), 1, keepdims=True)
    zt = (pt * np.log1p(np.abs(z0 - med))).sum(1) / tot
    return np.stack([np.log1p(tot), dt, zt], 1)


def build(raw6, ln):
    mask = np.arange(MAX_T)[None, :] < ln[:, None]
    x, _ = raw6_to_input_np(raw6, mask, max_tracks=MAX_T)
    capped = np.concatenate([cap_raw6_beam_energy_np(raw6[s:s + 200000], p_cap=P_CAP_GEV) for s in range(0, len(raw6), 200000)])
    hb = compute_handcrafted6_np(capped, mask).astype(np.float32)
    f = np.concatenate([physbase_feats(np.asarray(x[s:s + 100000]), ln[s:s + 100000]) for s in range(0, len(ln), 100000)]).astype(np.float32)
    f[:, 0] = hb[:, 1]  # sp_physbase: the exact hand-built HT replaces column 0
    bases = {"base_handbuilt_mt128_d6": hb, "base_hb6dz_d8": np.concatenate([hb, f[:, 1:]], 1).astype(np.float32),
             "base_htz_d2": f[:, [0, 2]]}
    return x, bases


def validate(name, n):
    names = extras_names(); lab = EXTRA_BASE + names.index(name)
    raw6, ln = parquet_to_raw6(DATASETS / f"{name}_pu0.parquet"); raw6, ln = raw6[:n], ln[:n]
    x, bases = build(raw6, ln)
    el = np.load(CACHE / "extras_labels.npy"); i0 = int(np.argmax(el == lab)); assert (el[i0:i0 + n] == lab).all()
    xs = np.load(CACHE / "extras_x.npy", mmap_mode="r")[i0:i0 + n]; ls = np.load(CACHE / "extras_len.npy")[i0:i0 + n]
    print(f"cache {name}: len equal {np.array_equal(ls, ln)}, x max|diff| {float(np.abs(np.asarray(xs) - x).max()):.3g}", flush=True)
    ev = len(np.load(CACHE / "eval_labels.npy")); j0 = ev + i0
    for b, z in bases.items():
        d = np.load(EMB / f"{b}.npz", mmap_mode="r"); zs = d["z"][j0:j0 + n]; assert (d["labels"][j0:j0 + n] == lab).all()
        print(f"{b}: max|diff| {float(np.abs(zs - z).max()):.3g}, exact {np.array_equal(zs, z)}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--names", default=""); ap.add_argument("--prefix", default="fresh")
    ap.add_argument("--validate", default=""); ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    if a.validate:
        validate(a.validate, a.n); return
    names = a.names.split(","); old = extras_names(); assert not set(names) & set(old)
    nm_path = CACHE / f"{a.prefix}_names.json"; assert not nm_path.exists(), f"{nm_path} exists; refusing to overwrite"
    first = EXTRA_BASE + len(old); labmap = {first + i: n for i, n in enumerate(names)}
    xs, lens, labs, bases = [], [], [], {b: [] for b in BASES}
    for l, n in labmap.items():
        raw6, ln = parquet_to_raw6(DATASETS / f"{n}_pu0.parquet"); x, bz = build(raw6, ln)
        xs.append(x); lens.append(ln); labs.append(np.full(len(ln), l, np.int64))
        for b in BASES: bases[b].append(bz[b])
        print(n, l, x.shape, flush=True)
    x = np.concatenate(xs); ln = np.concatenate(lens); lab = np.concatenate(labs)
    np.save(CACHE / f"{a.prefix}_x.npy", x); np.save(CACHE / f"{a.prefix}_len.npy", ln); np.save(CACHE / f"{a.prefix}_labels.npy", lab)
    nm_path.write_text(json.dumps({str(k): v for k, v in labmap.items()}))
    od = EMB.parent / f"embeddings_{a.prefix}"; od.mkdir(exist_ok=True)
    (od / "names.json").write_text(json.dumps({str(k): v for k, v in labmap.items()}))
    for b in BASES:
        z = np.concatenate(bases[b]); assert np.all(np.isfinite(z)) and len(z) == len(lab)
        np.savez(od / f"{b}.npz", z=z.astype(np.float32), labels=lab, n_tracks=ln.astype(np.int32),
                 provenance_json=np.array(json.dumps({"family": "baseline", "built_by": "sp_fresh_prep.py", "labels": labmap})))
    print("done", flush=True)


if __name__ == "__main__":
    main()
