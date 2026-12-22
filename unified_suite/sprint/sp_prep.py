"""One-off CPU step: build the input tensors (128 tracks, 7 TeV cap, vq6 features) for training, evaluation and the
extra samples, and the two fixed baselines on exactly the same tracks."""
from __future__ import annotations
import glob, json, os
import numpy as np, pyarrow.compute as pc, pyarrow.parquet as pq
from sp_common import CACHE, DATASETS, EXTRA_BASE, MAX_T, save_embedding
from common import (P_CAP_GEV, cap_raw6_beam_energy_np, compute_event_summaries_np, raw6_to_input_np, symlog_np)
from v3_common import EVAL_PARQUET, TRAIN_PARQUET, load_events_v3
from phase2_prepare_and_extract import compute_handcrafted6_np


def parquet_to_raw6(path, max_tracks=MAX_T, batch_rows=65536):
    """Same track selection and ordering as v3_common.load_events_v3 (pT-descending, first max_tracks, empty events dropped)."""
    pf = pq.ParquetFile(path); n = pf.metadata.num_rows
    raw6 = np.zeros((n, max_tracks, 6), np.float32); lens = np.zeros(n, np.int32); cur = 0
    for b in pf.iter_batches(batch_size=batch_rows, columns=["d0", "z0", "p", "pt", "phi", "theta"]):
        len_b = pc.list_value_length(b["d0"]).to_numpy(); keep = len_b > 0
        if not keep.any(): continue
        if not keep.all(): b = b.filter(keep); len_b = len_b[keep]
        nb = b.num_rows
        v = lambda c: b[c].values.to_numpy().astype(np.float32)
        d0, z0, p, pt, phi, th = symlog_np(v("d0")), symlog_np(v("z0")), v("p"), v("pt"), v("phi"), v("theta")
        ev = np.repeat(np.arange(nb, dtype=np.int64), len_b); order = np.lexsort((-pt, ev)); evs = ev[order]
        st = np.zeros(nb + 1, np.int64); np.cumsum(len_b, out=st[1:]); rank = np.arange(len(evs)) - st[evs]
        k = rank < max_tracks; sel = order[k]; e = evs[k] + cur; r = rank[k]
        for j, a in enumerate((d0, z0, p, pt, phi, th)): raw6[e, r, j] = a[sel]
        lens[cur:cur + nb] = np.minimum(len_b, max_tracks); cur += nb
    return raw6[:cur], lens[:cur]


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    tr = load_events_v3(TRAIN_PARQUET, max_tracks=MAX_T, sm_only=True)
    x, m = raw6_to_input_np(tr["raw6"], tr["mask"], max_tracks=MAX_T)
    np.save(CACHE / "train_x.npy", x); np.save(CACHE / "train_len.npy", tr["lengths"]); np.save(CACHE / "train_labels.npy", tr["labels"])
    v = x[m][:: 7]
    np.savez(CACHE / "scaler.npz", mean=v.mean(0), std=v.std(0))
    print("train", x.shape, flush=True); del tr, x, m

    ev = load_events_v3(EVAL_PARQUET, max_tracks=MAX_T, sm_only=False)
    names = sorted(os.path.basename(f)[: -len("_pu0.parquet")] for f in glob.glob(str(DATASETS / "*_pu0.parquet")))
    # samples added after the cache was frozen live in cache/<prefix>_names.json (sp_fresh_prep.py) and must not shift the frozen labels
    for fn in glob.glob(str(CACHE / "*_names.json")):
        if not fn.endswith("extras_names.json"): names = [n for n in names if n not in json.loads(open(fn).read()).values()]
    if (CACHE / "extras_names.json").exists():
        assert names == json.loads((CACHE / "extras_names.json").read_text()), "extra sample list differs from the frozen extras_names.json"
    raws, lens, labs = [], [], []
    for i, nme in enumerate(names):
        r, l = parquet_to_raw6(DATASETS / f"{nme}_pu0.parquet"); raws.append(r); lens.append(l); labs.append(np.full(len(l), EXTRA_BASE + i, np.int64))
    xr = np.concatenate(raws); xl = np.concatenate(lens); xlab = np.concatenate(labs); del raws
    (CACHE / "extras_names.json").write_text(json.dumps(names))
    xm = np.arange(MAX_T)[None, :] < xl[:, None]
    for tag, raw6, mask, ln, lab in (("eval", ev["raw6"], ev["mask"], ev["lengths"], ev["labels"]), ("extras", xr, xm, xl, xlab)):
        x, m = raw6_to_input_np(raw6, mask, max_tracks=MAX_T)
        np.save(CACHE / f"{tag}_x.npy", x); np.save(CACHE / f"{tag}_len.npy", ln); np.save(CACHE / f"{tag}_labels.npy", lab)
        print(tag, x.shape, flush=True)
    # baselines on the same 128 tracks with the same momentum cap
    raw_all = np.concatenate([ev["raw6"], xr]); mask_all = np.concatenate([ev["mask"], xm])
    lab_all = np.concatenate([ev["labels"], xlab]); len_all = np.concatenate([ev["lengths"], xl])
    capped = np.concatenate([cap_raw6_beam_energy_np(raw_all[s:s + 200000], p_cap=P_CAP_GEV) for s in range(0, len(raw_all), 200000)])
    save_embedding("base_handbuilt_mt128_d6", compute_handcrafted6_np(capped, mask_all), lab_all, len_all, {"family": "baseline", "max_t": MAX_T, "p_cap": P_CAP_GEV})
    x_all, m_all = raw6_to_input_np(raw_all, mask_all, max_tracks=MAX_T)
    save_embedding("base_summary_mt128_d24", compute_event_summaries_np(x_all, m_all), lab_all, len_all, {"family": "baseline", "max_t": MAX_T, "p_cap": P_CAP_GEV})
    print("done", flush=True)


if __name__ == "__main__":
    main()
