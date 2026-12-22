"""Physics baselines suggested by the Astra review (12 Dec): log summed track pT (HT), pT-weighted mean of log(1+|d0|) (DT),
and pT-weighted mean of log(1+|z0 - median z0|) (ZT). Built from the cached model inputs, same events and order as every embedding."""
import json, numpy as np
from sp_common import CACHE, save_embedding

def feats(x, ln):
    T = x.shape[1]; m = np.arange(T)[None, :] < ln[:, None]
    pt = np.exp(np.clip(x[..., 2].astype(np.float64), None, 9.0)) * m; tot = np.clip(pt.sum(1), 1e-3, None)
    dt = (pt * np.abs(x[..., 0])).sum(1) / tot  # the input d0 is symlog(d0), so |input| = log(1+|d0|)
    s = x[..., 1].astype(np.float64); z0 = np.sign(s) * np.expm1(np.clip(np.abs(s), None, 20.0))
    med = np.nanmedian(np.where(m, z0, np.nan), 1, keepdims=True)
    zt = (pt * np.log1p(np.abs(z0 - med))).sum(1) / tot
    return np.stack([np.log1p(tot), dt, zt], 1)

out, labs, lens = [], [], []
for tag in ("eval", "extras"):
    x = np.load(CACHE / f"{tag}_x.npy", mmap_mode="r"); ln = np.load(CACHE / f"{tag}_len.npy"); lab = np.load(CACHE / f"{tag}_labels.npy")
    for s in range(0, len(ln), 100000):
        out.append(feats(np.asarray(x[s:s + 100000]), ln[s:s + 100000]))
    labs.append(lab); lens.append(ln); print(tag, len(ln), flush=True)
z = np.concatenate(out).astype(np.float32); lab = np.concatenate(labs); ln = np.concatenate(lens)
hb = np.load(CACHE.parent / "embeddings" / "base_handbuilt_mt128_d6.npz")
assert (hb["labels"] == lab).all() and len(z) == len(hb["z"])
print("corr of log HT with hand-built column 1:", np.corrcoef(z[:200000, 0], hb["z"][:200000, 1])[0, 1], flush=True)
z[:, 0] = hb["z"][:, 1]  # use the exact hand-built HT so the three baselines share it
prov = {"family": "baseline", "cols": ["log1p HT (hand-built col 1)", "pT-weighted mean log1p|d0|", "pT-weighted mean log1p|z0-median|"]}
save_embedding("base_htdz_d3", z, lab, ln, prov)
save_embedding("base_htd_d2", z[:, [0, 1]], lab, ln, prov)
save_embedding("base_htz_d2", z[:, [0, 2]], lab, ln, prov)
save_embedding("base_hb6dz_d8", np.concatenate([hb["z"], z[:, 1:]], 1).astype(np.float32), lab, ln, prov)
print("done", flush=True)
