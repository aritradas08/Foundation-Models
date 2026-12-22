"""Control for the fact3w model (Astra review, 12 Dec): the exact training targets of its moment heads, computed directly.
Per input feature (standardised with track-level mean and spread from the first 200k eval events): mean, spread,
pT-weighted mean of |feature|, pT-weighted spread of |feature|. Then log track count and log1p summed pT. D = 26.
Column order: 4 per feature (6 features), then the 2 totals, so `sp_minp.py --group 4` tests one feature per group."""
import numpy as np
from sp_common import CACHE, save_embedding

x0 = np.asarray(np.load(CACHE / "eval_x.npy", mmap_mode="r")[:200000]).astype(np.float64); l0 = np.load(CACHE / "eval_len.npy")[:200000]
m0 = np.arange(x0.shape[1])[None, :] < l0[:, None]; tv = x0[m0]; MU, SD = tv.mean(0), np.clip(tv.std(0), 1e-3, None)

def feats(x, ln):
    x = x.astype(np.float64); T = x.shape[1]; m = (np.arange(T)[None, :] < ln[:, None]).astype(np.float64)
    cnt = np.clip(m.sum(1), 1.0, None); wt = np.exp(np.clip(x[..., 2], None, 9.0)) * m; tot = np.clip(wt.sum(1), 1e-3, None)
    cols = []
    for f in range(6):
        t = (x[..., f] - MU[f]) / SD[f]; mu = (t * m).sum(1) / cnt; sd = np.sqrt(((t - mu[:, None]) ** 2 * m).sum(1) / cnt)
        a = np.abs(t); wm = (a * wt).sum(1) / tot; wsd = np.sqrt(((a - wm[:, None]) ** 2 * wt).sum(1) / tot)
        cols += [mu, sd, wm, wsd]
    return np.stack(cols + [np.log(cnt), np.log1p(tot)], 1)

out, labs, lens = [], [], []
for tag in ("eval", "extras"):
    x = np.load(CACHE / f"{tag}_x.npy", mmap_mode="r"); ln = np.load(CACHE / f"{tag}_len.npy"); lab = np.load(CACHE / f"{tag}_labels.npy")
    for s in range(0, len(ln), 100000):
        out.append(feats(np.asarray(x[s:s + 100000]), ln[s:s + 100000]))
    labs.append(lab); lens.append(ln); print(tag, len(ln), flush=True)
z = np.concatenate(out).astype(np.float32); lab = np.concatenate(labs); ln = np.concatenate(lens)
hb = np.load(CACHE.parent / "embeddings" / "base_handbuilt_mt128_d6.npz"); assert (hb["labels"] == lab).all() and len(z) == len(hb["z"])
prov = {"family": "baseline", "cols": "per feature: mean, spread, pT-weighted mean and spread of |standardised feature|; then log count, log1p HT"}
save_embedding("base_w26_d26", z, lab, ln, prov)
save_embedding("base_w12_d14", z[:, [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 24, 25]], lab, ln, prov)  # weighted moments only, 2 per feature, + totals
print("done", z.shape, flush=True)
