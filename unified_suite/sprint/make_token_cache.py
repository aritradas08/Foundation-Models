"""Per-track vqvae_v3 codes aligned row-by-row and track-by-track with the sprint cache (cache/{train,eval,extras}_x.npy).

Writes cache/{split}_tok.npy: int16 (N, 128), -1 on padding. Tokenisation reproduces v3_train_suite.run_train_vqvae:
uncapped vq6 features (raw6_to_vqvae6_np: symlog d0, symlog raw z0, ln pT, eta, cos/sin dphi from the leading track),
scaler.pkl standardisation, file order, batches of 2048 padded to the longest event, bf16 autocast encoder, fp32
nearest-code assignment. The sprint cache x is the 7 TeV-capped version of the same features; for every split the
script asserts that raw6_to_input_np(raw6) reproduces cache x exactly before tokenising, so rows and tracks line up.

  python make_token_cache.py --splits train,eval,extras      # write the token caches
  python make_token_cache.py --checks                        # checks (a)-(c) against the written files
"""
from __future__ import annotations
import argparse, json, os, pickle, time
import numpy as np, torch
from sp_common import CACHE, DATASETS, EXTRA_BASE, MAX_T, ROOT, extras_names
import sys
sys.path.insert(0, str(ROOT / "Foundation-Models/Tokenization-scripts/scripts"))
from common import raw6_to_input_np, raw6_to_vqvae6_np  # noqa: E402
from v3_common import EVAL_PARQUET, TRAIN_PARQUET, load_events_v3  # noqa: E402
from sp_prep import parquet_to_raw6  # noqa: E402
from vqvae_tracks import TrackVQVAE  # noqa: E402

VQ_DIR = ROOT / "results/checkpoints_v3/vqvae_v3"
OLD_TOK = {"train": ROOT / "fm_cache_v3/train_sm_vq_tokens_v3.npz", "eval": ROOT / "fm_cache_v3/eval_all_vq_tokens_v3.npz"}
FNAMES = ["symlog_d0", "symlog_z0", "log_pt", "eta", "cos_dphi", "sin_dphi"]


def load_vqvae(dev):
    ck = torch.load(VQ_DIR / "vqvae_best.pt", map_location=dev)
    vq = TrackVQVAE(**ck["cfg"]).to(dev); vq.load_state_dict(ck["state_dict"]); vq.eval()
    with open(VQ_DIR / "scaler.pkl", "rb") as f: sc = pickle.load(f)
    return vq, sc.mean_.astype(np.float32).reshape(1, 1, 6), sc.scale_.astype(np.float32).reshape(1, 1, 6), ck


def load_raw6(split):
    if split == "train":
        d = load_events_v3(TRAIN_PARQUET, max_tracks=MAX_T, sm_only=True); return d["raw6"], d["mask"], d["lengths"], d["labels"]
    if split == "eval":
        d = load_events_v3(EVAL_PARQUET, max_tracks=MAX_T, sm_only=False); return d["raw6"], d["mask"], d["lengths"], d["labels"]
    raws, lens, labs = [], [], []
    for i, nme in enumerate(extras_names()):
        r, l = parquet_to_raw6(DATASETS / f"{nme}_pu0.parquet"); raws.append(r); lens.append(l); labs.append(np.full(len(l), EXTRA_BASE + i, np.int64))
    ln = np.concatenate(lens)
    return np.concatenate(raws), np.arange(MAX_T)[None, :] < ln[:, None], ln, np.concatenate(labs)


@torch.no_grad()
def tokenise(vq, mean, scale, vq6, mask, dev, bs=2048):
    N = len(vq6); tok = np.full((N, MAX_T), -1, np.int16)
    for st in range(0, N, bs):
        en = min(st + bs, N); mb = mask[st:en]; mt = max(int(mb.sum(1).max()), 1)
        xb = ((vq6[st:en, :mt] - mean) / scale).astype(np.float32); xb[~mb[:, :mt]] = 0.0
        xt = torch.from_numpy(xb).to(dev); mt_t = torch.from_numpy(np.ascontiguousarray(mb[:, :mt])).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ze = vq.encode(xt, mt_t)
        _, idx, _, _, _ = vq.vq(ze.float(), mt_t)
        tok[st:en, :mt] = idx.cpu().numpy().astype(np.int16)
    return tok


def build(split, vq, mean, scale, dev):
    t0 = time.time()
    raw6, mask, ln, lab = load_raw6(split)
    cx = np.load(CACHE / f"{split}_x.npy", mmap_mode="r")
    assert np.array_equal(ln, np.load(CACHE / f"{split}_len.npy")) and np.array_equal(lab, np.load(CACHE / f"{split}_labels.npy")), split
    assert cx.shape == (len(ln), MAX_T, 6), (split, cx.shape)
    vq6, mvq = raw6_to_vqvae6_np(raw6, mask, max_tracks_vq=MAX_T)
    n_cap_trk = 0
    for st in range(0, len(ln), 100_000):   # alignment: capped features of these rows == sprint cache, element by element
        en = min(st + 100_000, len(ln))
        xc, _ = raw6_to_input_np(raw6[st:en], mask[st:en], max_tracks=MAX_T)
        assert np.array_equal(xc, cx[st:en]), (split, st)
        n_cap_trk += int((vq6[st:en] != xc).any(-1).sum())
    del raw6
    print(f"[{split}] N={len(ln)} tracks={int(mvq.sum())} rows aligned with cache; tracks changed by the 7 TeV cap={n_cap_trk} "
          f"load={time.time() - t0:.0f}s", flush=True)
    t1 = time.time(); tok = tokenise(vq, mean, scale, vq6, mvq, dev)
    assert np.array_equal(tok >= 0, mvq), split
    tmp = CACHE / f".{split}_tok.tmp.{os.getpid()}.npy"; np.save(tmp, tok); os.replace(tmp, CACHE / f"{split}_tok.npy")
    print(f"[{split}] wrote {split}_tok.npy {tok.shape} {tok.dtype} tokenise={time.time() - t1:.0f}s", flush=True)
    return vq6, mvq, tok


def checks(vq, mean, scale, ck, dev, vq6_tr=None, m_tr=None):
    # (a) agreement with the v3 token files (eval: first 5000 and all; train: all)
    for split, f in OLD_TOK.items():
        new = np.load(CACHE / f"{split}_tok.npy", mmap_mode="r"); old = np.load(f)
        to, mo = old["tokens"], old["mask"]
        assert to.shape == new.shape, (split, to.shape, new.shape)
        for n in ([5000, len(to)] if split == "eval" else [len(to)]):
            nn_ = np.asarray(new[:n]); same_mask = np.array_equal(mo[:n], nn_ >= 0)
            print(f"(a) {split} first {n} events: masks equal={same_mask} code match on valid tracks="
                  f"{(to[:n] == nn_)[mo[:n]].mean():.6f}", flush=True)
    # (b) code usage / perplexity on 100k train events
    tok = np.load(CACHE / "train_tok.npy", mmap_mode="r")
    sel = np.sort(np.random.default_rng(0).choice(len(tok), 100_000, replace=False))
    c = np.asarray(tok[sel]); c = c[c >= 0].astype(np.int64)
    p = np.bincount(c, minlength=8192) / len(c); nz = p[p > 0]
    print(f"(b) 100k train events: {len(c)} tracks, codes used={int((p > 0).sum())}/8192, "
          f"perplexity={np.exp(-(nz * np.log(nz)).sum()):.1f}, top-10 code share={np.sort(p)[-10:].sum():.4f}", flush=True)
    # (c) reconstruction of decode(codebook[code]) in standardised space, ~100k tracks, VQ-VAE held-out and training events
    if vq6_tr is None:
        d = load_events_v3(TRAIN_PARQUET, max_tracks=MAX_T, sm_only=True); vq6_tr, m_tr = raw6_to_vqvae6_np(d["raw6"], d["mask"], MAX_T); del d
    split = np.load(VQ_DIR / "split.npz"); fw = vq.feat_w.cpu().numpy()
    hist = torch.load(VQ_DIR / "resume_ckpt.pt", map_location="cpu", weights_only=False)["history"]
    best = min(h["val_recon"] for h in hist)
    print(f"(c) checkpoint epoch={ck.get('epoch')} val_loss={ck.get('val_loss'):.5f}; history best val_recon={best:.5f}; feat_w={np.round(fw, 3).tolist()}", flush=True)
    cb = vq.vq.codebook
    for name, evs in (("vq-val events", split["val_ev"]), ("vq-train events", split["train_ev"])):
        evs = np.sort(np.random.default_rng(1).permutation(evs)[:3000])
        se = np.zeros(6); n = 0
        with torch.no_grad():
            for st in range(0, len(evs), 512):
                e = evs[st:st + 512]; mb = m_tr[e]; mt = max(int(mb.sum(1).max()), 1); mb = mb[:, :mt]
                xb = ((vq6_tr[e, :mt] - mean) / scale).astype(np.float32); xb[~mb] = 0.0
                tk = torch.from_numpy(np.asarray(tok[e, :mt]).astype(np.int64)).to(dev); mt_t = torch.from_numpy(mb).to(dev)
                assert torch.equal(tk >= 0, mt_t)
                zq = cb[tk.clamp(min=0)].masked_fill(~mt_t.unsqueeze(-1), 0.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    xr = vq.decode(zq, mt_t)
                r = (xr.float().cpu().numpy() - xb)[mb]; se += (r ** 2).sum(0); n += len(r)
        mse = se / n
        print(f"(c) {name}: {n} tracks, standardised MSE per feature " + ", ".join(f"{f}={v:.5f}" for f, v in zip(FNAMES, mse))
              + f"; unweighted mean={mse.mean():.5f}; feat_w-weighted mean (val_recon definition)={(mse * fw).mean():.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,eval,extras")
    ap.add_argument("--checks", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    vq, mean, scale, ck = load_vqvae(dev)
    keep = (None, None)
    for s in [x for x in a.splits.split(",") if x]:
        vq6, m, _ = build(s, vq, mean, scale, dev)
        keep = (vq6, m) if s == "train" else keep
        del vq6, m
    if a.checks: checks(vq, mean, scale, ck, dev, *keep)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
