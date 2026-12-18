"""Embed the extra signal samples (results/v5_sprint/datasets, order of cache/extras_names.json) with the older v3/v4
models whose embeddings live in results/v4_vq6_inputs/embeddings_v3, through the same input pipeline each model
used for the paper's evaluation set (v3_train_suite.py, v3_revision_controls.py).

Writes results/v5_sprint/embeddings_v3full/<model>.npz with z = [stored evaluation rows; extras rows] and labels equal
to results/v5_sprint/embeddings/msaj_ptw_d32_s0_dz.npz["labels"]. Read-only on results/v4_vq6_inputs and results/.

  --check N   re-embed the first N evaluation events and compare with the stored rows (writes nothing)
  --models    fnmatch patterns over the model names (default: every *.npz in the old embedding dir)
"""
from __future__ import annotations
import argparse, fnmatch, json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
sys.path.insert(0, str(SUITE))
sys.path.insert(0, str(ROOT / "Foundation-Models/Tokenization-scripts/scripts"))
os.environ.setdefault("FM_CACHE_V3_DIR", str(ROOT / "fm_cache_v3"))

from common import ProjectionHead, SetTransformerEncoder, raw6_to_input_np, raw6_to_vqvae6_np, compute_event_summaries_np, symlog_np, MLPEncoder  # noqa: E402
from phase2_prepare_and_extract import compute_handcrafted6_np, extract_set_transformer  # noqa: E402
from v3_common import set_seed  # noqa: E402
from vqvae_tracks import TrackVQVAE  # noqa: E402
from pretrain_ssl_contrastive_tokens import TokenSetTransformerEncoder  # noqa: E402

OLD_EMB = ROOT / "results/v4_vq6_inputs/embeddings_v3"
CK = ROOT / "results/v4_vq6_inputs/checkpoints_v3"
V3_PHYS = ROOT / "results/checkpoints_v3/physics_baselines/scalers.pkl"   # phys_handcrafted_d6 / mult_only_d1 (v3 root)
V4_PHYS = CK / "physics_baselines/scalers_vq6cap.pkl"                    # raw_summary_d24 / pca_summary_d8 / ae_mlp inputs
SPRINT = ROOT / "results/v5_sprint"
DATASETS = SPRINT / "datasets"
OUT = SPRINT / "embeddings_v3full"
EVAL_PARQUET = Path("/global/cfs/cdirs/m4958/usr/aritra08/paper1/dataset/data/evaluation_pu0.parquet")
REF_LABELS = SPRINT / "embeddings/msaj_ptw_d32_s0_dz.npz"


def read_raw6(path, max_tracks=256, limit=None, batch_rows=65536):
    """Same selection and ordering as v3_common.load_events_v3 (empty events dropped, pT-descending, first max_tracks)."""
    pf = pq.ParquetFile(path)
    cols = ["d0", "z0", "p", "pt", "phi", "theta"] + (["event_id"] if "event_id" in pf.schema_arrow.names else [])
    raws, lens, eids, n = [], [], [], 0
    for b in pf.iter_batches(batch_size=batch_rows, columns=cols):
        len_b = pc.list_value_length(b["d0"]).to_numpy(); keep = len_b > 0
        if not keep.all(): b = b.filter(keep); len_b = len_b[keep]
        nb = b.num_rows
        if nb == 0: continue
        raw6 = np.zeros((nb, max_tracks, 6), np.float32)
        v = lambda c: b[c].values.to_numpy().astype(np.float32)
        d0, z0, p, pt, phi, th = symlog_np(v("d0")), symlog_np(v("z0")), v("p"), v("pt"), v("phi"), v("theta")
        ev = np.repeat(np.arange(nb, dtype=np.int64), len_b); order = np.lexsort((-pt, ev)); evs = ev[order]
        st = np.zeros(nb + 1, np.int64); np.cumsum(len_b, out=st[1:]); rank = np.arange(len(evs)) - st[evs]
        k = rank < max_tracks; sel = order[k]; e = evs[k]; r = rank[k]
        for j, a in enumerate((d0, z0, p, pt, phi, th)): raw6[e, r, j] = a[sel]
        raws.append(raw6); lens.append(np.minimum(len_b, max_tracks).astype(np.int32))
        if "event_id" in cols: eids.append(b["event_id"].to_numpy().astype(np.int64))
        n += nb
        if limit and n >= limit: break
    raw6, ln = np.concatenate(raws), np.concatenate(lens)
    eid = np.concatenate(eids) if eids else None
    if limit: raw6, ln, eid = raw6[:limit], ln[:limit], (eid[:limit] if eid is not None else None)
    return raw6, ln, eid


def ldim(tag):
    import re
    return int(re.search(r"_d(\d+)", tag).group(1))


def load_pickle(p):
    with open(p, "rb") as f: return pickle.load(f)


class Embedder:
    """Computes, for one block of events (raw6 at T=256, uncapped), the embedding of every requested model."""

    def __init__(self, models, device):
        self.models, self.dev = models, device
        self.p4, self.p3 = load_pickle(V4_PHYS), load_pickle(V3_PHYS)
        self.vq = None
        self.cache = {}

    # ---- lazy model loaders ----
    def set_encoder(self, tag):
        if tag not in self.cache:
            if tag.startswith("random_init_d"):
                d = ldim(tag); set_seed(900 + d)
                enc = SetTransformerEncoder(in_dim=6, latent_dim=d, norm_first=True, activation="gelu", use_out_norm=True).to(self.dev)
                sc = load_pickle(CK / "shared_trk_scaler_mt128_vq6cap.pkl")
            else:
                sd = torch.load(CK / tag / "encoder.pt", map_location="cpu")
                enc = SetTransformerEncoder(in_dim=int(sd["input_proj.weight"].shape[1]), latent_dim=int(sd["out_proj.weight"].shape[0]),
                                            norm_first=True, activation="gelu", use_out_norm=True)
                enc.load_state_dict(sd); enc = enc.to(self.dev)
                sc = load_pickle(CK / tag / "scaler.pkl") if (CK / tag / "scaler.pkl").exists() else None
            enc.eval(); self.cache[tag] = (enc, sc)
        return self.cache[tag]

    def tok_encoder(self, tag):
        if tag not in self.cache:
            sd = torch.load(CK / tag / "encoder.pt", map_location="cpu")
            enc = TokenSetTransformerEncoder(codebook_size=8192, latent_dim=int(sd["out_proj.weight"].shape[0]))
            enc.load_state_dict(sd); enc = enc.to(self.dev).eval(); self.cache[tag] = enc
        return self.cache[tag]

    def proj_head(self, base):
        ph = ProjectionHead(in_dim=64, hidden_dim=64, out_dim=64).to(self.dev)
        ph.load_state_dict(torch.load(CK / base / "proj_head.pt", map_location=self.dev)); ph.eval()
        return ph

    def vqvae(self):
        if self.vq is None:
            ck = torch.load(CK / "vqvae_v3/vqvae_best.pt", map_location=self.dev)
            vq = TrackVQVAE(**ck["cfg"]).to(self.dev); vq.load_state_dict(ck["state_dict"]); vq.eval()
            sc = load_pickle(CK / "vqvae_v3/scaler.pkl")
            self.vq = (vq, sc.mean_.astype(np.float32).reshape(1, 1, 6), sc.scale_.astype(np.float32).reshape(1, 1, 6),
                       ck["state_dict"]["vq.codebook"].float().to(self.dev))
        return self.vq

    # ---- per-block inputs ----
    @torch.no_grad()
    def vq_pass(self, vq6, m):
        """v3_train_suite.run_train_vqvae evaluation pass (batch 2048, bf16): poolings + tokens (-1 padding)."""
        vq, mean_np, scale_np, _ = self.vqvae()
        N = len(vq6); enc, pre, quant = [], [], []
        tok = np.full((N, 128), -1, dtype=np.int16)
        for st in range(0, N, 2048):
            en = min(st + 2048, N); mb = m[st:en]; mt = max(int(mb.sum(axis=1).max()), 1); mb_s = mb[:, :mt]
            xb = ((vq6[st:en, :mt, :] - mean_np) / scale_np).astype(np.float32); xb[~mb_s] = 0.0
            xt = torch.from_numpy(xb).to(self.dev); mt_t = torch.from_numpy(mb_s).to(self.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = vq.encoder(vq.enc_in(xt), src_key_padding_mask=~mt_t)
                h_norm = vq.enc_out[0](h).float()
                ze = vq.enc_out[1](h_norm.to(h.dtype)).float()
            zq, idx, _, _, _ = vq.vq(ze, mt_t)
            mf = mt_t.unsqueeze(-1).float(); den = mf.sum(dim=1).clamp(min=1.0)
            enc.append(((h_norm * mf).sum(1) / den).cpu().numpy()); pre.append(((ze * mf).sum(1) / den).cpu().numpy())
            quant.append(((zq * mf).sum(1) / den).cpu().numpy()); tok[st:en, :mt] = idx.cpu().numpy().astype(np.int16)
        return {"vqvae_encoder_d128": np.concatenate(enc), "vqvae_code_d8": np.concatenate(pre), "vqvae_quant_d8": np.concatenate(quant)}, tok

    @torch.no_grad()
    def tokens_model(self, tag, tok, m, zq=False):
        enc = self.tok_encoder(tag) if not zq else self.set_encoder(tag)[0]
        cb = self.vqvae()[3] if zq else None
        out = []
        for st in range(0, len(tok), 2048):
            en = min(st + 2048, len(tok)); mb = m[st:en]; mt = max(int(mb.sum(axis=1).max()), 1)
            tb = torch.from_numpy(tok[st:en, :mt].astype(np.int64)).clamp(min=0).to(self.dev); mb_t = torch.from_numpy(mb[:, :mt]).to(self.dev)
            if zq: tb = cb[tb].masked_fill(~mb_t.unsqueeze(-1), 0.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out.append(enc(tb, mb_t).float().cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def ze_model(self, tag, vq6, m):
        vq, mean_v, scale_v, _ = self.vqvae(); enc = self.set_encoder(tag)[0]; out = []
        for st in range(0, len(vq6), 2048):
            en = min(st + 2048, len(vq6)); mb = m[st:en]; mt = max(int(mb.sum(axis=1).max()), 1)
            xb = ((vq6[st:en, :mt, :] - mean_v) / scale_v).astype(np.float32); xb[~mb[:, :mt]] = 0.0
            xt = torch.from_numpy(xb).to(self.dev); mt_t = torch.from_numpy(mb[:, :mt]).to(self.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ze = vq.encode(xt, mt_t).masked_fill(~mt_t.unsqueeze(-1), 0.0)
                out.append(enc(ze, mt_t).float().cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def postproj(self, base, z):
        ph = self.proj_head(base)
        return np.concatenate([ph(torch.from_numpy(z[s:s + 32768]).to(self.dev)).cpu().numpy() for s in range(0, len(z), 32768)])

    def embed(self, raw6, ln):
        """raw6: (N, 256, 6) uncapped, pT-sorted; returns {model: z}. Events are processed in length order and put back."""
        order = np.argsort(ln, kind="stable"); inv = np.empty_like(order); inv[order] = np.arange(len(order))
        raw6, ln = raw6[order], ln[order]
        m256 = np.arange(raw6.shape[1])[None, :] < ln[:, None]
        res, ms = {}, self.models
        need = lambda pats: any(fnmatch.fnmatch(x, p) for x in ms for p in pats)
        # physics baselines and ae_mlp (T=256)
        if need(["raw_summary_d24", "pca_summary_d8", "ae_mlp_*"]):
            x256, mm = raw6_to_input_np(raw6, m256, max_tracks=256)
            s = self.p4["sum_scaler"].transform(compute_event_summaries_np(x256, mm, scaler=self.p4["trk_scaler_256"])).astype(np.float32); del x256
            res["raw_summary_d24"] = s
            res["pca_summary_d8"] = self.p4["pca8_scaler"].transform(self.p4["pca8"].transform(s)).astype(np.float32)
            for t in [x for x in ms if x.startswith("ae_mlp_")]:
                enc = MLPEncoder(in_dim=24, hidden_1=256, hidden_2=128, latent_dim=ldim(t)).to(self.dev)
                enc.load_state_dict(torch.load(CK / t / "encoder.pt", map_location=self.dev)); enc.eval()
                with torch.no_grad(): res[t] = enc(torch.from_numpy(s).to(self.dev)).cpu().numpy()
        if need(["phys_handcrafted_d6", "mult_only_d1"]):
            hc = compute_handcrafted6_np(raw6, m256)
            res["phys_handcrafted_d6"] = self.p3["hc6_scaler"].transform(hc).astype(np.float32)
            res["mult_only_d1"] = self.p3["mult1_scaler"].transform(hc[:, 0:1]).astype(np.float32)
        # continuous set transformers on capped vq6 (T=128)
        cont = [x for x in ms if x.split("_d")[0] in ("supcon", "ssl_kinematic", "ae_transformer", "random_init", "ssl_kinematic_drop")
                or x == "supervised_e2e_d64" or x in ("ssl_kinematic_d64_postproj", "supcon_d64_postproj")]
        if cont:
            x128, m128 = raw6_to_input_np(raw6, m256, max_tracks=128)
            for t in cont:
                base = t[: -len("_postproj")] if t.endswith("_postproj") else t
                if base not in res:
                    enc, sc = self.set_encoder(base)
                    res[base] = extract_set_transformer(enc, x128, m128, sc, self.dev, max_t_cap=128)
                if t != base: res[t] = self.postproj(base, res[base])
            del x128
        # VQ-VAE family (uncapped vq6, T=128)
        vqf = [x for x in ms if x.startswith(("vqvae_", "ssl_tokens_", "supervised_tokens", "supervised_zq", "supervised_ze"))]
        if vqf:
            vq6, mv = raw6_to_vqvae6_np(raw6, m256, max_tracks_vq=128)
            pooled, tok = self.vq_pass(vq6, mv); res.update(pooled); res["_tokens"] = tok
            for t in vqf:
                if t.startswith("vqvae_"): continue
                base = t[: -len("_postproj")] if t.endswith("_postproj") else t
                if base not in res:
                    if base.startswith(("ssl_tokens_", "supervised_tokens")): res[base] = self.tokens_model(base, tok, mv)
                    elif base.startswith("supervised_zq"): res[base] = self.tokens_model(base, tok, mv, zq=True)
                    else: res[base] = self.ze_model(base, vq6, mv)
                if t != base: res[t] = self.postproj(base, res[base])
        return {k: v[inv] for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="*")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    allm = sorted(p.stem for p in OLD_EMB.glob("*.npz"))
    pats = a.models.split(",")
    models = [m for m in allm if any(fnmatch.fnmatch(m, p) for p in pats)]
    if not a.check and not a.overwrite: models = [m for m in models if not (OUT / f"{m}.npz").exists()]
    dev = torch.device("cuda")
    E = Embedder(models, dev)
    print("models:", models, flush=True)

    if a.check:
        raw6, ln, eid = read_raw6(EVAL_PARQUET, 256, limit=a.check)
        t0 = time.time(); res = E.embed(raw6, ln); print(f"embed {a.check} events: {time.time() - t0:.1f}s", flush=True)
        tc = np.load(ROOT / "fm_cache_v3/eval_all_vq_tokens_v3.npz") if "_tokens" in res else None
        if tc is not None:
            t_old, m_old = tc["tokens"][: a.check], tc["mask"][: a.check]
            print(f"tokens: fraction of valid tracks with the same code = {(t_old == res['_tokens'])[m_old].mean():.5f}", flush=True)
        for m in models:
            d = np.load(OLD_EMB / f"{m}.npz"); zo = d["z"][: a.check]
            assert np.array_equal(d["event_ids"][: a.check], eid), m
            diff = np.abs(res[m] - zo); scale = np.abs(zo).mean()
            print(f"CHECK {m:32s} max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e} mean|z|={scale:.3e} "
                  f"rows>1e-2*scale={(diff.max(1) > 1e-2 * scale).mean():.4f}", flush=True)
        return

    names = json.loads((SPRINT / "cache/extras_names.json").read_text())
    ref = np.load(REF_LABELS)["labels"]; xlab = np.load(SPRINT / "cache/extras_labels.npy"); xlen = np.load(SPRINT / "cache/extras_len.npy")
    parts = {m: [] for m in models}; t0 = time.time(); off = 0
    for i, nme in enumerate(names):
        raw6, ln, _ = read_raw6(DATASETS / f"{nme}_pu0.parquet", 256)
        n = len(ln)
        assert np.all(xlab[off:off + n] == 100 + i), nme
        assert np.array_equal(np.minimum(ln, 128), xlen[off:off + n]), nme   # same events as cache/extras_*
        off += n
        res = E.embed(raw6, ln)
        for m in models: parts[m].append(res[m].astype(np.float32))
        print(f"[{i + 1}/{len(names)}] {nme} n={n} t={time.time() - t0:.0f}s", flush=True)
    assert off == len(xlab)
    OUT.mkdir(parents=True, exist_ok=True)
    for m in models:
        d = np.load(OLD_EMB / f"{m}.npz"); zo = d["z"].astype(np.float32)
        z = np.concatenate([zo] + parts[m]); assert len(z) == len(ref) and np.all(np.isfinite(z)), m
        assert np.array_equal(d["labels"], ref[: len(zo)]), m
        prov = {"model": m, "old_rows": int(len(zo)), "extras_rows": int(len(z) - len(zo)),
                "source": "reextract_v3_extras.py: old rows copied from results/v4_vq6_inputs/embeddings_v3, extras re-embedded"}
        tmp = OUT / f".{m}.tmp.{os.getpid()}.npz"
        np.savez(tmp, z=z, labels=ref.astype(np.int64), provenance_json=np.array(json.dumps(prov)))
        os.replace(tmp, OUT / f"{m}.npz"); print("wrote", m, z.shape, flush=True)


if __name__ == "__main__":
    main()
