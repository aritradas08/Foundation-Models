"""Embed samples added after the cache was frozen (cache/<prefix>_x.npy from sp_fresh_prep.py) with trained encoders, using the
same code path as sp_train.py's extraction: encoder.pt in eval mode, encoder input = standardised targets (make_targets with the
run's --ips/--ips2/--etac settings) using the target statistics t_mu, t_sd stored in the run's resume.pt, bf16 autocast, batch 4096.
Writes embeddings_<prefix>/<tag>.npz (new rows only); never touches embeddings/.

  --tags a,b,c                 trained runs (checkpoints/<tag>/)
  --untrained-from <tag>       also write untrained_<readout>_d<dim>_s<seed>_dz from that run's init_state (the paired twin)
  --validate N                 instead: re-embed N events of the existing 'zprime' extra sample at the same batch alignment as
                               sp_train.py's extraction and compare with the stored embedding; writes nothing
"""
import argparse, json, os
import numpy as np, torch
import sp_train as T
from sp_common import CACHE, CKPT, EMB, EXTRA_BASE, extras_names


def setup(tag):
    cfg = json.loads((CKPT / tag / "config.json").read_text())
    assert cfg.get("dzin"), f"{tag}: only --dzin runs are supported"
    assert not cfg.get("qg") and not cfg.get("ple") and not cfg.get("field_mask"), f"{tag}: option not supported here"
    T.IPS = cfg.get("ips", 0.0); T.IPS2 = cfg.get("ips2", 0.0); T.NF = 8 if T.IPS2 > 0 else 6; T.ETAC = cfg.get("etac", False)
    T.QG_COLS, T.QG_TAB, T.PLE = [], None, 0
    rc = torch.load(CKPT / tag / "resume.pt", map_location="cpu", weights_only=False)
    return cfg, rc


def encoder(cfg, state, dev):
    e = T.Enc(cfg["dim"], cfg["readout"], in_dim=T.NF, ple=0).to(dev); e.load_state_dict(state); return e


def prep_fn(rc, dev):
    mu, sd = rc["model"]["t_mu"].to(dev), rc["model"]["t_sd"].to(dev)
    return lambda xb, m: torch.nan_to_num((T.make_targets(xb, m) - mu) / sd) * m[..., None]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", default=""); ap.add_argument("--untrained-from", default="")
    ap.add_argument("--prefix", default="fresh"); ap.add_argument("--validate", type=int, default=0)
    ap.add_argument("--validate-first", type=int, default=0, help="run the --validate check on N events first; abort before embedding if any max|diff| > 1e-3")
    a = ap.parse_args(); dev = torch.device("cuda"); od = EMB.parent / f"embeddings_{a.prefix}"
    dummy = torch.zeros(1, device=dev)  # extract() ignores mean/std when prep is given
    bad = []
    if a.validate or a.validate_first:
        a.validate = a.validate or a.validate_first
        lab = EXTRA_BASE + extras_names().index("zprime"); ev = len(np.load(CACHE / "eval_labels.npy"))
        el = np.load(CACHE / "extras_labels.npy"); i0 = int(np.argmax(el == lab))
        g0 = ((ev + i0) // 4096 + 1) * 4096; n = ((a.validate + 4095) // 4096) * 4096  # whole batches of the original extraction
        x = np.ascontiguousarray(np.load(CACHE / "extras_x.npy", mmap_mode="r")[g0 - ev:g0 - ev + n]); ln = np.load(CACHE / "extras_len.npy")[g0 - ev:g0 - ev + n]
        assert (el[g0 - ev:g0 - ev + n] == lab).all()
        jobs = [(t, False) for t in a.tags.split(",") if t] + ([(a.untrained_from, True)] if a.untrained_from else [])
        for tag, untr in jobs:
            cfg, rc = setup(tag); name = f"untrained_{cfg['readout']}_d{cfg['dim']}_s{cfg['seed']}_dz" if untr else tag
            st = rc["init_state"] if untr else torch.load(CKPT / tag / "encoder.pt", map_location="cpu")
            z = T.extract(encoder(cfg, st, dev), x, ln, dummy, dummy, dev, prep=prep_fn(rc, dev))
            zs = np.load(EMB / f"{name}.npz", mmap_mode="r")["z"][g0:g0 + n]
            z2 = T.extract(encoder(cfg, st, dev), x[1000:3000], ln[1000:3000], dummy, dummy, dev, prep=prep_fn(rc, dev))  # different batching
            print(f"VALIDATE {name} (n={n}, rows {g0}..): aligned max|diff| {np.abs(z - zs).max():.3g} exact {np.array_equal(z, zs)}; "
                  f"re-batched max|diff| {np.abs(z2 - zs[1000:3000]).max():.3g} (embedding scale {np.abs(zs).mean():.3g})", flush=True)
            if np.abs(z - zs).max() > 1e-3: bad.append(name)
        if not a.validate_first: return
        if bad: raise SystemExit(f"VALIDATION FAILED for {bad}; nothing embedded")
    x = np.load(CACHE / f"{a.prefix}_x.npy"); ln = np.load(CACHE / f"{a.prefix}_len.npy"); lab = np.load(CACHE / f"{a.prefix}_labels.npy")
    jobs = [(t, False) for t in a.tags.split(",") if t] + ([(a.untrained_from, True)] if a.untrained_from else [])
    for tag, untr in jobs:
        cfg, rc = setup(tag); name = f"untrained_{cfg['readout']}_d{cfg['dim']}_s{cfg['seed']}_dz" if untr else tag
        if (od / f"{name}.npz").exists():
            print(f"{name} exists, skipping", flush=True); continue
        st = rc["init_state"] if untr else torch.load(CKPT / tag / "encoder.pt", map_location="cpu")
        z = T.extract(encoder(cfg, st, dev), x, ln, dummy, dummy, dev, prep=prep_fn(rc, dev)); assert np.all(np.isfinite(z))
        tmp = od / f".{name}.tmp.{os.getpid()}.npz"
        np.savez(tmp, z=z.astype(np.float32), labels=lab.astype(np.int64), n_tracks=ln.astype(np.int32),
                 provenance_json=np.array(json.dumps({"family": "untrained" if untr else cfg["task"], "from": tag, "built_by": "sp_fresh_embed.py"})))
        os.replace(tmp, od / f"{name}.npz"); print(f"{name} {z.shape} done", flush=True)


if __name__ == "__main__":
    main()
