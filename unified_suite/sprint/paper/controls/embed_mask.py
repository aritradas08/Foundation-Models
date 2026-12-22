"""Re-embed every scored event with a trained sprint encoder after setting d0 = z0 = 0 on all tracks (impact-parameter
masking control). Writes results/v5_sprint/embeddings/<tag>_ipmask.npz (same events and order as <tag>.npz).
Usage: python embed_mask.py <tag> [--check N]   (--check N: embed the first N events WITHOUT masking and compare with
the existing <tag>.npz, no output written). Skips if the output exists. Supports the msaj* / --dzin / --ips2 runs."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sp_train as T
from sp_common import CACHE, CKPT, EMB, load_all_eval, save_embedding

tag = sys.argv[1]; check = int(sys.argv[sys.argv.index("--check") + 1]) if "--check" in sys.argv else 0
out = f"{tag}_ipmask"
if not check and (EMB / f"{out}.npz").exists():
    print(f"[{out}] exists, skipping"); sys.exit(0)
cfg = json.loads((CKPT / tag / "config.json").read_text())
assert cfg.get("dzin"), "only --dzin runs are supported"
T.IPS2 = cfg.get("ips2", 0.0); T.IPS = cfg.get("ips", 0.0); T.NF = 8 if T.IPS2 > 0 else 6; T.ETAC = cfg.get("etac", False)
assert not cfg.get("qg") and not cfg.get("ple"), "qg/ple runs not supported"
dev = torch.device("cuda")
st = torch.load(CKPT / tag / "resume.pt", map_location=dev)["model"]
t_mu, t_sd = st["t_mu"], st["t_sd"]
enc = T.Enc(cfg["dim"], cfg["readout"], in_dim=T.NF).to(dev)
enc.load_state_dict(torch.load(CKPT / tag / "encoder.pt", map_location=dev))
sc = np.load(CACHE / "scaler.npz"); mean = torch.from_numpy(sc["mean"]).to(dev); std = torch.from_numpy(sc["std"]).to(dev)


def prep(xb, m, mask_ip):
    if mask_ip:
        xb = xb.clone(); xb[..., 0] = 0.0; xb[..., 1] = 0.0   # inputs are symlog(d0), symlog(z0): 0 means d0 = z0 = 0
    t = T.make_targets(xb, m)
    return torch.nan_to_num((t - t_mu) / t_sd) * m[..., None]


x, ln, lab = load_all_eval()
if check:
    z = T.extract(enc, x[:check], ln[:check], mean, std, dev, prep=lambda xb, m: prep(xb, m, False))
    ref = np.load(EMB / f"{tag}.npz")["z"][:check]
    d = np.abs(z - ref); print(f"[{tag}] check on {check} events: max|dz|={d.max():.4g} mean|dz|={d.mean():.4g} mean|z|={np.abs(ref).mean():.4g}")
    zm = T.extract(enc, x[:check], ln[:check], mean, std, dev, prep=lambda xb, m: prep(xb, m, True))
    print(f"[{tag}] masked vs nominal on {check} events: mean|dz|={np.abs(zm - ref).mean():.4g}")
    sys.exit(0)
z = T.extract(enc, x, ln, mean, std, dev, prep=lambda xb, m: prep(xb, m, True))
save_embedding(out, z, lab, ln, {"family": "control", "source": tag, "control": "d0=z0=0 on every track before encoding"})
print(f"[{out}] done {z.shape}", flush=True)
