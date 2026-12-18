"""Per-event prediction error of a trained masked-track-prediction model, used as a label-free event summary.

For every event the model hides a random subset of tracks (same recipe as in training), predicts the hidden features
from the event embedding, and we record the Gaussian negative log-likelihood. Averaged over K random maskings.
Outputs three embeddings: <tag>_nll_d1 (mean per hidden feature), <tag>_nllsum_d1 (mean times track count, log1p-compressed
with sign), <tag>_nllf_d6 (mean per input feature).
"""
import argparse, json
import numpy as np, torch
from sp_common import CKPT, CACHE, EMB, load_all_eval, save_embedding
from sp_train import Task, make_targets, HIST_Q


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args(); dev = torch.device("cuda")
    if (EMB / f"{a.tag}_nllf_d6.npz").exists():
        print("exists, skipping"); return
    cfg = json.loads((CKPT / a.tag / "config.json").read_text()); assert cfg["task"] == "mtp_nll", cfg
    stats = {"t_mu": torch.zeros(6), "t_sd": torch.ones(6), "edges": torch.zeros(6, len(HIST_Q)), "logn_mu": torch.tensor(0.0), "logn_sd": torch.tensor(1.0)}
    model = Task(cfg["task"], cfg["dim"], cfg["readout"], stats).to(dev)
    rc = torch.load(CKPT / a.tag / "resume.pt", map_location=dev); assert rc["epoch"] == cfg["epochs"], (rc["epoch"], cfg["epochs"])
    model.load_state_dict(rc["model"]); model.eval()
    sc = np.load(CACHE / "scaler.npz"); mean = torch.from_numpy(sc["mean"]).to(dev); std = torch.from_numpy(sc["std"]).to(dev)
    x_all, len_all, lab_all = load_all_eval(); N = len(len_all)
    g = torch.Generator(device=dev); g.manual_seed(4242)
    from sp_train import subset, rnd
    out = np.zeros((N, 6), np.float32); tot = np.zeros(N, np.float32)
    for s in range(0, N, 2048):
        ln = torch.from_numpy(len_all[s:s + 2048].astype(np.int64)).to(dev); mt = max(int(ln.max()), 1)
        xb = torch.from_numpy(x_all[s:s + 2048, :mt]).to(dev); m = torch.arange(mt, device=dev)[None] < ln[:, None]
        tgt = (make_targets(xb, m) - model.t_mu) / model.t_sd; xs = ((xb - mean) / std) * m[..., None]
        B, T, _ = xs.shape; num = torch.zeros(B, 6, device=dev); den = torch.zeros(B, 6, device=dev)
        for _ in range(a.k):
            vis, hid = subset(m, 0.6, 0.7, g); z = model.encode(xs, vis)
            fm = (rnd((B, T, 6), dev, g) < 0.5).float()
            o = model.head(torch.cat([z[:, None].expand(B, T, -1), tgt * fm, fm], -1)); mu, lv = o.chunk(2, -1); lv = lv.clamp(-7.0, 5.0)
            l = 0.5 * (lv + (tgt - mu) ** 2 / lv.exp()); w = hid[..., None].float() * (1 - fm)
            num += (l * w).sum(1); den += w.sum(1)
        out[s:s + 2048] = (num / den.clamp(min=1.0)).cpu().numpy()
        tot[s:s + 2048] = (num.sum(1) / den.sum(1).clamp(min=1.0)).cpu().numpy()
    out = np.clip(np.nan_to_num(out), -50, 50); tot = np.clip(np.nan_to_num(tot), -50, 50)
    prov = {"family": "mtp_nll_surprise", "source": a.tag, "k": a.k}
    ssum = tot * len_all; ssum = np.sign(ssum) * np.log1p(np.abs(ssum))
    save_embedding(f"{a.tag}_nll_d1", tot[:, None], lab_all, len_all, prov)
    save_embedding(f"{a.tag}_nllsum_d1", ssum[:, None].astype(np.float32), lab_all, len_all, prov)
    save_embedding(f"{a.tag}_nllf_d6", out, lab_all, len_all, prov)
    print("done", out.mean(0), tot.mean())


if __name__ == "__main__":
    main()
