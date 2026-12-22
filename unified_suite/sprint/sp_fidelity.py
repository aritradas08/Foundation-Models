"""Generation check for the masked set diffusion objectives (msd, msdw, msdwn).
import os

For held-out SM events (the downstream evaluation set, never used in pretraining) we hide half of each event's
tracks, encode the visible half to z, and generate the hidden tracks from z with the trained flow-matching decoder
(Euler integration, 100 steps), using the true number of hidden tracks. We compare the generated hidden tracks with
the true hidden tracks:
  1. per-track feature distributions (aggregate),
  2. event-level quantities of the hidden set (aggregate distributions),
  3. the same quantities event by event (Pearson correlation of generated vs true), against a control where each
     event's z is replaced by another event's z (tells how much per-event information z carries).
For msdwn we also compare the predicted track count with the true count.
Uses the full last-epoch model from resume.pt so encoder and decoder match. Read-only on checkpoints.
Usage: python sp_fidelity.py --tags msdw_ptw_d8_s0_dzc4,... [--n 20000]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sp_common import CACHE, CKPT, OUT
from sp_train import Task, make_targets, subset

FEAT = ["symlog d0", "symlog dz0", "ln pT", "eta", "cos dphi", "sin dphi"]


def unsym(x):
    return np.sign(x) * np.expm1(np.abs(x))


def event_quants(t, m):
    """t: (B, T, 6) in physical target units; m: (B, T) bool. Returns dict of (B,) arrays over the masked tracks."""
    pt = np.exp(t[..., 2]) * m; d0 = unsym(t[..., 0]); dz = unsym(t[..., 1]); n = m.sum(1).clip(min=1)
    px, py = (pt * t[..., 4]).sum(1), (pt * t[..., 5]).sum(1)
    q = {"log N": np.log1p(m.sum(1)), "log HT": np.log1p(pt.sum(1)), "log MET": np.log1p(np.hypot(px, py)),
         "RMS d0 [mm]": np.sqrt(((d0 ** 2) * m).sum(1) / n), "max |d0| [mm]": (np.abs(d0) * m).max(1),
         "N(|d0|>1mm)": ((np.abs(d0) > 1.0) & m).sum(1), "RMS dz0 [mm]": np.sqrt(((dz ** 2) * m).sum(1) / n),
         "mean eta": (t[..., 3] * m).sum(1) / n, "pT-wtd <log(1+|d0|)>": (pt * np.log1p(np.abs(d0))).sum(1) / pt.sum(1).clip(min=1e-6)}
    return q


@torch.no_grad()
def generate(model, z, nsteps=100, gen=None):
    dev = z.device; x = torch.randn((len(z), 6), device=dev, generator=gen); dt = 1.0 / nsteps
    for k in range(nsteps):
        tt = torch.full((len(z), 1), (k + 0.5) * dt, device=dev)
        fr = torch.exp(torch.arange(8, device=dev).float() * 0.7)[None] * tt
        temb = torch.cat([torch.sin(fr), torch.cos(fr), torch.sin(2 * fr), torch.cos(2 * fr)], -1)
        inp = torch.cat([x, temb, z], -1); inp = inp + model.zin(z)
        x = x + dt * model.head(inp)
    return x


import os
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", required=True); ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args(); dev = torch.device("cuda"); out_dir = OUT / "fidelity"; out_dir.mkdir(exist_ok=True)
    x = np.load(CACHE / "eval_x.npy", mmap_mode="r"); ln = np.load(CACHE / "eval_len.npy"); lab = np.load(CACHE / "eval_labels.npy")
    sm = np.flatnonzero(np.isin(lab, [0, 1, 2])); sm = np.sort(np.random.default_rng(7).choice(sm, a.n, replace=False))
    xb_np = np.asarray(x[sm]); l = torch.from_numpy(ln[sm].astype(np.int64)).to(dev)
    report = {}
    for tag in a.tags.split(","):
        cfg = json.loads((CKPT / tag / "config.json").read_text()); import sp_train; sp_train.ETAC = bool(cfg.get("etac")); rc = torch.load(CKPT / tag / "resume.pt", map_location=dev)
        st = rc["model"]; stats = {k: st[k] for k in ("t_mu", "t_sd", "edges", "logn_mu", "logn_sd")}
        model = Task(cfg["task"], cfg["dim"], cfg["readout"], stats, chw=[float(v) for v in cfg["chw"].split(",")] if cfg.get("chw") else None,
                     wpow=cfg.get("wpow", 1.0)).to(dev)
        mk = model.load_state_dict(st, strict=False); assert set(mk.missing_keys) <= {"chw", "lead"} and not mk.unexpected_keys, mk; model.eval()  # oldest msd runs predate the chw buffer (all ones); assert cfg.get("dzin"), "only --dzin runs are supported"
        g = torch.Generator(device=dev); g.manual_seed(2024)
        T_true, T_gen, T_shuf, M_hid, logn_pred = [], [], [], [], []
        for s in range(0, a.n, 2048):
            li = l[s:s + 2048]; mt = int(li.max()); xb = torch.from_numpy(xb_np[s:s + 2048, :mt]).to(dev)
            m = torch.arange(mt, device=dev)[None] < li[:, None]; t = make_targets(xb, m)
            tn = torch.nan_to_num((t - model.t_mu) / model.t_sd) * m[..., None]
            vis, hid = subset(m, 0.5, 0.5, g); hid = hid & m
            if cfg["task"] in ("msda", "msaj", "msajh", "msajd", "msajhd", "msajm"):  # autoencoder: encode every track, regenerate every track
                vis, hid = m, m.clone()
            z = model.encode(tn * vis[..., None], vis)
            if cfg["task"] in ("msdwn", "msda", "msaj", "msajh", "msajd", "msajhd", "msajm"):
                logn_pred.append((model.nhead(z).squeeze(-1) * 0.6 + 4.0).detach().cpu().numpy())
            bi = torch.arange(len(m), device=dev)[:, None].expand_as(m)[hid]
            if cfg["task"] in ("msaj", "msajh", "msajd", "msajhd", "msajm"):  # joint set decoder: generate the whole track set of each event together
                zg = model.jsample(z, m, gen=g)[hid] * model.t_sd + model.t_mu
                zs = model.jsample(z.roll(1, 0), m, gen=g)[hid] * model.t_sd + model.t_mu
            else:
                zg = generate(model, z[bi], gen=g) * model.t_sd + model.t_mu
                zs = generate(model, z.roll(1, 0)[bi], gen=g) * model.t_sd + model.t_mu
            G = torch.zeros_like(t); G[hid] = zg; S = torch.zeros_like(t); S[hid] = zs
            pad = 128 - mt
            def P(a):
                return np.pad(a.cpu().numpy(), ((0, 0), (0, pad)) + ((0, 0),) * (a.dim() - 2))
            T_true.append(P(torch.nan_to_num(t))); T_gen.append(P(G)); T_shuf.append(P(S)); M_hid.append(P(hid))
        Tt, Tg, Ts, Mh = map(np.concatenate, (T_true, T_gen, T_shuf, M_hid))
        r = {"per_track": {}, "event": {}}
        for j, f in enumerate(FEAT):
            a_, b_ = Tt[..., j][Mh], Tg[..., j][Mh]
            qs = [0.01, 0.1, 0.5, 0.9, 0.99]
            r["per_track"][f] = {"true_q": np.quantile(a_, qs).round(3).tolist(), "gen_q": np.quantile(b_, qs).round(3).tolist(),
                                 "true_mean_sd": [float(a_.mean()), float(a_.std())], "gen_mean_sd": [float(b_.mean()), float(b_.std())]}
        r["per_track"]["cos^2+sin^2 (gen) q01,q50,q99"] = np.quantile(Tg[..., 4][Mh] ** 2 + Tg[..., 5][Mh] ** 2, [0.01, 0.5, 0.99]).round(3).tolist()
        Et, Eg, Es = event_quants(Tt, Mh), event_quants(Tg, Mh), event_quants(Ts, Mh)
        for k in Et:
            if k == "log N": continue
            r["event"][k] = {"true_mean_sd": [float(Et[k].mean()), float(Et[k].std())], "gen_mean_sd": [float(Eg[k].mean()), float(Eg[k].std())],
                             "corr_gen_true": float(np.corrcoef(Et[k], Eg[k])[0, 1]), "corr_shuffled_z": float(np.corrcoef(Et[k], Es[k])[0, 1])}
        if logn_pred:
            lp = np.concatenate(logn_pred); lt = np.log1p(ln[sm])
            r["count_head"] = {"corr": float(np.corrcoef(lp, lt)[0, 1]), "R2": float(1 - ((lp - lt) ** 2).mean() / lt.var())}
        report[tag] = r; print(tag, json.dumps(r["event"], indent=0)[:3000], flush=True)
        np.savez_compressed(out_dir / f"{tag}_samples.npz", true=Tt[:2000], gen=Tg[:2000], shuf=Ts[:2000], mask=Mh[:2000])
    (out_dir / os.environ.get("FID_JSON", "fidelity.json")).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
