"""One training script for every label-free pretraining task of the December 2026 sprint.

Every run: SM-only training events, 5% held out for validation every epoch, loss curves written (log-log),
resume after each epoch, best-validation epoch kept for the reconstruction-type tasks, and the untrained
network with identical initial weights saved as a paired control ("untrained twin").

Tasks (all losses pass through the D-number event embedding z):
  mtp       hide ~35% of tracks; from z and a random half of a hidden track's features predict the other half (Huber)
  mtp_nll   same, with a predicted variance per feature (Gaussian negative log-likelihood)
  hist      from ~50% of the tracks predict the per-feature histograms (with tail bins) and the track count of the full event
  compat    from z of the visible tracks decide whether a hidden track belongs to this event or to another one
  jepa      student sees 30-50% of tracks and predicts the EMA teacher's embedding of the full event (+ variance/covariance terms)
  simclr    contrastive, two views with 20-40% of tracks dropped and feature jitter, temperature 0.2
  msd       masked set diffusion: encoder sees 30-70% of tracks; a flow-matching decoder conditioned only on z must generate the hidden tracks (6D)
  cst2      contrastive between two DISJOINT random halves of the same event (no jitter), temperature 0.1
  jepa2     JEPA with disjoint halves: student sees half A, predicts the EMA teacher's embedding of half B (+ variance/covariance terms)
--dzin: the encoder input is the standardised target vector (z0 replaced by z0 - event median z0), so the primary-vertex
position cannot serve as an event identifier for contrastive or JEPA tasks.
Reconstruction targets use dz = z0 - median z0 of the event, so the primary-vertex position is not the thing to learn.
"""
from __future__ import annotations
import argparse, copy, json, math, os, shutil, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sp_common import CACHE, CKPT, EMB, MAX_T, load_all_eval, save_embedding

SELECT_ON_VAL = {"mstok", "msaj", "msajh", "msajd", "msajhd", "msajm", "mtp", "mtp_nll", "mtp_mdn", "nllhist", "hist", "compat", "eflow", "nlleflow", "fact", "fact2", "fact2m", "facths", "fact3m", "fact3w", "fact3z", "msd", "msdw", "msdwn", "msda"}
HIST_Q = [.005, .01, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99, .995]


class Enc(nn.Module):
    """Same 8-layer, 8-head, width-64 pre-LN set transformer as the paper. readout: 'cls' (paper) or 'mmc' (mean, max, log count)."""

    def __init__(self, latent_dim: int, readout: str = "mmc", in_dim: int = 6, md: int = 64, ple: int = 0):
        super().__init__()
        self.readout = readout; self.ple = ple
        # ple > 0: piecewise-linear encoding of every input feature over ple quantile bins (Gorishniy et al. 2022), next to the raw value
        self.input_proj = nn.Linear(in_dim * (1 + ple), md)
        if ple:
            self.register_buffer("ple_edges", torch.linspace(-2, 2, ple + 1).repeat(in_dim, 1))
        self.cls_token = nn.Parameter(torch.randn(1, 1, md) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=md, nhead=8, dim_feedforward=256, dropout=0.025, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=8, enable_nested_tensor=False)
        pooled = md if readout == "cls" else (3 * md + 1 if readout == "ptw" else (3 * md + 1 + 16 if readout == "ptwv" else 2 * md + 1))
        if readout == "ptwv":  # rotation-invariant vector pooling: 16 learned channels, length of the pT-weighted sum of track directions
            self.vproj = nn.Linear(md, 16)
        # ptw readout (energy-flow style pooling): adds the pT-weighted mean of the track outputs; the pT of each track is
        # recovered from input column 2 with pt_mu, pt_sd (set by the training script to the input standardisation of ln pT)
        self.register_buffer("pt_mu", torch.tensor(0.0)); self.register_buffer("pt_sd", torch.tensor(1.0))
        if readout == "ptwv":
            self.register_buffer("cs_mu", torch.zeros(2)); self.register_buffer("cs_sd", torch.ones(2))
        self.out_norm = nn.LayerNorm(pooled)
        self.out_proj = nn.Linear(pooled, latent_dim)

    def forward(self, x, mask):
        B = x.shape[0]
        xin = x
        if self.ple:
            e = self.ple_edges; w = (e[:, 1:] - e[:, :-1]).clamp(min=1e-6)
            xin = torch.cat([x, ((x[..., None] - e[:, :-1]) / w).clamp(0.0, 1.0).flatten(-2) * mask[..., None]], -1)
        h = torch.cat([self.cls_token.expand(B, 1, -1), self.input_proj(xin)], 1)
        pad = ~torch.cat([torch.ones((B, 1), dtype=torch.bool, device=mask.device), mask], 1)
        h = self.transformer(h, src_key_padding_mask=pad)
        if self.readout == "cls":
            p = h[:, 0]
        else:
            t = h[:, 1:].float(); mf = mask[..., None].float(); n = mf.sum(1).clamp(min=1.0)
            mean = (t * mf).sum(1) / n
            mx = t.masked_fill(~mask[..., None], -1e4).max(1).values
            p = torch.cat([mean, mx, torch.log(n)], -1)
            if self.readout in ("ptw", "ptwv"):
                w = torch.exp((x[..., 2].float() * self.pt_sd + self.pt_mu).clamp(max=9.0)) * mask.float()
                p = torch.cat([p, (t * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-6)], -1)
            if self.readout == "ptwv":  # x[..., 4:6] are standardised cos, sin of the track azimuth relative to the leading track
                c, sn = x[..., 4].float() * self.cs_sd[0] + self.cs_mu[0], x[..., 5].float() * self.cs_sd[1] + self.cs_mu[1]
                g = self.vproj(t) * w[..., None]  # (B, T, 16)
                vx, vy = (g * c[..., None]).sum(1), (g * sn[..., None]).sum(1)
                p = torch.cat([p, torch.log1p(torch.sqrt(vx ** 2 + vy ** 2 + 1e-6))], -1)
        return self.out_proj(self.out_norm(p.float()))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


def rnd(shape, dev, gen):
    return torch.rand(shape, device=dev, generator=gen)


def subset(m, lo, hi, gen):
    """Random visible subset: each event keeps a fraction ~U(lo, hi) of its tracks (at least one)."""
    p = lo + (hi - lo) * rnd((m.shape[0], 1), m.device, gen)
    vis = m & (rnd(m.shape, m.device, gen) < p)
    vis[:, 0] |= ~vis.any(1)
    return vis, m & ~vis


def sigreg(z, gen, M=256):
    """LeJEPA SIGReg (Balestriero & LeCun 2025): Epps-Pulley test of each random 1D projection against N(0,1),
    trapezoid rule on 17 knots over [-5, 5], weight exp(-t^2/2); averaged over M random unit directions."""
    N, D = z.shape; A = torch.randn(D, M, device=z.device, generator=gen); A = A / A.norm(dim=0, keepdim=True)
    x = z.float() @ A; t = torch.linspace(-5, 5, 17, device=z.device)
    xt = x[..., None] * t; cr, ci = torch.cos(xt).mean(0), torch.sin(xt).mean(0)
    err = (cr - torch.exp(-t ** 2 / 2)) ** 2 + ci ** 2
    return N * torch.trapz(err * torch.exp(-t ** 2 / 2), t, dim=-1).mean()


def epps(z, target="laplace", M=256, tmax=3.0, knots=17):
    """Sliced Epps-Pulley statistic as in github.com/AMHermansen/ml_utils (regularization/sliced_epps_pulley.py, rev 8f130de):
    knots on [0, tmax] with doubled trapezoid weights times exp(-t^2/2); target characteristic function exp(-t^2/2) (Gaussian)
    or (1 + t^2)^(-(D+1)/2) (multivariate Laplace, KerJEPA appendix C); scaled by the batch size, averaged over M directions."""
    N, D = z.shape; A = torch.randn(D, M, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(0, tmax, knots, device=z.device); dt = tmax / (knots - 1)
    w = torch.full((knots,), 2 * dt, device=z.device); w[[0, -1]] = dt; w = w * torch.exp(-t ** 2 / 2)
    phi = torch.exp(-t ** 2 / 2) if target == "gauss" else (1 + t ** 2) ** (-(D + 1) / 2)
    xt = (z.float() @ A)[..., None] * t
    err = (torch.cos(xt).mean(0) - phi) ** 2 + torch.sin(xt).mean(0) ** 2
    return ((err @ w) * N).mean()


def nt_xent(a, b, T):
    z = F.normalize(torch.cat([a, b]), dim=1); B = a.shape[0]
    s = z @ z.T / T
    s.fill_diagonal_(float("-inf"))
    tgt = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(s, tgt)


class Task(nn.Module):
    def __init__(self, name, D, readout, stats, chw=None, wpow=1.0, vis=(0.3, 0.7)):
        super().__init__()
        self.name = name; self.D = D
        self.enc = Enc(D, readout, in_dim=NF, ple=PLE)  # built first: same (seed, D, readout) gives the same initial encoder for every task
        for k, v in stats.items():
            self.register_buffer(k, v)
        if name in ("mtp", "mtp_nll", "nllhist", "nlleflow"):
            self.head = mlp(D + 12, 128, 6 if name == "mtp" else 12)
        if name == "mtp_mdn":  # mixture of 3 Gaussians per feature: weights, means, log-variances
            self.head = mlp(D + 12, 128, 54)
        if name in ("mtp", "mtp_nll", "mtp_mdn"):
            pass
        elif name in ("hist", "nllhist", "eflow", "nlleflow"):
            self.K = len(HIST_Q) + 1
            self.hhead = mlp(D, 256, 6 * self.K + 1)
        elif name in ("fact", "fact2", "fact2m", "facths", "fact3m", "fact3w", "fact3z"):  # W outputs per track feature plus one for totals; each group has its own small head
            self.W = {"fact": 1, "fact3m": 3, "fact3w": 3, "fact3z": 3}.get(name, 2); self.M = 4 if name in ("fact2m", "facths", "fact3m", "fact3w", "fact3z") else 0; self.split = name in ("facths", "fact3m", "fact3w", "fact3z"); self.ptw = name in ("fact3w", "fact3z"); self.zmed = name == "fact3z"  # facths: first output of the pair -> histograms, second -> moments  # fact2m: also predict mean, spread, min, max of the feature
            assert D == 6 * self.W + 1, "fact needs --dim 7, fact2 --dim 13, fact3m --dim 19"
            self.K = len(HIST_Q) + 1
            self.fheads = nn.ModuleList([mlp(1 if self.split else self.W, 64, 2 * self.K + (0 if self.split else self.M)) for _ in range(6)]); self.thead = mlp(1, 64, 2)
            if self.split:
                self.mheads = nn.ModuleList([mlp(self.W - 1, 64, self.M) for _ in range(6)])
        elif name == "compat":
            self.head = mlp(D + 6, 128, 1)
        elif name in ("msd", "msdw", "msdwn", "msda"):
            c = torch.tensor(chw if chw else [1.0] * 6); self.register_buffer("chw", c / c.mean()); self.wpow = wpow; self.vis = vis
            if name in ("msdwn", "msda"):  # msdw plus the size of the set: z also predicts the log track count of the whole event
                self.nhead = mlp(D, 64, 1)
            self.fe = nn.Linear(1, 16)
            self.head = nn.Sequential(nn.Linear(6 + 32 + D, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 6))
            self.zin = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 6 + 32 + D))  # FiLM-like additive conditioning on the decoder input
        elif name in ("msaj", "msajh", "msajd", "msajhd", "msajm"):  # joint set autoencoder: a transformer decoder sees the whole noisy track set at once (one flow time per event)
            c = torch.tensor(chw if chw else [1.0] * NF); self.register_buffer("chw", c / c.mean())
            if BALANCE: self.register_buffer("bal", torch.zeros(NF))  # only with --balance, so older checkpoints load unchanged
            self.nhead = mlp(D, 64, 1)
            self.din = nn.Linear(NF + 32, 128); self.dz = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128))
            dl = nn.TransformerEncoderLayer(d_model=128, nhead=8, dim_feedforward=512, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            self.dec = nn.TransformerEncoder(dl, num_layers=4, enable_nested_tensor=False); self.dout = nn.Linear(128, NF)
            self.lead = nn.Parameter(torch.zeros(128))  # msajh: marks the pass that regenerates only the 8 leading-pT tracks
            if FMASK > 0:  # --field-mask: marks which property group is hidden, and on which tracks
                self.fgrp = nn.Parameter(torch.zeros(5, 128)); self.fhid = nn.Parameter(torch.zeros(128))
            if name == "msajm":
                self.hidf = nn.Parameter(torch.zeros(128))  # msajm: marks the pass that regenerates the hidden tracks from the visible ones
            if name == "msajhd":
                self.disp = nn.Parameter(torch.zeros(128))  # msajhd: marks the pass over the 8 largest-|d0| tracks
        elif name == "mstok":  # autoregressive token decoder: z -> 4 prefix vectors, then a causal transformer predicts the VQ codes of the event's tracks in pT order and an end token
            self.cur = None; V = 8193
            self.pre = nn.Linear(D, 4 * 256); self.temb = nn.Embedding(V, 256); self.pemb = nn.Parameter(torch.zeros(4 + 129, 256))
            tl = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=1024, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            self.tdec = nn.TransformerEncoder(tl, num_layers=4, enable_nested_tensor=False); self.tout = nn.Linear(256, V)
        elif name == "lejepa":  # no predictor, no teacher: invariance across views + SIGReg on the embedding itself
            self.lam = 0.05
        elif name == "lejepa2":  # recipe of arXiv 2611.31011 (github.com/AMHermansen/lijepa): loss on a 3-layer projector output of width 16
            self.proj = nn.Sequential(nn.Linear(D, 4 * D), nn.BatchNorm1d(4 * D), nn.GELU(), nn.Linear(4 * D, 4 * D), nn.BatchNorm1d(4 * D), nn.GELU(), nn.Linear(4 * D, 16))
        elif name == "cst2":
            self.head = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 64))
        elif name in ("jepa", "jepa2"):
            self.head = mlp(D, 128, D)
            self.teacher = copy.deepcopy(self.enc)
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        elif name == "simclr":
            self.head = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 64))
        else:
            raise ValueError(name)

    def jvel(self, xt, tt, z, m, lead=False):  # msaj velocity field over a whole set: xt (B,T,6), tt (B,1), z (B,D), m (B,T)
        fr = torch.exp(torch.arange(8, device=xt.device).float() * 0.7)[None] * tt
        temb = torch.cat([torch.sin(fr), torch.cos(fr), torch.sin(2 * fr), torch.cos(2 * fr)], -1)
        h = self.din(torch.cat([xt, temb[:, None].expand(-1, xt.shape[1], -1)], -1)) + self.dz(z)[:, None] + (lead if torch.is_tensor(lead) else (self.lead if lead else 0.0))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = self.dec(h, src_key_padding_mask=~m)
        return torch.nan_to_num(self.dout(h.float()))

    @torch.no_grad()
    def jsample(self, z, m, steps=100, gen=None, lead=False):  # Euler integration of the joint flow from noise, for a given track mask
        x = torch.randn(m.shape + (NF,), device=z.device, generator=gen)
        for k in range(steps):
            x = x + self.jvel(x, torch.full((z.shape[0], 1), k / steps, device=z.device), z, m, lead) / steps
        return x

    def encode(self, xs, m):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = self.enc(xs, m)
        return z.float()

    def hist_loss(self, z, tgt, m, ptw=False):
        """Event histogram of each feature plus a total. ptw=False: track fractions and log track count.
        ptw=True (momentum flow): each track weighted by its pT, and the total is log summed pT (fixed rough scaling 5.0, 0.8)."""
        B = z.shape[0]
        bins = torch.stack([torch.bucketize(tgt[..., f].contiguous(), self.edges[f]) for f in range(6)], -1)
        if ptw:
            wt = torch.exp((tgt[..., 2] * self.t_sd[2] + self.t_mu[2]).clamp(max=9.0)) * m.float()
            tot = wt.sum(1).clamp(min=1e-3); ref = (torch.log(tot) - 5.0) / 0.8
        else:
            wt = m.float(); tot = wt.sum(1).clamp(min=1.0); ref = (torch.log(tot) - self.logn_mu) / self.logn_sd
        p = (F.one_hot(bins, self.K).float() * wt[..., None, None]).sum(1) / tot[:, None, None]
        out = self.hhead(z)
        ce = -(p * F.log_softmax(out[:, :-1].view(B, 6, self.K), -1)).sum(-1).mean()
        return ce + F.mse_loss(out[:, -1], ref)

    def loss(self, xs, tgt, m, gen=None):
        n = self.name; dev = xs.device; B, T, _ = xs.shape
        if n in ("mtp", "mtp_nll", "mtp_mdn", "nllhist", "nlleflow"):
            vis, hid = subset(m, 0.6, 0.7, gen)
            z = self.encode(xs, vis)
            fm = (rnd((B, T, 6), dev, gen) < 0.5).float()
            out = self.head(torch.cat([z[:, None].expand(B, T, -1), tgt * fm, fm], -1))
            w = hid[..., None].float() * (1 - fm)
            if n == "mtp":
                l = F.smooth_l1_loss(out, tgt, reduction="none")
            elif n == "mtp_mdn":
                o = out.view(B, T, 6, 3, 3); lw = F.log_softmax(o[..., 0], -1); mu = o[..., 1]; lv = o[..., 2].clamp(-7.0, 5.0)
                l = -torch.logsumexp(lw - 0.5 * (lv + (tgt[..., None] - mu) ** 2 / lv.exp()), -1)
            else:
                mu, lv = out.chunk(2, -1); lv = lv.clamp(-7.0, 5.0)
                l = 0.5 * (lv + (tgt - mu) ** 2 / lv.exp())
            loss = (l * w).sum() / w.sum().clamp(min=1.0)
            if n in ("nllhist", "nlleflow"):
                loss = loss + 0.5 * self.hist_loss(z, tgt, m, ptw=(n == "nlleflow"))
            return loss, z
        if n in ("hist", "eflow"):
            vis, _ = subset(m, 0.4, 0.6, gen)
            z = self.encode(xs, vis)
            return self.hist_loss(z, tgt, m, ptw=(n == "eflow")), z
        if n in ("fact", "fact2", "fact2m", "facths", "fact3m", "fact3w", "fact3z"):
            W = self.W
            # Output k (k<6) alone must predict the event's distribution of track feature k, by track count and by pT;
            # output 6 alone must predict log track count and log summed pT. Encoder sees about half of the tracks.
            vis, _ = subset(m, 0.4, 0.6, gen)
            z = self.encode(xs, vis)
            mf = m.float(); cnt = mf.sum(1).clamp(min=1.0)
            wt = torch.exp((tgt[..., 2] * self.t_sd[2] + self.t_mu[2]).clamp(max=9.0)) * mf; tot = wt.sum(1).clamp(min=1e-3)
            loss = 0.0
            for f in range(6):
                oh = F.one_hot(torch.bucketize(tgt[..., f].contiguous(), self.edges[f]), self.K).float()
                pc = (oh * mf[..., None]).sum(1) / cnt[:, None]; pw = (oh * wt[..., None]).sum(1) / tot[:, None]
                of = self.fheads[f](z[:, W * f:W * f + (1 if self.split else W)]); o = of[:, :2 * self.K].view(B, 2, self.K)
                if self.M:  # event mean, spread, min and max of feature f, each standardised over the batch
                    x = tgt[..., f]; mu = (x * mf).sum(1) / cnt; sd = (((x - mu[:, None]) ** 2 * mf).sum(1) / cnt).sqrt()
                    if self.ptw:  # fact3w: mean, spread, and the pT-weighted mean and spread of |feature|
                        ax = x.abs()
                        if self.zmed and f < 2:  # fact3z: d0 -> log(1+|d0|) (unstandardised); z0 -> log(1+|z0 - event median z0|), as in the three-number baseline
                            sr = x * self.t_sd[f] + self.t_mu[f]; ax = sr.abs()
                            if f == 1:
                                z0 = torch.sign(sr) * torch.expm1(sr.abs().clamp(max=20.0)); med = torch.nanmedian(z0.masked_fill(~m, float("nan")), 1, keepdim=True).values
                                ax = torch.log1p((z0 - torch.nan_to_num(med)).abs())
                        wm = (ax * wt).sum(1) / tot; wsd = (((ax - wm[:, None]) ** 2 * wt).sum(1) / tot).sqrt()
                        mom = torch.stack([mu, sd, wm, wsd], 1)
                    else:
                        mom = torch.stack([mu, sd, x.masked_fill(~m, float("inf")).amin(1), x.masked_fill(~m, float("-inf")).amax(1)], 1)
                    mom = ((mom - mom.mean(0)) / mom.std(0).clamp(min=1e-3)).detach()
                    loss = loss + 3.0 * F.smooth_l1_loss(self.mheads[f](z[:, W * f + 1:W * f + W]) if self.split else of[:, 2 * self.K:], mom)
                loss = loss - (pc * F.log_softmax(o[:, 0], -1)).sum(-1).mean() - (pw * F.log_softmax(o[:, 1], -1)).sum(-1).mean()
            o = self.thead(z[:, 6 * W:6 * W + 1])
            loss = loss / 12 + 0.5 * (F.mse_loss(o[:, 0], (torch.log(cnt) - self.logn_mu) / self.logn_sd) + F.mse_loss(o[:, 1], (torch.log(tot) - 5.0) / 0.8))
            return loss, z
        if n == "compat":
            vis, hid = subset(m, 0.5, 0.7, gen)
            z = self.encode(xs, vis)
            sc = rnd((B, T), dev, gen).masked_fill(~hid, -1.0)
            top = sc.topk(min(8, T), dim=1)
            q = torch.gather(tgt, 1, top.indices[..., None].expand(-1, -1, 6)); qm = (top.values >= 0).float()
            Q = q.shape[1]
            pos = self.head(torch.cat([z[:, None].expand(B, Q, -1), q], -1)).squeeze(-1)
            neg = self.head(torch.cat([z.roll(1, 0)[:, None].expand(B, Q, -1), q], -1)).squeeze(-1)
            l = F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos), reduction="none") + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg), reduction="none")
            return (l * qm).sum() / (2 * qm.sum().clamp(min=1.0)), z
        if n in ("msd", "msdw", "msdwn", "msda"):
            vis, hid = subset(m, self.vis[0], self.vis[1], gen)
            if n == "msda":  # diffusion autoencoder: the encoder sees every track and the decoder regenerates tracks of the whole event
                vis, hid = m, m
            z = self.encode(xs, vis)
            bi = torch.arange(B, device=dev)[:, None].expand(B, T)[hid]; x1 = tgt[hid]; Nh = x1.shape[0]
            if Nh == 0:
                return z.sum() * 0.0, z
            x0 = torch.randn(x1.shape, device=dev, generator=gen); tt = rnd((Nh, 1), dev, gen)
            xt = (1 - tt) * x0 + tt * x1
            fr = torch.exp(torch.arange(8, device=dev).float() * 0.7)[None] * tt
            temb = torch.cat([torch.sin(fr), torch.cos(fr), torch.sin(2 * fr), torch.cos(2 * fr)], -1)
            zz = z[bi]; inp = torch.cat([xt, temb, zz], -1); inp = inp + self.zin(zz)
            se = ((self.head(inp) - (x1 - x0)) ** 2 * self.chw).mean(-1)  # chw: per-channel loss weights, mean 1 (default all 1)
            if self.name in ("msdw", "msdwn"):  # each hidden track's loss weighted by pT**wpow relative to the batch mean
                w = torch.exp(self.wpow * (x1[:, 2] * self.t_sd[2] + self.t_mu[2]).clamp(max=9.0)); w = w / w.mean()
                if self.name == "msdwn":  # set size: standardised log(1 + N) of the full event, squared error, weight 1
                    nt = (torch.log1p(m.sum(1).float()) - 4.0) / 0.6
                    return (se * w).mean() + ((self.nhead(z).squeeze(-1) - nt) ** 2).mean(), z
                return (se * w).mean(), z
            if n == "msda":  # no pT weighting, so the decoder learns the track distribution itself; plus the set size
                nt = (torch.log1p(m.sum(1).float()) - 4.0) / 0.6
                return se.mean() + ((self.nhead(z).squeeze(-1) - nt) ** 2).mean(), z
            return se.mean(), z
        if n in ("msaj", "msajh", "msajd", "msajhd", "msajm"):
            z = self.encode(xs, m)
            def jl(mm, lead, zz=None):  # joint flow-matching loss over the tracks in mask mm (one flow time per event)
                zz = z if zz is None else zz
                x0 = torch.randn(tgt.shape, device=dev, generator=gen); tt = rnd((B, 1), dev, gen)
                if FTIME == "beta12": tt = 1 - torch.sqrt(tt)  # --flow-time beta12: Beta(1,2), more noise-dominated flow times
                xt = (1 - tt[..., None]) * x0 + tt[..., None] * tgt
                r2 = (self.jvel(xt, tt, zz, mm, lead) - (tgt - x0)) ** 2
                if BALANCE:  # --balance: channel weights inversely proportional to a running mean of each channel's loss, mean 1, within [0.5, 2]
                    with torch.no_grad():
                        pc = (r2.float() * mm[..., None].float()).sum((0, 1)) / mm.float().sum().clamp(min=1.0)
                        if self.training: self.bal.mul_(0.99).add_(0.01 * pc) if self.bal.sum() > 0 else self.bal.copy_(pc)
                        w = 1.0 / self.bal.clamp(min=1e-6); w = (w / w.mean()).clamp(0.5, 2.0); w = w / w.mean()
                    r2 = r2 * w
                se = (r2 * self.chw).mean(-1)
                return (se * mm.float()).sum() / mm.float().sum().clamp(min=1.0)
            se = jl(m, False)
            if FMASK > 0:  # --field-mask p: hide one property group (d0, dz, pT, eta, phi) on a fraction p of the tracks; the decoder
                # sees every other value clean and regenerates the hidden values from them and z (encoder sees the full event)
                g = torch.randint(0, 5, (B,), device=dev, generator=gen)
                cols = torch.tensor([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1]], device=dev, dtype=torch.bool)[g]
                th = (rnd((B, T), dev, gen) < FMASK) & m; H = th[..., None] & cols[:, None, :]
                x0 = torch.randn(tgt.shape, device=dev, generator=gen); tt = rnd((B, 1), dev, gen)
                xin = torch.where(H, (1 - tt[..., None]) * x0 + tt[..., None] * tgt, tgt)
                v = self.jvel(xin, tt, z, m, self.fgrp[g][:, None, :] + th[..., None].float() * self.fhid)
                se = se + FLOSS * ((v - (tgt - x0)) ** 2 * H.float()).sum() / H.float().sum().clamp(min=1.0)
            if n == "msajm":  # masked pass: encode a random 30-70% of the tracks, regenerate the hidden rest jointly through the same bottleneck
                vis, hid = subset(m, 0.3, 0.7, gen)
                se = se + jl(hid, self.hidf, self.encode(xs, vis))
            if n in ("msajh", "msajhd", "msajm"):  # tracks are stored in descending pT: the 8 leading tracks form a second, smaller set to regenerate
                se = se + jl(m & (torch.arange(T, device=dev)[None] < 8), True)
            if n in ("msajd", "msajhd"):  # the 8 tracks with the largest |d0| (symlog d0 in physical units) form the second set
                ad = torch.where(m, (tgt[..., 0] * self.t_sd[0] + self.t_mu[0]).abs(), torch.full_like(tgt[..., 0], -1.0))
                kk = min(8, T); top = ad.topk(kk, dim=1).indices; md = torch.zeros_like(m); md.scatter_(1, top, True)
                se = se + jl(m & md, self.disp if n == "msajhd" else True)
            nt = (torch.log1p(m.sum(1).float()) - 4.0) / 0.6
            gz = SIGLAM * sigreg(z, gen) if SIGLAM > 0 else 0.0  # --sigreg: push the embedding towards an isotropic Gaussian
            return se + gz + (0.0 if NOCOUNT else ((self.nhead(z).squeeze(-1) - nt) ** 2).mean()), z
        if n == "mstok":
            z = self.encode(xs, m); tok = self.cur["tok"]; L = tok.shape[1]  # (B, L) int64, -1 = padding
            n_t = m.sum(1); tgt_t = torch.where(tok >= 0, tok, torch.full_like(tok, -100))
            tgt_t = torch.cat([tgt_t, torch.full((B, 1), -100, device=dev, dtype=tok.dtype)], 1)
            tgt_t[torch.arange(B, device=dev), n_t] = 8192  # end token after the last track
            inp = self.temb(tok.clamp(min=0))  # inputs: tokens 0..L-1; position k predicts token k (prefix predicts token 0)
            h = torch.cat([self.pre(z).view(B, 4, 256), inp], 1) + self.pemb[: 4 + L]
            S = h.shape[1]; causal = torch.triu(torch.ones(S, S, device=dev, dtype=torch.bool), 1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = self.tdec(h, mask=causal, is_causal=True)
            logits = self.tout(o[:, 3:].float())  # positions 3..3+L predict tokens 0..L-1 and the end token
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_t.reshape(-1).long(), ignore_index=-100, reduction="sum")
            return ce / (n_t.float() + 1).sum(), z  # nats per token; per-event NLL = this x mean(n+1)
        if n == "lejepa":
            # views: the original event + 3 augmented copies (drop 10% of tracks, Gaussian smear of 0.05 standardised units,
            # z-flip of dz0 and eta with probability 1/2). Loss (1-lam) * mean squared distance of each view to the mean view + lam * SIGReg
            zs = [self.encode(xs, m)]
            for _ in range(3):
                keep = m & (rnd((B, T), dev, gen) > LJ_DROP); keep = torch.where(keep.any(1, keepdim=True), keep, m)
                xa = xs + LJ_SMEAR * torch.randn(xs.shape, device=dev, generator=gen)
                fl = (rnd((B, 1), dev, gen) < 0.5).float() * -2 + 1; sgn = torch.ones(6, device=dev); xa = xa.clone()
                xa[..., 1] = xa[..., 1] * fl; xa[..., 3] = xa[..., 3] * fl
                zs.append(self.encode(xa * keep[..., None], keep))
            Z = torch.stack(zs); mu = Z.mean(0)
            inv = ((Z - mu) ** 2).sum(-1).mean()
            sr = sum(sigreg(v, gen) for v in zs) / len(zs)
            return (1 - self.lam) * inv + self.lam * sr, zs[0]
        if n == "lejepa2":
            # views as in arXiv 2611.31011 adapted to events: the full event plus 3 views; each view keeps a fraction LJ_KEEP of the
            # tracks, shifts every eta by y ~ N(0, LJ_BOOST) (longitudinal boost), flips z with probability 1/2 (eta and dz0 change
            # sign) and smears eta and phi of each track by N(0, 0.1 / max(pT, 1 GeV)). d0, dz0 and pT are not smeared.
            # Loss (1 - LJ_LAM) * mean squared distance of each projected view to the mean view + LJ_LAM * Epps-Pulley toward LJ_TARGET.
            sd, mu = self.t_sd[:6], self.t_mu[:6]; raw = xs[..., :6].float() * sd + mu
            zs = [self.encode(xs, m)]
            for _ in range(3):
                keep = m & (rnd((B, T), dev, gen) < LJ_KEEP); keep = torch.where(keep.any(1, keepdim=True), keep, m)
                r = raw.clone(); s = 0.1 / torch.exp(r[..., 2].clamp(max=9.0)).clamp(min=1.0)
                y = LJ_BOOST * torch.randn((B, 1), device=dev, generator=gen); fl = (rnd((B, 1), dev, gen) < 0.5).float() * -2 + 1
                r[..., 3] = (r[..., 3] + y + s * torch.randn((B, T), device=dev, generator=gen)) * fl; r[..., 1] = r[..., 1] * fl
                dp = s * torch.randn((B, T), device=dev, generator=gen); c, si = raw[..., 4], raw[..., 5]
                r[..., 4] = c * torch.cos(dp) - si * torch.sin(dp); r[..., 5] = si * torch.cos(dp) + c * torch.sin(dp)
                xa = xs.clone(); xa[..., :6] = ((r - mu) / sd).to(xa.dtype)
                zs.append(self.encode(xa * keep[..., None], keep))
            Z = torch.stack(zs); V = Z.shape[0]
            P = self.proj(Z.float().reshape(V * B, -1)).float().reshape(V, B, -1)
            inv = ((P - P.mean(0, keepdim=True)) ** 2).mean()
            sr = sum(epps(P[v], LJ_TARGET) for v in range(V)) / V
            return (1 - LJ_LAM) * inv + LJ_LAM * sr, zs[0]
        if n == "cst2":
            a, _ = subset(m, 0.5, 0.5, gen); b = m & ~a
            b = torch.where(b.any(1, keepdim=True), b, a)  # one-track events: both views are that track
            z1 = self.encode(xs * a[..., None], a); z2 = self.encode(xs * b[..., None], b)
            return nt_xent(self.head(z1), self.head(z2), 0.1), z1
        if n in ("jepa", "jepa2"):
            if n == "jepa2":
                vis, tv = subset(m, 0.5, 0.5, gen); tv = torch.where(tv.any(1, keepdim=True), tv, vis)
            else:
                vis, _ = subset(m, 0.3, 0.5, gen); tv = m
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zt = self.teacher(xs * tv[..., None], tv).float()
            zt = (zt - zt.mean(0)) / zt.std(0).clamp(min=1e-3)
            z = self.encode(xs, vis)
            zc = z - z.mean(0); std = zc.std(0)
            cov = (zc.T @ zc) / (B - 1); off = cov - torch.diag(torch.diag(cov))
            return F.smooth_l1_loss(self.head(z), zt) + F.relu(1.0 - std).mean() + 0.04 * off.pow(2).sum() / self.D, z
        if n == "simclr":
            def view():
                vis, _ = subset(m, 0.6, 0.8, gen)
                noise = 0.05 * torch.randn(xs.shape, device=dev, generator=gen)
                return self.encode((xs + noise) * vis[..., None], vis)
            z1, z2 = view(), view()
            return nt_xent(self.head(z1), self.head(z2), 0.2), z1

    @torch.no_grad()
    def ema(self, mom=0.996):  # mom is scheduled 0.996 -> 0.9999 by the training loop
        if self.name in ("jepa", "jepa2"):
            for pt, ps in zip(self.teacher.parameters(), self.enc.parameters()):
                pt.mul_(mom).add_(ps.detach(), alpha=1 - mom)


FMASK, FLOSS, FTIME = 0.0, 1.0, "uniform"  # --field-mask, --field-loss, --flow-time
BALANCE = False  # --balance: running inverse-loss channel weights in the joint flow-matching loss
SIGLAM = 0.0  # --sigreg L: add L * SIGReg(z) to the joint autoencoder losses
NOCOUNT = False  # --nocount: joint autoencoders without the track-count regression
LJ_DROP, LJ_SMEAR = 0.10, 0.05  # lejepa view strength (--ljdrop, --ljsmear)
LJ_KEEP, LJ_BOOST, LJ_LAM, LJ_TARGET = 0.7, 0.3, 0.02, "laplace"  # lejepa2 (--ljkeep, --ljboost, --ljlam, --ljtarget)
IPS2 = 0.0  # --ips2 S: append d0 and dz at a second scale S as track features 7 and 8 (encoder input and reconstruction target)
QG_COLS = []  # --qg "0,1": these target columns pass through a rank-Gauss (quantile) transform fitted on training tracks
QG_TAB = None  # (knots (C, Q), Gaussian values (Q,)) once fitted
PLE = 0  # --ple K: piecewise-linear encoding of the encoder inputs over K quantile bins
NF = 6  # number of track features: 6, or 8 with --ips2
IPS = 0.0  # --ips S: impact parameters as sign * log(1 + |x| / S mm) instead of sign * log(1 + |x| / 1 mm); resolves prompt tracks
ETAC = False  # --etac: eta relative to the event's mean track eta (removes the longitudinal boost of the event)


def make_targets(xb, m):
    """[symlog d0, symlog dz, ln pT, eta, cos dphi, sin dphi] with dz = z0 - median z0 over the event's tracks."""
    s = xb[..., 1]; z0 = torch.sign(s) * torch.expm1(s.abs().clamp(max=20.0))
    med = z0.masked_fill(~m, float("nan")).nanmedian(1, keepdim=True).values
    dz = z0 - med
    t = xb.clone(); t[..., 1] = torch.sign(dz) * torch.log1p(dz.abs() / (IPS if IPS > 0 else 1.0))
    if IPS > 0:
        d0 = torch.sign(xb[..., 0]) * torch.expm1(xb[..., 0].abs().clamp(max=20.0)); t[..., 0] = torch.sign(d0) * torch.log1p(d0.abs() / IPS)
    if IPS2 > 0:
        d0 = torch.sign(xb[..., 0]) * torch.expm1(xb[..., 0].abs().clamp(max=20.0))
        t = torch.cat([t, (torch.sign(d0) * torch.log1p(d0.abs() / IPS2))[..., None], (torch.sign(dz) * torch.log1p(dz.abs() / IPS2))[..., None]], -1)
    if QG_TAB is not None:
        kn, gv = QG_TAB
        for j, c in enumerate(QG_COLS):
            v = t[..., c].contiguous(); k = kn[j]; i = torch.searchsorted(k, v).clamp(1, k.numel() - 1)
            lo, hi = k[i - 1], k[i]; f = ((v - lo) / (hi - lo).clamp(min=1e-9)).clamp(0.0, 1.0)
            t[..., c] = gv[i - 1] + f * (gv[i] - gv[i - 1])
    if ETAC:
        mf = m.float(); t[..., 3] = (t[..., 3] - (t[..., 3] * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True).clamp(min=1.0)) * mf
    return t


def effective_rank(z):
    s = torch.linalg.svdvals((z - z.mean(0)).double()); p = s ** 2 / (s ** 2).sum()
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


@torch.no_grad()
def extract(enc, x_np, len_np, mean, std, dev, bs=4096, prep=None):
    enc.eval(); out = []
    for s in range(0, len(x_np), bs):
        ln = torch.from_numpy(len_np[s:s + bs]).to(dev); mt = max(int(ln.max()), 1)
        xb = torch.from_numpy(x_np[s:s + bs, :mt]).to(dev); m = torch.arange(mt, device=dev)[None] < ln[:, None]
        xs = ((xb - mean) / std) * m[..., None] if prep is None else prep(xb, m)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out.append(enc(xs, m).float().cpu().numpy())
    return np.concatenate(out)


def plot_history(hist, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in hist]; fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    tr = np.array([h["train"] for h in hist]); va = np.array([h["val"] for h in hist])
    off = min(tr.min(), va.min()); off = off - 0.05 * abs(off) - 1e-6 if off <= 0 else 0.0
    ax[0].plot(ep, tr - off, "o-", label="train"); ax[0].plot(ep, va - off, "s-", label="validation")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss" + (f" - ({off:.3g})" if off else "")); ax[0].legend(); ax[0].set_title(title, fontsize=8)
    ax[1].plot(ep, [h["embed_std"] for h in hist], "o-", label="embedding std"); ax[1].plot(ep, [h["erank"] for h in hist], "s-", label="effective rank")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--readout", default="mmc"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--suffix", default=""); ap.add_argument("--no-extract", action="store_true"); ap.add_argument("--dzin", action="store_true")
    ap.add_argument("--chw", default=""); ap.add_argument("--wpow", type=float, default=1.0); ap.add_argument("--vis", default=""); ap.add_argument("--etac", action="store_true"); ap.add_argument("--ljdrop", type=float, default=0.10); ap.add_argument("--ljsmear", type=float, default=0.05); ap.add_argument("--ljkeep", type=float, default=0.7); ap.add_argument("--ljboost", type=float, default=0.3); ap.add_argument("--ljlam", type=float, default=0.02); ap.add_argument("--ljtarget", default="laplace"); ap.add_argument("--nocount", action="store_true"); ap.add_argument("--ips", type=float, default=0.0); ap.add_argument("--ips2", type=float, default=0.0); ap.add_argument("--sigreg", type=float, default=0.0); ap.add_argument("--field-mask", type=float, default=0.0); ap.add_argument("--field-loss", type=float, default=1.0); ap.add_argument("--flow-time", default="uniform"); ap.add_argument("--sched", default="cos"); ap.add_argument("--decay-frac", type=float, default=0.2); ap.add_argument("--branch-from", default=""); ap.add_argument("--qg", default=""); ap.add_argument("--ple", type=int, default=0); ap.add_argument("--balance", action="store_true")  # msd/msdw options; --etac: event-centred eta
    a = ap.parse_args()
    global ETAC, LJ_DROP, LJ_SMEAR, NOCOUNT, IPS, IPS2, NF, QG_COLS, PLE, SIGLAM, FMASK, FLOSS, FTIME; SIGLAM = a.sigreg; FMASK, FLOSS, FTIME = a.field_mask, a.field_loss, a.flow_time; assert not (FMASK > 0 and a.ips2 > 0), "--field-mask assumes six target columns"; QG_COLS = [int(c) for c in a.qg.split(",")] if a.qg else []; PLE = a.ple; assert 2 not in QG_COLS, "column 2 (ln pT) gives the ptw readout its weights"; assert not ((QG_COLS or PLE) and not a.dzin), "--qg/--ple need --dzin"; ETAC = a.etac; IPS = a.ips; IPS2 = a.ips2; NF = 8 if a.ips2 > 0 else 6; assert not (a.ips2 > 0 and not a.dzin), "--ips2 needs --dzin"; NOCOUNT = a.nocount; LJ_DROP, LJ_SMEAR = a.ljdrop, a.ljsmear; global BALANCE; BALANCE = a.balance; global LJ_KEEP, LJ_BOOST, LJ_LAM, LJ_TARGET; LJ_KEEP, LJ_BOOST, LJ_LAM, LJ_TARGET = a.ljkeep, a.ljboost, a.ljlam, a.ljtarget
    tag = f"{a.task}_{a.readout}_d{a.dim}_s{a.seed}{a.suffix}"
    if (EMB / f"{tag}.npz").exists():
        print(f"[{tag}] embedding exists, skipping", flush=True); return
    dev = torch.device("cuda"); sd = CKPT / tag; sd.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if not ((k in ("chw", "wpow", "vis") and v in ("", 1.0)) or (k == "etac" and v is False) or (k == "ljdrop" and v == 0.10) or (k == "ljsmear" and v == 0.05) or (k == "ljkeep" and v == 0.7) or (k == "ljboost" and v == 0.3) or (k == "ljlam" and v == 0.02) or (k == "ljtarget" and v == "laplace") or (k == "nocount" and v is False) or (k in ("ips", "ips2") and v == 0.0) or (k == "qg" and v == "") or (k == "ple" and v == 0) or (k == "sigreg" and v == 0.0) or (k == "field_mask" and v == 0.0) or (k == "field_loss" and v == 1.0) or (k == "flow_time" and v == "uniform") or (k == "sched" and v == "cos") or (k == "decay_frac" and v == 0.2) or (k == "branch_from" and v == "") or (k == "balance" and v is False))} | {"tag": tag}  # new options enter the config only when set, so older runs still resume
    if (sd / "config.json").exists() and json.loads((sd / "config.json").read_text()) != cfg:
        raise RuntimeError(f"[{tag}] config differs from the one on disk; use --suffix")
    (sd / "config.json").write_text(json.dumps(cfg, indent=1))

    x = np.load(CACHE / "train_x.npy"); ln = np.load(CACHE / "train_len.npy")
    if a.max_events:
        x, ln = x[: a.max_events], ln[: a.max_events]
    sc = np.load(CACHE / "scaler.npz"); mean = torch.from_numpy(sc["mean"]).to(dev); std = torch.from_numpy(sc["std"]).to(dev)
    N = len(ln); perm = np.random.default_rng(12345).permutation(N); n_val = N // 20
    val_idx = torch.from_numpy(np.sort(perm[:n_val])).to(dev); tr_idx = torch.from_numpy(perm[n_val:]).to(dev)
    xg = torch.from_numpy(x).to(dev); lg = torch.from_numpy(ln.astype(np.int64)).to(dev); del x
    cur = {}; tokg = None
    if a.task == "mstok":
        tk = np.load(CACHE / "train_tok.npy", mmap_mode="r"); tokg = torch.from_numpy(np.asarray(tk[: len(ln)]).astype(np.int16)).to(dev)

    def batch(idx):
        l = lg[idx]; mt = max(int(l.max()), 1); xb = xg[idx, :mt]; m = torch.arange(mt, device=dev)[None] < l[:, None]
        t = make_targets(xb, m)
        if tokg is not None:
            cur["tok"] = tokg[idx, :mt].long()
        return ((xb - mean) / std) * m[..., None], t, m

    # target statistics from the first 100k training events (fixed, stored with the model)
    xs0, t0, m0 = batch(tr_idx[:100_000].sort().values)
    if QG_COLS:  # fit the quantile tables on these tracks, then rebuild the targets with them
        global QG_TAB
        pq = torch.linspace(0.0005, 0.9995, 1001, device=dev); tv0 = t0[m0][:: 5]
        QG_TAB = (torch.stack([torch.quantile(tv0[:, c].float(), pq) for c in QG_COLS]).contiguous(), torch.special.ndtri(pq))
        xs0, t0, m0 = batch(tr_idx[:100_000].sort().values)
    tv = t0[m0]; t_mu, t_sd = tv.mean(0), tv.std(0).clamp(min=1e-3); tn = (tv - t_mu) / t_sd
    edges = torch.stack([torch.quantile(tn[:: 20, f], torch.tensor(HIST_Q, device=dev)) for f in range(6)])
    logn = torch.log(m0.sum(1).float())
    stats = {"t_mu": t_mu, "t_sd": t_sd, "edges": edges.contiguous(), "logn_mu": logn.mean(), "logn_sd": logn.std()}
    if PLE:  # bin edges of the encoder inputs: quantiles of the standardised targets
        pe = torch.linspace(0.0, 1.0, PLE + 1, device=dev); pe[0], pe[-1] = 0.002, 0.998
        ple_edges = torch.stack([torch.quantile(tn[:: 5, f], pe) for f in range(tn.shape[1])]).contiguous()
    del xs0, t0, m0, tv, tn

    torch.manual_seed(1000 * a.seed + a.dim); np.random.seed(1000 * a.seed + a.dim)
    model = Task(a.task, a.dim, a.readout, stats, chw=[float(v) for v in a.chw.split(",")] if a.chw else None, wpow=a.wpow,
                 vis=tuple(float(v) for v in a.vis.split(",")) if a.vis else (0.3, 0.7)).to(dev)
    if PLE:
        model.enc.ple_edges.copy_(ple_edges)
    if a.dzin:
        model.enc.pt_mu.fill_(float(t_mu[2])); model.enc.pt_sd.fill_(float(t_sd[2]))
        if a.readout == "ptwv":
            model.enc.cs_mu.copy_(t_mu[4:6]); model.enc.cs_sd.copy_(t_sd[4:6])
    else:
        model.enc.pt_mu.fill_(float(mean.flatten()[2])); model.enc.pt_sd.fill_(float(std.flatten()[2]))
    if a.task in ("jepa", "jepa2"):
        model.teacher.load_state_dict(model.enc.state_dict())
    if a.task == "mstok":
        model.cur = cur
    init_state = copy.deepcopy(model.enc.state_dict())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    spe = len(tr_idx) // a.bs; total = a.epochs * spe; warm = 500
    if a.sched == "wsd":  # warmup, stable at the peak rate, then linear decay to 0 over the last decay_frac of the epochs
        dse = a.epochs - max(1, round(a.decay_frac * a.epochs)); s0 = dse * spe
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (1.0 if s < s0 else max(0.0, (total - s) / max(1, total - s0))))
    else:
        dse = None
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * max(0.0, s - warm) / max(1, total - warm))))

    def norm_t(t):
        return (t - model.t_mu) / model.t_sd

    def enc_in(xs, t, m):  # --dzin: encoder sees the standardised targets (z0 relative to the event median)
        return torch.nan_to_num(norm_t(t)) * m[..., None] if a.dzin else xs

    def prep(xb, m):
        return enc_in(None, make_targets(xb, m), m)

    @torch.no_grad()
    def validate():
        model.eval(); g = torch.Generator(device=dev); g.manual_seed(999); tot, n, zs = 0.0, 0, []
        for s in range(0, len(val_idx), 2048):
            xs, t, m = batch(val_idx[s:s + 2048]); l, z = model.loss(enc_in(xs, t, m), norm_t(t), m, g)
            tot += float(l) * len(m); n += len(m)
            if s < 20480: zs.append(z.float())
        z = torch.cat(zs)
        return tot / n, float(z.std(0).mean()), effective_rank(z)

    hist, start, best = [], 1, float("inf"); rp = sd / "resume.pt"
    if rp.exists():
        rc = torch.load(rp, map_location=dev)
        model.load_state_dict(rc["model"]); opt.load_state_dict(rc["opt"]); sched.load_state_dict(rc["sched"])
        hist, start, best, init_state = rc["hist"], rc["epoch"] + 1, rc["best"], rc["init_state"]
        print(f"[{tag}] resumed at epoch {start}", flush=True)
    elif a.branch_from:  # wsd: start from another run's checkpoint taken at the end of a stable (undecayed) epoch, then follow this run's schedule
        rc = torch.load(a.branch_from, map_location=dev)
        model.load_state_dict(rc["model"]); opt.load_state_dict(rc["opt"])
        hist, start, best, init_state = rc["hist"], rc["epoch"] + 1, rc["best"], rc["init_state"]
        sched.last_epoch = rc["epoch"] * spe - 1; sched.step()
        print(f"[{tag}] branched from {a.branch_from} at epoch {start}", flush=True)
    elif a.epochs > 0:
        v, es, er = validate(); hist.append({"epoch": 0.5, "train": v, "val": v, "embed_std": es, "erank": er, "sec": 0.0})  # untrained reference point
    for ep in range(start, a.epochs + 1):
        model.train(); t0 = time.time(); steps = []; p = tr_idx[torch.randperm(len(tr_idx), device=dev)]; tot = 0.0
        for s in range(spe):
            xs, t, m = batch(p[s * a.bs:(s + 1) * a.bs]); l, _ = model.loss(enc_in(xs, t, m), norm_t(t), m)
            opt.zero_grad(set_to_none=True); l.backward(); gn = nn.utils.clip_grad_norm_(params, 1.0)
            if s % 100 == 0:  # per-step diagnostics: loss, learning rate, gradient norm before clipping
                steps.append({"epoch": ep, "step": (ep - 1) * spe + s, "loss": float(l.detach()), "lr": opt.param_groups[0]["lr"], "gnorm": float(gn)})
            opt.step(); sched.step(); model.ema(0.9999 - (0.9999 - 0.996) * 0.5 * (1 + math.cos(math.pi * ((ep - 1) * spe + s) / max(1, total))))
            tot += float(l.detach())
            if not math.isfinite(tot): raise RuntimeError(f"[{tag}] non-finite loss at epoch {ep} step {s}")
        v, es, er = validate()
        hist.append({"epoch": ep, "train": tot / spe, "val": v, "embed_std": es, "erank": er, "sec": time.time() - t0})
        if v < best:
            best = v; torch.save(model.enc.state_dict(), sd / "encoder_best.pt")
        tmp = sd / f".resume.{os.getpid()}.pt"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist, "epoch": ep, "best": best, "init_state": init_state}, tmp); os.replace(tmp, rp)
        if dse is not None and ep <= dse:  # wsd: keep every stable-phase state, so a decay can later be branched from any of them
            shutil.copyfile(rp, sd / f"stable_ep{ep:03d}.pt")
        json.dump(hist, open(sd / "history.json", "w"))
        with open(sd / "steps.jsonl", "a") as fs:
            fs.writelines(json.dumps(r) + "\n" for r in steps)
        plot_history(hist, sd / "loss_curve.png", tag)
        print(f"[{tag}] epoch {ep}/{a.epochs} train={tot / spe:.5f} val={v:.5f} std={es:.3f} erank={er:.2f} ({time.time() - t0:.0f}s)", flush=True)

    use_best = a.task in SELECT_ON_VAL and (sd / "encoder_best.pt").exists()
    if use_best:
        model.enc.load_state_dict(torch.load(sd / "encoder_best.pt", map_location=dev))
    torch.save(model.enc.state_dict(), sd / "encoder.pt")
    if a.no_extract:
        return
    del xg; torch.cuda.empty_cache()
    x_all, len_all, lab_all = load_all_eval()
    prov = cfg | {"family": a.task, "selected": "best_val" if use_best else "last", "best_val": best, "final": hist[-1] if hist else None}
    twin = f"untrained_{a.readout}_d{a.dim}_s{a.seed}" + ("_dz" if a.dzin else "")
    if not (EMB / f"{twin}.npz").exists():
        e0 = Enc(a.dim, a.readout, in_dim=NF, ple=PLE).to(dev); e0.load_state_dict(init_state)
        save_embedding(twin, extract(e0, x_all, len_all, mean, std, dev, prep=prep if a.dzin else None), lab_all, len_all, {"family": "untrained", "dim": a.dim, "readout": a.readout, "seed": a.seed})
    if a.epochs > 0:
        save_embedding(tag, extract(model.enc, x_all, len_all, mean, std, dev, prep=prep if a.dzin else None), lab_all, len_all, prov)
    print(f"[{tag}] done", flush=True)


if __name__ == "__main__":
    main()
