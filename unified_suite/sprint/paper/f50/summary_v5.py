"""Summary numbers for the paper rows: per embedding, joint-test f50 (%) on HP and HV averaged over the available data
draws (0-4), quirk mean over the nine quirk points, per-coordinate and whitened means. Family = mean over seeds that
have the largest number of draws (seeds with fewer draws are listed in the 'extra' column but not averaged).
Writes per_emb_v5.csv, per_family_v5.csv. Run from this directory."""
import csv, math
from load_v5 import joint, quirk, percoord, family, mean, comb_joint, comb_quirk

FAMS = ["base_handbuilt_mt128_d6", "base_hbonly1_d1", "base_htd_d2", "base_htz_d2", "base_htdz_d3", "base_hb6dz_d8",
        "supervised_e2e_d64", "supervised_tokens_e2e_d64", "supcon_d64", "ssl_kinematic_d64", "ssl_tokens_d8", "ssl_tokens_d64",
        "ae_transformer_d32", "ae_mlp_d32", "vqvae_code_d8", "vqvae_quant_d8", "random_init_d64",
        "msdw_ptw_d8_s*_dzc4", "msdw_ptw_d8_s*_dz", "jepa2_ptw_d8_s*_dz", "cst2_ptw_d8_s*_dz", "untrained_ptw_d8_s*_dz",
        "msajm_ptw_d8_s*_dzip2", "msajh_ptw_d8_s*_dzip2", "msajh_ptw_d8_s*_dznc", "msajh_ptw_d8_s*_dzip",
        "msd_ptw_d8_s*_dz", "msd_ptw_d8_s*_dzc4", "msdw_ptw_d8_s*_dzc8", "mtp_mmc_d8_s*", "mtp_nll_mmc_d6_s*_e40",
        "mtp_mdn_mmc_d8_s*", "compat_mmc_d8_s*", "simclr_mmc_d8_s*_dz", "eflow_mmc_d2_s*", "eflow_mmc_d6_s*",
        "untrained_mmc_d8_s*", "fact3w_mmc_d19_s*"]
COMBS = ["ms2s0", "ms2s1", "base8", "w1mm"]


def emb_row(e, J, Q, PC, WH):
    r = dict(emb=e, draws=len(J), HP=mean(v["HP"] for v in J.values()), HV=mean(v["HV"] for v in J.values()),
             quirk=mean(Q.values()) if len(Q) == 9 else float("nan"), nquirk=len(Q))
    r["mean"] = (r["HP"] + r["HV"]) / 2
    r["pc"] = mean((v["HP"] + v["HV"]) / 2 for v in PC.values()) if PC else float("nan")
    r["wh"] = mean((v["HP"] + v["HV"]) / 2 for v in WH.values()) if WH else float("nan")
    return r


def build():
    E, F = [], []
    for fam in FAMS:
        es = family(fam) if "*" in fam else [fam]
        rows = [emb_row(e, joint(e), quirk(e), percoord(e, "g1"), percoord(e, "g1p")) for e in es]
        rows = [r for r in rows if r["draws"] > 0]
        for r in rows:
            r["family"] = fam
        E += rows
        if not rows:
            continue
        nmax = max(r["draws"] for r in rows)
        use = [r for r in rows if r["draws"] == nmax]
        f = dict(family=fam, seeds=len(use), draws=nmax)
        for k in ("HP", "HV", "mean", "pc", "wh"):
            f[k] = mean(r[k] for r in use if not math.isnan(r[k])) if any(not math.isnan(r[k]) for r in use) else float("nan")
        q = [r["quirk"] for r in use if not math.isnan(r["quirk"])]
        f["quirk"] = mean(q) if q else float("nan")
        f["quirk_seeds"] = len(q)
        f["sd_mean"] = (sum((r["mean"] - f["mean"]) ** 2 for r in use) / (len(use) - 1)) ** 0.5 if len(use) > 1 else float("nan")
        f["extra"] = ";".join(f"{r['emb']}:{r['draws']}dr HP={r['HP']:.3f} HV={r['HV']:.3f}" for r in rows if r["draws"] != nmax)
        F.append(f)
    for c in COMBS:
        J, Q = comb_joint(c), comb_quirk(c)
        if J:
            r = emb_row("comb_" + c, J, Q, {}, {}); r["family"] = "comb_" + c; E.append(r)
            F.append(dict(family="comb_" + c, seeds=1, draws=r["draws"], HP=r["HP"], HV=r["HV"], mean=r["mean"], pc=float("nan"),
                          wh=float("nan"), quirk=r["quirk"], quirk_seeds=int(not math.isnan(r["quirk"])), sd_mean=float("nan"), extra=""))
    return E, F


if __name__ == "__main__":
    E, F = build()
    for name, rows in (("per_emb_v5.csv", E), ("per_family_v5.csv", F)):
        with open(name, "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    for f in F:
        print(f"{f['family']:28s} seeds={f['seeds']} draws={f['draws']} HP={f['HP']:.3f} HV={f['HV']:.3f} mean={f['mean']:.3f} "
              f"pc={f['pc']:.3f} wh={f['wh']:.3f} quirk={f['quirk']:.3f}({f['quirk_seeds']}) {f['extra']}")
