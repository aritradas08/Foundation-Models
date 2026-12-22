"""Shared loaders for the Section 5 figures and tables (sec5, 19 Dec), final protocol.
Frozen-probe numbers for EVERY model come from the converged refit, sec5/refit/<model>.json (probe_refit.py).
Kept from older files: erank_SM and the direct-head accuracy of the end-to-end classifiers (probes_v3/probe_summary_v3.csv;
for the new models erank from sec5/probes/<model>.json), LP-FT and training-from-scratch curves (probes_v3/*_curves_v3.csv,
sec5/lpft/*.csv). A model without a refit json has no probe numbers (NaN), so nothing from the old Adam fits leaks in.
OLD=1 in the environment returns the old protocol numbers instead (for the old-vs-new comparison in the report)."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
P3 = Path(__file__).resolve().parent / "v4"
SEC5 = Path(__file__).resolve().parent
DIMS = [2, 4, 8, 16, 32, 64]
BEST = "msajm_ptw_d{D}_s{s}_dzip2"
HB8 = "base_hb6dz_d8"; MSD = "msdw_ptw_d8_s0_dzc4"
COLS = ["sm3_linear_acc", "sm3_linear_auc", "sm3_mlp_acc", "sm3_mlp_auc", "ood_hp_v2_auc", "ood_hv_auc", "c5_linear_acc"]


def refit_row(name):
    p = SEC5 / f"refit/{name}.json"
    if not p.exists():
        return {"model": name}
    j = json.loads(p.read_text())
    return {"model": name, "latent_dim": j["latent_dim"],
            "sm3_linear_acc": j["sm3_linear"]["accuracy"], "sm3_linear_auc": j["sm3_linear"]["macro_auc"],
            "sm3_linear_acc_se": j["sm3_linear"]["accuracy_se"], "sm3_linear_auc_se": j["sm3_linear"]["macro_auc_se"],
            "sm3_mlp_acc": j["sm3_mlp"]["accuracy"], "sm3_mlp_auc": j["sm3_mlp"]["macro_auc"],
            "ood_hp_v2_auc": j["transfer_hp"]["macro_auc"], "ood_hv_auc": j["transfer_hv"]["macro_auc"],
            "ood_hp_v2_auc_se": j["transfer_hp"]["macro_auc_se"], "ood_hv_auc_se": j["transfer_hv"]["macro_auc_se"],
            "c5_linear_acc": j["c5_linear"]["accuracy"]}


def probes():
    """One row per model: erank and direct-head accuracy from the old summary / probe_suite, probe metrics from the refit."""
    old = pd.read_csv(P3 / "probe_summary_v3.csv")
    names = list(old["model"]) + [p.stem for p in sorted((SEC5 / "probes").glob("*.json")) if not p.stem.startswith("v3_")]
    er = dict(zip(old["model"], old["erank_sm"])); dim = dict(zip(old["model"], old["latent_dim"]))
    head = dict(zip(old["model"], old["sm3_e2e_head_full_acc"]))
    for p in (SEC5 / "probes").glob("*.json"):
        j = json.loads(p.read_text()); er[p.stem] = j["erank_sm"]; dim[p.stem] = j["latent_dim"]
    if os.environ.get("OLD"):
        new = [json.loads(p.read_text()) for p in (SEC5 / "probes").glob("*.json") if not p.stem.startswith("v3_")]
        rows = old.to_dict("records") + [{"model": j["model"], "latent_dim": j["latent_dim"], "erank_sm": j["erank_sm"],
                                          "sm3_linear_acc": j["sm3_linear"]["accuracy"], "sm3_linear_auc": j["sm3_linear"]["macro_auc"],
                                          "sm3_mlp_acc": j["sm3_mlp"]["accuracy"], "sm3_mlp_auc": j["sm3_mlp"]["macro_auc"],
                                          "ood_hp_v2_auc": j["transfer_hp"]["macro_auc"], "ood_hv_auc": j["transfer_hv"]["macro_auc"]} for j in new]
        return pd.DataFrame(rows)
    rows = []
    for m in dict.fromkeys(names):
        r = refit_row(m); r["erank_sm"] = er.get(m, np.nan); r.setdefault("latent_dim", dim.get(m, np.nan))
        r["sm3_e2e_head_full_acc"] = head.get(m, np.nan); rows.append(r)
    return pd.DataFrame(rows)


def best_scan(df):
    """Seed-0 value per D for the best model, and the rows of the three seeds at D=8."""
    line = df[df["model"].isin([BEST.format(D=D, s=0) for D in DIMS])].dropna(subset=["sm3_linear_auc"]).copy()
    line = line.sort_values("latent_dim")
    seeds = df[df["model"].isin([BEST.format(D=8, s=s) for s in range(3)])].dropna(subset=["sm3_linear_auc"])
    return line, seeds


def label_curves():
    """Rows model, probe_type, n_labeled, acc_mean, acc_std, auc_mean, auc_std, n_draws.
    Frozen linear and MLP curves: refit jsons only. LP-FT and from-scratch: their own runs."""
    extra = []
    for f, pts in [("lpft_curves_v3.csv", ["linear"]), ("supervised_scratch_d64_curves_v3.csv", ["linear", "mlp"]),
                   ("supervised_tokens_scratch_d64_curves_v3.csv", ["linear", "mlp"])]:
        extra += [agg(pd.read_csv(P3 / f), pt) for pt in pts]
    for mode, pts in [("lpft", ["linear"]), ("scratch", ["linear", "mlp"])]:
        p = SEC5 / f"lpft/{BEST.format(D=8, s=0)}_{mode}.csv"
        if p.exists():
            extra += [agg(pd.read_csv(p), pt) for pt in pts]
    if os.environ.get("OLD"):
        extra.append(pd.read_csv(P3 / "label_efficiency_v3.csv"))
    else:
        for p in sorted((SEC5 / "refit").glob("*.json")):
            j = json.loads(p.read_text())
            for c in j.get("label_curves", []):
                extra.append(pd.DataFrame([{"model": p.stem, "probe_type": c["probe_type"], "n_labeled": c["n_labeled"],
                                            "acc_mean": np.mean(c["acc"]), "acc_std": np.std(c["acc"], ddof=1),
                                            "auc_mean": np.mean(c["auc"]), "auc_std": np.std(c["auc"], ddof=1), "n_draws": len(c["acc"])}]))
    return pd.concat(extra, ignore_index=True)


def agg(d, pt):
    g = d.groupby(["model", "n_labeled"]).agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                                               auc_mean=("macro_auc", "mean"), auc_std=("macro_auc", "std"),
                                               n_draws=("accuracy", "size")).reset_index()
    g["probe_type"] = pt
    return g
