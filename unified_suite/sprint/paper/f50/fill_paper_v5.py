"""Write the joint-test f50 tables of the paper from per_family_v5.csv (run summary_v5.py first).
Usage: fill_paper_v5.py [output directory/]. Outputs: tab_f50_main.tex (label tab:f50) and tab_f50_other.tex (label tab:f50_other).
Columns: joint-test f50 (%) on HP and HV (mean over data draws and pretraining seeds) and their mean; mean f50 over the
four held-back signals (blank unless all were run). Each held-back signal and the per-coordinate and whitened tests go to tab_f50_signals.tex (label tab:f50_signals)."""
import csv, math, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
F = {r["family"]: r for r in csv.DictReader(open("per_family_v5.csv"))}


def num(r, k):
    v = r.get(k, "")
    try:
        v = float(v)
    except ValueError:
        return ""
    return "" if math.isnan(v) else f"${v:.2f}$"


def seeds_used(fam):
    """Seeds averaged in the benchmark columns (those with the most splits, as in summary_v5.py), used in every column."""
    r = [e for e in csv.DictReader(open("per_emb_v5.csv")) if e["family"] == fam]
    return [e["emb"] for e in r if int(e["draws"]) == max(int(x["draws"]) for x in r)]


def quirk_upper(fam):
    """True if any quirk point of any seed reaches 50% power already at the smallest fraction (f50 'upper' bound):
    the mean over points is then an upper bound and is printed with a leq sign."""
    import os
    from load_v5 import S, has, read
    embs = seeds_used(fam)
    for e in embs:
        for m in (100, 200, 300):
            for v in ("full_gj", "gj", "g1"):
                p = os.path.join(S, f"{e}__minp_q{m}_{v}.json")
                if has(p):
                    for r in read(p)["single"][-1].values():
                        f = r.get("f50") if r else None
                        if isinstance(f, dict) and f.get("bound") == "upper":
                            return True
                    break
    return False


def fresh(fam):
    """f50 (%) on the Z', gluino and wino samples: mean over the five splits of each scored seed, then over seeds."""
    import os
    from load_v5 import S, has, read
    cells, vals, uppers = [], [], []
    for sig, fmt in (("fresh_zprime_ssm1tev", ".2f"), ("fresh_gluino2200", ".3f"), ("fresh_wino600_1ns", ".2f")):
        per, upper = [], False
        for e in seeds_used(fam):
            v = []
            for k in range(5):
                p = os.path.join(S, f"{e}__minp_fresh_so{k}.json")
                if has(p):
                    f = read(p)["single"][-1][sig]["f50"]
                    if isinstance(f, dict):
                        assert f.get("bound") in (None, "none", "upper"), (p, f); upper |= f.get("bound") == "upper"; f = f["f50"]
                    v.append(100 * f)
            assert len(v) in (0, 5), (e, len(v))
            if v:
                per.append(sum(v) / 5)
        assert len(per) in (0, len(seeds_used(fam))), fam
        vals.append(sum(per) / len(per) if per else None); uppers.append(upper)
        cells.append(f"${'\\leq' if upper else ''}{sum(per) / len(per):{fmt}}$" if per else "")
    return cells, vals, uppers


def row(fam, lab, D, kind="other"):
    r = F.get(fam)
    if r is None:
        return f"{lab} & {D} & & \\multicolumn{{6}}{{c}}{{\\textit{{running}}}} \\\\"
    seeds = r["seeds"] if not fam.startswith("comb_") else ""
    pc, wh = num(r, "pc"), num(r, "wh")
    if D == 1:
        pc = wh = num(r, "mean")
    q = num(r, "quirk")
    if q and quirk_upper(fam):
        q = "$\\leq" + q[1:]
    cells, vals, uppers = fresh(fam) if kind != "other" else ([], [], [])
    if kind == "signals":
        c = [q] + cells + [pc, wh]
        return f"{lab} & {D} & {seeds} & {' & '.join(c)} \\\\" if any(c) else None
    if kind == "main":
        hb = ""  # mean over the four held-back signals, the nine quirk points counting as one; blank unless all four were run
        if q and None not in vals:
            hb = f"${'\\leq' if 'leq' in q or any(uppers) else ''}{(float(r['quirk']) + sum(vals)) / 4:.2f}$"
        return f"{lab} & {D} & {seeds} & {num(r, 'HP')} & {num(r, 'HV')} & {num(r, 'mean')} & {hb} \\\\"
    return f"{lab} & {D} & {seeds} & {num(r, 'HP')} & {num(r, 'HV')} & {num(r, 'mean')} & {q} & {pc} & {wh} \\\\"


HTD, HTZ = "$\\langle \\ln(1+|d_0|) \\rangle_{p_T}$", "$\\langle \\ln(1+|\\Delta z_0|) \\rangle_{p_T}$"
groups = [
    ("Hand-built observables", [
        ("base_handbuilt_mt128_d6", "Six hand-built observables", 6), ("base_hbonly1_d1", "$H_T$", 1),
        ("base_htd_d2", f"$H_T$, {HTD}", 2), ("base_htz_d2", f"$H_T$, {HTZ}", 2),
        ("base_htdz_d3", f"$H_T$, {HTD}, {HTZ}", 3), ("base_hb6dz_d8", f"Six observables, {HTD}, {HTZ}", 8)]),
    ("Trained with SM process labels", [
        ("supervised_e2e_d64", "Supervised classifier", 64), ("supervised_tokens_e2e_d64", "Supervised classifier on tokens", 64),
        ("supcon_d64", "Supervised contrastive", 64)]),
    ("Trained without labels (Secs.~\\ref{sec:ssl_contrastive}, \\ref{sec:tokenized_ssl})", [
        ("ssl_kinematic_d64", "Contrastive, continuous tracks", 64), ("ssl_tokens_d8", "Contrastive, tokens", 8), ("ssl_tokens_d64", "Contrastive, tokens", 64),
        ("ae_transformer_d32", "Summary autoencoder, set transformer", 32), ("ae_mlp_d32", "Summary autoencoder, feed-forward", 32),
        ("vqvae_code_d8", "Track tokeniser, mean of $\\mathbf{z}_e$", 8), ("vqvae_quant_d8", "Track tokeniser, mean of $\\mathbf{z}_q$", 8),
        ("random_init_d64", "Untrained encoder", 64)]),
    ("Trained without labels (Sec.~\\ref{sec:sprint_objectives})", [
        ("msdw_ptw_d8_s*_dzc4", "Masked set diffusion", 8), ("msdw_ptw_d8_s*_dz", "Masked set diffusion, equal channel weights", 8),
        ("jepa2_ptw_d8_s*_dz", "JEPA, disjoint halves", 8), ("cst2_ptw_d8_s*_dz", "Contrastive, disjoint halves", 8),
        ("untrained_ptw_d8_s*_dz", "Untrained encoder", 8)]),
    ("Set flow-matching autoencoders, trained without labels (Sec.~\\ref{sec:set_fm})", [
        ("msajm_ptw_d8_s*_dzip2", "Masked, two impact-parameter scales", 8),
        ("msajh_ptw_d8_s*_dzip2", "Leading-track pass, two impact-parameter scales", 8),
        ("msajh_ptw_d8_s*_dznc", "Leading-track pass, 1~mm scale", 8),
        ("msajh_ptw_d8_s*_dzip", "Leading-track pass, 10~$\\mu$m scale", 8)]),
]  # combined-test rows are in Table tab:comb of the paper (written by hand), not repeated here
HEAD = """\\begin{tabular}{lcccccccc}
\\toprule
 & & & \\multicolumn{3}{c}{Joint test} & Quirk & Per-coordinate & Whitened \\\\
\\cmidrule(lr){4-6}
Representation & $D$ & Seeds & HP & HV & Mean & Mean & Mean & Mean \\\\
\\midrule"""


HEAD_MAIN = """\\begin{tabular}{lcccccc}
\\toprule
 & & & \\multicolumn{3}{c}{Benchmark signals} & Held-back signals \\\\
\\cmidrule(lr){4-6}\\cmidrule(lr){7-7}
Representation & $D$ & Seeds & HP & HV & Mean & Mean \\\\
\\midrule"""
HEAD_SIG = """\\begin{tabular}{lcccccccc}
\\toprule
 & & & \\multicolumn{4}{c}{Joint test} & Per-coordinate & Whitened \\\\
\\cmidrule(lr){4-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-9}
Representation & $D$ & Seeds & Quirks & $Z'$ & Gluino & Wino & HP and HV & HP and HV \\\\
\\midrule"""


def table(groups, label, caption, kind="other"):
    head, nc = {"main": (HEAD_MAIN, 7), "signals": (HEAD_SIG, 9), "other": (HEAD, 9)}[kind]
    groups = [(g, [x for x in (row(*r, kind) for r in rows) if x]) for g, rows in groups]
    groups = [(g, rows) for g, rows in groups if rows]
    out = ["\\begin{table}[t]", "\\color{dmpropgreen}", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\resizebox{\\linewidth}{!}{%", head]
    for i, (g, rows) in enumerate(groups):
        if i:
            out.append("\\midrule")
        out.append(f"\\multicolumn{{{nc}}}{{l}}{{\\textit{{{g}}}}} \\\\")
        out += rows
    out += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    return "\n".join(out) + "\n"


CAP = ("$f_{50}$, the injected signal fraction in percent at which the joint test has $50\\%$ power at a $1\\%$ false-alarm rate, "
       "for HP, HV and their mean, and the mean over four held-back signals: quirks (averaged over nine points), $Z'$, gluino and wino. Lower is better. "
       "Values are averaged over reference and test splits and over pretraining seeds. "
       "A mean marked $\\leq$ is an upper bound. Each held-back signal is shown in Table~\\ref{tab:f50_signals}.")
other = [
    ("Masked set diffusion variants on the shared encoder, $D=8$", [
        ("msd_ptw_d8_s*_dz", "Masked set diffusion, no $p_T$ or channel weights", 8), ("msd_ptw_d8_s*_dzc4", "Masked set diffusion, no $p_T$ weights", 8),
        ("msdw_ptw_d8_s*_dzc8", "Masked set diffusion, $8\\times$ channel weights", 8)]),
    ("Objectives with mean, maximum and count pooling", [
        ("mtp_mmc_d8_s*", "Masked track prediction", 8), ("mtp_nll_mmc_d6_s*_e40", "Masked track prediction, Gaussian likelihood", 6),
        ("mtp_mdn_mmc_d8_s*", "Masked track prediction, mixture density", 8), ("compat_mmc_d8_s*", "Track-event compatibility", 8),
        ("simclr_mmc_d8_s*_dz", "Contrastive, augmented views", 8), ("eflow_mmc_d2_s*", "$p_T$-weighted histogram prediction", 2),
        ("eflow_mmc_d6_s*", "$p_T$-weighted histogram prediction", 6), ("untrained_mmc_d8_s*", "Untrained encoder", 8)]),
    ("Targets chosen by us", [("fact3w_mmc_d19_s*", "Event-summary prediction", 19)]),
]
CAP2 = "$f_{50}$ in percent for the other pretraining objectives and variants, as in Tables~\\ref{tab:f50} and~\\ref{tab:f50_signals}. Empty cells were not evaluated."
CAPC = ("$f_{50}$ in percent for each held-back signal with the joint test, and the mean over HP and HV with the per-coordinate and "
        "whitened tests, for the representations of Table~\\ref{tab:f50}. The quirk column is the mean over nine points. It is marked $\\leq$ if a point "
        "has $50\\%$ power already at the smallest fraction, $0.1\\%$.")
if __name__ == "__main__":
    open(OUT + "tab_f50_main.tex", "w").write("\\begin{dmproposal}\n" + table(groups, "tab:f50", CAP, "main") + "\\end{dmproposal}\n")
    open(OUT + "tab_f50_other.tex", "w").write("\\begin{dmproposal}\n" + table(other, "tab:f50_other", CAP2) + "\\end{dmproposal}\n")
    open(OUT + "tab_f50_signals.tex", "w").write("\\begin{dmproposal}\n" + table(groups, "tab:f50_signals", CAPC, "signals") + "\\end{dmproposal}\n")
    print(open(OUT + "tab_f50_signals.tex").read()); print(open(OUT + "tab_f50_main.tex").read()); print(open(OUT + "tab_f50_other.tex").read())
