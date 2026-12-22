"""Per-draw joint-test f50 and quirk f50 from the score files (results/v5_sprint/scores).

joint(emb) -> {draw: {"HP": f50 %, "HV": f50 %}} for draws 0-4. The joint test of a draw is read from, in order:
  <emb>__minp_gj_so<d>.json, <emb>__minp_so<d>.json, and for draw 0 also <emb>__minp_gj.json, <emb>__minp_g1.json,
  <emb>__minp.json (the joint test is the last entry of "single" in every file; it equals the gj file for the same draw).
  Draws 1 and 2 of the old runs are also stored as <emb>__minp_gj_so1 / _so2.
quirk(emb) -> {signal: f50 %} over the nine quirk points (files <emb>__minp_q{100,200,300}_full_gj.json, else _gj, else _g1).
percoord(emb, var) -> {draw: {...}} for the per-coordinate min-p test (var "g1") or whitened test ("g1p"), from "minp".
comb(name) -> same structure for the combined tests comb_<name>_so<d>.json / comb_<name>_q<m>.json (if present).
Lower f50 is better."""
import os, re
from scores import S, has, read, names
QV = ("full_gj", "gj", "g1")  # quirk score files in order of preference
SIG = {"higgs_portal": "HP", "hidden_valley": "HV"}


def _load(path, key="single"):
    try:
        d = read(path)
    except Exception:
        return None
    if key == "single" and isinstance(d.get("single"), dict) and "comb" in d:
        src = d["comb"]  # combined-test files (comb_*.json): "single" holds the members, "comb" the combined statistic
    else:
        src = d["single"][-1] if key == "single" else d.get("minp", {})
    out = {}
    for s, r in src.items():
        if r is None:
            continue
        f = r.get("f50")
        f = f.get("f50") if isinstance(f, dict) else f
        if f is not None:
            out[SIG.get(s, s)] = 100 * f
    return out


def joint(emb, ndraw=5):
    out = {}
    for d in range(ndraw):
        cands = [f"{emb}__minp_gj_so{d}.json", f"{emb}__minp_so{d}.json", f"{emb}__minp_g1_so{d}.json", f"{emb}__minp_g3_so{d}.json"]
        if d == 0:
            cands += [f"{emb}__minp_gj.json", f"{emb}__minp_g1.json", f"{emb}__minp.json", f"{emb}__minp_g3.json"]
        for c in cands:
            p = os.path.join(S, c)
            if has(p):
                r = _load(p)
                if r and "HP" in r and "HV" in r:
                    out[d] = {"HP": r["HP"], "HV": r["HV"]}
                    break
    return out


def quirk(emb, prefix=None):
    q = {}
    for m in (100, 200, 300):
        ps = [os.path.join(S, f"{emb}__minp_q{m}_{v}.json") for v in QV] if prefix is None else [os.path.join(S, f"{prefix}_q{m}.json")]
        for p in ps:
            r = _load(p) if has(p) else None
            if r:  # skip files without quirk events
                q.update(r); break
    return q


def percoord(emb, var="g1"):
    out = {}
    for d in range(5):
        cands = [f"{emb}__minp_{var}_so{d}.json"] + ([f"{emb}__minp_{var}.json"] + ([f"{emb}__minp.json", f"{emb}__minp_so0.json"] if var == "g1" else []) if d == 0 else [])
        if var == "g1" and d > 0:
            cands.append(f"{emb}__minp_so{d}.json")
        for c in cands:
            p = os.path.join(S, c)
            if has(p):
                r = _load(p, "minp")
                if r and "HP" in r and "HV" in r:
                    out[d] = {"HP": r["HP"], "HV": r["HV"]}
                    break
    return out


def comb_joint(name):
    out = {}
    for d in range(5):
        p = os.path.join(S, f"comb_{name}_so{d}.json")
        if has(p):
            r = _load(p)
            if r and "HP" in r and "HV" in r:
                out[d] = {"HP": r["HP"], "HV": r["HV"]}
    return out


def comb_quirk(name):
    return quirk(None, prefix=f"comb_{name}")


def family(pattern):
    """Embedding names in the score directory that match a family pattern with _s* for the seed."""
    rx = re.compile("^" + re.escape(pattern).replace(r"_s\*", r"_s\d+") + r"__minp")
    return sorted({n.split("__minp")[0] for n in names() if rx.match(n)})


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")
