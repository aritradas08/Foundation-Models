"""Access to the score files of the kernel tests.
The full files (null and toy statistics, about 300 MB) are on NERSC. scores_f50.json holds, for every file used by the
tables and figures, only f50, its bound and the power, so the tables and figures can be made without NERSC.
SPRINT_SCORES sets the directory of the full files. SPRINT_CONDENSED=1 uses scores_f50.json even if that directory exists.
`python scores.py` rebuilds scores_f50.json from the full files."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
S = os.environ.get("SPRINT_SCORES", "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/scores")
COND = os.path.join(HERE, "scores_f50.json")
_c = json.load(open(COND)) if (os.environ.get("SPRINT_CONDENSED") or not os.path.isdir(S)) else None


def has(path):
    return os.path.basename(path) in _c if _c is not None else os.path.exists(path)


def read(path):
    return _c[os.path.basename(path)] if _c is not None else json.load(open(path))


def names():
    return sorted(_c) if _c is not None else [os.path.basename(f) for f in glob.glob(f"{S}/*.json")]


def slim(d):
    keep = lambda t: {s: None if r is None else {k: r[k] for k in ("f50", "power") if k in r} for s, r in t.items()}  # noqa: E731
    out = {}
    if isinstance(d.get("single"), list):
        out["single"] = [keep(d["single"][-1])]
    elif isinstance(d.get("single"), dict):
        out["single"] = {}  # combined-test file: the members are not needed, the key marks the file type
    for k in ("minp", "comb"):
        if isinstance(d.get(k), dict):
            out[k] = keep(d[k])
    out.update({k: d[k] for k in ("n_not_converged", "n_fits") if k in d})
    return out


if __name__ == "__main__":
    import re
    from load_v5 import family
    from summary_v5 import FAMS, COMBS
    embs = {e for f in FAMS for e in (family(f) if "*" in f else [f])} | {f"msajm_ptw_d{D}_s{s}_dzip2" for D in (2, 4, 16, 32, 64) for s in range(3)}
    combs = tuple(f"comb_{c}_" for c in COMBS)
    use = [n for n in names() if n.startswith(combs) or ("__minp" in n and n.split("__minp")[0] in embs
           and re.fullmatch(r"(_(g1|g1p|g3|gj))?(_so\d)?|_q\d+_(full_gj|gj|g1)|_fresh_so\d", n.split("__minp")[1][:-5]))]
    json.dump({n: slim(json.load(open(os.path.join(S, n)))) for n in sorted(use)}, open(COND, "w"), separators=(",", ":"))
    print(len(use), "files,", os.path.getsize(COND), "bytes")
