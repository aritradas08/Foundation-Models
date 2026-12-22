"""SM-only check: the null statistics of each fresh joint test must equal those of the existing joint test of the same
embedding and draw (<emb>__minp_gj_so<k>.json), since reference, null and background draws depend on the SM rows only."""
import json, os, glob, numpy as np
S = "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/scores"
for f in sorted(glob.glob(f"{S}/*__minp_fresh_so*.json")):
    emb, so = os.path.basename(f).split("__minp_fresh_so"); so = so[:-5]; c = [f"{S}/{emb}__minp_gj_so{so}.json", f"{S}/{emb}__minp_so{so}.json", f"{S}/{emb}__minp_g1_so{so}.json"] + ([f"{S}/{emb}__minp_gj.json", f"{S}/{emb}__minp_g1.json", f"{S}/{emb}__minp.json"] if so == "0" else [])
    c = [x for x in c if os.path.exists(x)]
    if not c: print(f"{emb} so{so}: no existing joint-test file"); continue
    g = c[0]
    a = np.array(json.load(open(f))["null_t"][-1]); b = np.array(json.load(open(g))["null_t"][-1])
    print(f"{emb} so{so} vs {os.path.basename(g)}: nulls identical {np.array_equal(a, b)}, max|diff| {np.abs(a - b).max():.3g}")
