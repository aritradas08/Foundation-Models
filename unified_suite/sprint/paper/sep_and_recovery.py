"""Which of the eight observables separate each signal from SM (single-observable AUC), and how much of each the
masked set flow-matching autoencoder (D=8, seed 0) recovers linearly on SM events (R^2, 50/50 split). CPU only."""
from pathlib import Path
import sys, json, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sp_common import EMB, label_names
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression
F = '/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/embeddings_fresh/'
def load(tag):
    d = np.load(EMB / f"{tag}.npz"); z, lab = d["z"].astype(np.float64), d["labels"]
    e = np.load(F + f"{tag}.npz"); return np.concatenate([z, e["z"]]), np.concatenate([lab, e["labels"]])
xb, lb = load("base_hb6dz_d8"); zm, lm = load("msajm_ptw_d8_s0_dzip2")
assert (lb == lm).all()
names = label_names(); names.update({214: "Zprime", 215: "gluino", 216: "wino"})
cols = ["obs%d" % i for i in range(8)]
sm = lb < 3; rng = np.random.default_rng(0); idx = np.where(sm)[0]; rng.shuffle(idx); a, b = idx[:200000], idx[200000:400000]
r2 = [LinearRegression().fit(zm[a], xb[a, j]).score(zm[b], xb[b, j]) for j in range(8)]
print("R2 of each observable from the embedding (SM):", np.round(r2, 2))
smi = idx[:100000]
for l in [3, 4, 214, 215, 216] + [k for k, v in names.items() if str(v).startswith("quirk_m200_L1292")]:
    s = np.where(lb == l)[0][:50000]
    if len(s) == 0: continue
    y = np.r_[np.zeros(len(smi)), np.ones(len(s))]
    auc = [roc_auc_score(y, np.r_[xb[smi, j], xb[s, j]]) for j in range(8)]
    auc = [max(v, 1 - v) for v in auc]
    print(f"{str(names.get(l, l)):22s} AUC per observable:", np.round(auc, 2))
