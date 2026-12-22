"""Check of the frozen linear label-budget curves: the paper protocol (train_probe_v2: Adam lr 1e-3, batch min(2048, N),
60/40 epochs, best epoch by val loss) takes only 60-200 steps for N <= 1e4. Here the same subsets (StratifiedShuffleSplit
train_size=N, rs 1000+s, s=0..4), the same standardisation and the same class weights, but a converged multinomial
logistic regression (lbfgs, C=1). Same SM test split. CPU only. Output: sec5/frozen_curves_lbfgs.csv (restartable)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, label_binarize
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evaluate_probes import make_stratified_split  # noqa: E402

ROOT = Path("/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels")
V3 = ROOT / "results/v4_vq6_inputs/embeddings_v3"; V5 = ROOT / "results/v5_sprint/embeddings"
OUT = ROOT / "results/v5_sprint/consolidate_1219/sec5/frozen_curves_lbfgs.csv"
MODELS = ["supcon_d64", "ssl_kinematic_d64", "ssl_kinematic_drop_d64", "ssl_tokens_d64", "ae_transformer_d64", "ae_mlp_d64",
          "random_init_d64", "raw_summary_d24", "phys_handcrafted_d6", "msajm_ptw_d8_s0_dzip2", "base_hb6dz_d8"]
lab = np.load(ROOT / "results/v5_sprint/cache/eval_labels.npy"); n = len(lab)
sm = np.where(lab < 3)[0]; y = lab[sm]; tr, va, te = make_stratified_split(y, 0.70, 0.10, seed=42)
rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
done = {(r["model"], int(r["n_labeled"]), int(r["seed"])) for r in rows}
for m in MODELS:
    p = (V5 if (V5 / f"{m}.npz").exists() else V3) / f"{m}.npz"
    z = np.load(p)["z"][:n][sm].astype(np.float64)
    for nl in [100, 1_000, 10_000, 100_000]:
        for s in range(5):
            if (m, nl, s) in done:
                continue
            sub, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=nl, random_state=1000 + s).split(np.zeros(len(tr)), y[tr]))
            si = tr[sub]; sc = StandardScaler().fit(z[si])
            clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(z[si]), y[si])
            pr = clf.predict_proba(sc.transform(z[te]))
            rows.append({"model": m, "n_labeled": nl, "seed": s, "accuracy": float(accuracy_score(y[te], pr.argmax(1))),
                         "macro_auc": float(roc_auc_score(label_binarize(y[te], classes=[0, 1, 2]), pr, average="macro", multi_class="ovr"))})
    pd.DataFrame(rows).to_csv(OUT, index=False); print("done", m, flush=True)
d = pd.DataFrame(rows); print(d.groupby(["model", "n_labeled"])[["accuracy", "macro_auc"]].mean().round(4).to_string())
