"""Impact-parameter masking control for the eight hand-built observables (CPU). With d0 = z0 = 0 on every track,
RMS d0, max |d0|, N(|d0| > 1 mm), <ln(1+|d0|)>_pT and <ln(1+|dz0|)>_pT (columns 3-7 of base_hb6dz_d8) are 0 in every
event, and N_tracks, H_T and track missing pT (columns 0-2) are unchanged. Writes embeddings/base_hb6dz_d8_ipmask.npz."""
from pathlib import Path
import json, sys, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sp_common import EMB, save_embedding
if (EMB / "base_hb6dz_d8_ipmask.npz").exists(): print("exists"); sys.exit(0)
d = np.load(EMB / "base_hb6dz_d8.npz"); z = d["z"].copy(); z[:, 3:] = 0.0
save_embedding("base_hb6dz_d8_ipmask", z, d["labels"], d["n_tracks"], {"family": "control", "source": "base_hb6dz_d8", "control": "d0=z0=0: columns 3-7 set to 0"})
print("done", z.shape)
