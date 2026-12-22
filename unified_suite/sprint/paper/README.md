# Tables, figures and controls of the paper

Scripts for the kernel-test tables, the result figures and the control tests, with the condensed results they read.
Training and test code is one level up (`sp_train.py`, `sp_minp.py`, `sp_comb.py`). The trained models are listed in `../MODELS.md`.

Every figure script takes the output directory as its first argument (default: the current directory; give a trailing `/`).
Run each script from its own directory.

| Paper item | Command |
|---|---|
| f50 tables (main, held-back signals, other objectives) | `cd f50; python summary_v5.py; python fill_paper_v5.py <dir>/` |
| Combined-test table | rows `comb_*` of `f50/per_family_v5.csv` |
| f50 per seed; paired differences | `f50/fig_sprint_v5.py`, `f50/fig_paired_delta.py` |
| Z', gluino and wino samples | `fresh/fresh_results.py`, `fresh/fig_fresh_f50.py` |
| Multiplicity and impact-parameter controls | `controls/fig_controls.py` |
| Dimension scan; sample-size scan | `controls/fig_dscan.py`, `controls/fig_nd.py` |
| Linear probes and label efficiency | `probes/fig_probe_final.py` |
| Toy model of the kernel test | `toy/fig_toy_f50_vs_D.py <file>.pdf` |

These run from this repository alone. `f50/scores_f50.json` holds f50, its bound and the power of each test. The full score
files (null and toy statistics) are on NERSC and are used instead when present (`f50/scores.py`).

These need files on NERSC (embeddings, checkpoints, cached events or full score files):
- `controls/minp_ctl.py`, `controls/embed_mask.py`, `controls/base8_mask.py`: run the control tests
- `controls/fig_calibration.py`: null distributions and false-alarm rates (output numbers in `controls/calibration_v5.csv`)
- `probes/probe_refit.py`, `probe_suite.py`, `lpft_v5.py`, `frozen_curves_lbfgs.py`, `mlp_curves_converged.py`: run the probes
- `probes/fig_latent_pca_final.py`, `probes/fig_d2_final.py`: scatter plots of the embeddings
- `fig_dataset_distributions.py`, `fig_vqvae_fidelity.py`, `event_displays/`, `sep_and_recovery.py`, `fresh/null_check.py`

Python packages: numpy, scipy, pandas, matplotlib, scikit-learn; torch for the test and probe runs.
