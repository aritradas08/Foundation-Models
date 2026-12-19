# Pre-registration: fresh BSM signals (19 Dec 2026), written before any model is scored on them

Samples (produced 19 Dec, 20,000 events each, mu=0; /global/cfs/cdirs/m4958/usr/danieltm/ColliderML/fm_bsm_1219/data/hard_scatter/):
- zprime_ssm1tev: SSM Z' 1 TeV, free decays
- susy_gluino2200: gluino pair, m = 2.2 TeV, gluino -> q qbar chi1^0 (m = 100 GeV)
- susy_wino600_1ns: wino chargino 600 GeV, tau = 1 ns, chi+- -> chi0 pi+-

Nothing about these samples (distributions, separations, test results) has been looked at by Claude before this file was committed.
The production agent's validation (truth Z' mass, gluino HT, chargino decay radius, track counts) is generator/simulation QA only.

Representations scored (fixed list; nothing is added or dropped after the first result is seen):
1. eight hand-built observables, base_hb6dz_d8 (baseline of record)
2. six hand-built observables, base_handbuilt_mt128_d6
3. H_T and pT-weighted <ln(1+|dz0|)>, base_htz_d2
4. masked set flow-matching autoencoder, two-scale, msajm_ptw_d8_s{0,1,2}_dzip2 (best model; mean over the three seeds)
5. set flow-matching autoencoder with leading-track pass, two-scale, msajh_ptw_d8_s{0,1,2}_dzip2
6. set flow-matching autoencoder with leading-track pass, 1 mm, msajh_ptw_d8_s0_dznc
7. untrained encoder, untrained_ptw_d8_s0_dz
8. combined test comb over {msajh_ptw_d8_s0_dznc, msajh_ptw_d8_s0_dzip} x kernel-width quantiles {0.25, 0.5, 0.9, 0.99}, and the
   eight observables combined over the same widths (sp_comb.py as committed in f52a609 + docstring fix)

Protocol: sp_minp.py --group 1 --joint-only, same reference/null settings as all other joint tests (n_r 500k, n_d 100k, M 708,
sigma at the 0.90 quantile, 1000 nulls, 100 toys); fraction grid 0.0002,0.0005,0.001,0.0025,0.005,0.01,0.02,0.05,0.1,0.2;
five data draws (seed offsets 0-4). New sample labels are appended after the existing ones; existing integer labels and
extras_names.json entries are frozen.

Primary comparison: per channel, mean over draws of the paired f50 difference (model minus eight observables), and the number
of draws on which the model needs less signal. Best model passes on a channel if the mean paired difference is negative.
All channels and all representations are reported whatever the outcome. Models trained after this file (field-mask,
flow-time variants, embedding-size scan) may be scored on these samples later but are reported as post-hoc.
