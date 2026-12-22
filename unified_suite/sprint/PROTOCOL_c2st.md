# Learned two-sample test: fixed protocol (committed 2026-12-18, before any signal was injected)

Test: sp_c2st.py at this commit. NPLM loss, 2-layer tanh MLP, 32 hidden units, Adam lr 3e-3, 300 full-batch steps,
L2 1e-3 on weights, 100k reference events per fit (subset of the 500k reference), observed sample 100k events,
1000 null samples, 100 toys per injection fraction, fractions 0.001,0.0015,0.0025,0.005,0.01,0.02 (quirks: up to 0.2),
1% false-alarm threshold from the empirical nulls. Same reference/pool split, standardisation and draw seeds as sp_minp.py.

Null calibration (no signal, split-half, 1000 nulls): six observables 0.90%, msdw_ptw_d8_s0_dzc4 1.30%,
msaj_ptw_d32_s0_dz 1.40%, untrained_ptw_d32_s0_dz 0.90%. No setting was changed after any signal result.

Representations scored (all with identical settings):
msaj_ptw_d32_s0_dz msaj_ptw_d32_s1_dz msaj_ptw_d16_s0_dz msajh_ptw_d16_s0_dz msdw_ptw_d8_s0_dzc4
untrained_ptw_d32_s0_dz untrained_ptw_d16_s0_dz untrained_ptw_d8_s0_dz
base_handbuilt_mt128_d6 (six observables) base_hb6dz_d8 (eight) base_w26_d26 (26 widened) base_hbonly1_d1 (HT)
htdzfact3m_mmc_d22_s1 (summary-target) supervised_e2e_d64 supcon_d64 ae_transformer_d32

Signals: HP and HV at draws 0, 1, 2; the 9 quirk points (m 100/200/300 x Lambda 100/1292/10000) at draw 0.
Primary number: f50 (signal fraction at 50% power, 1% false-alarm rate). Paired comparisons by draw.
