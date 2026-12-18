# Pre-registration: does the 4x d0/z0 loss weighting hold up on an unseen signal (quirks)?

Written 18 Dec 2026, before any quirk score of any representation was computed. Committed to git before the jobs
were queued; the commit time is the record.

## Why
The masked set diffusion model with 4x loss weight on the d0 and z0 channels (msdw, chw 4,4,1,1,1,1) was chosen by
looking at Higgs portal (HP) and Hidden Valley (HV). Quirks were never scored by any representation. The paper keeps
the 4x weighting only if it also does well on quirks.

## Signal points (fixed grid, chosen without looking at the samples)
Masses 100, 200, 300 GeV x Lambda 100, 1292, 10000 (the lowest, middle and highest Lambda of the simulated grid):
quirk_m{100,200,300}_L{100,1292,10000}_mu0, 9 points, about 22,000 events each.

## Representations
Criterion set:
- A: 4x weighting, msdw_ptw_d8_s{0,1,2,3}_dzc4 (4 seeds)
- B: same model and training, no channel weighting, msdw_ptw_d8_s{0,1,2}_dz (3 seeds)
- C: six hand-built observables, base_handbuilt_mt128_d6
- D: HT alone, base_hbonly1_d1
- E: untrained network, untrained_ptw_d8_s{0..3}_dz

Reported, not in the criterion: 3-number baseline base_htdz_d3; 8x weighting msdw_ptw_d8_s{0,1}_dzc8; diffusion
without pT weighting msd_ptw_d8_s0_dz.

## Test
Same kernel test as the development results (sp_minp.py, M=708, lambda 1e-6, sigma at the 90th percentile, 1000 nulls,
100 toys, reference/pool split seed-offset 0), with injection fractions
0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2.
- Primary: per-coordinate plus joint min-p (`--group 1`), the test used to choose 4x. Draw 0.
- Secondary: joint test only (`--joint-only`), draws 0, 1, 2.
Metric: f50 (injected fraction at 50% power, 1% false alarm) per point; a point where 50% power is not reached by
20% counts as 20% and is flagged. Summary per representation: mean f50 over the 9 points (one value per seed).

## Criterion (primary test)
The 4x weighting "holds up on quirks" if all of:
1. Every one of the 4 A seeds has a lower mean quirk f50 than the mean of the B seeds.
2. The mean over A seeds is lower than C (six observables).
3. The mean over A seeds is lower than D (HT alone) and E (untrained, mean over seeds).
Reported whatever the outcome: per-point f50 for every representation, the secondary test, and the reference set.
No other quirk points are scored until this result is reported to the team.
