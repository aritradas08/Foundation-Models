# Sprint models (December 2026)

Frozen 18 Dec 2026. Checkpoints, loss curves and embeddings stay on NERSC CFS:
`/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/checkpoints/<tag>/` (weights, config.json, history.json, steps.jsonl when logged), embeddings in `/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/embeddings/<tag>.npz`, test scores in `/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/scores/<tag>__minp*.json`.

Each model was trained with `python sp_train.py --task <task> --dim <D> --readout <readout> --seed <seed> [--dzin] [--chw ...] [--suffix ...]` (see run_one.sh, mode `trainx`), then tested with `sp_minp.py`.

## Task descriptions (from sp_train.py)

```
One training script for every label-free pretraining task of the December 2026 sprint.

Every run: SM-only training events, 5% held out for validation every epoch, loss curves written (log-log),
resume after each epoch, best-validation epoch kept for the reconstruction-type tasks, and the untrained
network with identical initial weights saved as a paired control ("untrained twin").

Tasks (all losses pass through the D-number event embedding z):
  mtp       hide ~35% of tracks; from z and a random half of a hidden track's features predict the other half (Huber)
  mtp_nll   same, with a predicted variance per feature (Gaussian negative log-likelihood)
  hist      from ~50% of the tracks predict the per-feature histograms (with tail bins) and the track count of the full event
  compat    from z of the visible tracks decide whether a hidden track belongs to this event or to another one
  jepa      student sees 30-50% of tracks and predicts the EMA teacher's embedding of the full event (+ variance/covariance terms)
  simclr    contrastive, two views with 20-40% of tracks dropped and feature jitter, temperature 0.2
  msd       masked set diffusion: encoder sees 30-70% of tracks; a flow-matching decoder conditioned only on z must generate the hidden tracks (6D)
  cst2      contrastive between two DISJOINT random halves of the same event (no jitter), temperature 0.1
  jepa2     JEPA with disjoint halves: student sees half A, predicts the EMA teacher's embedding of half B (+ variance/covariance terms)
--dzin: the encoder input is the standardised target vector (z0 replaced by z0 - event median z0), so the primary-vertex
position cannot serve as an event identifier for contrastive or JEPA tasks.
Reconstruction targets use dz = z0 - median z0 of the event, so the primary-vertex position is not the thing to learn.
```

## compat

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| compat_mmc_d16_s0 | 16 | mmc | 0 | 15 | raw z0 | uniform |
| compat_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |

## cst2

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| cst2_mmc_d8_s0_dz | 8 | mmc | 0 | 15 | event-median dz | uniform |
| cst2_mmc_d8_s0_smoke | 8 | mmc | 0 | 1 | event-median dz | uniform |
| cst2_mmc_d8_s1_dz | 8 | mmc | 1 | 15 | event-median dz | uniform |
| cst2_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | uniform |
| cst2_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | uniform |

## eflow

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| eflow_mmc_d1_s0 | 1 | mmc | 0 | 15 | raw z0 | uniform |
| eflow_mmc_d1_s0_e40 | 1 | mmc | 0 | 40 | raw z0 | uniform |
| eflow_mmc_d1_s1 | 1 | mmc | 1 | 15 | raw z0 | uniform |
| eflow_mmc_d1_s1_e40 | 1 | mmc | 1 | 40 | raw z0 | uniform |
| eflow_mmc_d1_s2 | 1 | mmc | 2 | 15 | raw z0 | uniform |
| eflow_mmc_d1_s2_e40 | 1 | mmc | 2 | 40 | raw z0 | uniform |
| eflow_mmc_d1_s3 | 1 | mmc | 3 | 15 | raw z0 | uniform |
| eflow_mmc_d1_s4 | 1 | mmc | 4 | 15 | raw z0 | uniform |
| eflow_mmc_d2_s0 | 2 | mmc | 0 | 15 | raw z0 | uniform |
| eflow_mmc_d2_s0_e40 | 2 | mmc | 0 | 40 | raw z0 | uniform |
| eflow_mmc_d2_s1 | 2 | mmc | 1 | 15 | raw z0 | uniform |
| eflow_mmc_d2_s1_e40 | 2 | mmc | 1 | 40 | raw z0 | uniform |
| eflow_mmc_d2_s2 | 2 | mmc | 2 | 15 | raw z0 | uniform |
| eflow_mmc_d2_s2_e40 | 2 | mmc | 2 | 40 | raw z0 | uniform |
| eflow_mmc_d2_s3 | 2 | mmc | 3 | 15 | raw z0 | uniform |
| eflow_mmc_d2_s4 | 2 | mmc | 4 | 15 | raw z0 | uniform |
| eflow_mmc_d3_s0 | 3 | mmc | 0 | 15 | raw z0 | uniform |
| eflow_mmc_d3_s1 | 3 | mmc | 1 | 15 | raw z0 | uniform |
| eflow_mmc_d6_s0 | 6 | mmc | 0 | 15 | raw z0 | uniform |
| eflow_mmc_d6_s0_smoke | 6 | mmc | 0 | 1 | raw z0 | uniform |
| eflow_mmc_d6_s1 | 6 | mmc | 1 | 15 | raw z0 | uniform |
| eflow_mmc_d6_s2 | 6 | mmc | 2 | 15 | raw z0 | uniform |
| eflow_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |

## fact

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| fact_cls_d7_s0 | 7 | cls | 0 | 15 | raw z0 | uniform |
| fact_mmc_d7_s0 | 7 | mmc | 0 | 15 | raw z0 | uniform |
| fact_mmc_d7_s0_e40 | 7 | mmc | 0 | 40 | raw z0 | uniform |
| fact_mmc_d7_s0_smoke | 7 | mmc | 0 | 1 | raw z0 | uniform |
| fact_mmc_d7_s1 | 7 | mmc | 1 | 15 | raw z0 | uniform |
| fact_mmc_d7_s2 | 7 | mmc | 2 | 15 | raw z0 | uniform |
| fact_mmc_d7_s3 | 7 | mmc | 3 | 15 | raw z0 | uniform |
| fact_mmc_d7_s4 | 7 | mmc | 4 | 15 | raw z0 | uniform |
| fact_mmc_d7_s5 | 7 | mmc | 5 | 15 | raw z0 | uniform |
| fact_mmc_d7_s6 | 7 | mmc | 6 | 15 | raw z0 | uniform |

## fact2

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| fact2_mmc_d13_s0 | 13 | mmc | 0 | 15 | raw z0 | uniform |
| fact2_mmc_d13_s0_smoke | 13 | mmc | 0 | 1 | raw z0 | uniform |
| fact2_mmc_d13_s1 | 13 | mmc | 1 | 15 | raw z0 | uniform |
| fact2_mmc_d13_s2 | 13 | mmc | 2 | 15 | raw z0 | uniform |
| fact2_mmc_d13_s3 | 13 | mmc | 3 | 15 | raw z0 | uniform |
| fact2_mmc_d13_s4 | 13 | mmc | 4 | 15 | raw z0 | uniform |

## fact2m

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| fact2m_mmc_d13_s0 | 13 | mmc | 0 | 15 | raw z0 | uniform |
| fact2m_mmc_d13_s0_smoke | 13 | mmc | 0 | 1 | raw z0 | uniform |
| fact2m_mmc_d13_s1 | 13 | mmc | 1 | 15 | raw z0 | uniform |
| fact2m_mmc_d13_s2 | 13 | mmc | 2 | 15 | raw z0 | uniform |

## fact3m

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| fact3m_mmc_d19_s0 | 19 | mmc | 0 | 15 | raw z0 | uniform |
| fact3m_mmc_d19_s0_smoke | 19 | mmc | 0 | 1 | raw z0 | uniform |
| fact3m_mmc_d19_s1 | 19 | mmc | 1 | 15 | raw z0 | uniform |
| fact3m_mmc_d19_s2 | 19 | mmc | 2 | 15 | raw z0 | uniform |
| fact3m_mmc_d19_s3 | 19 | mmc | 3 | 15 | raw z0 | uniform |
| fact3m_mmc_d19_s4 | 19 | mmc | 4 | 15 | raw z0 | uniform |

## fact3w

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| fact3w_mmc_d19_s0 | 19 | mmc | 0 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s0_smoke | 19 | mmc | 0 | 1 | raw z0 | uniform |
| fact3w_mmc_d19_s1 | 19 | mmc | 1 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s2 | 19 | mmc | 2 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s3 | 19 | mmc | 3 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s4 | 19 | mmc | 4 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s5 | 19 | mmc | 5 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s6 | 19 | mmc | 6 | 15 | raw z0 | uniform |
| fact3w_mmc_d19_s7 | 19 | mmc | 7 | 15 | raw z0 | uniform |

## fact3z

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| fact3z_mmc_d19_s0 | 19 | mmc | 0 | 15 | raw z0 | uniform |
| fact3z_mmc_d19_s0_smoke | 19 | mmc | 0 | 1 | raw z0 | uniform |
| fact3z_mmc_d19_s1 | 19 | mmc | 1 | 15 | raw z0 | uniform |
| fact3z_mmc_d19_s2 | 19 | mmc | 2 | 15 | raw z0 | uniform |
| fact3z_mmc_d19_s3 | 19 | mmc | 3 | 15 | raw z0 | uniform |

## facths

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| facths_mmc_d13_s0 | 13 | mmc | 0 | 15 | raw z0 | uniform |
| facths_mmc_d13_s0_smoke | 13 | mmc | 0 | 1 | raw z0 | uniform |
| facths_mmc_d13_s1 | 13 | mmc | 1 | 15 | raw z0 | uniform |
| facths_mmc_d13_s2 | 13 | mmc | 2 | 15 | raw z0 | uniform |

## hist

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| hist_cls_d8_s0 | 8 | cls | 0 | 15 | raw z0 | uniform |
| hist_mmc_d16_s0 | 16 | mmc | 0 | 15 | raw z0 | uniform |
| hist_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |

## jepa

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| jepa_mmc_d16_s0 | 16 | mmc | 0 | 15 | raw z0 | uniform |
| jepa_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |
| jepa_mmc_d8_s0_dz | 8 | mmc | 0 | 15 | event-median dz | uniform |

## jepa2

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| jepa2_mmc_d8_s0_dz | 8 | mmc | 0 | 15 | event-median dz | uniform |
| jepa2_mmc_d8_s0_smoke | 8 | mmc | 0 | 1 | event-median dz | uniform |
| jepa2_mmc_d8_s1_dz | 8 | mmc | 1 | 15 | event-median dz | uniform |
| jepa2_ptw_d4_s0_dz | 4 | ptw | 0 | 15 | event-median dz | uniform |
| jepa2_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | uniform |
| jepa2_ptw_d8_s0_smoke | 8 | ptw | 0 | 1 | event-median dz | uniform |
| jepa2_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | uniform |

## msd

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| msd_mmc_d8_s0_dz | 8 | mmc | 0 | 15 | event-median dz | uniform |
| msd_mmc_d8_s0_smoke | 8 | mmc | 0 | 1 | event-median dz | uniform |
| msd_mmc_d8_s0_smoke2 | 8 | mmc | 0 | 1 | event-median dz | uniform |
| msd_mmc_d8_s1_dz | 8 | mmc | 1 | 15 | event-median dz | uniform |
| msd_mmc_d8_s2_dz | 8 | mmc | 2 | 15 | event-median dz | uniform |
| msd_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | uniform |
| msd_ptw_d8_s0_dzc4 | 8 | ptw | 0 | 15 | event-median dz | 4,4,1,1,1,1 |
| msd_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | uniform |

## msdw

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| msdw_mmc_d8_s0_dz | 8 | mmc | 0 | 15 | event-median dz | uniform |
| msdw_mmc_d8_s0_dzc4 | 8 | mmc | 0 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s0_dzc4 | 8 | ptw | 0 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s0_dzc4p2v1 | 8 | ptw | 0 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s0_dzc4r | 8 | ptw | 0 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s0_dzc8 | 8 | ptw | 0 | 15 | event-median dz | 8,8,1,1,1,1 |
| msdw_ptw_d8_s0_dze40 | 8 | ptw | 0 | 40 | event-median dz | uniform |
| msdw_ptw_d8_s0_dzp2 | 8 | ptw | 0 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s0_dzr | 8 | ptw | 0 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s0_dzv1 | 8 | ptw | 0 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s0_smoke | 8 | ptw | 0 | 1 | event-median dz | uniform |
| msdw_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s1_dzc4 | 8 | ptw | 1 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s1_dzc4p2v1 | 8 | ptw | 1 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s1_dzc4r | 8 | ptw | 1 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s1_dzc8 | 8 | ptw | 1 | 15 | event-median dz | 8,8,1,1,1,1 |
| msdw_ptw_d8_s1_dzp2 | 8 | ptw | 1 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s1_dzv1 | 8 | ptw | 1 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s2_dz | 8 | ptw | 2 | 15 | event-median dz | uniform |
| msdw_ptw_d8_s2_dzc4 | 8 | ptw | 2 | 15 | event-median dz | 4,4,1,1,1,1 |
| msdw_ptw_d8_s3_dzc4 | 8 | ptw | 3 | 15 | event-median dz | 4,4,1,1,1,1 |

## mtp

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| mtp_cls_d8_s0 | 8 | cls | 0 | 15 | raw z0 | uniform |
| mtp_mmc_d16_s0 | 16 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |

## mtp_mdn

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| mtp_mdn_mmc_d16_s0 | 16 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_mdn_mmc_d4_s0 | 4 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_mdn_mmc_d6_s0 | 6 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_mdn_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_mdn_mmc_d8_s1 | 8 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_mdn_mmc_d8_s2 | 8 | mmc | 2 | 15 | raw z0 | uniform |

## mtp_nll

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| mtp_nll_cls_d8_s0 | 8 | cls | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d16_s0 | 16 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d16_s1 | 16 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d1_s0 | 1 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d1_s1 | 1 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d1_s2 | 1 | mmc | 2 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d2_s0 | 2 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d2_s1 | 2 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d2_s2 | 2 | mmc | 2 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d3_s0 | 3 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d3_s1 | 3 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d3_s2 | 3 | mmc | 2 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d4_s0 | 4 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d4_s0_e40 | 4 | mmc | 0 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d4_s1 | 4 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d4_s1_e40 | 4 | mmc | 1 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d4_s2 | 4 | mmc | 2 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d6_s0 | 6 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d6_s0_e40 | 6 | mmc | 0 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d6_s0_e80 | 6 | mmc | 0 | 80 | raw z0 | uniform |
| mtp_nll_mmc_d6_s1 | 6 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d6_s1_e40 | 6 | mmc | 1 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d6_s1_e80 | 6 | mmc | 1 | 80 | raw z0 | uniform |
| mtp_nll_mmc_d6_s2 | 6 | mmc | 2 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d6_s2_e40 | 6 | mmc | 2 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d6_s3 | 6 | mmc | 3 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d6_s3_e40 | 6 | mmc | 3 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d6_s4 | 6 | mmc | 4 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d6_s4_e40 | 6 | mmc | 4 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d8_s0_e40 | 8 | mmc | 0 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d8_s0_e80 | 8 | mmc | 0 | 80 | raw z0 | uniform |
| mtp_nll_mmc_d8_s1 | 8 | mmc | 1 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d8_s1_e40 | 8 | mmc | 1 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d8_s2 | 8 | mmc | 2 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d8_s2_e40 | 8 | mmc | 2 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d8_s3 | 8 | mmc | 3 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d8_s3_e40 | 8 | mmc | 3 | 40 | raw z0 | uniform |
| mtp_nll_mmc_d8_s4 | 8 | mmc | 4 | 15 | raw z0 | uniform |
| mtp_nll_mmc_d8_s4_e40 | 8 | mmc | 4 | 40 | raw z0 | uniform |

## nlleflow

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| nlleflow_mmc_d3_s0 | 3 | mmc | 0 | 15 | raw z0 | uniform |
| nlleflow_mmc_d6_s0 | 6 | mmc | 0 | 15 | raw z0 | uniform |
| nlleflow_mmc_d6_s0_e40 | 6 | mmc | 0 | 40 | raw z0 | uniform |
| nlleflow_mmc_d6_s0_smoke | 6 | mmc | 0 | 1 | raw z0 | uniform |
| nlleflow_mmc_d6_s1 | 6 | mmc | 1 | 15 | raw z0 | uniform |
| nlleflow_mmc_d6_s2 | 6 | mmc | 2 | 15 | raw z0 | uniform |
| nlleflow_mmc_d6_s3 | 6 | mmc | 3 | 15 | raw z0 | uniform |
| nlleflow_mmc_d6_s4 | 6 | mmc | 4 | 15 | raw z0 | uniform |
| nlleflow_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |

## nllhist

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| nllhist_mmc_d4_s0 | 4 | mmc | 0 | 15 | raw z0 | uniform |
| nllhist_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |
| nllhist_mmc_d8_s1 | 8 | mmc | 1 | 15 | raw z0 | uniform |
| nllhist_mmc_d8_s2 | 8 | mmc | 2 | 15 | raw z0 | uniform |

## simclr

| tag | D | readout | seed | epochs | z0 input | channel weights |
|---|---|---|---|---|---|---|
| simclr_mmc_d8_s0 | 8 | mmc | 0 | 15 | raw z0 | uniform |
| simclr_mmc_d8_s0_dz | 8 | mmc | 0 | 15 | event-median dz | uniform |
