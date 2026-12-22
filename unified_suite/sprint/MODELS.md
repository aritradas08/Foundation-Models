# Sprint models (December 2026)

First list frozen 18 Dec 2026; later models are at the end. Checkpoints, loss curves and embeddings stay on NERSC CFS:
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

# Models added 18 to 20 December 2026

The options column lists the `sp_train.py` options that differ from the defaults. All use `--dzin`, except where the z0 column says raw.

Models in the paper's main f50 table: `msajm_ptw_d8_s{0,1,2}_dzip2` (masked, two impact-parameter scales, the main model), `msajh_ptw_d8_s{0,1,2}_dzip2`,
`msajh_ptw_d8_s{0,1,2}_dznc` (1 mm scale) and `msajh_ptw_d8_s{0,1}_dzip` (10 um scale), with `msdw`, `jepa2` and `cst2` from the lists above.
The dimension scan uses `msajm_ptw_d{2,4,8,16,32,64}_s0_dzip2`.

## lejepa2

LeJEPA recipe of arXiv:2611.31011 adapted to events.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| lejepa2_ptw_d16_s0_lj | 16 | ptw | 0 | 15 | event-median dz | none |
| lejepa2_ptw_d8_s0_lj | 8 | ptw | 0 | 15 | event-median dz | none |
| lejepa2_ptw_d8_s0_ljg | 8 | ptw | 0 | 15 | event-median dz | --ljtarget gauss |
| lejepa2_ptw_d8_s1_lj | 8 | ptw | 1 | 15 | event-median dz | none |

## lejepa

invariance between views and SIGReg on the embedding, without projector or teacher.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| lejepa_ptw_d16_s0_dz | 16 | ptw | 0 | 15 | event-median dz | none |
| lejepa_ptw_d16_s0_dzd0 | 16 | ptw | 0 | 15 | event-median dz | none |
| lejepa_ptw_d16_s1_dz | 16 | ptw | 1 | 15 | event-median dz | none |
| lejepa_ptw_d32_s0_dz | 32 | ptw | 0 | 15 | event-median dz | none |
| lejepa_ptw_d32_s0_dzd0 | 32 | ptw | 0 | 15 | event-median dz | none |
| lejepa_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |

## msaj

set flow-matching autoencoder: a transformer decoder generates the whole track set from z.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msaj_ptw_d16_s0_dz | 16 | ptw | 0 | 15 | event-median dz | none |
| msaj_ptw_d16_s1_dz | 16 | ptw | 1 | 15 | event-median dz | none |
| msaj_ptw_d32_s0_dz | 32 | ptw | 0 | 15 | event-median dz | none |
| msaj_ptw_d32_s1_dz | 32 | ptw | 1 | 15 | event-median dz | none |
| msaj_ptw_d32_s2_dz | 32 | ptw | 2 | 15 | event-median dz | none |
| msaj_ptw_d64_s0_dz | 64 | ptw | 0 | 15 | event-median dz | none |
| msaj_ptw_d64_s1_dz | 64 | ptw | 1 | 15 | event-median dz | none |
| msaj_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |
| msaj_ptw_d8_s0_dzip2 | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msaj_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | none |
| msaj_ptw_d8_s2_dz | 8 | ptw | 2 | 15 | event-median dz | none |
| msaj_ptwv_d8_s0_dz | 8 | ptwv | 0 | 15 | event-median dz | none |

## msajd

as msaj, with a second pass that generates the 8 tracks of largest |d0|.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msajd_ptw_d16_s0_dz | 16 | ptw | 0 | 15 | event-median dz | none |
| msajd_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |

## msajh

as msaj, with a second pass that generates the 8 leading-pT tracks.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msajh_ptw_d16_s0_dz | 16 | ptw | 0 | 15 | event-median dz | none |
| msajh_ptw_d16_s0_dzip2 | 16 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajh_ptw_d16_s1_dz | 16 | ptw | 1 | 15 | event-median dz | none |
| msajh_ptw_d16_s2_dz | 16 | ptw | 2 | 15 | event-median dz | none |
| msajh_ptw_d32_s0_dz | 32 | ptw | 0 | 15 | event-median dz | none |
| msajh_ptw_d32_s1_dz | 32 | ptw | 1 | 15 | event-median dz | none |
| msajh_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |
| msajh_ptw_d8_s0_dze30 | 8 | ptw | 0 | 30 | event-median dz | none |
| msajh_ptw_d8_s0_dzip | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips 0.01 |
| msajh_ptw_d8_s0_dzip1 | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips 0.1 |
| msajh_ptw_d8_s0_dzip2 | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajh_ptw_d8_s0_dzip2e30 | 8 | ptw | 0 | 30 | event-median dz | --nocount --ips2 0.01 |
| msajh_ptw_d8_s0_dzip2n375k | 8 | ptw | 0 | 60 | event-median dz | --max-events 375000 --nocount --ips2 0.01 |
| msajh_ptw_d8_s0_dzip2n750k | 8 | ptw | 0 | 30 | event-median dz | --max-events 750000 --nocount --ips2 0.01 |
| msajh_ptw_d8_s0_dzip2ple | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 --ple 16 |
| msajh_ptw_d8_s0_dzip2wsd | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 --sched wsd |
| msajh_ptw_d8_s0_dzip2wsd30 | 8 | ptw | 0 | 30 | event-median dz | --nocount --ips2 0.01 --sched wsd |
| msajh_ptw_d8_s0_dznc | 8 | ptw | 0 | 15 | event-median dz | --nocount |
| msajh_ptw_d8_s0_fm50 | 8 | ptw | 0 | 15 | event-median dz | --nocount --field-mask 0.5 |
| msajh_ptw_d8_s0_fm50ftb | 8 | ptw | 0 | 15 | event-median dz | --nocount --field-mask 0.5 --flow-time beta12 |
| msajh_ptw_d8_s0_ftb | 8 | ptw | 0 | 15 | event-median dz | --nocount --flow-time beta12 |
| msajh_ptw_d8_s0_qg01 | 8 | ptw | 0 | 15 | event-median dz | --nocount --qg 0,1 |
| msajh_ptw_d8_s0_qg013 | 8 | ptw | 0 | 15 | event-median dz | --nocount --qg 0,1,3 |
| msajh_ptw_d8_s0_qg01ple | 8 | ptw | 0 | 15 | event-median dz | --nocount --qg 0,1 --ple 16 |
| msajh_ptw_d8_s0_sg01 | 8 | ptw | 0 | 15 | event-median dz | --nocount --sigreg 0.01 |
| msajh_ptw_d8_s0_sg05 | 8 | ptw | 0 | 15 | event-median dz | --nocount --sigreg 0.05 |
| msajh_ptw_d8_s0_sg20 | 8 | ptw | 0 | 15 | event-median dz | --nocount --sigreg 0.2 |
| msajh_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | none |
| msajh_ptw_d8_s1_dzip | 8 | ptw | 1 | 15 | event-median dz | --nocount --ips 0.01 |
| msajh_ptw_d8_s1_dzip2 | 8 | ptw | 1 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajh_ptw_d8_s1_dzip2wsd | 8 | ptw | 1 | 15 | event-median dz | --nocount --ips2 0.01 --sched wsd |
| msajh_ptw_d8_s1_dznc | 8 | ptw | 1 | 15 | event-median dz | --nocount |
| msajh_ptw_d8_s1_fm50 | 8 | ptw | 1 | 15 | event-median dz | --nocount --field-mask 0.5 |
| msajh_ptw_d8_s1_qg01 | 8 | ptw | 1 | 15 | event-median dz | --nocount --qg 0,1 |
| msajh_ptw_d8_s2_dz | 8 | ptw | 2 | 15 | event-median dz | none |
| msajh_ptw_d8_s2_dzip2 | 8 | ptw | 2 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajh_ptw_d8_s2_dznc | 8 | ptw | 2 | 15 | event-median dz | --nocount |
| msajh_ptw_d8_s2_fm50 | 8 | ptw | 2 | 15 | event-median dz | --nocount --field-mask 0.5 |
| msajh_ptwv_d8_s0_dz | 8 | ptwv | 0 | 15 | event-median dz | none |
| msajh_ptwv_d8_s0_dzip2 | 8 | ptwv | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajh_ptwv_d8_s1_dzip2 | 8 | ptwv | 1 | 15 | event-median dz | --nocount --ips2 0.01 |

## msajhd

as msajh, with a further pass over the 8 tracks of largest |d0|.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msajhd_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |
| msajhd_ptw_d8_s0_dznc | 8 | ptw | 0 | 15 | event-median dz | --nocount |
| msajhd_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | none |

## msajm

as msajh, with a masked pass that generates hidden tracks from the embedding of the visible ones.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msajm_ptw_d16_s0_dz | 16 | ptw | 0 | 15 | event-median dz | none |
| msajm_ptw_d16_s0_dzip2 | 16 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d2_s0_dzip2 | 2 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d32_s0_dzip2 | 32 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d4_s0_dzip2 | 4 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d4_s1_dzip2 | 4 | ptw | 1 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d4_s2_dzip2 | 4 | ptw | 2 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d64_s0_dzip2 | 64 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |
| msajm_ptw_d8_s0_dzip | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips 0.01 |
| msajm_ptw_d8_s0_dzip2 | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d8_s0_dzip2bal | 8 | ptw | 0 | 15 | event-median dz | --nocount --ips2 0.01 --balance |
| msajm_ptw_d8_s0_dzip2c | 8 | ptw | 0 | 15 | event-median dz | --ips2 0.01 |
| msajm_ptw_d8_s0_dznc | 8 | ptw | 0 | 15 | event-median dz | --nocount |
| msajm_ptw_d8_s0_fm50 | 8 | ptw | 0 | 15 | event-median dz | --nocount --field-mask 0.5 |
| msajm_ptw_d8_s0_sg05 | 8 | ptw | 0 | 15 | event-median dz | --nocount --sigreg 0.05 |
| msajm_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | none |
| msajm_ptw_d8_s1_dzip2 | 8 | ptw | 1 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d8_s1_dzip2bal | 8 | ptw | 1 | 15 | event-median dz | --nocount --ips2 0.01 --balance |
| msajm_ptw_d8_s1_dzip2c | 8 | ptw | 1 | 15 | event-median dz | --ips2 0.01 |
| msajm_ptw_d8_s1_dznc | 8 | ptw | 1 | 15 | event-median dz | --nocount |
| msajm_ptw_d8_s1_fm50 | 8 | ptw | 1 | 15 | event-median dz | --nocount --field-mask 0.5 |
| msajm_ptw_d8_s2_dz | 8 | ptw | 2 | 15 | event-median dz | none |
| msajm_ptw_d8_s2_dzip2 | 8 | ptw | 2 | 15 | event-median dz | --nocount --ips2 0.01 |
| msajm_ptw_d8_s2_dzip2c | 8 | ptw | 2 | 15 | event-median dz | --ips2 0.01 |
| msajm_ptwv_d8_s0_dzip2c | 8 | ptwv | 0 | 15 | event-median dz | --ips2 0.01 |
| msajm_ptwv_d8_s1_dzip2c | 8 | ptwv | 1 | 15 | event-median dz | --ips2 0.01 |
| msajm_ptwv_d8_s2_dzip2c | 8 | ptwv | 2 | 15 | event-median dz | --ips2 0.01 |

## msda

set diffusion autoencoder: the encoder reads every track and the decoder generates tracks of the whole event; z also predicts the track count.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msda_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |
| msda_ptw_d8_s0_dzc4 | 8 | ptw | 0 | 15 | event-median dz | --chw 4,4,1,1,1,1 |
| msda_ptw_d8_s0_dze | 8 | ptw | 0 | 15 | event-median dz | --etac |
| msda_ptw_d8_s1_dz | 8 | ptw | 1 | 15 | event-median dz | none |
| msda_ptw_d8_s1_dze | 8 | ptw | 1 | 15 | event-median dz | --etac |
| msda_ptw_d8_s2_dz | 8 | ptw | 2 | 15 | event-median dz | none |
| msda_ptw_d8_s2_dze | 8 | ptw | 2 | 15 | event-median dz | --etac |
| msda_ptwv_d8_s0_dz | 8 | ptwv | 0 | 15 | event-median dz | none |
| msda_ptwv_d8_s1_dz | 8 | ptwv | 1 | 15 | event-median dz | none |
| msda_ptwv_d8_s2_dz | 8 | ptwv | 2 | 15 | event-median dz | none |

## msdwn

masked set diffusion with pT weights (msdw); z also predicts the track count.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| msdwn_ptw_d8_s0_dzc4 | 8 | ptw | 0 | 15 | event-median dz | --chw 4,4,1,1,1,1 |
| msdwn_ptw_d8_s1_dzc4 | 8 | ptw | 1 | 15 | event-median dz | --chw 4,4,1,1,1,1 |
| msdwn_ptw_d8_s2_dzc4 | 8 | ptw | 2 | 15 | event-median dz | --chw 4,4,1,1,1,1 |
| msdwn_ptw_d8_s3_dzc4 | 8 | ptw | 3 | 15 | event-median dz | --chw 4,4,1,1,1,1 |

## mstok

autoregressive decoder that predicts the track tokens of the event from z.

| tag | D | readout | seed | epochs | z0 input | options |
|---|---|---|---|---|---|---|
| mstok_ptw_d16_s0_dz | 16 | ptw | 0 | 15 | event-median dz | none |
| mstok_ptw_d16_s1_dz | 16 | ptw | 1 | 15 | event-median dz | none |
| mstok_ptw_d32_s0_dz | 32 | ptw | 0 | 15 | event-median dz | none |
| mstok_ptw_d8_s0_dz | 8 | ptw | 0 | 15 | event-median dz | none |
