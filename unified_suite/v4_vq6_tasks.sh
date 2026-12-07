#!/bin/bash
# v4_vq6_tasks.sh: run a sequence of v4 (vq6cap input) tasks on ONE GPU, one log per task, continuing after a failure.
# Meant to be started once per GPU inside an interactive allocation, e.g.
#   srun --jobid=<id> -N1 -n1 --gpus=1 --exact bash v4_vq6_tasks.sh ssl_kin_d64 ae_tr_d64
# No #SBATCH header on purpose: this script does not choose a queue.
#
# Required env:  FM_RESULTS_BASE   new results root (the python entry points refuse the v3 roots)
# Optional env:  FM_CACHE_V3_DIR   raw event caches + feature-set-named derived caches (default /pscratch/sd/d/danieltm/fm_cache_v3)
#                SSL_AUG           jitter_boost (default) | jitter   for every ssl_kin_* task
#                BOOST_ETA_MAX     half-width of the eta shift for SSL_AUG=jitter_boost (default 0.5)
#                BOOST_ETA_ACC     |eta| acceptance for SSL_AUG=jitter_boost (default 4.0)
#                SSL_TAG_SUFFIX    appended to ssl_kinematic model names (default empty; e.g. _jitter)
#                M_CENTERS         NPLM centres override (default: ceil(sqrt(N_R)) = 708 at N_R=500k, 1000 at N_R=1e6)
#                PY                python (default /global/common/software/nersc9/pytorch/2.13.0/bin/python)
set -uo pipefail

: "${FM_RESULTS_BASE:?set FM_RESULTS_BASE to the new results root}"
export FM_RESULTS_BASE
export FM_CACHE_V3_DIR="${FM_CACHE_V3_DIR:-/pscratch/sd/d/danieltm/fm_cache_v3}"
PY="${PY:-/global/common/software/nersc9/pytorch/2.13.0/bin/python}"
SUITE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSL_AUG="${SSL_AUG:-jitter_boost}"
BOOST_ETA_MAX="${BOOST_ETA_MAX:-0.5}"
BOOST_ETA_ACC="${BOOST_ETA_ACC:-4.0}"
SSL_TAG_SUFFIX="${SSL_TAG_SUFFIX:-}"
LOGDIR="${FM_RESULTS_BASE}/logs_v3"
mkdir -p "${LOGDIR}"

TRAIN=("${PY}" "${SUITE}/v3_train_suite.py" --results-root "${FM_RESULTS_BASE}" --gpu 0)
EVAL=("${PY}" "${SUITE}/v3_eval_suite.py" --results-root "${FM_RESULTS_BASE}" --gpu 0)
REV=("${PY}" "${SUITE}/v3_revision_controls.py" --results-root "${FM_RESULTS_BASE}" --gpu 0)
MC=()
if [ -n "${M_CENTERS:-}" ]; then MC=(--m-centers "${M_CENTERS}"); fi
SSL=(--ssl-aug "${SSL_AUG}" --boost-eta-max "${BOOST_ETA_MAX}" --boost-eta-acceptance "${BOOST_ETA_ACC}")
if [ -n "${SSL_TAG_SUFFIX}" ]; then SSL+=(--tag-suffix "${SSL_TAG_SUFFIX}"); fi

run_task() {
  local t="$1"
  case "${t}" in
    prepare)            "${TRAIN[@]}" --task prepare_caches ;;
    ssl_kin_d*_proj2)   d="${t#ssl_kin_d}"; d="${d%_proj2}"; "${TRAIN[@]}" --task train_ssl_kinematic --dim "${d}" --proj-out 2 "${SSL[@]}" ;;
    ssl_kin_drop_d64)   "${TRAIN[@]}" --task train_ssl_kinematic --dim 64 --drop-prob 0.10 "${SSL[@]}" ;;
    ssl_kin_d64_s1)     "${TRAIN[@]}" --task train_ssl_kinematic --dim 64 --seed-idx 1 "${SSL[@]}" ;;
    ssl_kin_d64_s2)     "${TRAIN[@]}" --task train_ssl_kinematic --dim 64 --seed-idx 2 "${SSL[@]}" ;;
    ssl_kin_d*)         "${TRAIN[@]}" --task train_ssl_kinematic --dim "${t#ssl_kin_d}" "${SSL[@]}" ;;
    supcon_d*_proj2)    d="${t#supcon_d}"; d="${d%_proj2}"; "${TRAIN[@]}" --task train_supcon --dim "${d}" --proj-out 2 ;;
    supcon_d*)          "${TRAIN[@]}" --task train_supcon --dim "${t#supcon_d}" ;;
    ae_tr_d*)           "${TRAIN[@]}" --task train_ae_transformer --dim "${t#ae_tr_d}" ;;
    ae_mlp_d*)          "${TRAIN[@]}" --task train_ae_mlp --dim "${t#ae_mlp_d}" ;;
    sup_e2e_d64)        "${TRAIN[@]}" --task train_supervised_3level --variant vq6 --dim 64 ;;
    postproj)           "${REV[@]}" --task postproj_and_d2mseed "${MC[@]}" ;;
    probes:*)           "${EVAL[@]}" --step probes --models ${t#probes:} ;;
    probes_all)         "${EVAL[@]}" --step probes ;;
    scratch)            "${EVAL[@]}" --step scratch_only ;;
    lpft_kin)           "${EVAL[@]}" --step lpft --lpft-families ssl_kinematic ;;
    lpft_tok)           "${EVAL[@]}" --step lpft --lpft-families ssl_tokens ;;
    tokens_scratch)     "${EVAL[@]}" --step tokens_scratch_only ;;
    sweep:*)            "${EVAL[@]}" --step nplm_sweep --shard "${t#sweep:}" "${MC[@]}" ;;
    sweep_models:*)     "${EVAL[@]}" --step nplm_sweep --models ${t#sweep_models:} "${MC[@]}" ;;
    highstats:*)        "${EVAL[@]}" --step nplm_highstats --models ${t#highstats:} "${MC[@]}" ;;
    nd:*)               "${EVAL[@]}" --step nd_scaling --models ${t#nd:} "${MC[@]}" ;;
    checks)             "${EVAL[@]}" --step nplm_checks "${MC[@]}" ;;
    extras)             "${EVAL[@]}" --step figure_extras "${MC[@]}" ;;
    finalize)           "${REV[@]}" --task finalize_tables ;;
    summarize)          "${EVAL[@]}" --step summarize_all ;;
    *) echo "unknown task ${t}"; return 2 ;;
  esac
}

for t in "$@"; do
  safe="${t//[:\/ ,]/_}"
  log="${LOGDIR}/v4_${safe}.log"
  echo "[$(date)] START ${t} on $(hostname) GPU=${CUDA_VISIBLE_DEVICES:-?} job=${SLURM_JOB_ID:-local}" | tee -a "${log}"
  run_task "${t}" >> "${log}" 2>&1
  rc=$?
  echo "[$(date)] END ${t} exit=${rc}" | tee -a "${log}"
  echo "$(date +%s) ${t} ${rc}" >> "${LOGDIR}/v4_exit_codes_${SLURM_JOB_ID:-local}.txt"
done
