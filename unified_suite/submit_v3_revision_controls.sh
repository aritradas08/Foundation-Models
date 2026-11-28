#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --ntasks=1
#SBATCH --job-name=fm_rev_ctrl
#SBATCH --output=/pscratch/sd/d/danieltm/fm_sprint_v3/results/logs_v3/rev_ctrl_%j.out
#SBATCH --error=/pscratch/sd/d/danieltm/fm_sprint_v3/results/logs_v3/rev_ctrl_%j.err

set -euo pipefail

export FM_RESULTS_BASE="/pscratch/sd/d/danieltm/fm_sprint_v3/results"
export FM_CACHE_V3_DIR="/pscratch/sd/d/danieltm/fm_cache_v3"
PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/pscratch/sd/d/danieltm/fm_sprint_v3/Foundation-Models/unified_suite"
LOGDIR="${FM_RESULTS_BASE}/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting Astra Revision Controls on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_revision_controls.py" --task zq_e2e --gpu 0 > "${LOGDIR}/rev_zq_e2e.log" 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_revision_controls.py" --task sup_e2e_capped --gpu 0 > "${LOGDIR}/rev_sup_e2e_capped.log" 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_revision_controls.py" --task supcon_capped --gpu 0 > "${LOGDIR}/rev_supcon_capped.log" 2>&1 &
P2=$!

CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_revision_controls.py" --task postproj_and_d2mseed --gpu 0 > "${LOGDIR}/rev_postproj_d2mseed.log" 2>&1 &
P3=$!

wait ${P0} ${P1} ${P2} ${P3}
CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_revision_controls.py" --task finalize_tables --gpu 0 > "${LOGDIR}/rev_finalize.log" 2>&1
echo "[$(date)] ALL REVISION CONTROLS COMPLETED!"
