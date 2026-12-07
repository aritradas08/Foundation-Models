#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --time=02:30:00
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/one_%x_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/one_%x_%j.err

set -euo pipefail

PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

LOG_TAG="$1"
shift

echo "[$(date)] Starting dedicated 1-GPU task ${LOG_TAG} on $(hostname) (Job ${SLURM_JOB_ID}): $*"
nvidia-smi -L
${PY} "${SUITE}/v3_train_suite.py" "$@" --gpu 0 >> "${LOGDIR}/${LOG_TAG}.log" 2>&1
echo "[$(date)] Finished ${LOG_TAG}!"
