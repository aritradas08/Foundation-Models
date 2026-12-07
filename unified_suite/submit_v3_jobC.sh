#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --ntasks=1
#SBATCH --job-name=fm_v3_jobC
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobC_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobC_%j.err
#SBATCH --qos=regular
#SBATCH --time=02:45:00

set -euo pipefail

PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting v3 Job C (AE-Transformer D=2..64 + Supervised Scratch Curves) on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task prepare_caches --gpu 0 >> "${LOGDIR}/prepare_caches_C.log" 2>&1

# GPU 0: AE-Transformer D={2, 4}
(
  for D in 2 4; do
    CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ae_transformer --dim ${D} --gpu 0 > "${LOGDIR}/train_ae_tr_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobC:GPU0] DONE!"
) &
P0=$!

# GPU 1: AE-Transformer D={8, 16}
(
  for D in 8 16; do
    CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_train_suite.py" --task train_ae_transformer --dim ${D} --gpu 0 > "${LOGDIR}/train_ae_tr_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobC:GPU1] DONE!"
) &
P1=$!

# GPU 2: AE-Transformer D={32, 64}
(
  for D in 32 64; do
    CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ae_transformer --dim ${D} --gpu 0 > "${LOGDIR}/train_ae_tr_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobC:GPU2] DONE!"
) &
P2=$!

# GPU 3: Supervised-from-scratch low-label curves (continuous feat7, N_labeled={100,1k,10k,100k} x 5 seeds)
(
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_eval_suite.py" --step scratch_only --gpu 0 > "${LOGDIR}/eval_scratch_feat7.log" 2>&1
  echo "[$(date)] [JobC:GPU3] DONE!"
) &
P3=$!

wait ${P0} ${P1} ${P2} ${P3}
echo "[$(date)] Job C COMPLETED ALL TASKS!"
