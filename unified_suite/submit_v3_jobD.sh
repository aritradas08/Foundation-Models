#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --ntasks=1
#SBATCH --job-name=fm_v3_jobD
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobD_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobD_%j.err
#SBATCH --qos=regular
#SBATCH --time=02:30:00

set -euo pipefail

PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting v3 Job D (SSL Tokens D=2..64 + seeds + Token Scratch Curves) on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

# GPU 0: SSL Tokens D={2, 4} + D=2 S^1 circle-crowding control (proj2)
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 2 --gpu 0 > "${LOGDIR}/train_ssl_tok_d2.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 4 --gpu 0 > "${LOGDIR}/train_ssl_tok_d4.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 2 --proj-out 2 --gpu 0 > "${LOGDIR}/train_ssl_tok_d2_proj2.log" 2>&1
  echo "[$(date)] [JobD:GPU0] DONE!"
) &
P0=$!

# GPU 1: SSL Tokens D={8, 16, 32}
(
  for D in 8 16 32; do
    CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim ${D} --gpu 0 > "${LOGDIR}/train_ssl_tok_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobD:GPU1] DONE!"
) &
P1=$!

# GPU 2: SSL Tokens D=64 + extra seeds (seed 1 & seed 2)
(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 64 --gpu 0 > "${LOGDIR}/train_ssl_tok_d64.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 64 --seed-idx 1 --gpu 0 > "${LOGDIR}/train_ssl_tok_d64_s1.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 64 --seed-idx 2 --gpu 0 > "${LOGDIR}/train_ssl_tok_d64_s2.log" 2>&1
  echo "[$(date)] [JobD:GPU2] DONE!"
) &
P2=$!

# GPU 3: Token supervised-from-scratch low-label curves
(
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_eval_suite.py" --step tokens_scratch_only --gpu 0 > "${LOGDIR}/eval_scratch_tokens.log" 2>&1
  echo "[$(date)] [JobD:GPU3] DONE!"
) &
P3=$!

wait ${P0} ${P1} ${P2} ${P3}
echo "[$(date)] Job D COMPLETED ALL TASKS!"
