#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --ntasks=1
#SBATCH --job-name=fm_v3_jobA
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobA_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobA_%j.err
#SBATCH --qos=regular
#SBATCH --time=02:45:00

set -euo pipefail

PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting v3 Job A on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

# Step 0: Build streaming /pscratch caches, verify 0 SM overlap, & extract physics baselines + random_init_d{2..64}
echo "[$(date)] [JobA] Running prepare_caches & physics baselines..."
CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task prepare_caches --gpu 0 > "${LOGDIR}/prepare_caches.log" 2>&1
echo "[$(date)] [JobA] prepare_caches DONE!"

# GPU 0: Leak-free SM-only TrackVQVAE (K=8192, 30 ep) -> Level-2 supervised_ze_e2e_d64 -> Level-2 supervised_tokens_e2e_d64
(
  echo "[$(date)] [JobA:GPU0] Training VQ-VAE + Level-2 E2E classifiers..."
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_vqvae --gpu 0 > "${LOGDIR}/train_vqvae.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant ze --gpu 0 > "${LOGDIR}/train_sup_ze.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant tokens --gpu 0 > "${LOGDIR}/train_sup_tokens.log" 2>&1
  echo "[$(date)] [JobA:GPU0] DONE!"
) &
P0=$!

# GPU 1: SupCon D in {2, 4, 8} + D=2 S^1 circle-crowding control (proj2)
(
  echo "[$(date)] [JobA:GPU1] Training SupCon D={2,4,8} + d2_proj2..."
  for D in 2 4 8; do
    CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_train_suite.py" --task train_supcon --dim ${D} --gpu 0 > "${LOGDIR}/train_supcon_d${D}.log" 2>&1
  done
  CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_train_suite.py" --task train_supcon --dim 2 --proj-out 2 --gpu 0 > "${LOGDIR}/train_supcon_d2_proj2.log" 2>&1
  echo "[$(date)] [JobA:GPU1] DONE!"
) &
P1=$!

# GPU 2: SupCon D in {16, 32, 64}
(
  echo "[$(date)] [JobA:GPU2] Training SupCon D={16,32,64}..."
  for D in 16 32 64; do
    CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_supcon --dim ${D} --gpu 0 > "${LOGDIR}/train_supcon_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobA:GPU2] DONE!"
) &
P2=$!

# GPU 3: Level-1 supervised_e2e_d64 (feat7) + supervised_vq6_e2e_d64 + AE-MLP D in {2,4,8,16,32,64}
(
  echo "[$(date)] [JobA:GPU3] Training Level-1 E2E (feat7, vq6) + AE-MLP D={2..64}..."
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant feat7 --gpu 0 > "${LOGDIR}/train_sup_feat7.log" 2>&1
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant vq6 --gpu 0 > "${LOGDIR}/train_sup_vq6.log" 2>&1
  for D in 2 4 8 16 32 64; do
    CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_train_suite.py" --task train_ae_mlp --dim ${D} --gpu 0 > "${LOGDIR}/train_ae_mlp_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobA:GPU3] DONE!"
) &
P3=$!

wait ${P0} ${P1} ${P2} ${P3}
echo "[$(date)] Job A COMPLETED ALL TASKS!"
