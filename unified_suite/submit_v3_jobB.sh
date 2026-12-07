#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --ntasks=1
#SBATCH --job-name=fm_v3_jobB
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobB_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobB_%j.err
#SBATCH --qos=regular
#SBATCH --time=02:45:00

set -euo pipefail

PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting v3 Job B (SSL Kinematic D=2..64 + controls + seeds) on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

# Ensure shared mt128 caches & scaler exist (gpfs_lock-safe if Job A is simultaneously running prepare_caches)
CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task prepare_caches --gpu 0 >> "${LOGDIR}/prepare_caches_B.log" 2>&1

# GPU 0: SSL Kinematic D={2, 4} + D=2 S^1 circle-crowding control (proj2)
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 2 --gpu 0 > "${LOGDIR}/train_ssl_kin_d2.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 4 --gpu 0 > "${LOGDIR}/train_ssl_kin_d4.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 2 --proj-out 2 --gpu 0 > "${LOGDIR}/train_ssl_kin_d2_proj2.log" 2>&1
  echo "[$(date)] [JobB:GPU0] DONE!"
) &
P0=$!

# GPU 1: SSL Kinematic D={8, 16, 32}
(
  for D in 8 16 32; do
    CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim ${D} --gpu 0 > "${LOGDIR}/train_ssl_kin_d${D}.log" 2>&1
  done
  echo "[$(date)] [JobB:GPU1] DONE!"
) &
P1=$!

# GPU 2: SSL Kinematic D=64 + drop control + legacy-aug control
(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --gpu 0 > "${LOGDIR}/train_ssl_kin_d64.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --drop-prob 0.10 --gpu 0 > "${LOGDIR}/train_ssl_kin_drop_d64.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --legacy-aug --gpu 0 > "${LOGDIR}/train_ssl_legacy_aug_d64.log" 2>&1
  echo "[$(date)] [JobB:GPU2] DONE!"
) &
P2=$!

# GPU 3: SSL Kinematic D=64 extra pretraining seeds (seed 1 & seed 2)
(
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --seed-idx 1 --gpu 0 > "${LOGDIR}/train_ssl_kin_d64_s1.log" 2>&1
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --seed-idx 2 --gpu 0 > "${LOGDIR}/train_ssl_kin_d64_s2.log" 2>&1
  echo "[$(date)] [JobB:GPU3] DONE!"
) &
P3=$!

wait ${P0} ${P1} ${P2} ${P3}
echo "[$(date)] Job B COMPLETED ALL TASKS!"
