#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/shared_%x_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/shared_%x_%j.err

set -euo pipefail

ROLE="${1:-vqvae}"
PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting shared GPU worker ROLE=${ROLE} on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

${PY} "${SUITE}/v3_train_suite.py" --task prepare_caches --gpu 0 >> "${LOGDIR}/prepare_caches_sh_${ROLE}.log" 2>&1

if [ "${ROLE}" = "vqvae" ]; then
  ${PY} "${SUITE}/v3_train_suite.py" --task train_vqvae --gpu 0 >> "${LOGDIR}/train_vqvae.log" 2>&1
  ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant ze --gpu 0 >> "${LOGDIR}/train_sup_ze.log" 2>&1
  ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant tokens --gpu 0 >> "${LOGDIR}/train_sup_tokens.log" 2>&1
  for D in 2 4 8 16 32 64; do
    ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim ${D} --gpu 0 >> "${LOGDIR}/train_ssl_tok_d${D}.log" 2>&1
  done
  ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_tokens --dim 2 --proj-out 2 --gpu 0 >> "${LOGDIR}/train_ssl_tok_d2_proj2.log" 2>&1
elif [ "${ROLE}" = "supcon" ]; then
  ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant feat7 --gpu 0 >> "${LOGDIR}/train_sup_feat7.log" 2>&1
  ${PY} "${SUITE}/v3_train_suite.py" --task train_supervised_3level --variant vq6 --gpu 0 >> "${LOGDIR}/train_sup_vq6.log" 2>&1
  for D in 2 4 8 16 32 64; do
    ${PY} "${SUITE}/v3_train_suite.py" --task train_supcon --dim ${D} --gpu 0 >> "${LOGDIR}/train_supcon_d${D}.log" 2>&1
  done
  ${PY} "${SUITE}/v3_train_suite.py" --task train_supcon --dim 2 --proj-out 2 --gpu 0 >> "${LOGDIR}/train_supcon_d2_proj2.log" 2>&1
elif [ "${ROLE}" = "ssl_kin1" ]; then
  for D in 2 4 8 16 32 64; do
    ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim ${D} --gpu 0 >> "${LOGDIR}/train_ssl_kin_d${D}.log" 2>&1
  done
  ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 2 --proj-out 2 --gpu 0 >> "${LOGDIR}/train_ssl_kin_d2_proj2.log" 2>&1
elif [ "${ROLE}" = "ssl_kin2" ]; then
  ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --drop-prob 0.10 --gpu 0 >> "${LOGDIR}/train_ssl_kin_drop_d64.log" 2>&1
  ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --legacy-aug --gpu 0 >> "${LOGDIR}/train_ssl_legacy_aug_d64.log" 2>&1
  ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --seed-idx 1 --gpu 0 >> "${LOGDIR}/train_ssl_kin_d64_s1.log" 2>&1
  ${PY} "${SUITE}/v3_train_suite.py" --task train_ssl_kinematic --dim 64 --seed-idx 2 --gpu 0 >> "${LOGDIR}/train_ssl_kin_d64_s2.log" 2>&1
elif [ "${ROLE}" = "ae" ]; then
  for D in 2 4 8 16 32 64; do
    ${PY} "${SUITE}/v3_train_suite.py" --task train_ae_mlp --dim ${D} --gpu 0 >> "${LOGDIR}/train_ae_mlp_d${D}.log" 2>&1
  done
  for D in 2 4 8 16 32 64; do
    ${PY} "${SUITE}/v3_train_suite.py" --task train_ae_transformer --dim ${D} --gpu 0 >> "${LOGDIR}/train_ae_tr_d${D}.log" 2>&1
  done
  ${PY} "${SUITE}/v3_eval_suite.py" --step scratch_only --gpu 0 >> "${LOGDIR}/eval_scratch_feat7.log" 2>&1
fi

echo "[$(date)] Shared GPU worker ROLE=${ROLE} COMPLETED!"
