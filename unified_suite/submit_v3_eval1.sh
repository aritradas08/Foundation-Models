#!/bin/bash
#SBATCH --account=m4958_g
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --ntasks=1
#SBATCH --job-name=fm_v3_eval
#SBATCH --output=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobE_eval_%j.out
#SBATCH --error=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3/jobE_eval_%j.err
#SBATCH --qos=regular
#SBATCH --time=02:45:00

set -euo pipefail

PY="/global/common/software/nersc9/pytorch/2.13.0/bin/python"
SUITE="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models/unified_suite"
LOGDIR="/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/logs_v3"
mkdir -p "${LOGDIR}"

echo "[$(date)] Starting v3 Job E (Full Wave 3 Evaluation: Probes, 3-Level Table, LP-FT, NPLM, Highstats, N_D Scaling) on $(hostname) (Job ${SLURM_JOB_ID})"
nvidia-smi -L

# GPU 0: Paired Probes + 3-Level Table + Low-Label Probe Curves -> LP-FT Curves
(
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_eval_suite.py" --step probes --gpu 0 > "${LOGDIR}/eval_probes.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 ${PY} "${SUITE}/v3_eval_suite.py" --step lpft --gpu 0 > "${LOGDIR}/eval_lpft.log" 2>&1
  echo "[$(date)] [JobE:GPU0] DONE!"
) &
P0=$!

# GPU 1: NPLM Sweep Shard 0/2 -> 10,000-Null Highstats Shard 0/2
(
  CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_eval_suite.py" --step nplm_sweep --shard 0/2 --gpu 0 > "${LOGDIR}/eval_nplm_sweep_0.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 ${PY} "${SUITE}/v3_eval_suite.py" --step nplm_highstats --shard 0/2 --gpu 0 > "${LOGDIR}/eval_nplm_highstats_0.log" 2>&1
  echo "[$(date)] [JobE:GPU1] DONE!"
) &
P1=$!

# GPU 2: NPLM Sweep Shard 1/2 -> 10,000-Null Highstats Shard 1/2 -> NPLM Checks (Poisson N_D + ZCA)
(
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_eval_suite.py" --step nplm_sweep --shard 1/2 --gpu 0 > "${LOGDIR}/eval_nplm_sweep_1.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_eval_suite.py" --step nplm_highstats --shard 1/2 --gpu 0 > "${LOGDIR}/eval_nplm_highstats_1.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 ${PY} "${SUITE}/v3_eval_suite.py" --step nplm_checks --gpu 0 > "${LOGDIR}/eval_nplm_checks.log" 2>&1
  echo "[$(date)] [JobE:GPU2] DONE!"
) &
P2=$!

# GPU 3: Single-Pool N_D in {25k, 50k, 100k, 250k, 480k} Scaling (N_R = 1,000,000)
(
  CUDA_VISIBLE_DEVICES=3 ${PY} "${SUITE}/v3_eval_suite.py" --step nd_scaling --gpu 0 > "${LOGDIR}/eval_nd_scaling.log" 2>&1
  echo "[$(date)] [JobE:GPU3] DONE!"
) &
P3=$!

wait ${P0} ${P1} ${P2} ${P3}
${PY} "${SUITE}/v3_eval_suite.py" --step summarize_all > "${LOGDIR}/eval_summarize_all.log" 2>&1
echo "[$(date)] Job E COMPLETED ALL WAVE 3 EVALUATIONS!"
