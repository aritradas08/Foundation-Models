#!/bin/bash
#SBATCH -A m4958_g -C gpu -q debug -N 1 --gpus-per-node 4 -t 00:30:00 -J fm-sprint-smoke
#SBATCH -o /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/logs/smoke_%j.out
umask 007
cd /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models-sprint/unified_suite/sprint
export FM_SPRINT_OUT=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/_smoke
mkdir -p $FM_SPRINT_OUT; ln -sfn /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/cache $FM_SPRINT_OUT/cache
srun -n1 -c 32 --gpus 4 bash /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models-sprint/unified_suite/sprint/smoke_inner.sh
echo "exit $?"
