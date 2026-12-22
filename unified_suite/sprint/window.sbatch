#!/bin/bash
#SBATCH -A m4958_g -C gpu -q interactive -N 4 --gpus-per-node 4 -t 04:00:00 -J fm-sprint-w
#SBATCH -o /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/logs/window_%j.out
umask 007
srun -N 4 --ntasks-per-node 1 -c 64 --gpus-per-node 4 bash /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models-sprint/unified_suite/sprint/window_inner.sh 4
echo "exit $? $(date)"
