#!/bin/bash
#SBATCH -A m4958 -C cpu -q debug -N 1 -t 00:30:00 -J fm-sprint-prep
#SBATCH -o /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint/logs/prep_%j.out
umask 007
cd /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/Foundation-Models-sprint/unified_suite/sprint
srun -n1 -c 64 /global/common/software/nersc9/pytorch/2.13.0/bin/python -u sp_prep.py
echo "exit $?"
