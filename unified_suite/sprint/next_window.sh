#!/bin/bash
# Waits for the given job to leave the queue, then requests a 4-node interactive window running window_inner2.sh.
# Retries the request up to 20 times, 60 s apart, if it is refused or times out before starting.
PREV=$1; NAME=$2; HERE="$(cd "$(dirname "$0")" && pwd)"
O=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint
while [ -n "$(squeue -h -j $PREV 2>/dev/null)" ]; do sleep 20; done
export GPULIST="0 1 2 3"
for try in $(seq 1 20); do
  echo "$(date +%FT%T) try $try"
  salloc -A m4958_g -C gpu -q interactive -N 4 --gpus-per-node 4 -t 04:00:00 -J $NAME \
    srun -N 4 --ntasks-per-node 1 -c 64 --gpus-per-node 4 --kill-on-bad-exit=0 bash $HERE/window_inner2.sh 4
  [ -n "$(sacct -n -X -u danieltm --name $NAME -S now-10minutes -o JobID 2>/dev/null)" ] && break
  sleep 60
done
echo "$(date +%FT%T) driver done"
