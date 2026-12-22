#!/bin/bash
# Start one queue worker on every GPU of this node that has no process on it. Workers wait for new queue lines instead of exiting.
HERE="$(cd "$(dirname "$0")" && pwd)"
export GPULIST=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<500{printf "%s ",$1}')
echo "$(hostname) free gpus: $GPULIST"
if [ -n "$GPULIST" ]; then bash $HERE/window_inner2.sh; fi; exit 0
