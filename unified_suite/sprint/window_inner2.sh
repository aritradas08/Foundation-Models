#!/bin/bash
# Runs on one node: one worker per GPU, each taking the next unclaimed line of the queue file until none is left.
# Claims are files created atomically (noclobber) and never deleted. A claim whose Slurm job is gone, with no
# .done/.failed marker, is renamed aside and taken over (training resumes from its last epoch).
NG=${1:-4}; O=/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v5_sprint; Q=$O/queue/queue.txt; L=$O/queue/locks
HERE="$(cd "$(dirname "$0")" && pwd)"; umask 007
claim() {  # $1 = key
  c=$L/$1.claim
  if ( set -o noclobber; echo "$SLURM_JOB_ID $(hostname) $(date +%FT%T)" > $c ) 2>/dev/null; then return 0; fi
  owner=$(cut -d' ' -f1 $c 2>/dev/null)
  # Takeover of a dead job's claim: sacct must answer and show the owner finished; mkdir is atomic, so one worker wins.
  if [ -n "$owner" ] && [ "$owner" != "$SLURM_JOB_ID" ]; then
    st=$(sacct -n -X -j $owner -o State 2>/dev/null | head -1 | tr -d ' ') || return 1
    case "$st" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY) ;; *) return 1 ;; esac
    mkdir $c.takeover.$owner 2>/dev/null || return 1
    echo "$SLURM_JOB_ID $(hostname) $(date +%FT%T)" > $c; return 0
  fi
  return 1
}
worker() {
  g=$1
  while true; do
    took=0; n=$(wc -l < $Q)
    for i in $(seq 1 $n); do
      line=$(sed -n "${i}p" $Q); [ -z "$line" ] && continue
      key=$(echo "$line" | tr ' /' '__'); [ ${#key} -gt 200 ] && key="${key:0:150}_$(echo "$line" | md5sum | cut -c1-12)"
      { [ -e $L/$key.done ] || [ -e $L/$key.failed ]; } && continue
      if claim $key; then
        CUDA_VISIBLE_DEVICES=$g bash $HERE/run_one.sh $line > $O/logs/runs/$key.$SLURM_JOB_ID.log 2>&1
        rc=$?; echo "$(date +%FT%T) rc=$rc job=$SLURM_JOB_ID gpu$g $line" >> $O/queue/finished.txt
        if [ $rc -eq 0 ]; then touch $L/$key.done; else touch $L/$key.failed; fi
        took=1; break
      fi
    done
    if [ $took -eq 0 ]; then idle=$((idle+1)); [ $idle -ge 200 ] && break; sleep 60; else idle=0; fi
  done
}
for g in $GPULIST; do worker $g & sleep 3; done
wait
