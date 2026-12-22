#!/bin/bash
# One unit of work on the GPU given by CUDA_VISIBLE_DEVICES. Usage: run_one.sh train <task> <dim> <readout> <seed> <epochs> | score <emb> [nopca] | clf <shard>
PY=/global/common/software/nersc9/pytorch/2.13.0/bin/python
cd "$(dirname "$0")"
case "$1" in
  train)
    tag="$2_$4_d$3_s$5$7"; twin="untrained_$4_d$3_s$5"
    $PY -u sp_train.py --task $2 --dim $3 --readout $4 --seed $5 --epochs $6 ${7:+--suffix $7} || exit 1
    for e in $tag $twin; do $PY -u sp_score.py --emb $e || exit 1; if [ "$3" -gt 6 ]; then $PY -u sp_score.py --emb $e --pca 6 || exit 1; fi; done ;;
  score)
    $PY -u sp_score.py --emb $2 || exit 1; [ "$3" = nopca ] || $PY -u sp_score.py --emb $2 --pca 6 || exit 1 ;;
  scorepca) $PY -u sp_score.py --emb $2 --pca $3 || exit 1 ;;
  surprise) $PY -u sp_surprise.py --tag $2 || exit 1; for e in nll_d1 nllsum_d1 nllf_d6; do $PY -u sp_score.py --emb ${2}_$e || exit 1; done ;;
  scoreq) $PY -u sp_score.py --emb $2 --sigma-q $3 --out-suffix _q$3 || exit 1 ;;
  minp) $PY -u sp_minp.py --emb $2 ${@:3} || exit 1 ;;
  comb) $PY -u sp_comb.py ${@:2} || exit 1 ;;
  py) $PY -u ${@:2} || exit 1 ;;  # py <absolute script path> [args]: any one-GPU script
  c2st) $PY -u sp_c2st.py --emb $2 ${@:3} || exit 1 ;;
  trainm) $PY -u sp_train.py --task $2 --dim $3 --readout $4 --seed $5 --epochs $6 --suffix "$7" || exit 1; T=${2}_${4}_d${3}_s${5}${7}; $PY -u sp_score.py --emb $T || exit 1; $PY -u sp_minp.py --emb $T || exit 1 ;;
  trainm2) $PY -u sp_train.py --task $2 --dim $3 --readout $4 --seed $5 --epochs $6 --suffix "$7" || exit 1; T=${2}_${4}_d${3}_s${5}${7}; $PY -u sp_minp.py --emb $T --group 2 --out-suffix _g2 || exit 1 ;;
  trainm3) $PY -u sp_train.py --task $2 --dim $3 --readout $4 --seed $5 --epochs $6 --suffix "$7" || exit 1; T=${2}_${4}_d${3}_s${5}${7}; $PY -u sp_minp.py --emb $T --group 3 --out-suffix _g3 || exit 1 ;;
  trainx) T=${2}_${4}_d${3}_s${5}${7}; $PY -u sp_train.py --task $2 --dim $3 --readout $4 --seed $5 --epochs $6 --suffix "$7" ${@:8} || exit 1; if [ $3 -gt 8 ]; then $PY -u sp_minp.py --emb $T --group 1 --joint-only --out-suffix _gj || exit 1; else $PY -u sp_minp.py --emb $T --group 1 --out-suffix _g1 || exit 1; fi ;;
  clf) $PY -u sp_clf.py --shard $2 || exit 1 ;;
  *) echo "unknown $1"; exit 2 ;;
esac
