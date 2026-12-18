PY=/global/common/software/nersc9/pytorch/2.13.0/bin/python
run() { g=$1; shift; CUDA_VISIBLE_DEVICES=$g $PY -u "$@" 2>&1 | grep -v Warning | sed "s/^/[gpu$g] /"; }
C="--dim 8 --epochs 2 --max-events 60000 --no-extract --suffix _t2"
( run 0 sp_train.py --task hist $C ) &
( run 1 sp_train.py --task jepa $C ) &
( run 2 sp_train.py --task simclr $C; run 2 sp_train.py --task hist --readout cls $C ) &
( run 3 sp_train.py --task mtp --dim 8 --epochs 1 --max-events 60000 --suffix _t2 ) &
wait
