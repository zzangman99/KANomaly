set -eu
cd "$(dirname "$0")/.."
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
    set -- --seed "$@"
fi

exec python -u main.py \
    --dataset SMAP \
    --batch_size 64 \
    --win_size 100 \
    --patch_sizes 20 10 5 2 1 \
    --drop 0.3 \
    --num_layers 1 \
    --gridsize 15 \
    --anomaly_ratio 1.7 \
    --norm LN \
    --d_model 32 \
    --embedding_dropout 0.1 \
    --num_epochs 80 \
    "$@"
