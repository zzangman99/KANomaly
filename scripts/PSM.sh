set -eu
cd "$(dirname "$0")/.."
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
    set -- --seed "$@"
fi

exec python -u main.py \
    --dataset PSM \
    --batch_size 64 \
    --win_size 100 \
    --patch_sizes 20 10 5 2 1 \
    --drop 0.3 \
    --num_layers 2 \
    --gridsize 5 \
    --anomaly_ratio 4.0 \
    --norm IN \
    --d_model 64 \
    --embedding_dropout 0.0 \
    --num_epochs 80 \
    "$@"
