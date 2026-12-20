set -eu
cd "$(dirname "$0")/.."
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
    set -- --seed "$@"
fi

exec python -u main.py \
    --dataset SMD \
    --batch_size 128 \
    --win_size 100 \
    --patch_sizes 20 10 5 2 1 \
    --drop 0.3 \
    --num_layers 1 \
    --gridsize 10 \
    --anomaly_ratio 0.3 \
    --norm BN \
    --d_model 32 \
    --embedding_dropout 0.0 \
    --num_epochs 80 \
    "$@"
