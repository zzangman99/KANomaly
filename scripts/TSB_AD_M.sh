set -eu
cd "$(dirname "$0")/.."
exec python -u tsb_ad.py \
    --batch_size 128 \
    --win_size 100 \
    --patch_sizes 20 10 5 2 1 \
    --drop 0.3 \
    --num_layers 2 \
    --gridsize 5 \
    --norm IN \
    --d_model 32 \
    --embedding_dropout 0.0 \
    --num_epochs 30 \
    "$@"
