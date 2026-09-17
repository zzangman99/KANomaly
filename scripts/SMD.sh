bs=(64)
ne=(80)
seed=${1:-2025}

python -u main.py \
        --anomaly_ratio 0.6 \
        --num_epochs $ne \
        --batch_size $bs \
        --seed $seed \
        --model_save_path checkpoints/seed_$seed \
        --mode train \
        --dataset SMD \
        --data_path dataset/SMD  \
        --input_c 38 \
        --output_c 38 \
        --patch_sizes "[20, 10, 5, 2, 1]" \
        --gridsize 5 \
        --num_layers 3 \
        --norm "IN"

python -u main.py \
        --anomaly_ratio 0.6 \
        --num_epochs $ne \
        --batch_size $bs \
        --seed $seed \
        --model_save_path checkpoints/seed_$seed \
        --mode test \
        --dataset SMD \
        --data_path dataset/SMD \
        --input_c 38 \
        --output_c 38 \
        --patch_sizes "[20, 10, 5, 2, 1]" \
        --gridsize 5 \
        --num_layers 3 \
        --norm "IN"
