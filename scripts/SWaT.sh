bs=(128)
ne=(80)
seed=${1:-2025}

python -u main.py \
        --anomaly_ratio 0.5 \
        --num_epochs $ne \
        --batch_size $bs \
        --seed $seed \
        --model_save_path checkpoints/seed_$seed \
        --mode train \
        --dataset SWaT \
        --data_path dataset/SWaT \
        --input_c 51 \
        --output_c 51 \
        --patch_sizes "[20, 10, 5, 2, 1]" \
        --gridsize 5 \
        --num_layers 1 \
        --norm "IN"

python -u main.py \
        --anomaly_ratio 0.5 \
        --num_epochs $ne \
        --batch_size $bs \
        --seed $seed \
        --model_save_path checkpoints/seed_$seed \
        --mode test \
        --dataset SWaT \
        --data_path dataset/SWaT \
        --input_c 51 \
        --output_c 51 \
        --patch_sizes "[20, 10, 5, 2, 1]" \
        --gridsize 5 \
        --num_layers 1 \
        --norm "IN"
