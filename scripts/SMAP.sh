bs=(128)
ne=(80)
seed=${1:-2025}

python -u main.py \
        --anomaly_ratio 0.7 \
        --num_epochs $ne \
        --batch_size $bs  \
        --seed $seed \
        --model_save_path checkpoints/seed_$seed \
        --mode train \
        --dataset SMAP \
        --data_path dataset/SMAP \
        --input_c 25 \
        --output_c 25 \
        --patch_sizes "[20, 10, 5, 2, 1]" \
        --gridsize 5 \
        --num_layers 2 \
        --norm "LN"

python -u main.py \
        --anomaly_ratio 0.7 \
        --num_epochs $ne \
        --batch_size $bs \
        --seed $seed \
        --model_save_path checkpoints/seed_$seed \
        --mode test \
        --dataset SMAP \
        --data_path dataset/SMAP \
        --input_c 25 \
        --output_c 25 \
        --patch_sizes "[20, 10, 5, 2, 1]" \
        --gridsize 5 \
        --num_layers 2 \
        --norm "LN"
