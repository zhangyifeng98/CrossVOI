#!/usr/bin/env bash

# Run from this directory. Data / feature paths below are examples; point them at
# your own dataset before use.
cd "$(dirname "$0")"
mkdir -p logs runs/batch tensorboard_logs/batch

thresholds=(0.3 0.4 0.5 0.6 0.7)
gpus=(0 2 3 4 5)

for i in "${!thresholds[@]}"; do
    thr="${thresholds[$i]}"
    gpu="${gpus[$i]}"
    run_name="threshold_${thr}"

    nohup python3 train.py \
        --dataset_path data/Origin_data.csv \
        --feature_cache_path data/Origin_data_features.npz \
        --run_name "$run_name" \
        --output_dir runs/batch \
        --tensorboard_dir tensorboard_logs/batch \
        --protein_model prot_t5 \
        --ligand_model chemberta2 \
        --split_strategy random \
        --epochs 25 \
        --batch_size 64 \
        --lr 1e-4 \
        --threshold "$thr" \
        --seed 42 \
        --gpu "$gpu" \
        > "logs/${run_name}.log" 2>&1 &

    echo "Started: $run_name on GPU $gpu"
done

echo "All jobs launched. Logs are in logs/"