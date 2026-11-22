#!/bin/bash
#SBATCH -p reserved
#SBATCH --reservation=ling282_20260929
#SBATCH -A ling282_fall_2026
#SBATCH -c 9
#SBATCH --mem=44g
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH -o logs/train_1M_seed1.out
#SBATCH -e logs/train_1M_seed1.err

eval "$(conda shell.bash hook)"
conda activate /scratch/ling_282_482_2026/env
export LD_LIBRARY_PATH=/scratch/ling_282_482_2026/env/lib:$LD_LIBRARY_PATH
export HF_HOME=/scratch/smoore59/hf_cache

# train a model on 1M words with seed 1, save it to models/1M_seed1
python -u src/train.py data/train_1M.txt models/1M_seed1 1
