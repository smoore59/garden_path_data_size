#!/bin/bash
#SBATCH -p reserved
#SBATCH --reservation=ling282_20260929
#SBATCH -A ling282_fall_2026
#SBATCH -c 9
#SBATCH --mem=44g
#SBATCH --gres=gpu:1
#SBATCH -t 1:00:00
#SBATCH -o logs/surprisal_gpt2.out
#SBATCH -e logs/surprisal_gpt2.err

eval "$(conda shell.bash hook)"
conda activate /scratch/ling_282_482_2026/env
export LD_LIBRARY_PATH=/scratch/ling_282_482_2026/env/lib:$LD_LIBRARY_PATH
export HF_HOME=/scratch/smoore59/hf_cache

python -u src/surprisal.py gpt2 results/gpt2.csv
