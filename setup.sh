# Sets up the environment on BlueHive. Run at the start of each session:
#     source setup.sh

module load git
conda activate /scratch/ling_282_482_2026/env

# lets scipy and matplotlib find the right libraries
export LD_LIBRARY_PATH=/scratch/ling_282_482_2026/env/lib:$LD_LIBRARY_PATH

# where Hugging Face saves downloaded models (change this to your own folder)
export HF_HOME=/scratch/smoore59/hf_cache
