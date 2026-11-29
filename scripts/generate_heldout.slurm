#!/bin/bash -l
#SBATCH --job-name=legal-gen
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --output=legal_gen_%j.out
#SBATCH --export=ALL

set -eo pipefail
module load mamba/latest
cd "$HOME/legalai-Lora"
source activate legalai-lora
export PYTHONNOUSERSITE=1
python -s -u scripts/generate_heldout.py
