#!/bin/bash -l
#SBATCH --job-name=legal-lora
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --output=legal_lora_%j.out
#SBATCH --export=ALL

set -eo pipefail

module load mamba/latest
cd "${SLURM_SUBMIT_DIR:-$HOME/legalai-Lora}"

# Create one private, solver-managed environment with a matching Torch/vision pair.
ENV_PREFIX="$HOME/.conda/envs/legalai-lora"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    mamba create --yes --name legalai-lora --override-channels -c pytorch -c nvidia -c conda-forge \
        python=3.12 pytorch=2.3.1 torchvision=0.18.1 pytorch-cuda=12.1 \
        'transformers>=4.51,<5' 'peft>=0.13' 'accelerate>=1.0' 'safetensors>=0.4'
fi
source activate legalai-lora
export PYTHONNOUSERSITE=1

OUTPUT_DIR="$HOME/legalai-Lora/legal-qwen3-lora"
mkdir -p "$OUTPUT_DIR"

echo "Job: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
echo "Python: $(python --version)"
nvidia-smi

python -s - <<'PY'
import torch
import torchvision
import transformers
import peft
import accelerate
print("PyTorch:", torch.__version__)
print("Torch CUDA build:", torch.version.cuda)
print("Torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("PEFT:", peft.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to start training on CPU.")
print("GPU:", torch.cuda.get_device_name(0))
PY

python -s -u train_lora.py \
  --train lora_train.jsonl \
  --test lora_test.jsonl \
  --model Qwen/Qwen3-8B \
  --output "$OUTPUT_DIR" \
  --epochs 2 \
  --max-length 4096

echo "Training finished: $OUTPUT_DIR"
