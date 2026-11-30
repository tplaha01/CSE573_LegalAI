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
cd "${SLURM_SUBMIT_DIR:-$HOME/legalai-Lora}"

# Match the known-good training job: create the pinned environment once,
# then activate it so system Python/modules cannot shadow its packages.
ENV_PREFIX="$HOME/.conda/envs/legalai-lora"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    mamba create --yes --name legalai-lora --override-channels -c pytorch -c nvidia -c conda-forge \
        python=3.12 pytorch=2.3.1 torchvision=0.18.1 pytorch-cuda=12.1 \
        'transformers>=4.51,<5' 'peft>=0.13' 'accelerate>=1.0' 'safetensors>=0.4'
fi
ENV_PYTHON="$ENV_PREFIX/bin/python"
if [[ ! -x "$ENV_PYTHON" ]]; then
    echo "Mamba Python not found at $ENV_PYTHON" >&2
    exit 1
fi
export PYTHONNOUSERSITE=1

echo "Job: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
echo "Python executable: $ENV_PYTHON"
"$ENV_PYTHON" --version
nvidia-smi

"$ENV_PYTHON" -s - <<'PY'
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
    raise SystemExit("CUDA is unavailable; refusing to start generation on CPU.")
print("GPU:", torch.cuda.get_device_name(0))
PY

"$ENV_PYTHON" -s -u generate_heldout.py
