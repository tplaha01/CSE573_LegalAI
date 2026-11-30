#!/bin/bash -l
#SBATCH --job-name=legal-cuda-check
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --gpus=a100:1
#SBATCH --output=legal_cuda_check_%j.out
#SBATCH --export=ALL

set -eo pipefail

echo "Job: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_JOB_GPUS: ${SLURM_JOB_GPUS:-<unset>}"
echo "SLURM_STEP_GPUS: ${SLURM_STEP_GPUS:-<unset>}"
echo "HOME: $HOME"
nvidia-smi -L

probe_torch() {
    local python_bin="$1"
    echo "--- Python: $python_bin ---"
    "$python_bin" - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("Built with CUDA:", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES:", __import__("os").environ.get("CUDA_VISIBLE_DEVICES"))
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
try:
    torch.cuda.init()
    print("CUDA init: OK")
    print("GPU:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("CUDA init error:", repr(exc))
PY
}

module load shpc/python/3.9.2-slim
if [[ -x "$HOME/venvs/legalai-lora/bin/python" ]]; then
    probe_torch "$HOME/venvs/legalai-lora/bin/python"
else
    echo "Training virtual environment not found at $HOME/venvs/legalai-lora."
fi
probe_torch "$(command -v python)"

module purge
module load mamba/latest
source activate pytorch-gpu-2.3.1-cuda-12.1
probe_torch "$(command -v python)"
