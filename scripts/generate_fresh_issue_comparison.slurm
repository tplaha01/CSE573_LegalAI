#!/bin/bash -l
#SBATCH --job-name=issue-compare
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --output=issue_compare_%j.out
#SBATCH --export=ALL

set -eo pipefail

module load mamba/latest
cd "${SLURM_SUBMIT_DIR:-$HOME/legalai-Lora}"

ENV_PYTHON="$HOME/.conda/envs/legalai-lora/bin/python"
if [[ ! -x "$ENV_PYTHON" ]]; then
  echo "Pinned legalai-lora environment is missing: $ENV_PYTHON" >&2
  exit 1
fi
export PYTHONNOUSERSITE=1

INPUT="issue_development_model_inputs.jsonl"
if [[ ! -f "$INPUT" ]]; then
  echo "Missing development-only input: $INPUT" >&2
  exit 1
fi

echo "Job: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
"$ENV_PYTHON" --version
nvidia-smi

# Both modes use the same base model, prompt, input file, and deterministic decoding.
# Run on development only; do not substitute the locked test file here.
"$ENV_PYTHON" -s -u generate_heldout.py \
  --mode base \
  --input "$INPUT" \
  --output issue_development_base.jsonl \
  --max-new-tokens 1024

"$ENV_PYTHON" -s -u generate_heldout.py \
  --mode adapter \
  --input "$INPUT" \
  --output issue_development_adapter.jsonl \
  --max-new-tokens 1024
