# Sol LoRA pilot runbook

This pilot fine-tunes Qwen3-8B with LoRA on party-attributed arguments and TA-generated structured IRAC targets. Targets are silver labels. This run is for pipeline validation, not a legal-quality claim. Keep `lora_test.jsonl` held out; do not train on it.

## Copy files into Sol

Upload `lora_data.zip`, `scripts/train_lora.py`, and `scripts/train_lora.slurm` into `~/legalai-Lora` using the Sol Web Portal Files view. Extract the archive there. The Slurm script creates the named Mamba environment from the package specifications documented below; do not install its CUDA stack from pip requirements.

## Prepare environment on Sol

The batch script creates a private Mamba environment with a matching
Torch/torchvision pair. It then validates imports and CUDA before loading the
model. Do not install Torch into the shared ASU environment with pip.

```bash
cd ~/legalai-Lora
unzip lora_data.zip
module load mamba/latest
mamba create --yes --name legalai-lora --override-channels -c pytorch -c nvidia -c conda-forge python=3.12 pytorch=2.3.1 torchvision=0.18.1 pytorch-cuda=12.1 "transformers>=4.51,<5" "peft>=0.13" "accelerate>=1.0" "safetensors>=0.4"
source activate legalai-lora
python -s -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

The private Mamba env keeps dependencies coherent and prevents packages under
`~/.local` from shadowing cluster libraries. Qwen3 recommends Torch 2.6 or
later; this setup pins the CUDA-tested Torch 2.3.1 / torchvision 0.18.1 pair.
Treat this as a pilot and inspect the log for any model compatibility issue.

## Submit training as a Slurm batch job (recommended)

After the files and JSONL data are in place, submit from the Sol login terminal:

```bash
cd ~/legalai-Lora
sbatch train_lora.slurm
```

Slurm prints a job ID. Check its state and follow its log with:

```bash
squeue -u "$USER"
tail -f legal_lora_<JOB_ID>.out
```

The batch script requests one A100 in Sol's `public` partition with the course
`class` QoS for up to 12 hours, staying within the course QoS GPU-minute cap. It creates the private Mamba environment on first run, verifies CUDA and imports, then starts training. The job can
continue after you disconnect from the login terminal. The adapter and epoch
checkpoints are saved under `~/legalai-Lora/legal-qwen3-lora`.

If the job fails, inspect `legal_lora_<JOB_ID>.out` before resubmitting. A failed
package install or model download will be visible there. Avoid submitting a
second copy while the first job is still running.

## Train interactively (for short debugging sessions)

```bash
module load mamba/latest
source activate legalai-lora
python -s train_lora.py \
  --train lora_train.jsonl \
  --test lora_test.jsonl \
  --model Qwen/Qwen3-8B \
  --output ~/legalai-Lora/legal-qwen3-lora \
  --epochs 2 --max-length 4096
```

The script applies loss only to assistant targets, uses BF16 and gradient checkpointing, evaluates held-out loss each epoch, and saves the LoRA adapter plus tokenizer and `heldout_metrics.json`.

## Before interpreting results

- The 1,224 training and 73 test examples come from model-generated annotations.
- Review a sample of prompts/targets and compare targets to source judgments before using the adapter for research outputs.
- This supervised task teaches structured issue analysis from party arguments. It does not teach verified citation support. The RAG app must still retrieve passages and validate citations independently.
- Preserve this split for comparisons; do not tune repeatedly on the held-out set.
