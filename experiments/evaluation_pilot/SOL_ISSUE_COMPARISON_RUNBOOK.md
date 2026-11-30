# Sol issue-only comparison runbook

This comparison uses only the 12 development cases and the party-attributed arguments. It does not include court reasoning, conclusions, gold labels, or any locked-test cases. Base and adapter use the same Qwen3-8B weights, prompt, deterministic decoding, and 1,024-token cap.

## Upload from Windows PowerShell

From the `taran-main` worktree root, run:

```powershell
scp .\scripts\generate_heldout.py .\scripts\generate_fresh_issue_comparison.slurm .\experiments\evaluation_pilot\issue_development_model_inputs_v2.jsonl tplaha@sol.asu.edu:~/legalai-Lora/
```

Complete the Sol account authentication in your terminal. The SSH session available to this coding session does not have the account credential.

## Submit on Sol

```bash
cd ~/legalai-Lora
sbatch generate_fresh_issue_comparison.slurm
```

The job writes:

- `issue_development_base.jsonl`
- `issue_development_adapter.jsonl`
- `issue_compare_<job-id>.out`

Check that Slurm reports `COMPLETED` and `0:0`, then inspect that both JSONL files contain all 12 sample IDs and share the same `run_metadata.input_sha256`.

## Download the outputs

From Windows PowerShell in the worktree root:

```powershell
scp tplaha@sol.asu.edu:~/legalai-Lora/issue_development_base.jsonl .\experiments\evaluation_pilot\
scp tplaha@sol.asu.edu:~/legalai-Lora/issue_development_adapter.jsonl .\experiments\evaluation_pilot\
```

Do not score the `reference` field from these generation files; the fresh input intentionally has no target labels. Semantic issue F1 requires source-reviewed issue annotations plus blind, adjudicated one-to-one matches. The annotation template is `issue_gold_annotations.template.jsonl`.
