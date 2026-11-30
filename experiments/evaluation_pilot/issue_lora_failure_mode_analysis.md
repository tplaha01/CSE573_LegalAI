# Fine-tuned Qwen3-8B issue-helper failure analysis

Paired development-only comparison on 12 cases, with 11 source-scoreable cases and 33 single-reviewed gold issues. The 40-case locked test was not used.

## Did fine-tuning improve the baseline?

No. The issue-only LoRA regressed on each paired issue-quality measure:

| Measure | Base Qwen3-8B | Issue LoRA | Adapter minus base |
|---|---:|---:|---:|
| Micro precision | 79.5% | 41.7% | -37.8% |
| Micro recall | 93.9% | 15.2% | -78.8% |
| Micro F1 | 86.1% | 22.2% | -63.9% |
| Macro case F1 | 83.5% | 15.9% | -67.6% (paired case-bootstrap 95% CI -90.0% to -40.6%) |
| Schema-valid generations | 100.0% | 25.0% | -75.0% |
| Token-limit hits | 0.0% | 75.0% | +75.0% |

## Quantified failure modes

- **Truncation / invalid JSON:** 9/12 adapter generations (75.0%) hit the token cap, versus 0/12 for base. In the 11 scoreable cases, 8/11 adapter generations were invalid/truncated.
- **Missed issues:** the adapter missed 28/33 gold issues (84.8%); base missed 2/33 (6.1%).
- **Wrong output type:** 12/12 adapter statements were reviewed as rules/holdings rather than issue formulations. Strict issue-form F1 was 0.0%; topical matches do not cure this task mismatch.
- **Extra / repeated content:** topical one-to-one scoring counted 7 adapter false positives versus 8 for base. The adapter had 1 exact duplicate normalized strings among its valid outputs. Topical matches do not establish legal correctness.
- **Sparse case coverage:** at least one topical issue match appeared in 3/11 scoreable adapter cases; base had matches across 11/11.
- **Cost:** adapter mean latency was 47.40s/case versus 2.65s (17.9x); generated tokens averaged 812 versus 78 (10.4x).

## Interpretation

There is no measured improvement to highlight from this fine-tuning run. The clearest regressions are task-format mismatch, truncation, and issue omission. Keep the adapter out of the app issue-helper path until the prompt/output contract and training examples are corrected and a new paired held-out evaluation shows a gain. This is a single-reviewer development result, not a final benchmark. The app-level helper on/off comparison is confounded by sequential execution, provider failures, and only 3 adapter-suggested cases; it cannot show that the adapter caused the app regression.

Machine-readable details: `issue_lora_failure_mode_analysis.json`; underlying runs and annotations are listed in `issue_helper_experiment_summary.md`.
