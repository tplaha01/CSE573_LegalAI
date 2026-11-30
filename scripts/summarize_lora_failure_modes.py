#!/usr/bin/env python3
"""Produce paired, development-only failure mode accounting for issue LoRA."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
GEN = PILOT / "issue_base_vs_adapter_generation_scores.json"
SEM = PILOT / "issue_semantic_scores.dev_single_review.json"
MATCH = PILOT / "issue_output_matches.dev_single_review.jsonl"
OUT_JSON = PILOT / "issue_lora_failure_mode_analysis.json"
OUT_MD = PILOT / "issue_lora_failure_mode_analysis.md"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    gen, sem = read_json(GEN), read_json(SEM)
    matches = [json.loads(line) for line in MATCH.read_text(encoding="utf-8").splitlines() if line.strip()]
    systems = sem["systems"]
    base, adapter = systems["base"], systems["adapter"]
    bg, ag = gen["systems"]["base"], gen["systems"]["adapter"]
    total_gold = int(base["micro"]["tp"] + base["micro"]["fn"])
    base_case_f1, adapter_case_f1 = base["macro_case_f1"], adapter["macro_case_f1"]
    bpred, apred = base["micro"]["tp"] + base["micro"]["fp"], adapter["micro"]["tp"] + adapter["micro"]["fp"]
    per_case = {row["sample_id"]: row for row in sem["systems"]["adapter"]["per_case"]}
    cases_with_any_match = sum(row["tp"] > 0 for row in per_case.values())
    issue_form = sem["task_compliance_review"]["adapter_issue_form_predictions"]
    strict = sem["task_compliance_review"]["adapter_strict_task_compliant_micro"]
    exact_duplicates = ag["valid_issue_string_uniqueness"]["duplicate_strings"]
    scoreable_cases = int(sem["scored_cases"])

    result = {
        "study_scope": "Paired development-only base-vs-issue-LoRA run; one-reviewer semantic annotation; locked test unused.",
        "sample": {"generation_cases": bg["cases"], "scoreable_semantic_cases": scoreable_cases, "source_reviewed_gold_issues": total_gold},
        "paired_quality_delta_adapter_minus_base": {
            "micro_precision": adapter["micro"]["precision"] - base["micro"]["precision"],
            "micro_recall": adapter["micro"]["recall"] - base["micro"]["recall"],
            "micro_f1": adapter["micro"]["f1"] - base["micro"]["f1"],
            "macro_case_f1": adapter_case_f1 - base_case_f1,
            "macro_case_f1_case_bootstrap_ci_95": sem["adapter_minus_base_macro_case_f1"]["case_bootstrap_ci_95"],
            "schema_valid_rate": ag["schema_valid_rate"] - bg["schema_valid_rate"],
            "token_limit_hit_rate": ag["token_limit_hit_rate"] - bg["token_limit_hit_rate"],
            "latency_seconds_mean": ag["latency_seconds"]["mean"] - bg["latency_seconds"]["mean"],
        },
        "failure_modes": {
            "truncated_or_invalid_json": {"adapter_generation_cases": ag["token_limit_hits"], "adapter_rate": ag["token_limit_hit_rate"], "base_generation_cases": bg["token_limit_hits"], "base_rate": bg["token_limit_hit_rate"], "scoreable_adapter_cases": scoreable_cases - adapter["schema_valid_outputs"], "scoreable_adapter_rate": 1 - adapter["schema_valid_rate"]},
            "issues_omitted": {"adapter_fn": adapter["micro"]["fn"], "adapter_fn_rate_of_gold_issues": adapter["micro"]["fn"] / total_gold, "base_fn": base["micro"]["fn"], "base_fn_rate_of_gold_issues": base["micro"]["fn"] / total_gold},
            "non_issue_form_outputs": {"adapter_noncompliant_predictions": sem["task_compliance_review"]["adapter_total_predictions"] - issue_form, "adapter_total_predictions": sem["task_compliance_review"]["adapter_total_predictions"], "strict_issue_form_micro_f1": strict["f1"], "base_issue_form_predictions": sem["task_compliance_review"]["base_issue_form_predictions"], "base_scoreable_predictions": sem["task_compliance_review"]["base_scoreable_total_predictions"]},
            "unsupported_or_extra_predictions_under_topical_matching": {"adapter_fp": adapter["micro"]["fp"], "base_fp": base["micro"]["fp"], "adapter_exact_duplicate_strings": exact_duplicates, "adapter_cases_with_at_least_one_topical_match": cases_with_any_match, "adapter_scoreable_cases": scoreable_cases},
            "latency_and_length": {"adapter_mean_seconds": ag["latency_seconds"]["mean"], "base_mean_seconds": bg["latency_seconds"]["mean"], "latency_ratio": ag["latency_seconds"]["mean"] / bg["latency_seconds"]["mean"], "adapter_mean_tokens": ag["new_tokens"]["mean"], "base_mean_tokens": bg["new_tokens"]["mean"], "token_ratio": ag["new_tokens"]["mean"] / bg["new_tokens"]["mean"]},
        },
        "improvements": {
            "issue_extraction_quality": "No improvement measured; adapter is worse on every paired semantic and operational measure reported.",
            "adapter_tp": adapter["micro"]["tp"], "base_tp": base["micro"]["tp"],
            "adapter_micro_f1": adapter["micro"]["f1"], "base_micro_f1": base["micro"]["f1"],
            "adapter_macro_case_f1": adapter_case_f1, "base_macro_case_f1": base_case_f1,
        },
        "limitations": [
            "Semantic issue labels and one-to-one topical matches came from one reviewer; independent second review and adjudication were not performed.",
            "Invalid/truncated generations count as no extractable predictions; semantic precision/recall are provisional.",
            "Topical overlap can credit an adapter holding or rule statement even though it is the wrong task output; strict issue-form scoring is reported separately.",
            "Small development pilot only. The 40-case locked test was not used.",
            "The separate app helper A/B used sequential runs, adapter suggestions were available on only 3 cases, and provider errors clustered in the second run; do not infer a causal app-quality effect.",
        ],
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    d = result["paired_quality_delta_adapter_minus_base"]
    f = result["failure_modes"]
    md = f'''# Fine-tuned Qwen3-8B issue-helper failure analysis

Paired development-only comparison on 12 cases, with 11 source-scoreable cases and 33 single-reviewed gold issues. The 40-case locked test was not used.

## Did fine-tuning improve the baseline?

No. The issue-only LoRA regressed on each paired issue-quality measure:

| Measure | Base Qwen3-8B | Issue LoRA | Adapter minus base |
|---|---:|---:|---:|
| Micro precision | {base['micro']['precision']:.1%} | {adapter['micro']['precision']:.1%} | {d['micro_precision']:+.1%} |
| Micro recall | {base['micro']['recall']:.1%} | {adapter['micro']['recall']:.1%} | {d['micro_recall']:+.1%} |
| Micro F1 | {base['micro']['f1']:.1%} | {adapter['micro']['f1']:.1%} | {d['micro_f1']:+.1%} |
| Macro case F1 | {base_case_f1:.1%} | {adapter_case_f1:.1%} | {d['macro_case_f1']:+.1%} (paired case-bootstrap 95% CI {sem['adapter_minus_base_macro_case_f1']['case_bootstrap_ci_95'][0]:+.1%} to {sem['adapter_minus_base_macro_case_f1']['case_bootstrap_ci_95'][1]:+.1%}) |
| Schema-valid generations | {bg['schema_valid_rate']:.1%} | {ag['schema_valid_rate']:.1%} | {d['schema_valid_rate']:+.1%} |
| Token-limit hits | {bg['token_limit_hit_rate']:.1%} | {ag['token_limit_hit_rate']:.1%} | {d['token_limit_hit_rate']:+.1%} |

## Quantified failure modes

- **Truncation / invalid JSON:** {ag['token_limit_hits']}/12 adapter generations ({ag['token_limit_hit_rate']:.1%}) hit the token cap, versus {bg['token_limit_hits']}/12 for base. In the 11 scoreable cases, {scoreable_cases-adapter['schema_valid_outputs']}/{scoreable_cases} adapter generations were invalid/truncated.
- **Missed issues:** the adapter missed {adapter['micro']['fn']}/{total_gold} gold issues ({f['issues_omitted']['adapter_fn_rate_of_gold_issues']:.1%}); base missed {base['micro']['fn']}/{total_gold} ({f['issues_omitted']['base_fn_rate_of_gold_issues']:.1%}).
- **Wrong output type:** {f['non_issue_form_outputs']['adapter_noncompliant_predictions']}/{f['non_issue_form_outputs']['adapter_total_predictions']} adapter statements were reviewed as rules/holdings rather than issue formulations. Strict issue-form F1 was {strict['f1']:.1%}; topical matches do not cure this task mismatch.
- **Extra / repeated content:** topical one-to-one scoring counted {adapter['micro']['fp']} adapter false positives versus {base['micro']['fp']} for base. The adapter had {exact_duplicates} exact duplicate normalized strings among its valid outputs. Topical matches do not establish legal correctness.
- **Sparse case coverage:** at least one topical issue match appeared in {cases_with_any_match}/{scoreable_cases} scoreable adapter cases; base had matches across {sum(c['tp'] > 0 for c in base['per_case'])}/{scoreable_cases}.
- **Cost:** adapter mean latency was {ag['latency_seconds']['mean']:.2f}s/case versus {bg['latency_seconds']['mean']:.2f}s ({ag['latency_seconds']['mean']/bg['latency_seconds']['mean']:.1f}x); generated tokens averaged {ag['new_tokens']['mean']:.0f} versus {bg['new_tokens']['mean']:.0f} ({ag['new_tokens']['mean']/bg['new_tokens']['mean']:.1f}x).

## Interpretation

There is no measured improvement to highlight from this fine-tuning run. The clearest regressions are task-format mismatch, truncation, and issue omission. Keep the adapter out of the app issue-helper path until the prompt/output contract and training examples are corrected and a new paired held-out evaluation shows a gain. This is a single-reviewer development result, not a final benchmark. The app-level helper on/off comparison is confounded by sequential execution, provider failures, and only 3 adapter-suggested cases; it cannot show that the adapter caused the app regression.

Machine-readable details: `issue_lora_failure_mode_analysis.json`; underlying runs and annotations are listed in `issue_helper_experiment_summary.md`.
'''
    OUT_MD.write_text(md, encoding="utf-8")
    print(json.dumps({"json": str(OUT_JSON), "markdown": str(OUT_MD), "delta": d, "failure_modes": f}, indent=2))


if __name__ == "__main__":
    main()
