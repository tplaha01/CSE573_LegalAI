# Issue extraction gold annotation guide

This file is for the issue-only track. It contains only party-attributed input and source links; it contains no model outputs. Keep it that way until two annotators complete and adjudicate the gold labels.

## What to label

For each case, read the linked source judgment and the supplied party arguments. Write each distinct legal question the parties ask the court to resolve. Do not write the court's answer, holding, outcome, general rule, or legal advice. Preserve important statutory provisions and procedural posture when they define the issue. Split distinct questions into separate concise issue statements; do not split one issue into paraphrase duplicates.

If the party input does not let you identify the issues reliably, set `unscorable` to `true` and explain why. Do not infer the issue from a model response. Annotators work independently in `annotator_1` and `annotator_2`; adjudication happens only after both are complete.

## Current coverage

The local party-argument source has usable input for 41 of the 60 fresh candidates: 12 in the existing development split and 29 in the locked-test split. Nineteen candidates lack enough party-attributed material for this issue-only prompt. The full-answer Track B can still use the separate 20/40 query split. Do not change that test query file to force a shared split.

`issue_gold_annotations.template.jsonl` is blank and was generated before any issue-model outputs on these cases. Its manifest records the input and source-data hashes. Once the source labels are adjudicated, freeze and hash the completed labels before generating either base or adapter outputs for the locked issue test.
