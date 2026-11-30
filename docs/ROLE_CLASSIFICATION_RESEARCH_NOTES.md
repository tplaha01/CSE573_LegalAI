# Rhetorical-role classification: research and current results

## Research findings

1. **Use document context and sequence structure.** LegalSeg compares sentence-only classifiers with hierarchical and contextual models. Its TransformerOverInLegalBERT encodes sentences with an Indian legal-domain encoder, adds sentence position, then contextualizes the sentence sequence. Its hierarchical BiLSTM-CRF reached F1 0.77 in the paper's benchmark; the sentence-only InLegalBERT version reported 0.49, while adding previous/next context reached 0.58. These are paper results on LegalSeg's seven-role expert-labeled data, not directly comparable to this project’s five-role, heading-derived corpus.
2. **Similar-example interpolation can help, but needs validation.** Santosh et al., “Mind Your Neighbours,” use a hierarchical BERT-BiLSTM-CRF baseline and interpolate its label distribution with a weighted k-nearest-neighbor distribution from training examples. They tune `k`, temperature, and interpolation weight on validation data. Their four benchmark datasets improved by varying amounts; the authors also report cases where performance falls or transfers poorly.
3. **Label quality and role definitions are central.** LegalSeg used multiple law-student annotators, regular calibration, and senior review of disagreements. Its labels distinguish petitioner and respondent arguments and include a `None` role. This project currently has a merged `ARGUMENTS` class, no `None` class, and heading-derived labels. The schemas and supervision quality differ materially.
4. **Avoid synthetic label inflation.** The papers report performance against human-annotated held-out judgments. For this project, all tuning stays within development folds grouped by case. The locked test cases remain unused.

## Experiment applied here

Implemented a lightweight adaptation of the “Mind Your Neighbours” inference method in `scripts/evaluate_role_neighbor_interpolation.py`: neighboring-sentence word/character TF-IDF with class-balanced LinearSVC scores, interpolated with weighted kNN label probabilities. The number of neighbors, distance temperature, and baseline/kNN mix are selected inside inner case-grouped folds; final scores come from outer held-out cases. This is **not** the paper's BERT-BiLSTM-CRF implementation.

On the same 52 blind-reviewed sentences and outer folds:

| Method | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| LinearSVC context baseline | 30.77% | 30.91% | 29.06% | 30.55% |
| Nested kNN interpolation | 30.77% | 30.91% | 29.21% | 30.57% |

The 0.15-point macro-F1 difference is negligible on 52 single-reviewed sentences. Do not claim a reliable gain or use interpolation as the selected model based on this pilot. The detailed per-class results, fold-specific hyperparameters, and paired predictions are in `experiments/evaluation_pilot/rhetorical_role_neighbor_interpolation.json`.

## Expanded reviewed-label experiment

The review set now has 117 usable sentence labels across 62 cases in five classes. A five-fold out-of-fold evaluation grouped by case compares frozen InLegalBERT features to text baselines. The three-sentence context window (previous, target, next) with a class-balanced LinearSVC achieved 65.0% accuracy, 55.5% balanced accuracy, 56.5% macro-F1, and 63.3% weighted-F1. On the same labels and folds, TF-IDF word/character context scored 56.4%, 39.8%, 41.2%, and 50.7%. The measured differences are +8.5 pp accuracy, +15.7 pp balanced accuracy, +15.3 pp macro-F1, and +12.6 pp weighted-F1. Context InLegalBERT also exceeded its target-sentence-only variant by +14.5 pp accuracy and +16.2 pp macro-F1.

These are exploratory results on curated, single-reviewed development labels. The third review round deliberately enriched issue-framing examples, and the set is not representative of natural class prevalence. `ARGUMENTS` F1 is only 0.10 (13 examples). The trained `models/inlegalbert_context_role_classifier.joblib` artifact is available with an inference wrapper, but the app API has not been wired to load it. Use predictions as assistive labels until a larger, double-reviewed evaluation confirms performance. Full metrics and per-example predictions: `experiments/evaluation_pilot/rhetorical_role_inlegalbert_context_cv.json`; summary: `experiments/evaluation_pilot/CURRENT_ALL_METRICS_SCORECARD.md`.

## Recommended path for stronger, defensible performance

The subsequent feature experiment retained the same folds and labels. The current wrapper augments context embeddings with local speech, question and disposition cues. It recognizes explicitly attributed party submissions unless the sentence contains a judicial assessment. Macro-F1 reached 0.606, compared with 0.565 for the original encoder and 0.588 with learned cues alone. Concatenating a second target-only embedding scored 0.561. The current scorecard records per-class tradeoffs and uncertainty.

- Have a second reviewer independently annotate these same examples, adjudicate disagreements, then add new cases with particular attention to `ARGUMENTS` and confusing boundaries such as `REASONING` vs `DECISION`. Keep new cases grouped by case and reserve the locked test set.
- Reconcile the project schema with the task before importing another dataset. Decide whether party arguments stay merged and whether out-of-scope sentences need `NONE`; do not map labels silently.
- After label definitions and adjudicated training labels are stable, benchmark an InLegalBERT sentence encoder with document position plus a BiLSTM/CRF or transformer-over-sentence-embeddings head. Use the existing local InLegalBERT checkpoint as the encoder. Tune only on development cases and retain the same locked case groups for final reporting.
- Re-test kNN interpolation on contextual InLegalBERT/BiLSTM sentence representations, as in the paper. The tested TF-IDF adaptation does not demonstrate a useful gain.

## Primary sources

- Nigam et al. (2025), [LegalSeg: Unlocking the Structure of Indian Legal Judgments Through Rhetorical Role Classification](https://aclanthology.org/2025.findings-naacl.63/), Findings of NAACL 2025. Reports expert-labeled Indian legal judgments and comparisons of hierarchical, contextual, sequence, and sentence-only systems.
- Santosh et al. (2024), [Mind Your Neighbours: Leveraging Analogous Instances for Rhetorical Role Labeling for Legal Documents](https://aclanthology.org/2024.lrec-main.987/), LREC-COLING 2024. Describes validation-tuned, similarity-weighted kNN interpolation and prototype methods on Indian legal-role datasets.
- Malik et al. (2022), [Semantic Segmentation of Legal Documents via Rhetorical Roles](https://aclanthology.org/2022.nllp-1.13/), NLLP 2022. Studies multi-task label-shift prediction as an auxiliary objective for document-level rhetorical-role segmentation.
- Sindhu et al. (2023), [NITK_LEGAL at SemEval-2023 Task 6](https://aclanthology.org/2023.semeval-1.160/), SemEval 2023. Describes a hierarchical BiLSTM-CRF system and handcrafted sentence features.
