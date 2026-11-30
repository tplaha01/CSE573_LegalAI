#!/usr/bin/env python3
"""Record blind source review decisions for round-two role samples."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
REVIEW = PILOT / "rhetorical_role_blind_review_round2.jsonl"
KEY = PILOT / "rhetorical_role_blind_review_round2_key.jsonl"
OUT = PILOT / "rhetorical_role_blind_review_round2.jsonl"
SUMMARY = PILOT / "rhetorical_role_blind_review_round2_summary.json"

# Decisions below are based on the presented sentence and surrounding text;
# the silver key and classifier predictions were not consulted.
LABELS = {
    "1136921_sf417ce75a8ef2331": ("REASONING", "high", "Summarizes and applies prior contract-limitation decisions."),
    "1136921_s80f2fb26f86a11dc": ("DECISION", "high", "Allows appeals, sets aside High Court judgment, and affirms trial decree."),
    "130733451_sfbbbd282b9860409": ("REASONING", "high", "Court's own appraisal of evidence and conclusion on conviction."),
    "130733451_s98f89197fb8edf4c": ("REASONING", "high", "Interprets the statutory meaning of gratification."),
    "12846086_sad4f333f03fca330": ("DECISION", "high", "Sets aside specified orders and abatement."),
    "12846086_scb939417edfd8943": ("REASONING", "high", "States the Court's standard for condoning delay and abatement."),
    "12846086_s36080c682b30b7d9": ("REASONING", "medium", "Introduces and quotes a prior legal proposition applied in analysis."),
    "1351797_sab28cabb8b45ca22": ("DECISION", "high", "Allows appeals and makes an operative costs order."),
    "1351797_sd8a3dae2f025d83e": ("ARGUMENTS", "high", "Attributes a legal contention to Mr. Nariman."),
    "643909_se657e7e9fa39b038": ("REASONING", "high", "Sets out statutory powers relevant to the Court's analysis."),
    "643909_s4ef1c731db418c53": ("FACTS", "high", "Reports the company's procedural history and party status."),
    "739751_s25f0bc6f694b4489": ("REASONING", "high", "Quotes statutory revision powers relevant to the legal analysis."),
    "739751_scf4f9ba8718c2ad7": ("REVIEW_REQUIRED", "low", "OCR fragment and citation alone do not identify the sentence's function."),
    "42885821_s0400ec5c9a892469": ("REASONING", "high", "Explains the constitutional meaning and reach of deprivation under Article 300-A."),
    "42885821_s3c6927fd8f47f761": ("REASONING", "high", "Uses a historical legal precedent to explain the doctrine of necessity."),
    "45932283_s75b0844010756506": ("REASONING", "medium", "Concludes discussion with a legal dictum about counsel's duty."),
    "527065_s3b105afde06dc89c": ("DECISION", "high", "Declares the Act invalid; states the outcome."),
    "527065_s8a755800590c29be": ("ARGUMENTS", "high", "Presents counsel's submission that the Act violates Article 26(c)."),
    "1338872_s997b478e16a69b65": ("REASONING", "high", "Applies prior decisions to conclude the municipality's valuation authority is limited."),
    "1338872_s9e653b92ca5c98f9": ("REASONING", "medium", "Interprets the phrase to let as part of statutory valuation analysis."),
    "1446894_s38be24d554d2c882": ("REASONING", "medium", "Summarizes a precedent's legal holding as part of the Court's analysis."),
    "123036_s7e112fa4590c4a1b": ("DECISION", "high", "Rejects interference and dismisses the appeal."),
    "123036_s90dff9a41a54f897": ("DECISION", "high", "Dismisses appeal and issues costs direction."),
    "1336616_sc700c0e633b9cf2c": ("REASONING", "high", "Explains statutory terms and the Court's reasoning on tariff regulation."),
    "1114841_sc5d12235efe9597c": ("FACTS", "high", "Describes factory occupancy and tax-demand notice chronology."),
    "1114841_s7c00f41bf063b094": ("FACTS", "medium", "Procedural caption identifies the appeal and challenged High Court order."),
    "179507118_s847ae664df9a9b93": ("ISSUE", "medium", "Frames a factual question for determination."),
    "226270_s1de4e80901eb4775": ("REASONING", "high", "States a precedent-based rule on taking possession."),
    "226270_s6dbd0b5d861b986c": ("ARGUMENTS", "high", "Explicitly attributes the constructive-res-judicata point to the Attorney General."),
    "471083_sa2a357be11bf42b1": ("REASONING", "high", "Applies the evidentiary standard to whether motive was established."),
    "137645444_s6dedd978b23ee004": ("REASONING", "high", "Court evaluates the plaintiff's failure to produce a registered document."),
    "159930938_se3d01dff95b7562e": ("FACTS", "high", "Describes the consumer forum's order and procedural history."),
    "666909_s16fef5f3e1aa00ba": ("REASONING", "high", "Explains why the opposing statutory interpretation overlooks the required proof."),
    "666909_s817060d3ceb93a02": ("REASONING", "high", "Court applies waiver and contract-timing principles to the case."),
    "622430_s1d92eea5cc6bf5a0": ("REASONING", "high", "Court weighs procedural conduct and applies its discretionary standard."),
    "92780964_s03949cb389e843dc": ("FACTS", "high", "Reports the application, trial-court order, and subsequent revision history."),
    "44789_s81b61d6e870d42b6": ("DECISION", "high", "Operative disposition: appeals dismissed."),
    "167236031_sc02a990f5c85a32c": ("FACTS", "high", "Describes an earlier suit and the lower-court decree history."),
    "199223138_sc72daa2ec71b8b82": ("REVIEW_REQUIRED", "low", "Judicial signatures and date are document metadata, not a sentence-level role."),
}


def main():
    rows = [json.loads(line) for line in REVIEW.read_text(encoding="utf-8").splitlines() if line.strip()]
    key = {row["sample_id"]: row["silver_role"] for row in (json.loads(line) for line in KEY.read_text(encoding="utf-8").splitlines() if line.strip())}
    if {row["sample_id"] for row in rows} != set(LABELS):
        raise ValueError("Round-two sample IDs differ from the blind review mapping.")
    matrix = Counter()
    disagreements = []
    valid = 0
    for row in rows:
        role, confidence, note = LABELS[row["sample_id"]]
        row.update(reviewed_role=role, confidence=confidence, review_note=note)
        if role == "REVIEW_REQUIRED":
            row["review_status"] = "review_required"
            continue
        row["review_status"] = "reviewed_blind_to_silver_and_model_outputs"
        valid += 1
        silver = key[row["sample_id"]]
        matrix[(silver, role)] += 1
        if silver != role:
            disagreements.append({"sample_id": row["sample_id"], "silver_role": silver, "reviewed_role": role, "note": note})
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "reviewer_id": "Codex",
        "blinded_to": ["silver labels", "model predictions"],
        "reviewed_cases": len({row["doc_id"] for row in rows}),
        "candidate_sentences": len(rows), "valid_reviewed_sentences": valid,
        "review_required_count": len(rows) - valid,
        "silver_agreement_on_valid_reviewed": sum(matrix[(label, label)] for label in ("ARGUMENTS", "DECISION", "FACTS", "ISSUE", "REASONING")) / valid,
        "reviewed_label_counts": dict(Counter(LABELS[row["sample_id"]][0] for row in rows if LABELS[row["sample_id"]][0] != "REVIEW_REQUIRED")),
        "silver_disagreements": disagreements,
        "locked_case_overlap": 0,
        "interpretation": "Single-reviewer blind source review, not independent gold adjudication. REVIEW_REQUIRED snippets remain excluded from classification scoring and training.",
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
