#!/usr/bin/env python3
"""Refine the one-reviewer development issue annotations from party arguments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "experiments/evaluation_pilot/issue_gold_annotations.dev_single_review.jsonl"

REFINEMENTS = {
    "fresh-1448438": [
        "Whether Article 276(2)'s annual ceiling applies to the circumstances-and-property levy.",
        "Whether the Article 276(2) proviso preserves a pre-Constitution levy despite the annual ceiling.",
        "Whether the State may combine multiple legislative tax entries to impose a consolidated levy that would otherwise exceed Article 276(2)'s ceiling.",
        "Whether the State may artificially define circumstances or property-tax terms to reach income taxation beyond its legislative competence.",
        "Whether the pith-and-substance doctrine can sustain the circumstances-and-property levy when it is not incidental to the professions-tax power.",
    ],
    "fresh-1182204": [
        "Whether the High Court's revisional jurisdiction under section 15(5) extends to propriety as well as legality of the appellate authority's order.",
        "Whether the High Court and appellate authority made material factual errors or mechanically adopted faulty reasoning when assessing the evidence.",
        "Whether the landlady's bona fide need for personal occupation was established on a reasonable assessment of the evidence.",
        "Whether evidence that the landlady faced eviction from her own rented home should be admitted under Order 41 Rule 27 CPC to support her claimed need.",
    ],
    "fresh-760665": [
        "Whether fair compensation for the requisitioned building should be assessed by the notional fair rent of a hypothetical tenant, without temporary rent-control restrictions.",
        "Whether the High Court erred by averaging rents from nearby premises and disregarding expert valuation evidence, including floor-specific rates.",
        "Whether the building's potential use should be considered when determining compensation.",
    ],
    "fresh-908801": [
        "Whether the decree under the Encumbered Estates Act may be executed against bhumidhari rights created after the decree under the Abolition Act, or whether those new rights are protected from attachment and sale.",
        "Whether sections 19 and 24 require the bhumidhari rights themselves to be separately named in the decree/report, or whether reporting the nature and extent of the property is sufficient; whether creditors are limited to abolition compensation.",
        "Whether the execution decree reaches trees/groves on the scheduled land, including whether they were covered by the decree and remained the appellants' property.",
    ],
    "fresh-1319295": [
        "Whether the Land Tribunal's occupancy order was prima facie illegal and could be challenged in the later writ proceeding.",
        "Whether remitting the challenge to the Tribunal or High Court without bringing the deceased applicant's legal representatives into the proceeding violated natural justice or caused prejudice.",
    ],
    "fresh-1173284": [
        "Whether a mother was entitled to a share equal to a son on partition under the applicable Mitakshara law.",
        "Whether the partition was invalid because it allotted the mother no share to which she was legally entitled.",
        "Whether signing the partition document and delaying a challenge established acquiescence or relinquishment of the mother's share.",
        "Whether acquiescence or relinquishment could be relied on when it had not been pleaded and no trial issue had been framed on it.",
    ],
    "fresh-21852": [
        "Whether the employee occupied the company-leased flat as the company's licensee or as a tenant in his own right, and how that status affects the company's section 630 Companies Act recovery claim.",
        "Whether the High Court correctly applied the cited section 630 precedent where the parties disputed the employee's and company's rights in the flat.",
        "Whether the company's section 630 complaint was properly instituted through its authorized officer and whether any alleged authorization irregularity caused a failure of justice.",
    ],
}


def main():
    rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if row["sample_id"] in REFINEMENTS:
            row["gold_issues"] = REFINEMENTS[row["sample_id"]]
            row["notes"] += " Issue list refined after separating distinct party-contentions."
    PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"Updated {len(REFINEMENTS)} case annotations in {PATH}")


if __name__ == "__main__":
    main()
