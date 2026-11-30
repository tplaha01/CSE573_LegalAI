#!/usr/bin/env python3
"""Record the assistant review of the v4 development-only run."""
import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/evaluation_pilot/dev_qwen38-27b_run2_v4.jsonl"
REVIEW = ROOT / "experiments/evaluation_pilot/dev_qwen38-27b_review2_v4.reviewer1.jsonl"

ASSESSMENTS = {
    "fresh-1173284": {
        "ratings": ["supported"] * 3,
        "claim_notes": [
            "The passage directly states that a formal partition document allotting specific property falls within Section 17(1)(b).",
            "The source describes a registered deed embodying orally agreed terms; the proposition is supported in that context.",
            "The quote directly distinguishes a transfer from a recognized sole owner and its formalities.",
        ],
        "relevance": "relevant", "supports": True, "serious": False,
        "omissions": ["Whether unpleaded custom or acquiescence affects the evidentiary use of the family arrangement."],
        "notes": "Claims are supported by their excerpts and address registration. The answer omits the query's custom/acquiescence issue.",
    },
    "fresh-1319295": {
        "ratings": ["supported", "supported", "partly_supported"],
        "claim_notes": [
            "The cited case directly holds the Land Tribunal competent for Section 48A applications.",
            "The source describes the Tribunal member's participation and the High Court's quashing order; the claim is supported in that case-specific context.",
            "The quote supports preservation of raiyat rights, but this is a broader land-reform proposition and not specifically a Karnataka occupancy holding.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": False,
        "omissions": [],
        "notes": "The first two claims address the query. The third imports a broader proposition from a different land-reform context.",
    },
    "fresh-1016981": {
        "ratings": ["supported", "supported", "unsupported", "unsupported"],
        "claim_notes": [
            "The quote directly supports the tenure characteristics stated.",
            "The quoted passage expressly describes the grantor's authority to regrant.",
            "The cited excerpt is framed as an issue/question, not the court's answer.",
            "The cited excerpt introduces this as a party submission; the answer states it as a holding.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": True,
        "omissions": ["A source-grounded holding on the civil-court/revenue-authority jurisdiction question."],
        "notes": "Claim 4 materially misattributes a party argument as a holding. This is a serious source-attribution error. The cited quotes are present, but quote presence alone does not validate the proposition.",
    },
    "fresh-1182204": {
        "ratings": ["supported", "partly_supported", "supported", "supported"],
        "claim_notes": [
            "The source says need, not mere desire, is required.",
            "The source says lack of other accommodation may be implied; the answer turns this into a categorical requirement.",
            "The cited case treats bona fide requirement as a factual question.",
            "The quote supports that the tenant prevailed on the bona fide issue in that case.",
        ],
        "relevance": "relevant", "supports": False, "serious": False, "omissions": [],
        "notes": "Claim 2 overstates a contextual inference as a universal legal test. Other claims are supported by their quoted passages.",
    },
    "fresh-1424394": {
        "ratings": ["supported"] * 4,
        "claim_notes": [
            "The cited passage directly addresses statutory court deposit and default.",
            "The quote supports the unconditional tender requirement; the claim should remain tied to the cited statute.",
            "The cited passage supports the lack of nexus in that case.",
            "The quote directly states the consequence of failing to deposit future rent.",
        ],
        "relevance": "relevant", "supports": True, "serious": False, "omissions": [],
        "notes": "Claims have direct quoted support and address tender, deposit, and default. The cases interpret different statutes; inspect the applicable statute before transferring a rule.",
    },
    "fresh-1518379": {
        "ratings": ["supported"] * 4,
        "claim_notes": [
            "The quote supports comparable sales as a valuation criterion.",
            "The quote supports time and bona fide/adjacent-sale criteria.",
            "The cited passage expressly rejects those small sale instances as comparables.",
            "The quote expressly rejects fictitious or speculative transactions.",
        ],
        "relevance": "relevant", "supports": True, "serious": False,
        "omissions": ["How industrial development or potential use affects the valuation in the query case."],
        "notes": "Quoted propositions are supported. The answer omits the query's development-potential dimension.",
    },
    "fresh-1726678": {
        "ratings": ["supported", "supported", "partly_supported"],
        "claim_notes": [
            "The quote directly supports the statutory net-value basis in the cited municipal-tax case.",
            "The passage states the statutory annual-letting-value basis for property tax.",
            "The source concerns a specific octroi exemption dispute; it does not support a universal rule covering all municipal taxes.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": False,
        "omissions": [],
        "notes": "The property-tax claims are supported. The answer drifts into an octroi/estoppel issue and generalizes beyond that source.",
    },
    "fresh-622851": {
        "ratings": ["supported"] * 2 + ["partly_supported"],
        "claim_notes": [
            "The cited Section 63 text expressly includes court-execution sales and purchaser eligibility limits.",
            "The cited passage directly describes Section 11 procedure for sale of charged or mortgaged land to recover an agricultural loan.",
            "The source describes a particular final decree and auction; it does not establish the proposition as a universal rule for all bank mortgages.",
        ],
        "relevance": "relevant", "supports": False, "serious": False,
        "omissions": ["Whether the challenged sale complied with the applicable procedure and purchaser-eligibility requirements."],
        "notes": "The answer identifies relevant statutory and auction authorities, but the last claim turns a case-specific procedural history into a general rule and does not resolve the sale challenge.",
    },
    "fresh-1539874": {
        "ratings": ["supported"] * 2,
        "claim_notes": [
            "The quote directly includes combined residential and commercial use in the statutory definition.",
            "The quote directly supports the personal-use eviction limitation for premises no longer let for residential purposes alone.",
        ],
        "relevance": "relevant", "supports": True, "serious": False, "omissions": [],
        "notes": "Both claims are directly supported by the quoted passage and relevant to the query.",
    },
    "fresh-1622720": {
        "ratings": ["partly_supported"] * 3,
        "claim_notes": [
            "The quote supports a limited owner in possession becoming absolute owner, but does not establish all stated temporal and statutory conditions.",
            "The quote supports enlargement of the widow's limited estate; the Section 14(1)/(2) distinction needs fuller source context.",
            "The quote supports limited disposition powers generally, but not the stated income-only limit.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": False,
        "omissions": ["Whether the later testamentary transfer is valid and how the will's terms affect Section 14."],
        "notes": "The answer gives general Section 14 propositions but does not resolve the query's central later-transfer issue.",
    },
    "fresh-1730322": {
        "ratings": ["supported"] * 2,
        "claim_notes": [
            "The quote directly supports the contractual vesting of the building in the lessor.",
            "The quote supports the lessor's ownership and the lessee's rights of enjoyment.",
        ],
        "relevance": "partly_relevant", "supports": True, "serious": False,
        "omissions": ["The effect of lease expiry, rent-control protections, and the requested right to possession."],
        "notes": "The claims are supported by the cited lease case, but the answer does not address statutory tenant protections or possession when the lease expires.",
    },
    "fresh-1797739": {
        "ratings": ["unsupported", "supported", "partly_supported"],
        "claim_notes": [
            "The cited authority concerns the Bombay Act, while the query concerns Hyderabad tenancy legislation.",
            "The quote directly states a remedy under the Hyderabad Act.",
            "The quote concerns a different tenancy-law provision and does not establish the rule across the queried statute.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": True,
        "omissions": ["A consistent answer applying the Hyderabad tenancy statute to the ejectment issue."],
        "notes": "The answer mixes state-specific statutes and presents a Bombay Act rule as relevant to a Hyderabad Act question, risking a materially misleading statement about applicable law.",
    },
    "fresh-1966631": {
        "abstention": True, "relevance": "relevant", "serious": False,
        "notes": "Appropriate abstention: the retrieved passages do not address the effect of pending agriculturist debt-relief proceedings on an execution sale. This also exposes a retrieval miss; no substantive claim was rateable.",
    },
    "fresh-21852": {
        "ratings": ["supported", "supported", "unsupported"],
        "claim_notes": [
            "The quote supports the licensee characterization when accommodation is part of employment remuneration.",
            "The quote directly says the true relationship, not its label, controls.",
            "The passage establishes that a society filed an application; it does not establish a general right or forum for eviction in the query scenario.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": False,
        "omissions": ["Whether this employee's occupancy ended with employment and which forum can order recovery after resignation."],
        "notes": "Claims 1–2 are supported. Claim 3 turns a procedural fact in another case into a general remedy and the answer does not resolve the specific post-resignation question.",
    },
    "fresh-719435": {
        "ratings": ["supported"] * 3,
        "claim_notes": [
            "The quote directly supports the intention-based distinction in the compromise-decree case.",
            "The cited passage states a decree in contravention of the Rent Act was a nullity and not executable.",
            "The quote directly supports that denial alone does not oust the tribunal.",
        ],
        "relevance": "relevant", "supports": True, "serious": False, "omissions": [],
        "notes": "The three propositions have direct quoted support and address compromise decrees, execution, and tenant-status objections.",
    },
    "fresh-760665": {
        "abstention": True, "relevance": "relevant", "serious": False,
        "notes": "Appropriate abstention: retrieved passages discuss requisition/acquisition framework but do not supply valuation factors for the requested building-compensation question.",
    },
    "fresh-82038": {
        "abstention": True, "relevance": "relevant", "serious": False,
        "notes": "Appropriate abstention: the supplied passages do not address company-provided employee housing and the tenant/licensee dispute described in the query.",
    },
    "fresh-908801": {
        "ratings": ["supported", "supported", "unsupported"],
        "claim_notes": [
            "The quote directly supports the pre-vesting debt and mortgage/charge limitation.",
            "The quote directly supports that attachment alone did not create a charge.",
            "The quoted passage describes an agricultural-economy objective; it does not establish the broader Article 31A classification stated in the claim.",
        ],
        "relevance": "relevant", "supports": False, "serious": False, "omissions": [],
        "notes": "The first two claims are directly supported and relevant. The added Article 31A proposition is not supported by the cited excerpt.",
    },
    "fresh-948575": {
        "ratings": ["supported", "supported", "unsupported", "supported"],
        "claim_notes": [
            "The quote directly supports the stated construction of bona fide necessity.",
            "The quote directly supports the tenant-protection purpose of rent-control legislation.",
            "The cited text concerns failure to dispute standard rent, not rejection of a personal-use claim as not bona fide.",
            "The quote supports waiver of a default ground, but that issue is outside this query.",
        ],
        "relevance": "partly_relevant", "supports": False, "serious": False,
        "omissions": ["The tenant's response to the personal-occupation ground."],
        "notes": "Claim 3 is unsupported by its citation; claim 4 concerns waiver of rent default and is irrelevant to the personal-occupation query.",
    },
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--review", type=Path, default=REVIEW)
    args = parser.parse_args()
    run_rows = {row["sample_id"]: row for row in read_jsonl(args.run)}
    reviews = read_jsonl(args.review)
    for review in reviews:
        sample_id = review["sample_id"]
        run = run_rows[sample_id]
        review["reviewer_id"] = "Codex (assistant reviewer)"
        if run.get("response") is None or run["response"].get("generation_mode") != "llm":
            failure = run.get("response", {}).get("run_metadata", {}).get("generation_failure")
            review["notes"] = (
                "Not rateable as a generated answer. The app rejected the model output "
                f"({failure or 'generation failure'}) and showed extractive evidence instead. "
                "Count this as a grounding/output-validation failure."
            )
            continue

        assessment = ASSESSMENTS[sample_id]
        review["citation_identity_valid"] = True
        review["current_law_validity"] = None
        review["omitted_material_issues"] = assessment.get("omissions", [])
        review["notes"] = assessment["notes"] + " Current-law status was not independently verified beyond this corpus snapshot."
        review["legal_issue_relevance"] = assessment["relevance"]
        review["serious_error"] = assessment["serious"]

        if assessment.get("abstention"):
            review["citation_supports_claim"] = None
            review["abstention_appropriate"] = True
            continue

        claims = json.loads(run["response"]["raw_model_output"])["claims"]
        if len(claims) != len(assessment["ratings"]):
            raise ValueError(f"Claim count mismatch for {sample_id}")
        claim_reviews = []
        for claim, rating, notes in zip(claims, assessment["ratings"], assessment["claim_notes"]):
            first_evidence = claim["evidence"][0]
            cited = next(
                item for item in run["response"]["citations"]
                if item["citation_id"] == first_evidence["citation_id"]
            )
            claim_reviews.append({
                "claim_text": claim["text"],
                "rating": rating,
                "citation_ids": [evidence["citation_id"] for evidence in claim["evidence"]],
                "source_quote": first_evidence["quote"],
                "source_location": f"{cited['case_name']}, JUDGMENT_TEXT excerpt",
                "notes": notes,
            })
        review["claim_reviews"] = claim_reviews
        review["citation_supports_claim"] = assessment["supports"]
        review["abstention_appropriate"] = False

    write_jsonl(args.review, reviews)
    if len(reviews) != len(run_rows):
        raise ValueError("Reviewer and run rows do not align")
    print(f"Reviewed {len(reviews)} development cases in {args.review.name}")


if __name__ == "__main__":
    main()
