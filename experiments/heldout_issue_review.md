# Issue-only held-out generation review

## Scope and limits

This is a preliminary issue-alignment review of the 30 records that passed the JSON/schema validator in `heldout_generations_issueonly.jsonl`. The remaining 43 of 73 records were truncated at the 512-token cap and are counted as generation-format failures; their partial issue text was not scored.

For each valid record, the generated `legal_issue` statements were compared with the supplied reference `legal_issue` statements. Ratings assess whether the generated issues capture the reference issues, not whether the reference is legally correct. The references are silver annotations. This review has not independently verified every point against the full judgment text and is not a formal gold-standard legal evaluation.

## Run-level results

- JSON/schema valid: 30/73 (41.1%).
- Truncated at token limit: 43/73 (58.9%).
- Generated issue objects in valid records: 78.
- Reference issue objects for those records: 104.
- Valid records with equal generated/reference issue counts: 9/30. Equal count does not imply issue alignment.
- Exact normalized text matches: 0. This is not a semantic accuracy measure because correct paraphrases need not match verbatim.
- Preliminary case review: 11 partial alignments; 19 material mismatches or contradictions; no case was judged fully aligned based on this comparison.

## Case-by-case preliminary review

| DOC_ID | Rating | Issue-alignment note |
|---|---|---|
| 105871119 | Material mismatch | Misses the reference issues about attestation under Section 63(c) and proof of the will; instead discusses testamentary gifts and mutation. |
| 118156411 | Partial | Captures the District Magistrate’s lack of jurisdiction over apportionment, but says civil-court referral requires consent, contrary to the reference’s mandatory statutory referral. |
| 120343307 | Partial | Touches on quantity variation and appellate restraint, but omits the contractual threshold questions and the plausible-view standard central to the references. |
| 12632048 | Material mismatch | Gives generic compensation-enhancement propositions; misses valuation using an industrial-plot exemplar and proof of fruit-tree income. |
| 129471751 | Partial | Captures last-seen and unreliable-witness themes, but omits the unlawful-assembly issue and the required procedure for proving prior-statement contradictions. |
| 134319399 | Material mismatch | Focuses on a tenant’s regrant of Watan land; the references concern appeal/revision procedure, tenancy protections, and statutory purchase rights. |
| 146327678 | Material mismatch | Repeats one proposition and frames quashing around whether a threat is established; the references state the grounds on which proceedings may be quashed. |
| 152941779 | Partial | Captures the pre-amendment limitation idea and lack of statutory review power, but omits the cancellation-deed timing and refund-interest issues. |
| 155202664 | Material mismatch | Misstates the title-based limitation rule and adds unrelated assertions about ownership proof, construction, and appeal delay. |
| 156708742 | Partial | Captures the effect of urbanization on pending rural-law proceedings and addresses possession, but omits the Article 142 relief issue. |
| 159125935 | Material mismatch | Misses the binding prior determination and the need to resolve legal complications before reapplying; adds unsupported assignment/extension propositions. |
| 159930938 | Material mismatch | Discusses notice and reasons for cancellation, while the references concern conditional industrial-plot allotment, genuine progress, and refund with interest. |
| 177898520 | Partial | Captures the interest-rate and compensation-reduction themes, but omits the consumer’s entitlement to refund rather than possession and overstates writ-court review. |
| 181884512 | Contradiction | Says a subsequent purchaser may challenge acquisition or lapse; the reference says the subsequent purchaser has no locus. |
| 182692120 | Material mismatch | Weakens the alternative-remedy rule and introduces public interest as a ground; misses exceptional fraud/collusion and extinguishment of redemption. |
| 198318320 | Contradiction | Says a later Supreme Court interpretation cannot reopen the earlier ruling; the reference says the later interpretation applies to the lapse question. |
| 35702503 | Material mismatch | Repeats generic review propositions and misstates the lis-pendens timing; omits the central specific-performance and limitation issues. |
| 3927172 | Partial | Recognizes differential compensation and an equality challenge, but substitutes different ownership categories and adds unsupported propositions. |
| 47340491 | Material mismatch | Uses denial of title as the limitation trigger; the reference applies Article 65 and focuses on when possession became adverse. |
| 52623507 | Contradiction | Says insufficient evidence can justify remand; the references say insufficiency alone does not justify remand when the appellate court can decide the case. |
| 57016366 | Material mismatch | Discusses recruitment and religious discrimination; the references concern dealership-applicant classification and fairness by a public-sector undertaking. |
| 59053192 | Partial | Captures the remand topic but duplicates the proposition and omits the narrow Section 37 review scope and why remand was unnecessary. |
| 59566351 | Contradiction | Reverses the reference’s sanction rule: the reference says sanction is not required for conduct outside official duty and refusal of sanction alone does not quash the complaint. |
| 7212530 | Partial | Captures Section 27 discovery evidence and the sufficiency of circumstantial evidence, but omits the acquittal-review standard and Section 8 conduct point. |
| 87272592 | Material mismatch | Repeats a vague penalty proposition and omits the statutory conditions for penalty under Section 271AAA. |
| 89463141 | Partial | Captures the deemed-conveyance stamp-duty issue, but omits credit for duty already paid and the rule on impounded instruments. |
| 9324039 | Material mismatch | Reframes a cheating/civil-dispute issue as forgery and repeats the generated proposition. |
| 95534391 | Material mismatch | Discusses the Prevention of Corruption Act, while the references concern cheating allegations arising from a sale agreement and misuse of criminal proceedings. |
| 95990979 | Partial | Captures co-owner authority and a power-of-attorney testimony issue, but reverses or misses the limitation-related reason specific performance may be denied. |
| 97646663 | Contradiction | Says delay may be condoned and the plan may accommodate contingent claims; the references treat deemed knowledge and substantial delay as grounds not to reopen the process. |

## Interpretation

Format validity improved from 12/73 in the earlier run to 30/73 in this run. The content review still shows frequent omissions, off-topic issues, duplicated propositions, and direct contradictions among the valid outputs. Do not report 30/73 as legal accuracy. Treat the review as a diagnostic comparison against silver references; use judgment-level human review before making legal-quality claims.
