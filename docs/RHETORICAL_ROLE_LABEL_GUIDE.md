# Rhetorical role labeling guide

Label the sentence by what it is doing in the court's opinion, using the surrounding sentences for context. Assign one primary role. Do not infer a role from a model prediction.

| Label | Use when the text is… | Do not use when… |
|---|---|---|
| `ARGUMENTS` | Attributing a submission, contention, or requested outcome to a party or counsel. | The court states its own analysis or conclusion. |
| `FACTS` | Describing events, evidence, procedural history, or findings about what happened. | The sentence states a legal rule, question, or court's application of law. |
| `ISSUE` | Framing the legal question or point the court must decide. | It is already analyzing or answering that question. |
| `REASONING` | Explaining legal rules, weighing evidence, applying law, or giving reasons. | It states only the final holding or operative order. |
| `DECISION` | Giving the court's holding, disposition, or operative relief/order. A concluding sentence belongs here only when it states the outcome. | It merely summarizes reasoning without stating the result. |

`JUDGMENT` names the whole court document, not a sentence-level class. If a sentence cannot be assigned confidently from its context, mark it `REVIEW_REQUIRED` and keep it out of scored gold labels until adjudicated.

For the final part of an opinion, label by function rather than location: a reasoned conclusion explaining why the law applies is `REASONING`; a sentence declaring who wins or what legal rule the Court adopts is `DECISION`; a final direction, remedy, dismissal, or costs order is `DECISION`. Do not create a separate `JUDGMENT` class for the document title or a separate `CONCLUSION` class that duplicates these functions.

For review, hide the existing `section` label and model predictions. Record a short reason for each corrected or ambiguous label. Silver heading labels and reviewer-authored labels must remain separately identified.
