"""Tokenize structured legal queries without counting boilerplate equally."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

TOKEN = re.compile(r"[a-z0-9]+")

# Remove only function words. Legal negation, provision numbers, and domain terms
# remain searchable because they can change the meaning of a legal issue.
QUERY_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "for",
    "as", "by", "at", "from", "with", "into", "this", "that", "these",
    "those", "what", "which", "who", "when", "where", "how", "would",
    "could", "should", "can", "did", "does", "do", "is", "are", "was",
    "were", "be", "been", "being", "has", "have", "had", "it", "its",
    "their", "his", "her", "they", "them", "we", "you", "i",
}

# Emphasize legal issues and statutory provisions. Facts, evidence, and party
# positions still contribute, while the natural-language question is a light cue.
FIELD_WEIGHTS = (
    ("issues_query", 3.0),
    ("statutes_query", 2.5),
    ("evidence_query", 1.5),
    ("facts_query", 1.25),
    ("arguments_query", 1.0),
    ("question_query", 0.75),
    ("case_context_query", 1.5),
)


def query_term_weights(query, *, mode: str = "field_weighted") -> dict[str, float]:
    """Return capped query term weights; fall back for legacy full_query callers.

    Terms repeated across multiple structured fields accumulate some weight,
    while repetition inside one field is capped so copied text cannot dominate.
    """
    if mode not in {"field_weighted", "full_query"}:
        raise ValueError("mode must be 'field_weighted' or 'full_query'")
    weighted: dict[str, float] = defaultdict(float)
    has_structured = False
    if mode == "field_weighted":
        for field, field_weight in FIELD_WEIGHTS:
            value = str(getattr(query, field, "") or "")
            if not value.strip():
                continue
            has_structured = True
            for term, count in Counter(TOKEN.findall(value.casefold())).items():
                if term not in QUERY_STOPWORDS:
                    weighted[term] += field_weight * min(count, 2)
    if not has_structured:
        for term, count in Counter(TOKEN.findall(str(getattr(query, "full_query", "")).casefold())).items():
            if term not in QUERY_STOPWORDS:
                weighted[term] += float(min(count, 2))
    return dict(weighted)
