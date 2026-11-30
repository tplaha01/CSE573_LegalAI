"""Surface evidence for rhetorical function, shared by training and prediction."""
import re

import numpy as np

# Each cue is a separate feature so the supervised head can learn its strength.
CUES = [re.compile(pattern, re.I) for pattern in (
    r"\b(?:submit(?:s|ted)?|submissions?|contend(?:s|ed)?|contentions?|argu(?:es|ed|ment)|urged|pleaded)\b",
    r"\b(?:learned counsel|counsel for|on behalf of|according to the (?:appellant|respondent))\b",
    r"\b(?:whether|question (?:is|of law|arises)|issue (?:is|arises)|for consideration)\b",
    r"\?",
    r"\b(?:we (?:allow|dismiss|direct|order)|hereby|accordingly|no order as to costs)\b",
    r"\b(?:appeals?|petitions?|orders?|judgment)\b.{0,48}\b(?:allowed|dismissed|set aside|quashed|remanded|disposed of)\b",
    r"\b(?:filed|instituted|purchased|executed|registered|acquired|entered into|sold|issued notice)\b",
    r"\b(?:19|20)\d{2}\b",
    r"\b(?:in our (?:view|opinion)|it follows|therefore|thus|in the light of|settled law|we find)\b",
    r"\b(?:section|article|provision|statute|principle)\b",
)]


def augment(features, contexts):
    rows = []
    for context in contexts:
        previous, _, remainder = context.partition(" Target sentence: ")
        target, _, following = remainder.partition(" Next sentence: ")
        rows.append([weight * bool(cue.search(text))
                     for text, weight in ((target, 3.0), (previous, 1.0), (following, 1.0))
                     for cue in CUES])
    return np.column_stack((features, np.asarray(rows, dtype=np.float32)))


# In direct reports of advocacy the speaker is explicit. Distinguish these
# from judicial assessments such as "we reject counsel's submission".
PARTY_REPORT = re.compile(
    r"\b(?:counsel|advocate|appellants?|respondents?|petitioners?|plaintiffs?|defendants?)\b"
    r"[^.!?;]{0,85}?\b(?:submits?|submitted|contends?|contended|argues?|argued|urged)\b"
    r"|\b(?:submitted|contended|urged|argued)\s+(?:by|on behalf of)\b", re.I)
JUDICIAL_ASSESSMENT = re.compile(
    r"\b(?:we|court)\s+(?:cannot|accept|reject|agree|disagree|find|hold|held|consider)\b", re.I)


def resolve_role(sentence, predicted):
    if PARTY_REPORT.search(sentence) and not JUDICIAL_ASSESSMENT.search(sentence):
        return "ARGUMENTS"
    return str(predicted)
