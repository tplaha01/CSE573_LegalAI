"""Dataset-backed lexical passage retrieval (stdlib only)."""
import json
import math
import os
import re
import csv
import sys
import hashlib
from datetime import date, datetime
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from app.schemas import LegalQuery, Passage
from app.services.retriever import Retriever
from app.services.query_terms import query_term_weights

TOKEN = re.compile(r"[a-z0-9]+")
MOJIBAKE_MARKERS = ("Ã", "Â", "â", "ð")
MATCH_STOPWORDS = {
    "a", "about", "above", "after", "against", "and", "any", "are", "as", "at", "be", "been", "before",
    "between", "by", "case", "cases", "court", "courts", "decision", "decisions", "did", "discussing", "do",
    "does", "for", "from", "find", "have", "how", "in", "into", "is", "it", "judgment", "judgments", "land",
    "legal", "may", "of", "on", "or", "prior", "property", "relevant", "should", "supreme", "that", "the",
    "their", "this", "to", "under", "was", "what", "when", "which", "with", "would", "your", "facts", "issue",
    "issues", "claims", "claim", "considered", "question", "has", "who",
}


def _tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def _repair_common_mojibake(value: str) -> str:
    """Repair common UTF-8 text that was decoded once as Latin-1/Windows-1252."""
    text = str(value or "")
    for _ in range(2):
        if not any(marker in text for marker in MOJIBAKE_MARKERS):
            break
        before = sum(text.count(marker) for marker in MOJIBAKE_MARKERS)
        repaired_text = text
        for encoding in ("latin-1", "cp1252"):
            try:
                candidate = text.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            after = sum(candidate.count(marker) for marker in MOJIBAKE_MARKERS)
            if after < before:
                repaired_text = candidate
                break
        if repaired_text == text:
            break
        text = repaired_text
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)


def _decision_date(value: str):
    text = str(value or "")
    for pattern in (r"\bon\s+(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})", r"\b(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})\b"):
        match = re.search(pattern, text, re.I)
        if match:
            for fmt in ("%d %B, %Y", "%d %B %Y", "%d %b, %Y", "%d %b %Y"):
                try:
                    return datetime.strptime(match.group(1), fmt).date()
                except ValueError:
                    pass
    match = re.search(r"\b((?:19|20)\d{2})\b", text)
    if match:
        return date(int(match.group(1)), 12, 31)
    return None


def _first(row: dict, *keys: str, default=""):
    return next((row[k] for k in keys if row.get(k) not in (None, "")), default)


def _sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_title(row: dict, text: str | None = None):
    text = str(row.get("text") or "") if text is None else text
    title = str(_first(row, "title", "case_name", "case_title") or "").strip()
    if title:
        return title
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    title = lines[0]
    if (
        len(lines) > 1
        and re.search(r"\bon(?:\s+\d{1,2}(?:\s+[A-Za-z]+)?[,]?)?$", title, re.I)
        and re.fullmatch(r"(?:(?:\d{1,2}\s+)?[A-Za-z]+,?\s+)?(?:19|20)\d{2}", lines[1], re.I)
    ):
        title = f"{title} {lines[1]}"
    return title


def _exact_date(value: str):
    text = str(value or "").strip()
    iso = re.search(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b", text)
    if iso:
        try:
            return date.fromisoformat(iso.group(1))
        except ValueError:
            return None
    numeric = re.search(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b", text)
    if numeric:
        try:
            return date(int(numeric.group(3)), int(numeric.group(2)), int(numeric.group(1)))
        except ValueError:
            return None
    day_month = re.search(r"\b(\d{1,2}\s+[A-Za-z]+,?\s+((?:19|20)\d{2}))\b", text)
    if day_month:
        for fmt in ("%d %B, %Y", "%d %B %Y", "%d %b, %Y", "%d %b %Y"):
            try:
                return datetime.strptime(day_month.group(1), fmt).date()
            except ValueError:
                pass
    return None


def _row_decision_metadata(row: dict):
    """Return (date, source, conflict); conflicting dates fail closed."""
    text = str(row.get("text") or "")
    title = _row_title(row, text)
    exact_dates = []
    year_values = []
    for key in ("decision_date", "date", "judgment_date", "date_of_decision"):
        raw = str(row.get(key) or "").strip()
        if raw:
            parsed = _exact_date(raw)
            if parsed:
                exact_dates.append((parsed, key))
            elif re.fullmatch(r"(?:19|20)\d{2}", raw):
                year_values.append(int(raw))
    title_date = _exact_date(title)
    if title_date:
        exact_dates.append((title_date, "case_title"))
    header_date = re.search(
        r"DATE\s+OF\s+JUDGMENT\s*:?\s*(\d{1,2})/(\d{1,2})/(\d{4})",
        text,
        re.I,
    )
    if header_date:
        try:
            exact_dates.append((date(int(header_date.group(3)), int(header_date.group(2)), int(header_date.group(1))), "judgment_header"))
        except ValueError:
            pass
    for key in ("year", "decision_year", "case_year", "title_year"):
        raw_year = str(row.get(key) or "").strip()
        if re.fullmatch(r"(?:19|20)\d{2}", raw_year):
            year_values.append(int(raw_year))

    exact_values = {value for value, _ in exact_dates}
    distinct_years = set(year_values)
    conflict = len(exact_values) > 1 or len(distinct_years) > 1
    if exact_values and distinct_years and any(value.year not in distinct_years for value in exact_values):
        conflict = True
    if conflict:
        return None, "conflicting_metadata", True
    if exact_dates:
        return exact_dates[0][0], exact_dates[0][1], False
    if len(distinct_years) == 1:
        return date(next(iter(distinct_years)), 12, 31), "year_metadata", False
    return None, "unknown", False


def _row_decision_date(row: dict):
    return _row_decision_metadata(row)[0]


def _split_passage(text: str, max_chars: int = 1200):
    """Keep evidence snippets readable and retain paragraph boundaries when possible."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    result, current = [], ""
    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            sentence_cut = max(
                paragraph.rfind(". ", 0, max_chars),
                paragraph.rfind("? ", 0, max_chars),
                paragraph.rfind("! ", 0, max_chars),
            )
            cut = sentence_cut + 1 if sentence_cut >= max_chars // 2 else paragraph.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                result.append(current)
                current = ""
            result.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if current and len(current) + len(paragraph) + 2 > max_chars:
            result.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}".strip()
    if current:
        result.append(current)
    return result


def load_passages(path: Path, limit: int | None = None) -> list[Passage]:
    """Load the supplied land-dispute JSONL without assuming every row is valid."""
    passages = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if limit and len(passages) >= limit:
                break
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            doc_id = str(_first(row, "doc_id", "case_id", "id")).strip()
            title = str(_first(row, "title", "case_name", "case_title", default=f"Case {doc_id}"))
            # Court-authored fields are retrieval material for precedent cases,
            # never query material in the held-out case path.
            sections = [(key, row.get(key)) for key in ("facts", "issues", "analysis_of_the_law", "precedent_analysis", "courts_reasoning", "conclusion", "text")]
            # The supplied sections.jsonl may wrap the content in a sections object.
            nested = row.get("sections")
            if isinstance(nested, dict):
                sections.extend((key, value) for key, value in nested.items())
            if not doc_id:
                continue
            decision_date, decision_date_source, decision_date_conflict = _row_decision_metadata(row)
            for section, raw in sections:
                if isinstance(raw, str) and len(raw.strip()) >= 40:
                    for part_no, snippet in enumerate(_split_passage(raw.strip()), 1):
                        passages.append(Passage(
                            chunk_id=f"{doc_id}:{section}:{part_no}", doc_id=doc_id,
                            case_name=title,
                            source_url=_first(row, "url", "source_url", default=None),
                            decision_date=decision_date,
                            decision_date_source=decision_date_source,
                            decision_date_conflict=decision_date_conflict,
                            section=section.upper(), text=snippet,
                        ))
        return passages


def load_case_records(path: Path) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ident = str(_first(row, "doc_id", "case_id", "id")).replace("case_", "").strip()
            if ident:
                records[ident] = row
    return records


def load_csv_passages(path: Path, limit: int | None = None) -> list[Passage]:
    """Load the TA's flat case_years_with_text.csv export."""
    # Judgment bodies can be much larger than csv's 128 KiB default field cap.
    field_limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(field_limit)
            break
        except OverflowError:
            field_limit //= 10
    results = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row_no, row in enumerate(csv.DictReader(stream), 1):
            if limit and len(results) >= limit:
                break
            if row.get("text_status", "ok").lower() not in {"ok", "success", ""}:
                continue
            doc_id = str(row.get("doc_id", "")).strip()
            text = _repair_common_mojibake((row.get("text") or "").strip())
            if not doc_id or len(text) < 40:
                continue
            title = _repair_common_mojibake(_row_title(row, text) or f"Case {doc_id}")
            source_url = row.get("url") or (
                f"https://indiankanoon.org/doc/{doc_id}/" if doc_id.isdigit() else None
            )
            decision_date, decision_date_source, decision_date_conflict = _row_decision_metadata(row)
            for part_no, snippet in enumerate(_split_passage(text), 1):
                results.append(Passage(
                    chunk_id=f"{doc_id}:TEXT:{part_no}", doc_id=doc_id,
                    case_name=title, source_url=source_url,
                    decision_date=decision_date,
                    decision_date_source=decision_date_source,
                    decision_date_conflict=decision_date_conflict,
                    text=snippet,
                    section="JUDGMENT_TEXT",
                ))
    return results


class DatasetRetriever(Retriever):
    def __init__(self, passages: Iterable[Passage], records=None, corpus_kind="unknown", source_path=None, corpus_sha256=None, query_mode="field_weighted"):
        self.passages = list(passages)
        self.records = records or {}
        self.corpus_kind = corpus_kind
        self.source_path = str(source_path) if source_path else None
        self.corpus_sha256 = corpus_sha256
        self.query_mode = query_mode
        self.date_conflicted_cases = len({p.doc_id for p in self.passages if p.decision_date_conflict})
        self.undated_cases = len({p.doc_id for p in self.passages if not p.decision_date and not p.decision_date_conflict})
        self.document_frequency = Counter()
        self.lengths = []
        self.postings = defaultdict(list)
        for index, passage in enumerate(self.passages):
            counts = Counter(_tokens(passage.text))
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.document_frequency[term] += 1
                self.postings[term].append((index, count))
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))

    def _retrieve(self, query: LegalQuery, top_k: int = 5, doc_ids: set[str] | None = None, max_per_case: int = 1) -> list[Passage]:
        terms = query_term_weights(query, mode=self.query_mode)
        scores = defaultdict(float)
        matched_terms = defaultdict(list)
        total = len(self.passages)
        cutoff = None
        if query.query_date:
            try:
                cutoff = date.fromisoformat(query.query_date)
            except (TypeError, ValueError):
                pass
        for term, query_weight in terms.items():
            df = self.document_frequency.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for index, tf in self.postings[term]:
                passage = self.passages[index]
                if doc_ids is not None and passage.doc_id not in doc_ids:
                    continue
                if query.query_doc_id and passage.doc_id == query.query_doc_id:
                    continue
                if cutoff:
                    case_date = (
                        None
                        if passage.decision_date_conflict
                        else passage.decision_date or _decision_date(passage.case_name)
                    )
                    # Unknown dates cannot prove historical eligibility.
                    if not case_date or case_date >= cutoff:
                        continue
                matched_terms[index].append(term)
                length = self.lengths[index]
                denom = tf + 1.2 * (1 - 0.75 + 0.75 * length / max(1, self.average_length))
                scores[index] += query_weight * idf * tf * 2.2 / denom
        # Primary retrieval selects one best passage per case. Targeted
        # context retrieval can request several distinct passages per case.
        ranked_by_case = defaultdict(list)
        for index, score in scores.items():
            passage = self.passages[index]
            if score <= 0:
                continue
            ranked_by_case[passage.doc_id].append((score, index))

        selected = []
        for doc_id, ranked in ranked_by_case.items():
            selected.extend(sorted(ranked, key=lambda item: item[0], reverse=True)[:max(1, max_per_case)])
        ranked_cases = sorted(selected, key=lambda item: item[0], reverse=True)
        output = []
        for score, index in ranked_cases[:top_k]:
            passage = self.passages[index]
            terms = sorted(
                {term for term in matched_terms[index] if term not in MATCH_STOPWORDS},
                key=lambda term: self.document_frequency.get(term, total),
            )[:6]
            output.append(passage.model_copy(update={
            "lexical_score": round(score, 5), "combined_score": round(score, 5),
            "relevance_reasons": ["Matched wording: " + ", ".join(terms)] if terms else ["Retrieved by wording overlap"],
            }))
            if len(output) >= top_k:
                break
        return output

    def retrieve(self, query: LegalQuery, top_k: int = 5) -> list[Passage]:
        return self._retrieve(query, top_k)

    def retrieve_for_doc_ids(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 1) -> list[Passage]:
        return self._retrieve(query, max(1, len(doc_ids) * top_k_per_doc), doc_ids, max_per_case=top_k_per_doc)

    def retrieve_case_context(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 1) -> list[Passage]:
        return self.retrieve_for_doc_ids(query, doc_ids, top_k_per_doc)


def configured_retriever():
    configured = os.getenv("LEGAL_AI_CORPUS_FILE") or os.getenv("LEGAL_AI_LAND_JSONL")
    allow_annotation_corpus = os.getenv(
        "LEGAL_AI_ALLOW_ANNOTATION_CORPUS", "false"
    ).strip().lower() in {"1", "true", "yes"}
    workspace = Path(__file__).resolve().parents[4]
    configured_path = Path(configured).expanduser() if configured else None
    if configured_path and not configured_path.is_absolute():
        configured_path = workspace / configured_path
    sources = [configured_path] if configured_path else []
    sources += [workspace / "data" / "raw" / "case_years_with_text.csv"]
    for source in sources:
        if not source.is_file():
            continue
        if source.suffix.lower() == ".jsonl" and not allow_annotation_corpus:
            continue
        try:
            passages = load_csv_passages(source) if source.suffix.lower() == ".csv" else load_passages(source)
            if passages:
                records = load_case_records(source) if source.suffix.lower() == ".jsonl" else {}
                corpus_kind = "judgment_text" if source.suffix.lower() == ".csv" else "annotated_sections"
                return DatasetRetriever(
                    passages,
                    records,
                    corpus_kind=corpus_kind,
                    source_path=source,
                    corpus_sha256=_sha256_file(source),
                )
        except (OSError, ValueError, UnicodeError):
            continue
    return None
