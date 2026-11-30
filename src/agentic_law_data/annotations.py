"""Verify attributed judgment passages against the exact attached PDF extraction."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .normalize import document_id


PARTY_ROLES = frozenset({"party_allegation", "party_evidence", "party_argument"})
COURT_ROLES = frozenset({"court_finding", "court_reasoning", "court_outcome"})


def load_annotations(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or payload.get("schema_version") != "1.0"
            or not isinstance(payload.get("cases"), list)):
        raise ValueError("Expected annotation schema 1.0 with a list of cases")
    annotations = {}
    for annotation in payload["cases"]:
        if not isinstance(annotation, dict):
            raise ValueError("Every annotation case must be an object")
        ident = annotation.get("doc_id")
        if not isinstance(ident, str) or document_id(ident) != ident or ident in annotations:
            raise ValueError(f"Invalid or repeated annotation doc_id: {ident!r}")
        fingerprint = annotation.get("source_pdf_sha256")
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
            raise ValueError(f"Annotation {ident} requires a PDF SHA-256")
        if annotation.get("review_status") not in ("draft", "approved"):
            raise ValueError(f"Annotation {ident} review_status must be draft or approved")
        if not isinstance(annotation.get("passages"), list):
            raise ValueError(f"Annotation {ident} requires a list of passages")
        aliases = annotation.get("citation_aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(x, str) or not x.strip() for x in aliases):
            raise ValueError(f"Annotation {ident} citation_aliases must contain nonempty strings")
        annotations[ident] = annotation
    return annotations


def verify_passages(annotation: dict, source_pages: list[str], source_pdf: str,
                    source_pdf_sha256: str) -> dict:
    ident = annotation["doc_id"]
    if source_pdf_sha256 != annotation["source_pdf_sha256"]:
        raise ValueError(f"Annotation {ident} PDF SHA-256 does not match {source_pdf}")
    passages = []
    for index, passage in enumerate(annotation["passages"], start=1):
        where = f"Annotation {ident}, passage {index}"
        if not isinstance(passage, dict):
            raise ValueError(f"{where}: expected an object")
        page, start, end = (passage.get(key) for key in ("page", "char_start", "char_end"))
        if (any(type(value) is not int for value in (page, start, end))
                or not 1 <= page <= len(source_pages)
                or not 0 <= start < end <= len(source_pages[page - 1])):
            raise ValueError(f"{where}: invalid PDF page or source offsets")
        quote = passage.get("text")
        if not isinstance(quote, str) or not quote.strip() or quote != source_pages[page - 1][start:end]:
            raise ValueError(f"{where}: quote differs from exact source passage")
        role, speaker = passage.get("role"), passage.get("speaker")
        if isinstance(speaker, str):
            speaker = speaker.strip()
        if (not isinstance(role, str) or role not in PARTY_ROLES | COURT_ROLES
                or not isinstance(speaker, str) or not speaker.strip()
                or speaker.casefold() in ("unknown", "unattributed", "mixed")
                or (speaker.casefold() == "court") != (role in COURT_ROLES)):
            raise ValueError(f"{where}: role and speaker must identify a party or the Court")
        passages.append({"span_id": f"{ident}:p{page}:{start}-{end}", "role": role,
                         "speaker": speaker, "page": page, "char_start": start,
                         "char_end": end, "text": quote})
    passages.sort(key=lambda span: (span["page"], span["char_start"]))
    for first, second in zip(passages, passages[1:]):
        if first["page"] == second["page"] and first["char_end"] > second["char_start"]:
            raise ValueError(f"Annotation {ident} contains overlapping passages")
    party = [span for span in passages if span["role"] in PARTY_ROLES]
    court = [span for span in passages if span["role"] in COURT_ROLES]
    if not party or not court:
        raise ValueError(f"Annotation {ident} requires both party and Court passages")
    return {"doc_id": ident, "source_pdf": source_pdf, "source_pdf_sha256": source_pdf_sha256,
            "offset_basis": "pdfplumber_extracted_page_text", "review_status": annotation["review_status"],
            "party": party, "court": court, "citation_aliases": annotation.get("citation_aliases", [])}
