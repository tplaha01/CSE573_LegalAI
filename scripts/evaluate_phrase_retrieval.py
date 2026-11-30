"""Paired comparison of chunk BM25 and phrase reranking on development queries."""
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.schemas import CaseAnalysisRequest, LegalQuery
from app.services.query_builder import LegalQueryBuilder
from evaluate_app_retriever import BM25Retriever, CASES_PATH, CHUNKS_PATH, GOLD_PATH, PILOT, QUERY_PATH, read_jsonl, score


class CaseSupportRetriever(BM25Retriever):
    """Experimental bounded bonus for corroborating passages in the same case."""
    case_support = False

    def _rank_phrases(self, query, ranked):
        ranked = super()._rank_phrases(query, ranked)
        if not self.case_support:
            return ranked
        scores = defaultdict(list)
        for value, index in ranked:
            scores[str(self.rows[index]['doc_id'])].append(value)
        bonuses = {doc_id: sum(weight * value for weight, value in zip((0.1, 0.05), sorted(values, reverse=True)[1:3]))
                   for doc_id, values in scores.items()}
        return sorted(((value + bonuses[str(self.rows[index]['doc_id'])], index) for value, index in ranked), reverse=True)


def main():
    queries = read_jsonl(QUERY_PATH)
    locked = {str(r["doc_id"]) for r in read_jsonl(PILOT / "locked_test_queries.jsonl")}
    assert all(q["split"] == "development" and str(q["doc_id"]) not in locked for q in queries)
    model = CaseSupportRetriever(CHUNKS_PATH, CASES_PATH)
    dates = {str(r["doc_id"]): model.cases.get(str(r["doc_id"]), {}).get("decision_date")
             for r in model.rows if not model.cases.get(str(r["doc_id"]), {}).get("metadata_conflicts")}
    # Older reports have a short editor-written subject digest before the headnote.
    # Use only that field; exclude case citations, counsel, narrative and holdings.
    split = json.loads((CASES_PATH.parent / "split_manifest.json").read_text(encoding="utf-8"))
    allowed = set(split["development_query_ids"]) - set(split["test_case_ids"]) - locked
    seen = {q["doc_id"] for q in queries}
    for chunk in model.rows:
        source = chunk["doc_id"]
        if source not in allowed or source in seen or not dates.get(source):
            continue
        digest = re.search(r"(?ims)^\s*ACT:\s*(.{30,2500}?)\s*^\s*HEADNOTE:", chunk["text"])
        if not digest or re.search(r"\b(?:v\.|vs\.|versus\b|AIR\s+\d{4}\b|SCC\b|SCR\b)|https?://", digest[1], re.I):
            continue
        seen.add(source)
        queries.append({"doc_id": source, "query_date": dates[source], "facts": "",
                        "legal_issues": " ".join(digest[1].split()), "question": ""})
    sources = {q["doc_id"]: q for q in queries}
    silver = defaultdict(set)
    with (CASES_PATH.parent / "references.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            edge = json.loads(line)
            source, target = edge["source_id"], edge["target_id"]
            if source in sources and target != source and dates.get(target) and dates[target] < sources[source]["query_date"]:
                silver[source].add(target)
    reviewed = {r["doc_id"]: set(r["relevant_precedent_ids"]) for r in read_jsonl(GOLD_PATH) if not r.get("unscorable")}
    rows = []
    for q in queries:
        source = q["doc_id"]
        if source not in reviewed and not silver[source]:
            continue
        if "sample_id" in q:
            query = LegalQueryBuilder().build(CaseAnalysisRequest(
                facts=q["facts"], legal_issues=q["legal_issues"], question=q["question"],
                query_doc_id=source, query_date=q["query_date"]))
        else:
            query = LegalQuery(full_query=q["legal_issues"], issues_query=q["legal_issues"],
                               query_doc_id=source, query_date=q["query_date"])
        ranks = {}
        for variant, enabled, support in (("baseline", False, False), ("phrase", True, False), ("case_support", True, True)):
            model.phrase_rerank = enabled
            model.case_support = support
            passages = model.retrieve(query, 10)
            assert all(p.doc_id != source and date.fromisoformat(dates[p.doc_id]) < date.fromisoformat(q["query_date"]) for p in passages)
            ranks[variant] = [p.doc_id for p in passages]
        rows.append({"doc_id": source, "query": query.full_query, "reviewed": sorted(reviewed.get(source, [])), "silver": sorted(silver[source]), **ranks})
    summary = {}
    for label in ("reviewed", "silver"):
        scored = [row for row in rows if row[label]]
        summary[label] = {"queries": len(scored)}
        for variant in ("baseline", "phrase", "case_support"):
            scores = [score(row[variant], set(row[label])) for row in scored]
            summary[label][variant] = {key: sum(s[key] for s in scores)/len(scores) for key in scores[0]} if scores else {}
    output = {"total_development_queries": len(queries), "summary": summary, "rankings": rows}
    (PILOT / "case_support_retrieval.dev.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
