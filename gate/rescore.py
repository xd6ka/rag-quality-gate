"""Re-score committed reports from the answers they already contain.

A run costs ten minutes of CPU; the report it leaves behind stores every answer. So
when the scorer is wrong — a refusal phrased in words the regex did not know — the
honest fix is to correct the scorer and re-score the stored answers, not to re-run
the model and pretend the old numbers never existed. ``--diff`` prints which
questions changed verdict; the old status is kept as ``previous_status``.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from . import corpus, metrics, real_corpus


@dataclass
class StoredChunk:
    """The part of a retrieved chunk a report keeps: no text, only identity and score."""

    source: str
    page: int
    score: float


def labels_for(document: dict) -> dict:
    """Which question set this report was scored against.

    ``config.corpus_set`` is what decides it: re-scoring a real-corpus report against the
    fixture would raise a KeyError on the first id, and re-scoring it against nothing at
    all would leave the old verdicts in place while claiming they were recomputed.
    """
    if document.get("config", {}).get("corpus_set") == "real":
        return {row["id"]: row for row in real_corpus.questions()}
    return {row["id"]: row for row in corpus.questions()}


def rescore_report(path: Path) -> tuple[dict, list[str]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = labels_for(document)
    config = document.get("config", {})
    k = config.get("k", 4)

    records = []
    changes = []
    for record in document["records"]:
        row = rows[record["id"]]
        contexts = [StoredChunk(c["source"], c["page"], c["score"]) for c in record["contexts"]]
        fresh = metrics.score_record(row, contexts, record["answer"], k)
        fresh["retrieve_ms"] = record.get("retrieve_ms")
        fresh["generate_ms"] = record.get("generate_ms")
        fresh["previous_status"] = record.get("previous_status", record["status"])
        # Compare against what the report says *now*, not against the original: re-scoring
        # a report twice must report nothing the second time, or the log claims changes
        # that already happened.
        if record["status"] != fresh["status"]:
            changes.append(f"{record['id']}: {record['status']} -> {fresh['status']}")
        records.append(fresh)

    document["records"] = records
    document["aggregate"] = metrics.aggregate(records)
    document["rescored"] = "verdicts recomputed from the stored answers; no model call"
    return document, changes


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-score reports from their stored answers")
    parser.add_argument("paths", nargs="+", help="report JSON files")
    parser.add_argument("--write", action="store_true", help="overwrite the reports in place")
    args = parser.parse_args()

    for raw in args.paths:
        path = Path(raw)
        document, changes = rescore_report(path)
        print(f"{path.name}: {len(document['records'])} questions, {len(changes)} verdict changes")
        for change in changes:
            print(f"  {change}")
        print(json.dumps(document["aggregate"], indent=2))
        if args.write:
            path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  written {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
