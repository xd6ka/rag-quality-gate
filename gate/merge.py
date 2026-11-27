"""Merge a report produced in slices back into one run.

``run_eval --offset N --limit M`` exists because a full set is twenty minutes of CPU
and a laptop that sleeps mid-run loses the whole thing. The slices are the same code
and the same configuration; merging only concatenates records, checks that the
question ids line up with the corpus, and recomputes the aggregate — it never
scores anything the run did not already answer.
"""
import argparse
import json
from pathlib import Path

from . import corpus, metrics


def merge(paths: list[Path]) -> dict:
    parts = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    records = [record for part in parts for record in part["records"]]
    expected = [row["id"] for row in corpus.questions()]
    got = [record["id"] for record in records]
    if got != expected:
        raise SystemExit(f"chunks do not line up with the corpus: {len(got)} of {len(expected)} questions")

    merged = {
        "config": dict(parts[0]["config"], questions=len(records)),
        "corpus": parts[0].get("corpus"),
        "seconds": round(sum(part.get("seconds", 0) for part in parts), 1),
        "aggregate": metrics.aggregate(records),
        "records": records,
        "note": f"merged from {len(parts)} slices ({', '.join(path.name for path in paths)}); same code, same config",
    }
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge chunked reports into one run")
    parser.add_argument("paths", nargs="+", help="slice reports, in question order")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    merged = merge([Path(raw) for raw in args.paths])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {merged['config']['questions']} questions, {merged['seconds']} s")
    print(json.dumps(merged["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
