"""Run the golden set through the pipeline, score it, and compare with a baseline.

    python -m gate.run_eval --index --out reports/run_1.json
    python -m gate.run_eval --out reports/run_2.json
    python -m gate.run_eval --out reports/run_3.json --k 1 --baseline reports/run_1.json
    python -m gate.run_eval --model qwen2.5:1.5b --out reports/run_1p5b.json \
        --baseline reports/run_1.json

Exit code 1 when a metric moves in the wrong direction past the tolerance, which is
what makes this usable in CI: a regression fails the job instead of landing in a
dashboard nobody reads.
"""
import argparse
import json
import time
from pathlib import Path

from . import corpus, metrics, real_corpus
from .pipeline import Gate

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Defaults per corpus set. The fixture is 24 chunks of 250 characters and fits the
# pipeline's usual settings; the real set is 8 arXiv papers (~300 chunks) where a
# 250-character window cuts the sentence that carries the answer in half, so those
# two numbers have to be chosen rather than inherited.
DEFAULTS = {
    "fixture": {"corpus_dir": PROJECT_ROOT / "corpus", "chroma": PROJECT_ROOT / "chroma_db",
                "collection": "quality_gate", "budget": 250, "retrieve_k": 24},
    "real": {"corpus_dir": PROJECT_ROOT / "corpus_real", "chroma": PROJECT_ROOT / "chroma_real",
             "collection": "real", "budget": 900, "retrieve_k": 24},
}


def build_corpus(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return corpus.write_corpus(directory)


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer-quality gate for the RAG pipeline")
    parser.add_argument("--set", dest="corpus_set", default="fixture", choices=list(DEFAULTS),
                        help="fixture = the synthetic 60-question set, real = the eight arXiv papers")
    parser.add_argument("--corpus-dir", default=None)
    parser.add_argument("--chroma", default=None, help="Chroma directory to read")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--index", action="store_true", help="write/download the PDFs and (re)index them")
    parser.add_argument("--k", type=int, default=4, help="chunks sent to the model")
    parser.add_argument("--retrieve-k", type=int, default=None,
                        help="candidates pulled before reranking (24 = all chunks of the fixture)")
    parser.add_argument("--budget", type=int, default=None, help="characters per context block")
    parser.add_argument("--source-quota", type=int, default=None,
                        help="candidates taken from each document instead of one global top-k (0 = off)")
    parser.add_argument("--sentences", type=int, default=None,
                        help="sentences kept per context block (0 = the whole block)")
    parser.add_argument("--tables", action="store_true",
                        help="append row · column = value cells recovered from the block's page")
    parser.add_argument("--claim-ask", action="store_true",
                        help="answer each clause of a two-part question from its own evidence sentence")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--model", default=None, help="Ollama model to use (default: the RAG project's own)")
    parser.add_argument("--offset", type=int, default=0, help="skip N questions first (debugging)")
    parser.add_argument("--limit", type=int, default=0, help="stop after N questions (debugging)")
    parser.add_argument("--kind", default="all", choices=["all", "answerable", "unanswerable", "multihop"])
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "run.json"))
    parser.add_argument("--baseline", default=None, help="earlier report to compare against")
    parser.add_argument("--tolerance", type=float, default=0.08,
                        help="fallback threshold when a metric is missing from the band")
    parser.add_argument("--band-questions", type=float, default=2.0,
                        help="band per metric, in questions worth of that metric's resolution")
    parser.add_argument("--flip-against", default=None, help="earlier report: report per-question flips only")
    args = parser.parse_args()

    defaults = DEFAULTS[args.corpus_set]
    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else defaults["corpus_dir"]
    retrieval_k = args.retrieve_k or defaults["retrieve_k"]
    budget = args.budget or defaults["budget"]

    rows = real_corpus.questions() if args.corpus_set == "real" else corpus.questions()
    if args.kind != "all":
        rows = [row for row in rows if row["kind"] == args.kind]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    # The model is an argument, not a constant: "the same pipeline, a smaller model" is
    # the comparison most readers of a RAG repo actually want.
    gate = Gate(budget=budget, retrieve_k=retrieval_k, model=args.model,
                chroma_path=str(Path(args.chroma) if args.chroma else defaults["chroma"]),
                collection=args.collection or defaults["collection"],
                source_quota=args.source_quota, sentences=args.sentences,
                claim_ask=args.claim_ask, tables=args.tables)
    print(f"model: {gate.model}  corpus: {args.corpus_set}  budget: {budget}  "
          f"quota: {gate.source_quota}  chunks: {gate.chunks()}")

    corpus_info = None
    if args.index:
        if args.corpus_set == "real":
            paths = real_corpus.fetch(corpus_dir)
        else:
            paths = build_corpus(corpus_dir)
        corpus_info = gate.index(corpus_dir)
        print(f"indexed {len(paths)} PDFs -> {corpus_info['chunks_total']} chunks")
        corpus_info["total_chunks"] = gate.chunks()

    started = time.perf_counter()
    records = []
    for number, row in enumerate(rows, start=1):
        outcome = gate.ask(row["question"], k=args.k, rerank=not args.no_rerank, max_tokens=args.max_tokens)
        record = metrics.score_record(row, outcome["contexts"], outcome["answer"], args.k)
        record["claim"] = outcome.get("claim")
        record["retrieve_ms"] = outcome["retrieve_ms"]
        record["generate_ms"] = outcome["generate_ms"]
        records.append(record)
        print(f"[{number:>2}/{len(rows)}] {record['status']:<16} {row['id']:<18} {outcome['generate_ms']:>7.0f} ms  {row['question'][:60]}")

    aggregate = metrics.aggregate(records)
    report = {
        "config": {
            "corpus_set": args.corpus_set,
            "chroma": args.chroma or str(defaults["chroma"]),
            "collection": args.collection or defaults["collection"],
            "model": gate.model,
            "k": args.k,
            "retrieve_k": retrieval_k,
            "budget": budget,
            "source_quota": gate.source_quota,
            "sentences": gate.sentences,
            "claim_ask": gate.claim_ask,
            "tables": gate.tables,
            "max_tokens": args.max_tokens,
            "rerank": not args.no_rerank,
            "questions": len(rows),
        },
        "corpus": corpus_info,
        "seconds": round(time.perf_counter() - started, 1),
        "aggregate": aggregate,
        "records": records,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten {out}  ({report['seconds']} s)")
    print(json.dumps(aggregate, indent=2))

    if args.flip_against:
        other = json.loads(Path(args.flip_against).read_text(encoding="utf-8"))
        flips = metrics.flip_rate(other["records"], records)
        print(f"\nflips vs {Path(args.flip_against).name}: {flips['count']} ({flips['share']}) {flips['flips']}")

    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        band_table = metrics.band(baseline["records"], args.band_questions)
        comparison = metrics.compare(baseline["aggregate"], aggregate, args.tolerance, band=band_table)
        print(f"\nvs {Path(args.baseline).name} (band = {args.band_questions} questions of each metric's resolution):")
        for row in comparison["rows"]:
            if row["regression"]:
                mark = "REGRESSION"
            elif row["improvement"]:
                mark = "improvement"
            else:
                mark = ""
            print(
                f"  {row['metric']:<32} {row['baseline']:.3f} -> {row['current']:.3f}  "
                f"({row['delta']:+.3f}, band {row['band']:.3f}) {mark}"
            )
        print("gate:", "PASS" if comparison["passed"] else "FAIL")
        out.with_suffix(".compare.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        return 0 if comparison["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


