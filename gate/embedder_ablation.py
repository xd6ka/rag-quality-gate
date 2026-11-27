"""Does the embedder matter when a cross-encoder sits behind it?

This measures retrieval only — hit rate and MRR at the gold page — because that is
the one thing an embedder is responsible for. Answers are somebody else's job and
would cost an hour per cell to change nothing about the number under test.

Two modes per embedder, because "the embedder is worse" and "the pipeline recovers
it" are different claims:

- ``dense``: cosine top-k, no cross-encoder, no MMR — the embedder alone;
- ``full``:  the pipeline as it ships — cross-encoder over ``retrieve_k`` candidates, then MMR.

The reranker can only recover what the dense stage hands it, so ``full`` is run at
both ``retrieve_k=24`` (the whole fixture, where nothing is truncated) and at the
pipeline's shipped default of 12 (half of it, where a mid-ranked gold page is
invisible to the reranker that would have ranked it first).

One subprocess per embedder, because project one reads ``EMBEDDING_MODEL`` at
import time; flipping an environment variable inside one process would silently
keep the first model loaded and mislabel every row.

    python -m gate.embedder_ablation                  # the committed matrix
    python -m gate.embedder_ablation --embedder BAAI/bge-small-en-v1.5 --mode dense
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import corpus, metrics
from .pipeline import Gate

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The baseline is the embedder the pipeline ships with. The challenger is the same
# size class (384 dimensions, ~130 MB) so that a difference is a difference of
# training, not of capacity.
EMBEDDERS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]


def build_corpus(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return corpus.write_corpus(directory)


def run_cell(embedder: str, mode: str, chroma_dir: Path, corpus_dir: Path, k: int, retrieve_k: int) -> dict:
    """Index the fixture with ``embedder`` and record the rank of the gold page."""
    gate = Gate(retrieve_k=retrieve_k, chroma_path=str(chroma_dir), collection="ablation",
                embedding_model=embedder)
    indexed = gate.index(corpus_dir)
    rows = [row for row in corpus.questions() if row.get("source") and row.get("page") is not None]

    started = time.perf_counter()
    records = []
    for row in rows:
        contexts = gate.retrieve(row["question"], k=k, mmr=mode == "full", cross_encoder=mode == "full")
        rank = metrics.retrieval_rank(contexts, row["source"], row["page"])
        records.append({
            "id": row["id"],
            "kind": row["kind"],
            "rank": rank,
            "hit": rank is not None,
            "mrr": (1.0 / rank) if rank else 0.0,
            "top": [
                {"source": chunk.source, "page": int(chunk.page), "score": round(float(chunk.score), 3)}
                for chunk in contexts[:k]
            ],
        })
    seconds = round(time.perf_counter() - started, 1)
    hit_rate = round(sum(1 for r in records if r["hit"]) / len(records), 4)
    mrr = round(sum(r["mrr"] for r in records) / len(records), 4)
    missed = [r["id"] for r in records if not r["hit"]]
    return {
        "embedder": embedder,
        "model_used": gate.embedding_model,
        "mode": mode,
        "k": k,
        "retrieve_k": retrieve_k,
        "chunks": indexed["chunks_total"],
        "questions": len(records),
        "hit_rate": hit_rate,
        "mrr": mrr,
        "missed": missed,
        "seconds": seconds,
        "records": records,
    }


def child(args) -> int:
    cell = run_cell(args.embedder, args.mode, Path(args.chroma_dir), Path(args.corpus_dir), args.k,
                    args.retrieve_k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cell, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{cell['embedder']:<28} {cell['mode']:<5} hit {cell['hit_rate']:.3f}  mrr {cell['mrr']:.3f}  "
          f"({cell['seconds']} s)")
    return 0


def parent(args) -> int:
    corpus_dir = Path(args.corpus_dir)
    build_corpus(corpus_dir)
    cells = []
    for embedder in args.embedders:
        for spec in args.modes:
            mode, _, retrieve_k = spec.partition(":")
            retrieve_k = int(retrieve_k) if retrieve_k else args.retrieve_k
            chroma_dir = PROJECT_ROOT / "chroma_ablation" / f"{embedder.replace('/', '_')}_{mode}"
            cell_out = (PROJECT_ROOT / "reports" / "ablation_cells"
                        / f"{embedder.replace('/', '_')}_{mode}_{retrieve_k}.json")
            command = [
                sys.executable, "-m", "gate.embedder_ablation",
                "--embedder", embedder, "--mode", mode,
                "--chroma-dir", str(chroma_dir), "--corpus-dir", str(corpus_dir),
                "--k", str(args.k), "--retrieve-k", str(retrieve_k),
                "--out", str(cell_out),
            ]
            print(f"-> {embedder} / {mode} / retrieve_k={retrieve_k}", flush=True)
            result = subprocess.run(command, cwd=str(PROJECT_ROOT), env={**os.environ})
            if result.returncode != 0:
                raise RuntimeError(f"cell failed: {embedder} {mode} {retrieve_k}")
            cells.append(json.loads(cell_out.read_text(encoding="utf-8")))

    report = {
        "corpus_questions": len(cells[0]["records"]),
        "k": args.k,
        "cells": cells,
        "summary": [
            {
                "embedder": cell["embedder"], "mode": cell["mode"], "retrieve_k": cell["retrieve_k"],
                "hit_rate": cell["hit_rate"], "mrr": cell["mrr"], "missed": cell["missed"],
                "seconds": cell["seconds"],
            }
            for cell in cells
        ],
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten {out}")
    for row in report["summary"]:
        print(f"  {row['embedder']:<28} {row['mode']:<5} rk={row['retrieve_k']:<3} "
              f"hit {row['hit_rate']:.3f}  mrr {row['mrr']:.3f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Embedder ablation, retrieval only")
    parser.add_argument("--embedder", default=None, help="one cell: which embedding model")
    parser.add_argument("--mode", default="full", choices=["dense", "full"])
    parser.add_argument("--embedders", default=",".join(EMBEDDERS), help="parent run: comma-separated models")
    parser.add_argument("--modes", default="dense:24,full:24,full:12",
                        help="parent run: comma-separated mode:retrieve_k cells")
    parser.add_argument("--chroma-dir", default=str(PROJECT_ROOT / "chroma_ablation" / "cell"))
    parser.add_argument("--corpus-dir", default=str(PROJECT_ROOT / "corpus"))
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--retrieve-k", type=int, default=24)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "embedder_ablation.json"))
    args = parser.parse_args()
    args.embedders = [name.strip() for name in args.embedders.split(",") if name.strip()]
    args.modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    return child(args) if args.embedder else parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
