"""Scoring: retrieval rank, answer correctness, abstention, citation support.

The three things this module refuses to conflate:

- retrieval found the page  — the chunk containing the gold fact is in the top k;
- the answer is right       — the gold string appears in the answer text;
- the answer is sourced     — the *cited* chunk is the page that states it.

A system can have the first two and fail the third, and that failure is invisible to
any metric that stops at "did it answer correctly".
"""
import re
import unicodedata
from typing import Sequence

ABSTENTION_PATTERNS = re.compile(
    r"(do not know|don't know|not stated|not mentioned|no information|"
    r"cannot find|can't find|not in the (document|context)|does not contain|"
    r"is not specified|are not specified|not specified|no specific|"
    r"cannot be determined|not provided|not given|does not state)",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lower-case, unify dashes/quotes, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text or "")
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def fact_in(answer: str, gold: str | None) -> bool:
    """Is the gold fact literally in the answer?

    Short golds ("yes", "no") are matched on word boundaries: a substring check
    would score "no" inside "not" and turn every refusal into a pass.
    """
    if not gold:
        return False
    answer_n, gold_n = normalize(answer), normalize(gold)
    if len(gold_n) <= 3:
        return re.search(rf"\b{re.escape(gold_n)}\b", answer_n) is not None
    return gold_n in answer_n


def citations(answer: str) -> list[int]:
    """Block numbers cited in the answer, in order, 1-based, de-duplicated."""
    seen: list[int] = []
    for raw in re.findall(r"\[(\d+)\]", answer or ""):
        number = int(raw)
        if number not in seen:
            seen.append(number)
    return seen


def is_abstention(answer: str) -> bool:
    return bool(ABSTENTION_PATTERNS.search(answer or ""))


def retrieval_rank(contexts: Sequence, source: str | None, page: int | None) -> int | None:
    """1-based rank of the first chunk on the gold page, or None if absent."""
    if not source or page is None:
        return None
    for index, chunk in enumerate(contexts, start=1):
        if chunk.source == source and int(chunk.page) == int(page):
            return index
    return None


def score_record(row: dict, contexts: Sequence, answer: str, k: int) -> dict:
    """Turn one (question, contexts, answer) triple into one scoreable record."""
    rank = retrieval_rank(contexts, row.get("source"), row.get("page"))
    cited = citations(answer)
    abstained = is_abstention(answer)

    support = False
    if rank is not None:
        # The cited block must be the gold chunk itself, not merely a chunk of the
        # same document: citing page 2 for a page-3 fact is the failure mode here.
        support = any(1 <= number <= len(contexts) and contexts[number - 1] is contexts[rank - 1]
                      for number in cited)

    status = "unknown"
    if row["kind"] == "answerable":
        if abstained:
            status = "false_abstention"
        elif fact_in(answer, row.get("gold")):
            status = "correct"
        else:
            status = "wrong"
    elif row["kind"] == "unanswerable":
        status = "correct_refusal" if abstained else "hallucination"
    else:  # multihop: every required token must be present, not just one of them
        tokens = row.get("must_include") or [row.get("gold")]
        status = (
            "correct"
            if (not abstained and all(fact_in(answer, token) for token in tokens if token))
            else "wrong"
        )

    return {
        "id": row["id"],
        "kind": row["kind"],
        "question": row["question"],
        "gold": row.get("gold"),
        "status": status,
        "correct": status in {"correct", "correct_refusal"},
        "abstained": abstained,
        "answer": answer,
        "cited": cited,
        "hit": rank is not None,
        "rank": rank,
        "mrr": (1.0 / rank) if rank else 0.0,
        "supported": support,
        "contexts": [
            {"source": c.source, "page": int(c.page), "score": round(float(c.score), 3)}
            for c in contexts[:k]
        ],
        "answerable": row["kind"] == "answerable",
    }


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def aggregate(records: Sequence[dict]) -> dict:
    answerable = [r for r in records if r["kind"] == "answerable"]
    absent = [r for r in records if r["kind"] == "unanswerable"]
    multi = [r for r in records if r["kind"] == "multihop"]

    correct = [r for r in answerable if r["status"] == "correct"]
    supported = [r for r in correct if r["supported"]]
    answered = [r for r in answerable if not r["abstained"]]
    cited_any = [r for r in answered if r["cited"]]

    return {
        "questions": len(records),
        "retrieval": {
            "hit_rate": _rate(sum(1 for r in answerable if r["hit"]), len(answerable)),
            "mrr": round(sum(r["mrr"] for r in answerable) / len(answerable), 4) if answerable else 0.0,
        },
        "answer": {
            "accuracy": _rate(len(correct), len(answerable)),
            "wrong": len([r for r in answerable if r["status"] == "wrong"]),
            "false_abstention_rate": _rate(
                len([r for r in answerable if r["status"] == "false_abstention"]), len(answerable)
            ),
        },
        "abstention": {
            "recall": _rate(len([r for r in absent if r["status"] == "correct_refusal"]), len(absent)),
            "hallucination_rate": _rate(len([r for r in absent if r["status"] == "hallucination"]), len(absent)),
        },
        "citation": {
            "support_rate": _rate(len(supported), len(correct)),
            "any_citation_rate": _rate(len(cited_any), len(answered)),
        },
        "multihop": {
            "accuracy": _rate(len([r for r in multi if r["status"] == "correct"]), len(multi)),
        },
    }


# Metrics the gate compares between runs, as dotted paths into the aggregate.
GATE_METRICS = [
    "retrieval.hit_rate",
    "retrieval.mrr",
    "answer.accuracy",
    "answer.false_abstention_rate",
    "abstention.recall",
    "abstention.hallucination_rate",
    "citation.support_rate",
    "citation.any_citation_rate",
    "multihop.accuracy",
]


# Metrics where lower is better. Both are error rates, so a *rise* is the regression.
# This list exists because the first version of compare() treated every metric as
# higher-is-better and reported the k=1 run's hallucination drop (0.25 -> 0.00) as a
# regression — the gate would have failed the build for an improvement.
LOWER_IS_BETTER = {
    "answer.false_abstention_rate",
    "abstention.hallucination_rate",
}


def metric_value(aggregate_doc: dict, path: str) -> float:
    node = aggregate_doc
    for part in path.split("."):
        node = node.get(part, {}) if isinstance(node, dict) else {}
    return float(node) if isinstance(node, (int, float)) else 0.0


def flip_rate(first: Sequence[dict], second: Sequence[dict]) -> dict:
    """How many questions changed pass/fail between two runs of the same config.

    This is the number that decides whether a gate can be trusted: if identical runs
    already flip questions, a tolerance tighter than that flip rate will fail the build
    on noise.
    """
    by_id = {r["id"]: r["correct"] for r in second}
    flips = [r["id"] for r in first if r["id"] in by_id and r["correct"] != by_id[r["id"]]]
    return {
        "flips": flips,
        "count": len(flips),
        "share": _rate(len(flips), len(first)),
    }


def compare(baseline: dict, current: dict, tolerance: float) -> dict:
    """Per-metric delta against the baseline, judged in each metric's own direction."""
    rows = []
    regressions = []
    improvements = []
    for path in GATE_METRICS:
        before = metric_value(baseline, path)
        after = metric_value(current, path)
        delta = round(after - before, 4)
        lower_better = path in LOWER_IS_BETTER
        worse = delta > tolerance if lower_better else delta < -tolerance
        better = delta < -tolerance if lower_better else delta > tolerance
        rows.append(
            {
                "metric": path,
                "baseline": before,
                "current": after,
                "delta": delta,
                "lower_is_better": lower_better,
                "regression": worse,
                "improvement": better,
            }
        )
        if worse:
            regressions.append(path)
        elif better:
            improvements.append(path)
    return {
        "tolerance": tolerance,
        "rows": rows,
        "regressions": regressions,
        "improvements": improvements,
        "passed": not regressions,
    }
