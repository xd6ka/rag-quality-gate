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
    # "57 %" and "57%" are the same fact; so are "10 bar" and "10  bar" after collapsing.
    text = re.sub(r"(\d)\s*(%)", r"\1\2", text)
    return text.strip().lower()


def fact_in(answer: str, gold: str | None) -> bool:
    """Is the gold fact literally in the answer?

    Short golds ("yes", "no", "57%") are matched on word boundaries: a substring check
    would score "no" inside "not" and turn every refusal into a pass. The boundary is
    only required where the gold's own edge is a word character — ``\\b57%\\b`` can
    never match, because ``%`` is already a non-word character, and that cost four
    correct percentage answers their pass before it was fixed.

    A second chance is offered on token boundaries, because the same number is printed
    several ways and all of them are the same fact: ``1,399`` and ``1399``, ``20-point``
    and ``20 points``, ``4.3%`` and ``4.3 %``. Both flips in the budget comparison were
    this, not a model regression — a quote copied verbatim was scored wrong because it
    lost a thousands separator.
    """
    if not gold:
        return False
    answer_n, gold_n = normalize(answer), normalize(gold)
    can_contain = len(gold_n) > 3      # shorter strings need boundaries; see below
    if can_contain and _contains_whole(answer_n, gold_n):
        return True
    if not can_contain:
        left = r"\b" if re.match(r"\w", gold_n) else ""
        right = r"\b" if re.search(r"\w$", gold_n) else ""
        if re.search(rf"{left}{re.escape(gold_n)}{right}", answer_n):
            return True
    return _tokens_contain(answer_n, gold_n)


TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")


def _contains_whole(answer_n: str, gold_n: str) -> bool:
    """Substring search that refuses to match inside a longer number.

    ``1,399`` inside ``1,3999`` is a different number, and a substring check cannot see
    that; the same for ``4.3%`` inside ``14.3%``. Letters are left alone, because there
    the substring hit is usually a legitimate morphology ("points" in "pressure points").
    """
    for match in re.finditer(re.escape(gold_n), answer_n):
        before = answer_n[match.start() - 1] if match.start() else ""
        after = answer_n[match.end()] if match.end() < len(answer_n) else ""
        if gold_n[0].isdigit() and before.isdigit():
            continue
        if gold_n[-1].isdigit() and after.isdigit():
            continue
        return True
    return False


def _tokens(text: str) -> list[str]:
    """Numbers and words, with the formatting that does not change the fact removed."""
    tokens = []
    for raw in TOKEN.findall(text):
        token = raw.replace(",", "")
        if len(token) > 3 and token.endswith("s") and not token[-2].isdigit():
            token = token[:-1]        # "points" -> "point"; "1,399" is left alone
        tokens.append(token)
    return tokens


def _tokens_contain(answer_n: str, gold_n: str) -> bool:
    haystack = _tokens(answer_n)
    needle = _tokens(gold_n)
    if not needle:
        return False
    for start in range(len(haystack) - len(needle) + 1):
        if haystack[start : start + len(needle)] == needle:
            return True
    return False


def claims(answer: str, token: str | None, anchor: str | None) -> bool:
    """Does the answer make the claim, or merely mention the token?

    For a superlative question ("which pump is the lightest?") the round-trip
    mention is not enough: ``The PX-54 is the lightest ... higher than the PX-12``
    contains the right token in the wrong sentence and used to score as correct.
    A token counts only if it shares a sentence with the anchor word, which is the
    same test a reader applies.
    """
    if not token:
        return False
    present = fact_in(answer, token)
    if not present or not anchor:
        return present
    sentences = [part for part in re.split(r"[.!?\n;]+", normalize(answer)) if part.strip()]
    anchor_n = normalize(anchor)
    for sentence in sentences:
        if anchor_n in sentence and fact_in(sentence, token):
            return True
    return False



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


def retrieval_rank(contexts: Sequence, source: str | None, page: int | None,
                   pages: Sequence[int] | None = None) -> int | None:
    """1-based rank of the first chunk on the gold page, or None if absent.

    ``pages`` lets a row name more than one acceptable page: some facts are stated in
    the body and repeated in an appendix, and a retriever that lands on the appendix
    has genuinely found the fact rather than missed it.
    """
    if not source:
        return None
    wanted = set(pages) if pages else ({page} if page is not None else set())
    if not wanted:
        return None
    for index, chunk in enumerate(contexts, start=1):
        if chunk.source == source and int(chunk.page) in wanted:
            return index
    return None


def score_record(row: dict, contexts: Sequence, answer: str, k: int) -> dict:
    """Turn one (question, contexts, answer) triple into one scoreable record."""
    rank = retrieval_rank(contexts, row.get("source"), row.get("page"), row.get("pages"))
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
        anchor = row.get("anchor")
        status = (
            "correct"
            if (not abstained and all(claims(answer, token, anchor) for token in tokens if token))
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


def _rate(numerator: int, denominator: int) -> float | None:
    """A rate over an empty set is a blank, not a zero.

    ``multihop.accuracy = 0.0`` on a corpus with no multi-hop questions reads as "the
    model failed them all", which is the opposite of what happened: they were never
    asked. ``None`` travels through ``compare`` as a skipped metric.
    """
    return round(numerator / denominator, 4) if denominator else None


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
            "mrr": (round(sum(r["mrr"] for r in answerable) / len(answerable), 4)
                    if answerable else None),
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


def metric_absent(aggregate_doc: dict, path: str) -> bool:
    """True when the report carries no number for this metric (``null``, not ``0``)."""
    node = aggregate_doc
    for part in path.split("."):
        node = node.get(part, {}) if isinstance(node, dict) else None
    return node is None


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


def denominators(records: Sequence[dict]) -> dict:
    """How many questions each metric is computed over — its resolution.

    One question moves ``multihop.accuracy`` by 0.25 and ``abstention.recall`` by 0.125,
    so a single tolerance across all metrics is the wrong instrument: it is either tight
    enough to fire on one flipped multi-hop question or loose enough to hide a real drop
    in abstention. The gate reads this table and sets a band per metric instead.
    """
    answerable = [r for r in records if r["kind"] == "answerable"]
    absent = [r for r in records if r["kind"] == "unanswerable"]
    multi = [r for r in records if r["kind"] == "multihop"]
    correct = [r for r in answerable if r["status"] == "correct"]
    answered = [r for r in answerable if not r["abstained"]]
    return {
        "retrieval.hit_rate": len(answerable),
        "retrieval.mrr": len(answerable),
        "answer.accuracy": len(answerable),
        "answer.false_abstention_rate": len(answerable),
        "abstention.recall": len(absent),
        "abstention.hallucination_rate": len(absent),
        "citation.support_rate": len(correct),
        "citation.any_citation_rate": len(answered),
        "multihop.accuracy": len(multi),
    }


def band(records: Sequence[dict], questions: float = 2.0) -> dict:
    """Per-metric tolerance: ``questions`` questions worth of resolution.

    The default of two questions is a rule, not a taste: identical runs on this fixture
    flipped one question, so a drop smaller than two questions is inside the noise the
    fixture itself produces.
    """
    table = denominators(records)
    return {path: (round(questions / count, 4) if count else 1.0) for path, count in table.items()}


def compare(baseline: dict, current: dict, tolerance: float = 0.08, band: dict | None = None) -> dict:
    """Per-metric delta against the baseline, judged in each metric's own direction.

    ``band`` gives the threshold per metric (see :func:`band`); ``tolerance`` is the
    fallback for metrics missing from it.
    """
    rows = []
    regressions = []
    improvements = []
    skipped = []
    for path in GATE_METRICS:
        if metric_absent(baseline, path) or metric_absent(current, path):
            # A metric with no questions behind it is not a zero, it is a blank. Comparing
            # a blank against a number would either invent a regression or hide one.
            skipped.append(path)
            continue
        before = metric_value(baseline, path)
        after = metric_value(current, path)
        delta = round(after - before, 4)
        limit = (band or {}).get(path, tolerance)
        lower_better = path in LOWER_IS_BETTER
        worse = delta > limit if lower_better else delta < -limit
        better = delta < -limit if lower_better else delta > limit
        rows.append(
            {
                "metric": path,
                "baseline": before,
                "current": after,
                "delta": delta,
                "band": limit,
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
        "tolerance": tolerance if band is None else None,
        "band": band,
        "rows": rows,
        "skipped": skipped,
        "regressions": regressions,
        "improvements": improvements,
        "passed": not regressions,
    }
