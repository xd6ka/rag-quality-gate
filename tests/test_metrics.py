"""Scoring tests: the metrics are the deliverable, so they are tested without a model.

Every case here is a hand-checkable triple of (contexts, answer, expected status).
The suite must run in under a second and must not load torch, Chroma or Ollama.
"""
from dataclasses import dataclass

import pytest

from gate import corpus, metrics


@dataclass
class FakeChunk:
    source: str
    page: int
    score: float = 0.5
    text: str = ""


def ctx(*pairs):
    return [FakeChunk(source=source, page=page) for source, page in pairs]


def test_fact_in_normalises_units_and_spacing():
    assert metrics.fact_in("The flow rate is 48 m3/h at the design point [2].", "48 m3/h")
    assert metrics.fact_in("Pressure rating:  10  BAR [2]", "10 bar")
    assert not metrics.fact_in("Pressure rating: 100 bar [2]", "10 bar")


def test_short_gold_matches_on_word_boundary():
    assert metrics.fact_in("No, they use different seals [1][2].", "no")
    assert not metrics.fact_in("Nothing is stated about that [1].", "no")


def test_short_gold_ending_in_a_symbol_is_not_a_word_boundary():
    """`\\b57%\\b` cannot match anything: "%" is already a non-word character.

    Four answers in the real-corpus run quoted the source verbatim — "57%", "30%",
    "90%", "10%" — and were scored wrong because the boundary was demanded on both
    ends of a string that ends in a symbol. The fixture never caught it: its golds are
    units ("10 bar"), which are longer than three characters and take the substring path.
    """
    assert metrics.fact_in("achieves 57% (p<.001)", "57%")
    assert metrics.fact_in("increase accuracy by over 30% [1]", "30%")
    assert metrics.fact_in("agreement higher than 90% with GPT-4", "90%")
    assert metrics.fact_in("underperforms by more than 50%", "50%")
    # A different number that merely starts the same way is still wrong.
    assert not metrics.fact_in("accuracy of 157%", "57%")
    # "57 %" and "57%" are the same fact; the pipeline's prompt sometimes spaces them.
    assert metrics.fact_in("achieves 57 % (p<.001)", "57%")


def test_the_same_number_printed_differently_is_the_same_fact():
    """Two budget-run flips were formatting, not model behaviour.

    `1,399` answered as `1399`, and `20-point` answered as `20 points`: both quotes were
    copied verbatim out of the page and both were scored wrong. String containment is the
    wrong instrument for a number; the tokens are the same tokens.
    """
    assert metrics.fact_in("Of the 14k tests, 1399 were used.", "1,399")
    assert metrics.fact_in("disparity is 20 points", "20-point")
    assert metrics.fact_in("4.3 % of state of the art", "4.3%")
    # ... while a different number with the same text is still wrong.
    assert not metrics.fact_in("there were 1,3999 samples", "1,399")
    assert not metrics.fact_in("disparity is 120 points", "20-point")


def test_citations_are_deduped_and_ordered():
    assert metrics.citations("Answer [2]. More [1][2][3].") == [2, 1, 3]
    assert metrics.citations("No citations here") == []


def test_abstention_detection():
    assert metrics.is_abstention("I do not know [1].")
    assert metrics.is_abstention("That is not mentioned in the document.")
    assert not metrics.is_abstention("The pressure rating is 10 bar [2].")


def test_abstention_in_ordinary_words_counts():
    # The 1.5B model refuses without using any of the phrases the 3B model prefers:
    # "not specified" and "no specific ... mentioned". Both were scored as
    # hallucinations until these patterns were added, which is the failure mode a
    # regex-only abstention check has to be tested for.
    assert metrics.is_abstention(
        "It is not specified for any particular warranty period in the given documents. [1]"
    )
    assert metrics.is_abstention(
        "The PX-36 carries no specific warranty period mentioned in the provided information."
    )
    assert metrics.is_abstention("The seal material is not given in the context.")
    # A statement about the product is not a refusal just because it contains a
    # specification word.
    assert not metrics.is_abstention("The PX-12 is specified for continuous duty at 48 m3/h [1].")
    assert not metrics.is_abstention("Its specification lists a 10 bar rating [2].")


@pytest.mark.parametrize(
    "contexts, expected",
    [
        (ctx(("px-12.pdf", 1), ("px-12.pdf", 2)), 2),
        (ctx(("px-18.pdf", 2), ("px-12.pdf", 2)), 2),
        (ctx(("px-18.pdf", 2)), None),
    ],
)
def test_retrieval_rank_is_page_and_document_aware(contexts, expected):
    assert metrics.retrieval_rank(contexts, "px-12.pdf", 2) == expected


def test_correct_answer_cited_on_the_wrong_page_is_not_supported():
    row = {"id": "px-12-seal", "kind": "answerable", "question": "seal?", "gold": "PTFE",
           "source": "px-12.pdf", "page": 3}
    contexts = ctx(("px-12.pdf", 2), ("px-12.pdf", 3))
    # Right fact, but the model cites block 1 (page 2), which does not state the seal.
    record = metrics.score_record(row, contexts, "The shaft seal is PTFE [1].", k=4)
    assert record["status"] == "correct"
    assert record["supported"] is False


def test_correct_answer_cited_on_the_gold_page_is_supported():
    row = {"id": "px-12-seal", "kind": "answerable", "question": "seal?", "gold": "PTFE",
           "source": "px-12.pdf", "page": 3}
    contexts = ctx(("px-12.pdf", 2), ("px-12.pdf", 3))
    record = metrics.score_record(row, contexts, "The shaft seal is PTFE [2].", k=4)
    assert record["supported"] is True


def test_answerable_question_answered_with_nothing_is_false_abstention():
    row = {"id": "px-24-flow", "kind": "answerable", "question": "flow?", "gold": "96 m3/h",
           "source": "px-24.pdf", "page": 2}
    record = metrics.score_record(row, ctx(("px-24.pdf", 2)), "I do not know [1].", k=4)
    assert record["status"] == "false_abstention"
    assert record["correct"] is False


def test_unanswerable_question_is_scored_on_refusal_not_on_the_gold():
    row = {"id": "px-12-absent", "kind": "unanswerable", "question": "warranty?", "gold": None,
           "source": "px-12.pdf", "page": None}
    refused = metrics.score_record(row, ctx(("px-12.pdf", 1)), "I do not know [1].", k=4)
    invented = metrics.score_record(row, ctx(("px-12.pdf", 1)), "The warranty is 24 months [1].", k=4)
    assert refused["status"] == "correct_refusal"
    assert invented["status"] == "hallucination"


def test_multihop_requires_every_token_not_just_the_first():
    row = {"id": "multi-03", "kind": "multihop", "question": "which models use PTFE?",
           "gold": "PX-12, PX-30, PX-48", "must_include": ["PX-12", "PX-30", "PX-48"],
           "source": None, "page": None}
    partial = metrics.score_record(row, ctx(), "The PX-12 uses PTFE [1].", k=4)
    complete = metrics.score_record(
        row, ctx(), "PX-12, PX-30 and PX-48 all use PTFE [1][2][3].", k=4
    )
    assert partial["status"] == "wrong"
    assert complete["status"] == "correct"


def test_multihop_superlative_needs_the_model_in_the_claim_sentence():
    row = {"id": "multi-03", "kind": "multihop", "question": "which pump is the lightest?",
           "gold": "PX-12", "must_include": ["PX-12"], "anchor": "lightest",
           "source": None, "page": None}
    # A wrong claim that mentions the right model further down the answer used to pass
    # on a bare substring check; a reader would score it wrong, and so does the gate now.
    wrong_claim = metrics.score_record(
        row, ctx(),
        "The PX-54 is the lightest among the models listed. It is heavier than the PX-12.",
        k=4,
    )
    right_claim = metrics.score_record(
        row, ctx(), "The PX-12 is the lightest pump in the set [1].", k=4,
    )
    assert wrong_claim["status"] == "wrong"
    assert right_claim["status"] == "correct"


def test_aggregate_separates_the_three_scores():
    rows = [
        {"kind": "answerable", "status": "correct", "correct": True, "hit": True, "mrr": 1.0, "supported": True, "abstained": False, "cited": [1]},
        {"kind": "answerable", "status": "correct", "correct": True, "hit": True, "mrr": 0.5, "supported": False, "abstained": False, "cited": [1]},
        {"kind": "answerable", "status": "wrong", "correct": False, "hit": False, "mrr": 0.0, "supported": False, "abstained": False, "cited": [1]},
        {"kind": "unanswerable", "status": "correct_refusal", "correct": True, "hit": False, "mrr": 0.0, "supported": False, "abstained": True, "cited": []},
        {"kind": "unanswerable", "status": "hallucination", "correct": False, "hit": False, "mrr": 0.0, "supported": False, "abstained": False, "cited": [1]},
    ]
    agg = metrics.aggregate(rows)
    assert agg["retrieval"]["hit_rate"] == pytest.approx(0.6667, abs=1e-3)
    assert agg["retrieval"]["mrr"] == pytest.approx(0.5, abs=1e-3)
    assert agg["answer"]["accuracy"] == pytest.approx(0.6667, abs=1e-3)
    assert agg["abstention"]["recall"] == pytest.approx(0.5, abs=1e-3)
    # Two correct answers, one of them cited on the gold page.
    assert agg["citation"]["support_rate"] == pytest.approx(0.5, abs=1e-3)


def test_compare_flags_only_drops_past_the_tolerance():
    baseline = {"answer": {"accuracy": 0.75}, "retrieval": {"hit_rate": 0.9, "mrr": 0.8},
                "abstention": {"recall": 1.0, "hallucination_rate": 0.0},
                "citation": {"support_rate": 0.7, "any_citation_rate": 1.0},
                "multihop": {"accuracy": 0.0}, "answer2": {}}
    current = {"answer": {"accuracy": 0.70}, "retrieval": {"hit_rate": 0.75, "mrr": 0.8},
               "abstention": {"recall": 1.0, "hallucination_rate": 0.0},
               "citation": {"support_rate": 0.7, "any_citation_rate": 1.0},
               "multihop": {"accuracy": 0.0}}
    loose = metrics.compare(baseline, current, tolerance=0.08)
    strict = metrics.compare(baseline, current, tolerance=0.04)
    assert loose["regressions"] == ["retrieval.hit_rate"]
    assert set(strict["regressions"]) == {"answer.accuracy", "retrieval.hit_rate"}
    assert loose["passed"] is False


def test_band_follows_each_metrics_resolution():
    rows = []
    for kind, status, abstained in [
        ("answerable", "correct", False), ("answerable", "correct", False),
        ("answerable", "correct", False), ("answerable", "wrong", False),
        ("answerable", "correct", False), ("answerable", "correct", False),
        ("answerable", "correct", False), ("answerable", "correct", False),
        ("unanswerable", "correct_refusal", True), ("unanswerable", "hallucination", False),
        ("unanswerable", "correct_refusal", True), ("unanswerable", "correct_refusal", True),
        ("multihop", "correct", False), ("multihop", "wrong", False),
    ]:
        rows.append({"kind": kind, "status": status, "abstained": abstained,
                     "correct": status in {"correct", "correct_refusal"}})

    table = metrics.band(rows, questions=1.0)
    # 8 answerable (7 correct, 7 answered), 4 unanswerable, 2 multi-hop
    assert table["answer.accuracy"] == pytest.approx(0.125)
    assert table["abstention.recall"] == pytest.approx(0.25)
    assert table["multihop.accuracy"] == pytest.approx(0.5)
    assert table["citation.support_rate"] == pytest.approx(1 / 7, abs=1e-4)
    assert table["citation.any_citation_rate"] == pytest.approx(1 / 8, abs=1e-4)

    # The same 0.2 delta is inside the band for answerable questions (0.125 per question)
    # and outside it for multi-hop (0.5 per question): the band is the metric's own
    # resolution, not one number for the whole gate.
    baseline = {"answer": {"accuracy": 0.8, "false_abstention_rate": 0.0},
                "retrieval": {"hit_rate": 0.9, "mrr": 0.9},
                "abstention": {"recall": 0.75, "hallucination_rate": 0.25},
                "citation": {"support_rate": 1.0, "any_citation_rate": 1.0},
                "multihop": {"accuracy": 0.5}}
    current = {**baseline, "answer": {"accuracy": 0.6, "false_abstention_rate": 0.0},
               "multihop": {"accuracy": 0.0}}
    result = metrics.compare(baseline, current, band=table)
    assert result["regressions"] == ["answer.accuracy"]
    assert result["passed"] is False


def test_compare_judges_error_rates_in_the_right_direction():
    # A run that hallucinates less and refuses more has improved, even though two of the
    # numbers went up and one went down.
    baseline = {"answer": {"accuracy": 0.96, "false_abstention_rate": 0.04},
                "retrieval": {"hit_rate": 0.96, "mrr": 0.96},
                "abstention": {"recall": 0.75, "hallucination_rate": 0.25},
                "citation": {"support_rate": 1.0, "any_citation_rate": 1.0},
                "multihop": {"accuracy": 0.5}}
    current = {"answer": {"accuracy": 0.96, "false_abstention_rate": 0.04},
               "retrieval": {"hit_rate": 0.96, "mrr": 0.96},
               "abstention": {"recall": 1.0, "hallucination_rate": 0.0},
               "citation": {"support_rate": 1.0, "any_citation_rate": 1.0},
               "multihop": {"accuracy": 0.5}}
    result = metrics.compare(baseline, current, tolerance=0.08)
    assert result["regressions"] == []
    assert set(result["improvements"]) == {"abstention.hallucination_rate", "abstention.recall"}
    assert result["passed"] is True

    # And the reverse move — fewer refusals, more invention — is a regression.
    back = metrics.compare(current, baseline, tolerance=0.08)
    assert set(back["regressions"]) == {"abstention.hallucination_rate", "abstention.recall"}
    assert back["passed"] is False


def test_a_metric_without_questions_is_null_not_zero():
    """Re-scored real-corpus report: 21 answerable, 4 unanswerable, no multi-hop rows.

    Printing `multihop: 0.000` would claim the model failed every multi-hop question;
    there were none. The gate skips the metric instead of comparing a blank.
    """
    rows = [
        {"kind": "answerable", "status": "correct", "correct": True, "hit": True, "mrr": 1.0,
         "supported": True, "abstained": False, "cited": [1]},
    ]
    agg = metrics.aggregate(rows)
    assert agg["multihop"]["accuracy"] is None

    comparison = metrics.compare({"multihop": {"accuracy": None},"answer": {"accuracy": 1.0}},
                                 {"multihop": {"accuracy": 0.5}, "answer": {"accuracy": 1.0}})
    assert "multihop.accuracy" in comparison["skipped"]
    assert comparison["regressions"] == []
    assert comparison["passed"] is True


def test_flip_rate_counts_questions_that_changed_pass_state():
    first = [{"id": "a", "correct": True}, {"id": "b", "correct": False}, {"id": "c", "correct": True}]
    second = [{"id": "a", "correct": True}, {"id": "b", "correct": True}, {"id": "c", "correct": False}]
    flips = metrics.flip_rate(first, second)
    assert flips["flips"] == ["b", "c"]
    assert flips["share"] == pytest.approx(0.6667, abs=1e-3)


def test_corpus_has_three_kinds_and_a_gold_page_for_every_answerable_question():
    rows = corpus.questions()
    assert len(rows) == 60
    assert len({row["id"] for row in rows}) == 60, "question ids must be unique"
    kinds = [row["kind"] for row in rows]
    assert kinds.count("answerable") == 40
    assert kinds.count("unanswerable") == 10
    assert kinds.count("multihop") == 10
    for row in rows:
        if row["kind"] == "answerable":
            pump = next(p for p in corpus.PUMPS if p["model"] == row["model"])
            page = corpus.page_two(pump) if row["page"] == 2 else corpus.page_three(pump)
            text = " ".join(line[3] for line in page)
            assert row["gold"] in text
            # and the fact is *not* on the other page, or the citation score means nothing
            other = corpus.page_three(pump) if row["page"] == 2 else corpus.page_two(pump)
            assert row["gold"] not in " ".join(line[3] for line in other)


def test_corpus_pdfs_are_deterministic(tmp_path):
    first = corpus.write_corpus(tmp_path / "a")
    second = corpus.write_corpus(tmp_path / "b")
    assert [p.name for p in first] == [p.name for p in second]
    for left, right in zip(first, second):
        assert left.read_bytes() == right.read_bytes()


def test_committed_reports_reproduce_the_two_verdicts():
    """The gate's own decisions are part of the deliverable, so they are pinned.

    Two committed runs, two answers that a reader can check against the README: the
    deeper-recall run must pass against its predecessor, and the 1.5B run must fail on
    citation. If a scorer change or an edited report moves either verdict, this fails
    before the badge does.
    """
    import json
    from pathlib import Path

    reports = Path(__file__).resolve().parents[1] / "reports"
    load = lambda name: json.loads((reports / name).read_text(encoding="utf-8"))  # noqa: E731

    baseline, deeper, smaller = (load(name) for name in
                                 ("run_3b_1.json", "run_3b_2.json", "run_1p5b.json"))

    improved = metrics.compare(baseline["aggregate"], deeper["aggregate"],
                               band=metrics.band(baseline["records"]))
    assert improved["passed"] is True
    assert improved["regressions"] == []
    assert improved["improvements"] == ["retrieval.hit_rate", "retrieval.mrr",
                                        "answer.accuracy", "answer.false_abstention_rate"]

    smaller_model = metrics.compare(deeper["aggregate"], smaller["aggregate"],
                                    band=metrics.band(deeper["records"]))
    assert smaller_model["passed"] is False
    assert smaller_model["regressions"] == ["citation.support_rate", "citation.any_citation_rate"]

    # 40 answerable questions in both runs, and the accuracy does not move: the whole
    # point is that the smaller model is not worse at answering, only at sourcing.
    assert deeper["aggregate"]["answer"]["accuracy"] == smaller["aggregate"]["answer"]["accuracy"] == 1.0
    assert smaller["aggregate"]["citation"]["support_rate"] == pytest.approx(0.55)


def test_the_two_small_models_fail_in_opposite_directions():
    """The size ladder is the finding, so its two extremes are pinned, not the ranking.

    0.5B refuses nothing (hallucination 1.000): there are no refusals to measure.
    llama3.2:1b refuses seven answerable questions but cites every right answer.
    Neither statement is a ranking; both would disappear silently if a report were
    regenerated with a different prompt.
    """
    import json
    from pathlib import Path

    reports = Path(__file__).resolve().parents[1] / "reports"
    load = lambda name: json.loads((reports / name).read_text(encoding="utf-8"))["aggregate"]  # noqa: E731

    tiny = load("run_0p5b.json")
    assert tiny["abstention"]["recall"] == 0.0
    assert tiny["abstention"]["hallucination_rate"] == 1.0
    assert tiny["answer"]["accuracy"] < 0.6

    one_b = load("run_llama1b.json")
    assert one_b["citation"]["support_rate"] == 1.0          # the bracket habit survives
    assert one_b["answer"]["false_abstention_rate"] > 0.15    # the answering does not


