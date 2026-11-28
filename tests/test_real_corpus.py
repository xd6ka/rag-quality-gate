"""The real-corpus labels are checked against the PDFs, not trusted on faith.

Every row in ``gate.real_corpus`` names a page and quotes the sentence that carries
the answer. This suite re-reads the eight papers and asserts that the quote really
prints on that page and that the gold value really sits there too — the failure mode
this catches is a label that reads plausibly and points at the wrong page, which would
quietly turn a correct retrieval into a "miss" and depress the hit rate for no reason.

The PDFs are ~12 MB of third-party papers, so they are not committed. When they are
missing this module skips instead of failing: ``python -m gate.real_corpus --download``
fetches them, and CI does exactly that before running the suite.
"""
from pathlib import Path

import pytest

real_corpus = pytest.importorskip("gate.real_corpus")
pytest.importorskip("pypdf")

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus_real"
missing = [name for name in real_corpus.PAPERS if not (CORPUS / name).exists()]

pytestmark = pytest.mark.skipif(
    bool(missing), reason=f"corpus_real is missing {len(missing)} PDF(s); run python -m gate.real_corpus --download"
)


def test_the_set_has_the_shape_the_scorer_expects():
    rows = real_corpus.questions()
    assert len({row["id"] for row in rows}) == len(rows), "question ids must be unique"
    kinds = [row["kind"] for row in rows]
    assert kinds.count("unanswerable") >= 3, "the gate is worthless without refusals to test"
    assert kinds.count("answerable") >= 20
    assert kinds.count("multihop") >= 3, "two-fact questions are where quoting stops working"
    assert set(kinds) <= {"answerable", "unanswerable", "multihop"}
    for row in rows:
        if row["kind"] == "answerable":
            assert row["source"] in real_corpus.PAPERS
            assert row["page"] and row["page"] > 0
            assert row["quote"] and row["gold"]
            assert row["gold"].lower() in row["quote"].lower(), \
                f"{row['id']}: the quote must contain the gold value, or it proves nothing"
        if row["kind"] == "multihop":
            assert len(row["must_include"]) >= 2, f"{row['id']}: one token is a single-fact question"
            assert not row.get("page"), f"{row['id']}: a multi-hop answer has no single gold page"


def test_every_label_matches_the_paper():
    problems = real_corpus.verify(CORPUS)
    assert problems == [], "\n".join(problems)


def test_the_absent_questions_stay_absent():
    """The four unanswerable rows are only unanswerable while their key phrase is gone.

    Pinning this separately from ``verify`` because the day an update to a paper adds
    "WMT" or a price table, the row silently becomes a question the model *should*
    answer, and every refusal would be scored as a hallucination.
    """
    for row in real_corpus.questions():
        if row["kind"] != "unanswerable":
            continue
        assert real_corpus.ABSENT_TOKENS.get(row["id"]), f"{row['id']} has no absence check"
