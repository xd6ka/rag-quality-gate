"""The label validator must see whether a number belongs to the thing the question names.

The bug this exists for: the first version of ``multi-rag-vs-dpr`` asked for DPR's top-20
on Natural Questions and required 59.1% — which is BM25's number, printed in the same
sentence as DPR's 78.4%. Token-exists validation accepted it, two runs were scored against
it, and the README called the model's 76.1% invented when it is a real row of DPR's Table 6.
"""

from __future__ import annotations

from gate import real_corpus
from gate.real_corpus import _subject_near


def test_subject_next_to_the_number_passes():
    texts = {"a.pdf": ["With DPR performing better than BM25 on all datasets, the gap is large: "
                       "78.4% vs. 59.1% for top-20 accuracy on Natural Questions."]}
    assert _subject_near(texts, "59.1%", "BM25") is True


def test_subject_nowhere_near_the_number_fails():
    texts = {"a.pdf": ["Grouped-query attention reduces memory. " * 40 +
                       "The retrieval accuracy reached 59.1% in this setting."]}
    assert _subject_near(texts, "59.1%", "BM25") is False


def test_the_window_is_bounded_not_the_whole_page():
    """A subject 600 characters away is a different claim, even on the same page."""
    filler = "x" * 600
    texts = {"a.pdf": [f"BM25 is a strong baseline. {filler} 59.1% of the questions were answered."]}
    assert _subject_near(texts, "59.1%", "BM25") is False


def test_every_multi_hop_token_has_a_subject():
    """A token without a subject would skip the check silently."""
    for row in real_corpus.QUESTIONS:
        if row["kind"] != "multihop":
            continue
        tokens = set(row["must_include"])
        subjects = {token for token, _ in real_corpus.CLAIMS[row["id"]]}
        assert tokens == subjects, f"{row['id']}: tokens {tokens} vs claims {subjects}"


def test_the_corrected_question_names_the_subject_it_asks_for():
    """DPR's own top-20 is 78.4%, so a question about BM25 is what 59.1% belongs to."""
    row = next(r for r in real_corpus.QUESTIONS if r["id"] == "multi-rag-vs-dpr")
    assert "BM25" in row["question"]
    assert "DPR report" not in row["question"]
