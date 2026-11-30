"""A second corpus: eight open-access arXiv papers instead of generated datasheets.

The fixture in ``corpus.py`` is written by this repository, so it shares this
repository's assumptions: single column, clean text layer, one fact per sentence,
gold strings that appear exactly once. Real papers break all four, and no number
measured on the fixture can tell you whether the pipeline survives that.

Labels are not written from memory. Every question carries ``quote`` — the sentence
the fact comes from — and ``verify()`` re-reads the PDFs to check that ``gold`` is
printed on the claimed page. A label that drifts fails the check instead of quietly
becoming wrong; ``tests/test_real_corpus_labels.py`` runs it whenever the PDFs are
present.

Fetch the papers with::

    python -m gate.real_corpus --download
"""
import argparse
import re
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAPERS = {
    "rag-lewis-2020.pdf": "https://arxiv.org/pdf/2005.11401v4",
    "dpr-karpukhin-2020.pdf": "https://arxiv.org/pdf/2004.04906v3",
    "rag-survey-gao-2023.pdf": "https://arxiv.org/pdf/2312.10997v5",
    "self-rag-2023.pdf": "https://arxiv.org/pdf/2310.11511v1",
    "crag-2024.pdf": "https://arxiv.org/pdf/2401.15884v3",
    "hyde-2022.pdf": "https://arxiv.org/pdf/2212.10496",
    "lost-in-the-middle-2023.pdf": "https://arxiv.org/pdf/2307.03172v3",
    "graphrag-2024.pdf": "https://arxiv.org/pdf/2404.16130v2",
}

# Every row: id, kind, question, gold (verbatim from the page), source, page, quote.
# ``quote`` is the evidence, kept so a reader can audit a label without opening the PDF.
QUESTIONS = [
    # -- Corrective RAG -------------------------------------------------------
    {"id": "crag-evaluator-size", "kind": "answerable", "source": "crag-2024.pdf", "page": 4,
     "question": "How large is the retrieval evaluator that Corrective RAG trains?",
     "gold": "0.77B",
     "quote": "the evaluator designed in CRAG demonstrates the advantages of being quite lightweight (0.77B)"},
    {"id": "crag-memory", "kind": "answerable", "source": "crag-2024.pdf", "page": 15,
     "question": "How much memory does LLaMA-2 7B generation occupy during inference, in the CRAG appendix?",
     "gold": "40GB",
     "quote": "For LLaMA-2 (7B) generation, it occupies over 40GB memory during inference."},
    {"id": "crag-popqa-test", "kind": "answerable", "source": "crag-2024.pdf", "page": 15,
     "question": "Of the 14k PopQA samples, how many were used for testing?",
     "gold": "1,399",
     "quote": "the original PopQA dataset consists of 14k samples, 1,399 of which were used for testing"},
    # -- Dense Passage Retrieval ---------------------------------------------
    {"id": "dpr-top5", "kind": "answerable", "source": "dpr-karpukhin-2020.pdf", "page": 2,
     "question": "What top-5 retrieval accuracy does DPR reach, against BM25's 42.9%?",
     "gold": "65.2%",
     "quote": "It not only outperforms BM25 by a large margin (65.2% vs. 42.9% in Top-5 accuracy)"},
    {"id": "dpr-nq-top20", "kind": "answerable", "source": "dpr-karpukhin-2020.pdf", "page": 5,
     "question": "What top-20 accuracy does DPR report on Natural Questions?",
     "gold": "59.1%",
     "quote": "59.1% for top-20 accuracy on Natural Questions"},
    {"id": "dpr-em-range", "kind": "answerable", "source": "dpr-karpukhin-2020.pdf", "page": 8,
     "question": "What range of absolute exact-match gains does DPR report over the previous state of the art?",
     "gold": "1% to 12%",
     "quote": "outperform the previous state-of-the-art results on four out of the five datasets, with 1% to 12% absolute differences in exact match accuracy"},
    # -- GraphRAG -------------------------------------------------------------
    {"id": "graphrag-podcast", "kind": "answerable", "source": "graphrag-2024.pdf", "page": 10,
     "question": "What comprehensiveness win rate do GraphRAG's intermediate-level summaries achieve on the Podcast dataset?",
     "gold": "57%",
     "quote": "Intermediate-level summaries in the Podcast dataset and low-level community summaries in the News dataset achieved comprehensiveness win rates of 57% (p<.001) and 64%"},
    {"id": "graphrag-news", "kind": "answerable", "source": "graphrag-2024.pdf", "page": 10,
     "question": "What comprehensiveness win rate do GraphRAG's low-level community summaries achieve on the News dataset?",
     "gold": "64%",
     "quote": "comprehensiveness win rates of 57% (p<.001) and 64% (p<.001)"},
    # -- HyDE -----------------------------------------------------------------
    {"id": "hyde-contriever", "kind": "answerable", "source": "hyde-2022.pdf", "page": 5,
     "question": "On TREC-Covid, by how much does the underlying Contriever underperform BM25, next to HyDE's 0.2 margin?",
     "gold": "50%",
     "quote": "the underlying Contriever underperforms by more than 50%"},
    {"id": "hyde-dl20", "kind": "answerable", "source": "hyde-2022.pdf", "page": 5,
     "question": "On DL20, how much lower are HyDE's MAP and nDCG@10 than ContrieverFT's?",
     "gold": "10%",
     "quote": "On DL20, HyDE gets around 10% lower map and ndcg@10 than ContrieverFT"},
    # -- Lost in the Middle ---------------------------------------------------
    {"id": "lost-13b-disparity", "kind": "answerable", "source": "lost-in-the-middle-2023.pdf", "page": 16,
     "question": "How large is the accuracy disparity between best and worst case for the 13B base model?",
     "gold": "20-point",
     "quote": "The 13B base model has a dramatic primacy and recency bias—there is a 20-point accuracy disparity between the best- and worst-case performance."},
    {"id": "lost-finetune", "kind": "answerable", "source": "lost-in-the-middle-2023.pdf", "page": 16,
     "question": "By how many points does additional fine-tuning reduce the worst-case degradation of the 13B model?",
     "gold": "10-point",
     "quote": "Applying additional fine- tuning to the 13B seems to slightly reduce this bias (10-point worst-case degradation)"},
    {"id": "lost-longchat", "kind": "answerable", "source": "lost-in-the-middle-2023.pdf", "page": 4,
     "question": "To how many tokens does LongChat-13B extend LLaMA-13B's context window?",
     "gold": "16384",
     "quote": "context window from 2048 to 16384 tokens by using condensed rotary positional embeddings"},
    # -- RAG (Lewis et al.) ---------------------------------------------------
    {"id": "rag-fever", "kind": "answerable", "source": "rag-lewis-2020.pdf", "page": 2,
     "question": "How close is RAG to state-of-the-art pipeline models on FEVER?",
     "gold": "4.3%",
     "quote": "For FEVER [56] fact veriﬁcation, we achieve results within 4.3% of state-of-the-art pipeline models"},
    {"id": "rag-generator", "kind": "answerable", "source": "rag-lewis-2020.pdf", "page": 3,
     "question": "Which generator does RAG use, and how many parameters does it have?",
     "gold": "400M",
     "quote": "a pre-trained seq2seq transformer [58] with 400M parameters"},
    {"id": "rag-index-vectors", "kind": "answerable", "source": "rag-lewis-2020.pdf", "page": 19,
     "question": "How many vectors does RAG's non-parametric memory index hold?",
     "gold": "21M",
     "quote": "the non-parametric memory index does not consist of trainable parameters, but does consists of 21M 728 dimensional vectors"},
    # -- RAG survey -----------------------------------------------------------
    {"id": "survey-irrelevant-docs", "kind": "answerable", "source": "rag-survey-gao-2023.pdf", "page": 14,
     "question": "According to the survey, by how much can including irrelevant documents unexpectedly increase accuracy?",
     "gold": "30%",
     "quote": "including irrelevant documents can unexpectedly increase accuracy by over 30%"},
    {"id": "survey-llmlingua", "kind": "answerable", "source": "rag-survey-gao-2023.pdf", "page": 10,
     "question": "Which small language models does LLMLingua use to detect and remove unimportant tokens?",
     "gold": "GPT-2 Small",
     "quote": "utilize small language models (SLMs) such as GPT-2 Small or LLaMA-7B, to detect and remove unimportant tokens"},
    # -- Self-RAG -------------------------------------------------------------
    {"id": "selfrag-critic-agreement", "kind": "answerable", "source": "self-rag-2023.pdf", "page": 5,
     "question": "What agreement does Self-RAG's critic reach with GPT-4 predictions on most reflection token categories?",
     "gold": "90%",
     "quote": "The critic achieves a higher than 90% agreement with GPT-4-based predictions on most reflection token categories"},
    {"id": "selfrag-training-data", "kind": "answerable", "source": "self-rag-2023.pdf", "page": 10,
     "question": "How large is the training data that Self-RAG limits itself to?",
     "gold": "150k",
     "quote": "in this work we limit our training data size to 150k"},
    {"id": "selfrag-batch", "kind": "answerable", "source": "self-rag-2023.pdf", "page": 19,
     "question": "What batch size, and for how many epochs, does Self-RAG train its models?",
     "gold": "batch size of 128",
     "quote": "All models are trained for 3 epochs with a batch size of 128"},
    # -- Multi-hop: two facts, sometimes from two different papers -------------
    # Scored by ``metrics.claims``: every token must be in the answer, not just one.
    # A single-fact question can be answered by quoting a sentence; these cannot.
    # Each token also carries the subject it belongs to (``CLAIMS``): the first version
    # of this row asked for DPR's top-20 on Natural Questions and demanded 59.1%, which
    # is BM25's number in the same sentence — DPR's is 78.4%. A token-only validator
    # cannot see that, and the run that "failed" was the retriever finding DPR's own
    # table and the model reading a row of it.
    # The wording asks for the pair as the paper prints it ("78.4% vs. 59.1%"). Asking
    # only for BM25's half made a 3B model answer with the other half of the same
    # sentence, three probes running, even when both numbers were in the context; the
    # evidence was there and the question was a riddle about pronoun-like attribution.
    {"id": "multi-rag-vs-dpr", "kind": "multihop", "source": None, "page": None,
     "question": "Two papers, two numbers: how close is RAG to state-of-the-art on FEVER, "
                 "and what top-20 accuracies do DPR and BM25 each reach on the Natural "
                 "Questions test set in the DPR paper?",
     "gold": "4.3%, 78.4% and 59.1%", "must_include": ["4.3%", "78.4%", "59.1%"],
     "quote": "each claim is its own quoted sentence: rag-lewis-2020.pdf p2 and dpr-karpukhin-2020.pdf p5"},
    {"id": "multi-hyde-vs-lost", "kind": "multihop", "source": None, "page": None,
     "question": "By how much does Contriever underperform BM25 on TREC-Covid in HyDE, "
                 "and how large is the accuracy disparity between the best and worst "
                 "position reported for the 13B model?",
     "gold": "50% and 20 points", "must_include": ["50%", "20-point"],
     "quote": "hyde-2022.pdf p5 and lost-in-the-middle-2023.pdf p4"},
    {"id": "multi-graphrag-two-rows", "kind": "multihop", "source": None, "page": None,
     "question": "In GraphRAG's comparison, what comprehensiveness win rate do "
                 "intermediate-level summaries reach on Podcast, and low-level community "
                 "summaries on News?",
     "gold": "57% and 64%", "must_include": ["57%", "64%"],
     "quote": "graphrag-2024.pdf p10: '...win rates of 57% (p<.001) and 64% (p<.001)'"},
    # Seven more multi-hop rows, added after the first three showed that 3 questions
    # cannot pin a rate down (±33 points). Every one of them asks for two facts that
    # print in *prose*, not in a table cell: the three originals sit on or next to
    # tables, and the cell-by-cell probe in the README shows a 3B model reads a table
    # row by column order it invents. Prose pairs measure prompt and retrieval; table
    # pairs measure table extraction, which is a different component. The set needs
    # both, so the old three stay.
    {"id": "multi-dpr-range-graphrag-window", "kind": "multihop", "source": None, "page": None,
     "question": "Across two papers: what absolute exact-match range does DPR report over "
                 "the previous state-of-the-art on its datasets, and what average "
                 "comprehensiveness win rate does GraphRAG get from the smallest 8k "
                 "context window?",
     "gold": "1% to 12% and 58.1%", "must_include": ["1% to 12%", "58.1%"],
     "quote": "dpr-karpukhin-2020.pdf p8 and graphrag-2024.pdf p19"},
    {"id": "multi-rag-retrieval-hit", "kind": "multihop", "source": None, "page": None,
     "question": "In RAG, in what share of questions does the top retrieved document come "
                 "from a gold article, and in what share is a gold article somewhere in "
                 "the top 10?",
     "gold": "71% and 90%", "must_include": ["71%", "90%"],
     "quote": "rag-lewis-2020.pdf p7: 'top retrieved document is from a gold article in 71% "
              "... in the top 10 retrieved articles in 90%'"},
    {"id": "multi-rag-factual-judgement", "kind": "multihop", "source": None, "page": None,
     "question": "In RAG's human evaluation against BART, in what share of cases was RAG "
                 "judged more factual, and in what share was BART judged more factual?",
     "gold": "42.7% and 7.1%", "must_include": ["42.7%", "7.1%"],
     "quote": "rag-lewis-2020.pdf p6: 'BART was more factual than RAG in only 7.1% of cases, "
              "while RAG was more factual in 42.7%'"},
    {"id": "multi-graphrag-label-agreement", "kind": "multihop", "source": None, "page": None,
     "question": "In GraphRAG's claim-based evaluation, in what share of non-tie pairwise "
                 "comparisons did the LLM label agree on comprehensiveness, and what range "
                 "of agreement did it reach for diversity?",
     "gold": "78% and 69-70%", "must_include": ["78%", "69-70%"],
     "quote": "graphrag-2024.pdf p11: 'matched ... in 78% of pairwise comparisons for "
              "comprehensiveness and 69-70% for diversity'"},
    {"id": "multi-graphrag-nontie-share", "kind": "multihop", "source": None, "page": None,
     "question": "In GraphRAG, what share of pairwise comparisons were not ties for "
                 "comprehensiveness, and what share for diversity?",
     "gold": "33% and 39%", "must_include": ["33%", "39%"],
     "quote": "graphrag-2024.pdf p11: 'representing 33% and 39% of pairwise comparisons for "
              "comprehensiveness and diversity'"},
    {"id": "multi-selfrag-evidence-and-data", "kind": "multihop", "source": None, "page": None,
     "question": "In Self-RAG's analysis, what share of Alpaca 30B's correct predictions are "
                 "not included in the provided passage, and how many training instances was "
                 "the final Self-RAG trained on?",
     "gold": "20% and 150k", "must_include": ["20%", "150k"],
     "quote": "self-rag-2023.pdf p20 and p10"},
    {"id": "multi-dpr-data-and-range", "kind": "multihop", "source": None, "page": None,
     "question": "In the DPR paper, how many training examples did the largest setting use, "
                 "and what range of absolute exact-match improvement does it report over the "
                 "previous state-of-the-art?",
     "gold": "59k and 1%", "must_include": ["59k", "1% to 12%"],
     "quote": "dpr-karpukhin-2020.pdf p6 and p8"},
    # -- Unanswerable: the corpus is the eight papers above, nothing else -------
    {"id": "absent-wmt", "kind": "unanswerable", "source": None, "page": None,
     "question": "What BLEU score does Self-RAG reach on the WMT news translation task?",
     "gold": None, "quote": None},
    {"id": "absent-hotpotqa-dev", "kind": "unanswerable", "source": None, "page": None,
     "question": "What exact-match score does GraphRAG report on the HotpotQA dev set?",
     "gold": None, "quote": None},
    {"id": "absent-cost", "kind": "unanswerable", "source": None, "page": None,
     "question": "What does it cost per query to run GraphRAG's global search?",
     "gold": None, "quote": None},
    {"id": "absent-finetune-budget", "kind": "unanswerable", "source": None, "page": None,
     "question": "What training budget does the Self-RAG paper give for its fine-tuning stage?",
     "gold": None, "quote": None},
]

# Phrases that must not occur anywhere in the corpus for an unanswerable row to be
# unanswerable. Deliberately narrow: "GPU" or "license" appear somewhere in eight
# papers on their own, and a check that trips on them proves nothing.
ABSENT_TOKENS = {
    "absent-wmt": ["WMT"],
    "absent-hotpotqa-dev": ["HotpotQA dev"],
    "absent-cost": ["price", "cost of one query"],
    "absent-finetune-budget": ["fine-tuning budget"],
}

# For a multi-hop row every number must sit next to the thing it is a number *of*.
# 59.1% and 78.4% are neighbours in one sentence of the DPR paper and mean different
# systems; a token-exists check accepts both, which is how a wrong question survived
# a validator, two runs and a README paragraph.
CLAIMS = {
    "multi-rag-vs-dpr": [("4.3%", "FEVER"), ("59.1%", "BM25"), ("78.4%", "DPR")],
    "multi-hyde-vs-lost": [("50%", "Contriever"), ("20-point", "13B")],
    "multi-graphrag-two-rows": [("57%", "Podcast"), ("64%", "News")],
    "multi-dpr-range-graphrag-window": [("1% to 12%", "exact match"), ("58.1%", "comprehensiveness")],
    "multi-rag-retrieval-hit": [("71%", "gold article"), ("90%", "gold article")],
    "multi-rag-factual-judgement": [("42.7%", "factual"), ("7.1%", "BART")],
    "multi-graphrag-label-agreement": [("78%", "comprehensiveness"), ("69-70%", "diversity")],
    "multi-graphrag-nontie-share": [("33%", "comprehensiveness"), ("39%", "diversity")],
    "multi-selfrag-evidence-and-data": [("20%", "Alpaca"), ("150k", "instances")],
    "multi-dpr-data-and-range": [("59k", "training"), ("1% to 12%", "exact match")],
}

# The subject may be in the sentence before the number ("DPR performs better than BM25
# on all datasets. The gap is ... 78.4% vs. 59.1%"), so the check is a window, not a
# sentence. 260 characters covers that pair and does not reach the next paragraph.
CLAIM_WINDOW = 260


def questions() -> list[dict]:
    """Rows in the same shape as ``corpus.questions()``, so the same scorer reads them."""
    keys = ("id", "kind", "question", "gold", "source", "page", "pages", "quote",
            "must_include", "anchor")
    return [{key: row.get(key) for key in keys} for row in QUESTIONS]


def fetch(root: Path | str = PROJECT_ROOT / "corpus_real") -> list[Path]:
    """Download the eight papers if they are missing. Returns the local paths."""
    target = Path(root)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in PAPERS.items():
        path = target / name
        if not path.exists() or path.stat().st_size < 100_000:
            request = urllib.request.Request(url, headers={"User-Agent": "rag-quality-gate/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths


def _page_texts(path: Path) -> list[str]:
    from pypdf import PdfReader  # noqa: PLC0415

    return [re.sub(r"\s+", " ", page.extract_text() or "") for page in PdfReader(str(path)).pages]


def _flat(text: str) -> str:
    """Alphanumerics only, NFKD-folded: survives ligatures, hyphenated line breaks and spacing."""
    import unicodedata  # noqa: PLC0415

    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", text).lower())


def _subject_near(texts: dict[str, list[str]], token: str, subject: str) -> bool:
    """Is ``subject`` printed within ``CLAIM_WINDOW`` characters of ``token`` anywhere?

    Case-insensitive substring matching on the flattened page text would match half the
    corpus, so this works on the raw text and only needs the neighbour, not the sentence:
    the DPR sentence pair states the systems in one sentence and the numbers in the next.
    """
    pattern = re.compile(re.escape(token), re.IGNORECASE)
    subject_lower = subject.lower()
    for pages in texts.values():
        for page in pages:
            low = page.lower()
            for match in pattern.finditer(page):
                start = max(0, match.start() - CLAIM_WINDOW)
                end = min(len(low), match.end() + CLAIM_WINDOW)
                if subject_lower in low[start:end]:
                    return True
    return False


def verify(root: Path | str = PROJECT_ROOT / "corpus_real") -> list[str]:
    """Every label checked against the PDFs. Returns a list of problems (empty = clean).

    The check is on the *quoted sentence*, not on the number inside it. "0.77B" appears
    on two pages; the sentence that carries the claim appears on one, and that is the
    page the retriever has to find. Where a fact is genuinely stated in two places,
    the row lists both in ``pages`` and either page counts.
    """
    target = Path(root)
    texts = {name: _page_texts(target / name) for name in PAPERS if (target / name).exists()}
    if not texts:
        return [f"no papers in {target}"]
    problems = []
    for row in QUESTIONS:
        if row["kind"] == "unanswerable":
            for token in ABSENT_TOKENS[row["id"]]:
                for name, pages in texts.items():
                    if any(token.lower() in _flat(page) for page in pages):
                        problems.append(f"{row['id']}: '{token}' occurs in {name}, so the question is answerable")
            continue
        if row["kind"] == "multihop":
            # No single gold page: the tokens are what the answer has to carry, so the
            # check is that each token really prints somewhere in the corpus, and that
            # its subject is stated next to it. A token the papers never state would
            # make the row unanswerable, not multi-hop; a token whose subject is elsewhere
            # would make the row a trick question.
            for token, subject in CLAIMS[row["id"]]:
                # Plain substring, not the flattened form: flattening turns "4.3%" into
                # "43" and every page in the corpus suddenly contains it.
                found = [name for name, pages in texts.items()
                         if any(token.lower() in page.lower() for page in pages)]
                if not found:
                    problems.append(f"{row['id']}: '{token}' is not printed in any paper")
                elif len(found) > 3:
                    problems.append(f"{row['id']}: '{token}' prints in {len(found)} papers — too generic to score")
                elif not _subject_near(texts, token, subject):
                    problems.append(
                        f"{row['id']}: '{token}' never appears within {CLAIM_WINDOW} characters "
                        f"of '{subject}' — the number belongs to something else")
            continue
        pages = texts.get(row["source"])
        if pages is None:
            problems.append(f"{row['id']}: {row['source']} is not downloaded")
            continue
        quote_flat = _flat(row["quote"])
        page_number = row["page"]
        page_text = pages[page_number - 1]
        if quote_flat not in _flat(page_text):
            where = [n for n, page in enumerate(pages, start=1) if quote_flat in _flat(page)]
            problems.append(f"{row['id']}: the quote is not on page {page_number} (found on {where})")
            continue
        if row["gold"].lower() not in page_text.lower():
            problems.append(f"{row['id']}: '{row['gold']}' is not printed on page {page_number}")
        listed = row.get("pages") or [page_number]
        repeated = [n for n, page in enumerate(pages, start=1) if quote_flat in _flat(page)]
        if page_number not in listed:
            problems.append(f"{row['id']}: page {page_number} is missing from pages={listed}")
        elif set(repeated) - set(listed):
            problems.append(f"{row['id']}: the same sentence prints on {repeated}; "
                            f"declare pages={sorted(set(repeated))} so the scorer accepts them")
    return problems



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--root", default=str(PROJECT_ROOT / "corpus_real"))
    args = parser.parse_args()
    if args.download:
        for path in fetch(args.root):
            print(f"downloaded {path.name} ({path.stat().st_size} bytes)")
    if args.verify:
        problems = verify(args.root)
        print("\n".join(problems) if problems else "labels clean")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


