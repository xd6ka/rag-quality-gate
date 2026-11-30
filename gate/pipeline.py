"""The system under test: project one's retrieval and generation, imported.

The gate does not re-implement chunking, retrieval or prompting. It points the RAG
project at its own Chroma directory and calls the same ``Retriever`` and
``answer_question`` the UI calls, so a score here is a score of that pipeline rather
than of a look-alike. The only things this repo decides are the corpus, the labels
and the thresholds.
"""
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_ROOT = Path(os.getenv("RAG_ROOT", str(PROJECT_ROOT.parent / "rag-document-assistant")))
CHROMA_PATH = os.getenv("CHROMA_PATH", str(PROJECT_ROOT / "chroma_db"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "quality_gate")


def _prepare(
    budget: int | None,
    retrieve_k: int | None,
    model: str | None = None,
    chroma_path: str | None = None,
    collection: str | None = None,
    embedding_model: str | None = None,
    source_quota: int | None = None,
    sentences: int | None = None,
) -> None:
    """Environment must be set before project one's config module is imported."""
    if not RAG_ROOT.exists():
        raise RuntimeError(f"RAG project not found at {RAG_ROOT}; set RAG_ROOT")
    os.environ["CHROMA_PATH"] = chroma_path or CHROMA_PATH
    os.environ["CHROMA_COLLECTION"] = collection or COLLECTION
    if budget is not None:
        os.environ["CONTEXT_BUDGET"] = str(budget)
    if retrieve_k is not None:
        os.environ["RETRIEVE_K"] = str(retrieve_k)
    if source_quota is not None:
        # Chunks per document in the candidate pool; 0 restores the global top-k.
        os.environ["SOURCE_QUOTA"] = str(source_quota)
    if sentences is not None:
        # Sentences kept per block; 0 keeps the whole block.
        os.environ["SENTENCES_PER_BLOCK"] = str(sentences)
    if model:
        os.environ["LLM_MODEL"] = model
    if embedding_model:
        # Only takes effect if project one has not been imported yet: its config
        # reads EMBEDDING_MODEL at import time. That is why the embedder ablation
        # runs one subprocess per model instead of flipping a flag in a loop.
        os.environ["EMBEDDING_MODEL"] = embedding_model
    if str(RAG_ROOT) not in sys.path:
        sys.path.insert(0, str(RAG_ROOT))


class Gate:
    # ``retrieve_k=24`` is not a round number by accident: the fixture is 8 PDFs × 3 pages,
    # so 24 chunks is the whole corpus and the recall stage stops truncating. At the
    # pipeline's default of 12, four questions had their gold page ranked 13th–16th by
    # the dense stage and never reached the cross-encoder, which would have put them
    # first — a 0.900 → 1.000 difference in hit rate for a one-number change.
    def __init__(
        self,
        *,
        budget: int | None = 250,
        retrieve_k: int | None = 24,
        model: str | None = None,
        chroma_path: str | None = None,
        collection: str | None = None,
        embedding_model: str | None = None,
        source_quota: int | None = None,
        sentences: int | None = None,
        claim_ask: bool = False,
        tables: bool = False,
    ):
        _prepare(budget, retrieve_k, model, chroma_path, collection, embedding_model, source_quota,
                 sentences)
        from src.config import EMBEDDING_MODEL, LLM_MODEL, SENTENCES_PER_BLOCK, SOURCE_QUOTA  # noqa: PLC0415
        from src.generation import answer_question  # noqa: PLC0415
        from src.retrieval import Retriever  # noqa: PLC0415
        from src.store import DocumentStore  # noqa: PLC0415

        self.model = LLM_MODEL
        self.embedding_model = EMBEDDING_MODEL
        self.source_quota = SOURCE_QUOTA
        self.sentences = SENTENCES_PER_BLOCK
        self.claim_ask = claim_ask
        self.tables = tables
        self.pdf_root = PROJECT_ROOT / "corpus_real"
        self._DocumentStore = DocumentStore
        self._answer_question = answer_question
        self._Retriever = Retriever

    # -- corpus ---------------------------------------------------------------
    def index(self, corpus_dir: Path | str) -> dict:
        from src.ingest import ingest_path  # noqa: PLC0415

        store = self._DocumentStore()
        done = []
        for pdf in sorted(Path(corpus_dir).glob("*.pdf")):
            result = ingest_path(pdf, store=store)
            done.append({"file": pdf.name, "chunks": result.get("chunks"), "pages": result.get("pages")})
        return {"documents": done, "chunks_total": store.count()}

    def chunks(self) -> int:
        return self._DocumentStore().count()

    # -- retrieval only -------------------------------------------------------
    def retrieve(self, question: str, *, k: int = 4, mmr: bool = True, cross_encoder: bool = True) -> list:
        """The retrieval half of ``ask``, without a model call.

        An embedder ablation needs ranks, not answers, and generating 60 answers
        per cell would cost hours to change nothing about the number under test.
        """
        store = self._DocumentStore()
        retriever = self._Retriever(store)
        return retriever.retrieve(question, k=k, rerank=mmr, cross_encoder=cross_encoder)

    # -- one question ---------------------------------------------------------
    def _with_table_cells(self, question: str, chunk):
        """Append `row · column = value` cells recovered from the page the block came from.

        The raw block keeps its place in the prompt: the model is not asked to read a table
        row from ten undelimited floats, but it still sees the prose around the table.
        """
        from gate.tables import tables_for  # noqa: PLC0415

        pdf = self.pdf_root / chunk.source
        rendered = []
        for table in tables_for(pdf, chunk.page):
            text = table.render(question, max_cells=8)
            if text:
                rendered.append(text)
        if not rendered:
            return chunk
        from src.store import RetrievedChunk  # noqa: PLC0415

        return RetrievedChunk(
            text=chunk.text + "\n\n" + "\n\n".join(rendered),
            source=chunk.source,
            page=chunk.page,
            score=chunk.score,
            embedding=getattr(chunk, "embedding", None),
            rerank_score=getattr(chunk, "rerank_score", None),
        )

    def ask(self, question: str, *, k: int = 4, rerank: bool = True, max_tokens: int = 96) -> dict:
        store = self._DocumentStore()
        retriever = self._Retriever(store)
        started = time.perf_counter()
        contexts = retriever.retrieve(question, k=k, rerank=rerank)
        if self.tables:
            contexts = [self._with_table_cells(question, chunk) for chunk in contexts]
        retrieve_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        claim_info = None
        if self.claim_ask and contexts:
            from src.claim_ask import decomposed_answer  # noqa: PLC0415
            from src.query_split import split_question  # noqa: PLC0415

            clauses = split_question(question)
            if len(clauses) > 1:
                answer, claim_info = decomposed_answer(question, contexts, model=self.model)
            else:
                answer = self._answer_question(question, contexts, temperature=0.2, max_tokens=max_tokens)
        else:
            answer = self._answer_question(question, contexts, temperature=0.2, max_tokens=max_tokens) if contexts else ""
        generate_ms = (time.perf_counter() - started) * 1000
        return {
            "contexts": contexts,
            "answer": answer,
            "claim": claim_info,
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
        }
