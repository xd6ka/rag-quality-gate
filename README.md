# rag-quality-gate

[![tests](https://github.com/xd6ka/rag-quality-gate/actions/workflows/tests.yml/badge.svg)](https://github.com/xd6ka/rag-quality-gate/actions/workflows/tests.yml)

An answer-quality gate for the RAG pipeline from
[rag-document-assistant](https://github.com/xd6ka/rag-document-assistant): a labelled
golden set, three scores that are usually conflated — retrieval rank, answer
correctness, citation support — and a comparison against a committed baseline that
exits non-zero when quality drops.

Part of a four-project set measured on one laptop:
[agent-toolbench](https://github.com/xd6ka/agent-toolbench) (tool-calling agent with its
own reliability benchmark), [pdf-field-extractor](https://github.com/xd6ka/pdf-field-extractor)
(schema-checked extraction with field-level F1), [rag-service](https://github.com/xd6ka/rag-service)
(the same pipeline served, with measured p50/p95), and this one, which asks whether the
answers were any good.

## What it found

**A retrieval stage that cut at half the corpus.** The pipeline pulls 12 candidates before
reranking; the fixture is 8 datasheets × 3 pages = 24 chunks, so 12 is exactly half. Four
questions had their gold page ranked 13th–16th by the dense stage — and the cross-encoder
would have put those chunks **first**. They never got the chance, the model answered from a
neighbouring page, and the gate scored it wrong. Raising the recall depth to 24 (one number)
moves four metrics in the same run:

| | recall depth 12 | recall depth 24 |
|---|---|---|
| retrieval hit rate / MRR | 0.900 / 0.900 | **1.000 / 1.000** |
| answer accuracy (40 answerable) | 0.900 (36/40) | **1.000 (40/40)** |
| false abstention | 0.100 (4/40) | **0.000** |

That is `reports/run_3b_1.json` → `reports/run_3b_2.json`, same model, same prompt, same
`k=4`, five questions flipped (`run_3b_2.compare.json`). Nothing about the LLM changed, which
is why a model-only benchmark would never have seen it.

**Abstention fails by drift, not by invention.** Of the ten questions whose answer is absent
from the corpus, the 3B model refused seven and answered three — and all three
"hallucinations" are *true statements about a different attribute*: asked for a spare part
number, it answers "the shaft seal material for the PX-24 is Viton". Every sentence is
supported by a real page and cited correctly. A guardrail that scans for invented numbers
passes all three.

**Half the memory, the same accuracy, no provenance.** `qwen2.5:1.5b` answers **40 of 40**
single-fact questions correctly — exactly the 3B score — while citation support falls
1.000 → 0.550: **17 of those 40 right answers arrive with no `[n]` at all**
("The PX-12 carries a pressure rating of 10 bar."). A correctness-only benchmark reports a
free 53% memory saving. The gate returns **FAIL** on citation alone
(`run_1p5b.compare.json`). The little model is also the more cautious one: it refuses 9 of 10
unanswerable questions against 7, so "smaller" is not a uniform downgrade — it trades
provenance for abstention.

**Multi-hop is a model limit, not a context limit.** Cross-document questions ("which pump
is the heaviest?") sit at 0.500. Doubling the context to `k=8` does not move it —
`reports/multihop_k8.json` is 5/10, the same as `k=4`. The facts are all retrievable; the 3B
model cannot compare eight datasheets, and paying for more context does not fix that.

**Two-fact questions fail on column alignment, and cells fix it.** On the real-paper set the
10 two-fact questions score 7/10 while the facts are all retrieved: the 3B reads a printed
table row and assigns columns by its own convention. Recovering the cells as
`row · column = value` (`gate/tables.py`, no OCR) lifts the same run to **9/10**, with both
table-flavoured questions flipping and prose staying at 7/7. Details in
[the real-corpus section](#the-same-gate-on-real-papers-and-what-the-fixture-was-hiding).

**The fixture is too easy, and it took real papers to prove it.** A second set of eight
open-access arXiv papers (1,005 chunks, 154 pages) drops accuracy 1.000 → 0.762, citation
support 1.000 → 0.563, and refusal recall 0.700 → 0.500 — with one invention that carries a
number, a benchmark name and a citation for a sentence no paper contains. Halving the context
block to the pipeline's shipped 250 characters then trades three answers for two refusals and
citation support 0.563 → 0.857: on a paper, a block is a claim, not a paragraph. Building that
set also found two scorer bugs: `\b57%\b` can never match, and `1,399` ≠ `1399` to a substring
check — six verbatim-correct answers were scored wrong until both were fixed. Details in
[the real-corpus section](#the-same-gate-on-real-papers-and-what-the-fixture-was-hiding).

## Four models, four failure modes

Same corpus, same `k=4`, same prompt, same 60 questions, four local models:

| model | on disk | accuracy (40) | false abstention | abstention recall (10) | hallucination | citation support | multi-hop (10) |
|---|---|---|---|---|---|---|---|---|
| `qwen2.5:0.5b` | 397 MB | 0.575 (23/40) | 0.000 | **0.000** | **1.000** | 0.391 (9/23) | 0.300 |
| `llama3.2:1b` | 1.3 GB | 0.825 (33/40) | 0.175 (7/40) | 0.700 | 0.300 | **1.000** | 0.200 |
| `qwen2.5:1.5b` | 986 MB | 1.000 | 0.000 | 0.900 | 0.100 | 0.550 | 0.500 |
| `qwen2.5:3b` | 1.9 GB | 1.000 | 0.000 | 0.700 | 0.300 | 1.000 | 0.500 |

Every one of them is wrong in a different place, and the gate fails three of the four for
three different reasons (`run_0p5b.compare.json`, `run_llama1b.compare.json`,
`run_1p5b.compare.json`):

- **0.5B does not refuse.** Zero of ten unanswerable questions are refused — it answers every
  one of them, and 17 of 40 answerable questions come back wrong. Accuracy 0.575,
  hallucination 1.000. A model this small does not have the failure mode "too cautious"; it
  has the failure mode "no idea that a question can be unanswerable".
- **`llama3.2:1b` refuses too much and cannot compare.** Accuracy 0.825 with **seven**
  false abstentions on questions the corpus answers, and multi-hop 0.200 — the worst of the
  four at cross-document work. But it cites perfectly (1.000): the bracket habit survives at
  1.3 GB where the facts do not.
- **`qwen2.5:1.5b` is the one that answers right and cannot say where.** 40/40 accuracy,
  9/10 refusals, and citation support 0.550.
- **3B answers everything and still fails at abstention and at four-document questions:**
  7/10 refusals, 5/10 multi-hop.

So "smaller" is not one axis. Two models under 1.5 GB disagree about which failure they
have — one refuses nothing, one refuses everything it is unsure of — and the citation
metric, which looks like it should degrade with size, is worse at 1.5B than at 1B llama.
That is what a labelled set buys: not a ranking, but a per-model failure map.

## The golden set

Eight fictional pump datasheets, three pages each, generated by this repo's own PDF writer
(`gate/pdfwriter.py`): page 1 general, page 2 hydraulic data, page 3 installation data. The
ground truth is checkable by construction — every answerable question knows its gold string
*and* the page that states it, which is what makes a citation scoreable.

| kind | count | gold | what it measures |
|---|---|---|---|
| answerable | 40 (8 models × flow / head / pressure / seal / dry weight) | value + page | retrieval rank, correctness, citation support |
| unanswerable | 10 (warranty, price, spare part, recalibration) | none | does it refuse, or answer something else |
| multi-hop | 10 (superlatives, which models share a seal, thresholds) | every required model code | answering across several documents |

The unanswerable questions are about facts no page mentions. They exist to measure
abstention, not to be guessed — and the model has no way to know they are special, which is
the point. The five answerable questions per pump deliberately split 3/2 across pages 2 and
3, so an answer taken from the wrong page of the right document is visible to the citation
score.

## Numbers

Config: `k=4` context blocks, 250 characters per block, 96 answer tokens, cross-encoder
reranking plus MMR, `qwen2.5:3b` on CPU, `temperature 0.2`, 60 questions. `depth 12` is the
pipeline's own default; `depth 24` is the same run with `--retrieve-k 24`. `1.5b` is the same
configuration as `depth 24` with the 986 MB model.

| metric | depth 12 (3B) | depth 24 (3B) | depth 24 repeat | `1.5b` |
|---|---|---|---|---|
| retrieval hit rate (gold page in context) | 0.900 | **1.000** | 1.000 | 1.000 |
| retrieval MRR | 0.900 | **1.000** | 1.000 | 1.000 |
| answer accuracy (40 answerable) | 0.900 | **1.000** | 1.000 | 1.000 |
| false abstention on answerable | 0.100 | **0.000** | 0.000 | 0.000 |
| abstention recall (10 unanswerable) | 0.700 | 0.700 | 0.700 | **0.900** |
| hallucination rate (answered anyway) | 0.300 | 0.300 | 0.300 | **0.100** |
| citation support (cited the gold page) | 1.000 | 1.000 | 1.000 | **0.550** |
| any citation at all | 1.000 | 1.000 | 1.000 | **0.575** |
| multi-hop accuracy (10) | 0.600 | 0.500 | 0.500 | 0.500 |
| wall clock | 1319.8 s | 1362.6 s | 1344.8 s | 787.0 s |

Reports committed: `run_3b_1.json`, `run_3b_2.json`, `run_3b_3.json`, `run_1p5b.json`,
`run_0p5b.json`, `run_llama1b.json`, `multihop_k8.json`, and the comparisons
`run_3b_2.compare.json`, `run_3b_3.compare.json`, `run_1p5b.compare.json`,
`run_0p5b.compare.json`, `run_llama1b.compare.json`. `citation.support_rate` is conditional
on being correct — "when it was right, did it say where the fact lives".

**The repeat run reproduced all sixty verdicts.** `run_3b_3.json` is the same command as
`run_3b_2`, four slices later, and `run_3b_3.compare.json` reports **0 flips**: same
answers, same ranks, same citations. On this machine and this prompt, decoding is
deterministic enough that the fixture has no sampling noise to measure — which turns the
multi-hop 0.600 → 0.500 loss into a real effect rather than a coin toss: the deeper recall
changes which four blocks reach the model, and `multi-05` then names two of three PTFE
models instead of all three. One question bought four.

The earlier 36-question fixture lives in `reports/legacy-36q/` and is not comparable with
these numbers: the set, the labels and the band all changed.

## The embedder is not the lever it looks like

Retrieval only, no model: rank the gold page for the 50 questions that have a
`source`/`page` label, under two embedders of the same size class (384 dimensions,
~130 MB) and three configurations. `gate/embedder_ablation.py`, `k=4`:

| embedder | dense top-4 (no reranker) | + cross-encoder, 24 candidates | + cross-encoder, 12 candidates |
|---|---|---|---|
| `all-MiniLM-L6-v2` (shipped) | 0.750 hit / 0.558 MRR | 1.000 / 1.000 | **0.900 / 0.900** |
| `BAAI/bge-small-en-v1.5` | **0.875 / 0.698** | 1.000 / 1.000 | 1.000 / 1.000 |

Read the columns left to right and the claim disappears and comes back. Alone, the
challenger is better by five questions and +0.14 MRR. With the whole fixture in the
candidate window, both are perfect — the cross-encoder reads (query, passage) jointly and
erases the difference. At the pipeline's shipped window of 12 of 24 chunks, the difference
returns exactly where it matters: 0.900 against 1.000, five questions.

The shape of the error is the more useful finding. MiniLM's ten dense misses are
`PX-18/24/30/36/48/54-weight` and four pressures — six of one column of a spec table; bge's
five misses are all `pressure` — the other column of the same table. Neither embedder fails
to read the document; each conflates one column of a table row with the other. Swapping
embedders does not fix that, it moves it.

Which is the argument against swapping at all here: `--retrieve-k 24` reaches 1.000/1.000
with the model already installed, one environment variable, and no re-index; the new
embedder reaches 1.000/1.000 only after re-embedding every chunk, and it still loses five
questions at depth 12. The window is the lever, the embedder is a tuning knob with a
re-indexing bill. The README keeps both because "we tried the better embedder" and "the
better embedder was not the fix" are different claims, and only the second one is true
here — with one caveat that belongs next to the number: `bge-small-en-v1.5` is documented
to want a query instruction prefix (`Represent this sentence for searching relevant
passages: `), and this pipeline's `embed_query` has no hook for it, so the challenger is
measured slightly worse than it could be. That cuts both ways: an embedder that needs a
prompt the pipeline cannot send is an embedder that needs a code change, not a config
value.


## The same gate on real papers (and what the fixture was hiding)

The sixty questions above are asked of eight PDFs written for this repo: three pages each,
one fact per page, no tables, no ligatures, no appendix. The gate scored 1.000 on them, and
that number says more about the fixture than about the pipeline. So the second set is eight
open-access arXiv papers on retrieval (1,005 chunks, ~154 pages) with 28 hand-written
questions: 25 single-fact ones whose every label is a quoted sentence plus the page it
prints on, and 3 two-fact ones that need numbers from two papers at once (run separately,
`--kind multihop`, because the single-fact run predates them):

| paper | id |
|---|---|
| Lewis et al. 2020, *Retrieval-Augmented Generation* | 2005.11401 |
| Karpukhin et al. 2020, *Dense Passage Retrieval* | 2004.04906 |
| Gao et al. 2023, *RAG for LLMs: a survey* | 2312.10997 |
| Asai et al. 2023, *Self-RAG* | 2310.11511 |
| Yan et al. 2024, *Corrective RAG* | 2401.15884 |
| Gao et al. 2022, *HyDE* | 2212.10496 |
| Liu et al. 2023, *Lost in the Middle* | 2307.03172 |
| Edge et al. 2024, *GraphRAG* | 2404.16130 |

`gate/real_corpus.py` holds the URLs and the labels; `python -m gate.real_corpus --verify`
re-reads all eight PDFs and checks that each quote prints on the page it claims and that
each gold value is printed there too. Nothing is trusted because it was written down.

| metric | fixture, 60 q, 3B | **8 arXiv papers, 25 q, 3B** |
|---|---|---|
| retrieval hit rate (gold page in context) | 1.000 | **0.857 (18/21)** |
| retrieval MRR | 1.000 | **0.786** |
| answer accuracy (answerable) | 1.000 (40) | **0.762 (16/21)** |
| false abstention on answerable | 0.000 | **0.095 (2)** |
| abstention recall (unanswerable) | 0.700 (10) | **0.500 (2/4)** |
| hallucination rate (answered anyway) | 0.300 | **0.500 (2/4)** |
| citation support (cited the gold page) | 1.000 | **0.563 (9/16)** |
| any citation at all | 1.000 | 1.000 |
| wall clock | 1362.6 s | 1298.9 s |

Config differs from the fixture table on purpose and is not comparable: `budget=900`
characters instead of 250 (a 250-character window cuts the sentence carrying the answer
roughly in half on a paper page), `retrieve_k=24` out of 1,005 chunks instead of out of 24.
Both are the honest settings for a real corpus, and neither is the fixture's config, so the
two columns are two different measurements, not a before-and-after.

**Four things the fixture could not show.**

1. **Refusal collapses to a coin toss.** On the fixture the 3B model refused 7 of 10
   unanswerable questions. Here it refused 2 of 4 — and one of the two inventions is the
   worst kind: *"GraphRAG reports an exact match score of 49.4 on the HotpotQA dev set [3]"*.
   A number, a benchmark, a citation, and no such sentence anywhere in the eight papers
   (`HotpotQA dev` is one of the checked-absent strings). The fixture's refusals were asked
   of pages that never mentioned the topic; here retrieval always returns something
   topically adjacent, and "the context talks about GraphRAG, so an exact-match score is
   plausible" is enough for the model to fill the gap.
2. **A right answer on the wrong page is a miss.** `rag-fever` answered *"within 4.3% of
   state-of-the-art"* correctly with `rank=None`: the page that states it was never
   retrieved, the model knew the fact anyway. Citation support 0.563 is the same failure
   from the other side — 7 of 16 correct answers cited a block that is not the page holding
   the fact. On a three-page document a neighbour page is usually harmless; across 154
   pages "somewhere in the paper" is what an unsourced answer looks like.
3. **Tables and near-misses.** `dpr-nq-top20` answered 78.1 where the paper says 59.1 —
   a plausible number from a neighbouring table row, which the string check catches and a
   net of human readers would not. `rag-generator` answered *"RAG uses LLaMA2"* where the
   paper says BART-large: a real model name, in the right paper family, on the wrong page.
4. **The scorer had a bug that only real data could find.** Five answers quoted the source
   verbatim — `57%`, `30%`, `90%`, `50%`, `10%` — and were scored **wrong**, because
   `fact_in` applied a `\b…\b` boundary to gold strings of three characters or fewer, and
   `\b57%\b` can never match: `%` is already a non-word character, so there is no boundary
   after it. The fixture never hit it: its short golds are units like `10 bar`, four
   characters or more, which take the substring path. Accuracy on this run went 0.524 →
   0.762 after fixing one regex and re-scoring the stored answers (`gate.rescore`), no
   model re-run; five questions changed verdict, all of them from wrong to correct. The
   lesson is not
   "write better regexes" but that a scorer only exercised on synthetic text is a scorer
   tested on the easy cases of its own assumptions.

The report is `reports/real_run_3b.json`, marked `"rescored"` — verdicts recomputed from
the stored answers by the fixed scorer. `multihop.accuracy` is `null`, not `0.000`: this
set has no multi-hop questions, and a blank is not a zero.

**A second scorer fix, from the same corpus.** Re-running the set at the fixture's 250
characters flipped two more verdicts that were formatting, not model behaviour: `1,399`
answered as `1399`, and `20-point` answered as `20 points`. Both were quotes copied out of
the page. `fact_in` now falls back to a token comparison that strips thousands separators
and folds a plural, and refuses to match a number inside a longer number (`1,399` inside
`1,3999`, `4.3%` inside `14.3%`). Two bugs in a scorer, both found by real text and neither
visible on the fixture: that is the argument for a second corpus, and it is not the argument
for a bigger one.

**What the window is worth on a paper.** The same 25 questions, same retrieval, only the
characters per context block changed — 900 against the pipeline's shipped 250. Retrieval
cannot move (it never sees the budget); everything downstream does:

| | budget 900 | budget 250 |
|---|---|---|
| answer accuracy (21 answerable) | **0.762 (16)** | 0.667 (14) |
| false abstention | 0.095 (2) | 0.191 (4) |
| refusal recall (4 unanswerable) | 0.500 (2) | 0.750 (3) |
| hallucination rate | 0.500 (2) | 0.250 (1) |
| citation support (cited the gold page) | 0.563 (9/16) | **0.857 (12/14)** |
| retrieval hit / MRR | 0.857 / 0.786 | 0.857 / 0.786 |
| wall clock | 1298.9 s | 622.5 s |

The gate calls this a **FAIL** on `false_abstention_rate` alone (`real_run_3b_b250.compare.json`),
and it is right to: three answers went to "I do not know" (crag-evaluator-size, lost-longchat,
rag-fever) because the sentence carrying the number was cut in half. But the smaller window
buys something for that money — citation support 0.563 → 0.857, because with 250 characters a
block contains one claim instead of three, and the model stops quoting a neighbour. The
single most instructive flip is `graphrag-news`: at 900 the block held *"…win rates of 57%
(p<.001) and 64%…"* and the model answered 57% for the low-level summaries; at 250 that
sentence did not fit, and it answered 64% correctly. Truncation removed the distractor
along with the answer.

Which is the same lesson as the fixture's recall depth, one layer down: the number that
matters is not how much context you can afford but what a context block contains. A window
is a unit of *claims*, not of characters.

**Two facts are not one fact twice.** Three questions in the set need two numbers, two of
them from two different papers (`multi-rag-vs-dpr`: RAG's FEVER gap and DPR's NQ top-20;
`multi-hyde-vs-lost`: HyDE's BM25 gap on TREC-Covid and Lost-in-the-Middle's 20-point
disparity; `multi-graphrag-two-rows`: GraphRAG's 57% and 64%). They are scored by token
presence, not by a gold page — an answer has to carry both numbers, and the labels are
checked against the corpus the same way (`--verify` refuses a token that prints in more
than three papers, or in none).

| | `k=4` | `k=8` |
|---|---|---|
| two-fact accuracy (3) | 1/3 | **1/3** |
| wall clock | 156 s | 388 s |

The one that passes is the same-paper pair, and it passes because both numbers sit in one
sentence on one page: *"…win rates of 57% (p<.001) and 64% (p<.001)"*. The two cross-paper
questions fail, and both fail the same way — retrieval never returns the second paper. At
`k=4` all four blocks for the RAG-vs-DPR question came from `rag-lewis-2020.pdf`; at `k=8`,
seven of eight did, and the one DPR block was page 12, not the page with the number.

What the model does with that hole is worse than refusing: it fills it with a confident
number. At `k=4`: *"DPR reports a top-20 accuracy of 89.7% on Natural Questions"*
(the paper says 59.1%) and *"Contriever underperforms BM25 by more than 0.2"* (the paper
says more than 50%). At `k=8`: *"76.1% on the development set"*, *"26.3 percentage points"*,
*"48.0 percentage points"*.

An earlier version of this paragraph said none of those four numbers exists in any of the
eight papers. A scan of the corpus says that was wrong for three of them: `76.1%` is on DPR
page 12 (Table 6, L2-NLL top-20) and in Lost-in-the-Middle, `26.3` is in HyDE, `48.0` prints
in four papers. Only `89.7%` is invented. The correction makes the failure *worse*, not
better: the model was reading a neighbouring row of a real table and reporting a real metric
of the wrong kind, which is harder to catch than a number that appears nowhere. The label
validator grew a subject check because of this (`CLAIMS` in `gate/real_corpus.py`: every
required token must print within 260 characters of the system it belongs to).

This is the fixture's multi-hop result with the cause relocated. On datasheets, 5/10 was a
model limit: the facts were retrievable and the model could not compare eight of them.
Here, `k=8` does not help either, but the reason is upstream — a question about two papers
is one query, and the dense stage answers it with the paper the question leads with. MMR
reranks for diversity *within* the candidate pool it was given, and it never saw the second
document. Fixing that is a retrieval change (per-document quotas, or a query per claim, or
a two-step retrieve-then-retrieve), and this repo can say so because the runs are committed:
`reports/real_multihop.json`, `reports/real_multihop_k8.json`.

**The first of those three was tried.** The pipeline grew a `SOURCE_QUOTA` knob
(`query_per_source`: the best *n* chunks of *each* document instead of one global top-24),
it was measured on the same three questions at `k=4`, and the result is
`reports/real_multihop_quota3.json`:

| | no quota, `k=4` | quota 3, `k=4` |
|---|---|---|
| two-fact accuracy | 1/3 | **1/3** |
| wall clock | 156 s | 261 s |

The quota did exactly what it says. The second paper is now in the prompt: the RAG-vs-DPR
blocks became `rag p7`, `rag p8`, `dpr p12`, `crag p7`, and the HyDE-vs-Lost ones became
`hyde p5`, `dpr p6`, `dpr p8`, `hyde p6`. What it does not do is put the *fact* in the
prompt, because of where the two numbers actually sit:

| number | paper, page | dense rank inside its own document | cross-encoder, within that document's own pool |
|---|---|---|---|
| `59.1%` | DPR p5 | 11 | 3rd of 11 |
| `20-point` | Lost-in-the-Middle p16 | 23 | **1st of 23** |
| `4.3%` | RAG p2 | 7 | — |
| `50%` | HyDE p5 | 5 | — |

A quota of 3 asks each paper for its best three chunks by embedding similarity, and the
evidence page is 11th and 23rd by that measure — so it is not among them. The quota
guarantees a paper's *presence*, not its *evidence*. Raising it to 24 (192 candidates,
~15 s of cross-encoder per question) did not fix it either: the pages enter the pool and
then lose to chunks that merely resemble the two-part question, which is what a
cross-encoder trained on single-passage questions does when handed two intents at once.

So the run got slower (261 s against 156 s — four papers in the prompt is more prefill than
one) and no more correct, and the answers changed shape without becoming grounded: the
RAG-vs-DPR question went from *"89.7%"* to *"76.1%"*, the HyDE one from *"more than 0.2"* to
*"by 4.1 points"*, both invented. A wrong answer in a new costume is not progress, and it is
only visible because the two runs are kept side by side.

The numbers point at the intent split rather than the budget: querying each clause
separately moves its own page — `20-point` from 23rd to 3rd inside Lost-in-the-Middle,
`59.1%` from 11th to 5th inside DPR, `4.3%` from 7th to 1st inside RAG. That is where the
next change belongs: split the question, retrieve per clause, keep clause-local ranks.
This section stays as the record of why that is the next thing and not the last one.

**That change, built and measured.** `query_split.split_question` cuts a question only when
the second half opens like a question of its own (`what / which / how / why / where / when /
who / did / does / is / are / do / can`), at a semicolon, at ", and ", at ", whereas ",
", while " or " and ". A question that continues a noun phrase ("chunking and overlap")
and the GraphRAG one are not split at all, which is the point: a wrong split costs one
clause's evidence.
Retrieval sends each clause through its own embedding → per-document quota → cross-encoder
pass (`_clause_pool`), then interleaves the clause lists block by block, three blocks per
clause by default in this run. Thirteen tests cover the splitter and the switch.

Retrieval alone, no model call, answers the question this section asked: all six required
tokens are in the prompt for the first time.

| question | blocks in order | tokens present |
|---|---|---|
| `multi-rag-vs-dpr` | rag p2, dpr p12, rag p18, dpr p12, crag p2, **dpr p5** | `4.3%` ✓ `59.1%` ✓ |
| `multi-hyde-vs-lost` | **hyde p5**, **lost p16**, hyde p5, lost p16, hyde p5, lost p9 | `50%` ✓ `20-point` ✓ |
| `multi-graphrag-two-rows` | one clause, 4 blocks, graphrag p10 | `57%` ✓ `64%` ✓ |

The same three questions through the model, 800-character chunks:

| | no quota, `k=4` | quota 3 | **split, quota 16, 3 blocks** |
|---|---|---|---|
| two-fact accuracy | 1/3 | 1/3 | **2/3** |
| wall clock | 156 s | 261 s | 353 s |
| blocks in the prompt | 4 | 4 | 6 |

`multi-hyde-vs-lost` flips and it is the cleanest flip in this repo: *"Contriever
underperforms BM25 by more than 50% on TREC-Covid [1]. The accuracy disparity between the
best and worst position is 20 percentage points [2]"* — two papers, two numbers, both
right. `multi-graphrag-two-rows` still passes.

`multi-rag-vs-dpr` still fails, and the reason is now visible rather than guessed. At a
900-character budget the prompt holds four of the six blocks and the one carrying both DPR
numbers (`dpr p5`) is fifth, so `59.1%` never reaches the model; it answers `78.1%`, which
is Table 6's row. At 1400 all six fit and it answers `78.1%` and `65.0%` — two rows of the
same table, and worse than before. Hand it only the two blocks that carry the two facts
(`rag p2` + `dpr p5`) and the same 3B model answers *"RAG … 4.3% [1] … DPR 78.4% … BM25
59.1%"* correctly. So the retriever now supplies the sentence and the model still prefers a
table whenever a table is in the window; that is a model limit, not a retrieval one, and
the two-block probe is what separates them.

| per-block budget, same six blocks | verdict | what happened |
|---|---|---|
| 400 | 1/3 | the trimmer keeps sentences that match the question and cuts `59.1%` out of p5 |
| 900 | 2/3 | four of six blocks fit; p5 is fifth |
| 1400 | 2/3 | all six fit; the model reads Table 6 instead of the sentence |

A bigger local model was tried rather than assumed. `qwen2.5:7b-instruct-q4_K_M` (4.7 GB,
same CPU, 194 s per answer against 80 s) reads the same six blocks and answers *"the top-100
retrieval accuracy for DPR is 85.0% and for BM25 84.4%"* — a different table row of the same
page, still not the sentence. So the failure survives a model 2.3× larger, which moves it
out of the "the 3B is too small" column and into "the prompt shows a table next to a
sentence that says the same thing".

Stripping the table out was tried as the obvious next move, and it fails in an instructive
way: drop every line that is mostly numeric (`Gold 44.9 66.8 78.1 85.0`, `L2 NLL 43.5 …`)
and the DPR blocks lose 164 of 785 characters — and the model then answers `86.5%` for DPR
and `79.1%` for BM25. `86.5` prints in a *different* paper (`lost-in-the-middle-2023.pdf`
p17), `79.1` prints nowhere. With the table gone the model stops reading rows and starts
inventing a pair, which is the failure the gate exists to catch and the reason this is
described as a probe rather than shipped as a filter.

**Sentences instead of blocks, which is the more principled version of the same idea.** The
pipeline grew `SENTENCES_PER_BLOCK`: rank a block's sentences lexically against the question
and keep the best *n* (`src/generation.py:keep_sentences`, five tests). Same three questions,
budget 1400, split on:

| sentences per block | verdict | what broke |
|---|---|---|
| the whole block | 2/3 | the number reaches the prompt and the table wins |
| 3 | 1/3 | HyDE loses the "50%" sentence; DPR still reads 78.1% |
| 1 | 0/3 | GraphRAG answers 57% and **60%** — the 64% sentence lost the lexical race |

The graphrag row is the diagnosis in one line: the sentence that carries the number is not
the sentence that resembles the question, and a lexical ranker cannot tell them apart. On
`hyde-vs-lost` it also breaks the *good* case, which is the argument against shipping this
knob on by default — it is in the repo with tests and a measured cost, not as a default.

So the honest stop is 2/3 on these three questions. Retrieval supplies both facts (proven
without a model), the block budget decides whether the fact reaches the prompt, and past
that the limit is a 3B model that prefers a table row — and a 7B model that prefers the one
under it. What is left is a scoring function that ranks *claims* rather than passages, which
is a different project, not another knob here — and the cheap approximation of it, asking one
clause at a time, is measured in the next subsection and rejected.

**What the split costs the other questions.** The switch is off by default, and the price is
the reason: with `QUERY_SPLIT=1` on the 21 answerable questions,

| | split off, `real_run_3b.json` | split on |
|---|---|---|
| answer accuracy | 0.7619 | 0.7143 |
| citation support | 0.5625 | 0.6667 |
| retrieval hit / MRR | 0.857 / 0.786 | 0.857 / 0.790 |
| wall clock | 1299 s for 25 questions | 1027 s for 21 |

One question flips from correct to wrong (`crag-evaluator-size`, answered with a retrieved
sentence about correcting irrelevant documents instead of the evaluator size) and citation
support goes up by 0.10, which is the two-fact prompt shape doing what it was built for:
one block per clause means fewer blocks quoting a neighbour. The accuracy loss is exactly
one question, which is the width of the gate's own band (0.048 against 0.050), so this run
says "no measurable regression, one measurable gain" and stops short of saying "free".
`reports/real_answerable_split.json` keeps it side by side with the baseline.

The label changed with it. The first version asked for "the top-20 accuracy BM25 reaches",
and in the paper that number shares a sentence with DPR's own *"78.4% vs. 59.1% for top-20
accuracy"*. Three probes returned the other half of that sentence. The question now asks
for the pair the page actually prints, and `CLAIMS` keeps `59.1%` tied to `BM25` within 260
characters so a future edit cannot drift the label back to the ambiguous one. The rewording
did not flip the verdict on the 3B — the table still wins — but it stops the gate from
grading a question the corpus answers in a different shape.

One dead end belongs here too. Reindexing at 300 characters (2931 chunks) improved the
retriever and destroyed the answers: contexts were right, replies were fragments (`"0.2"`,
`"72-83%"`, `"86.3%"`) because the claim was cut by a chunk boundary, 0/3 in 214 s
(`reports/real_multihop_split.json`). A block has to hold a whole sentence; shrinking chunks
to fit more of them is the wrong lever.

**Claims instead of passages, attempted and rejected.** The paragraph above promised a
scoring function over claims; the cheap version of it is a *claim-scoped re-ask*: split the
two-fact question, then ask the model one clause at a time, so it cannot answer "the
question it sees" (FEVER) instead of the one it was asked (Natural Questions). Implemented as
`src/claim_ask.py` in the pipeline (six tests) behind `--claim-ask`, and measured at three
scopes, each with the same budget 1400 and split on:

| scope given to the model | verdict | wall clock | what the model did |
|---|---|---|---|
| one sentence per clause | 1/3 | 13 s then 5 s | refused both questions: `not in the sentence` |
| one block per clause | 1/3 | 272 s | refused; on HyDE the number and its system are in *different* blocks |
| all blocks, one clause per call, strict prompt | 1/3 | 266 s | refused FEVER, and on NQ read `78.1%` / `43.9%` — the wrong table columns |
| all blocks, one clause per call, must-answer prompt | 1/3 | 241 s | `DPR 78.1%, BM25 43.9%`; HyDE `69.1-96.4`, `70.5-20.5=50.0` |

Two things follow, and both are negative. The first is that narrowing the *evidence* always
loses a fact: the one-sentence scope makes a correct refusal, because the subject of a number
and the number itself are neighbours, not the same sentence; the one-block scope makes the
same refusal one level up. The second is that narrowing the *question* does not touch the
failure that actually remains — the model is not confusing the two sub-questions, it is
reading a table row and assigning columns by convention it invented. Asked only about DPR's
Natural Questions accuracy, with all six blocks in front of it and a prompt that forbids
abstention, the 3B answered `78.1%` and `43.9%`: Table 5's DPR column is 78.1% and the BM25
column is 43.9%, in rows labelled Gold and Dist. Sup. — the model picked a row and split the
cells the way a reader would if the header were missing.

So `--claim-ask` stays off by default and the report carries `claim_ask: false`. It is in the
repo with the plumbing and the tests because the measurement is the deliverable: three
scopes, four runs, 1/3 each, against 2/3 without it.

**Where the failure actually is, tested cell by cell.** Three more prompts, each one block of
text and the same question, isolate the variable:

| what the model is given | answer |
|---|---|
| Table 2 rows exactly as `pypdf` extracts them, plus the caption `Table 2: … test sets` | `BM25 68.8% top-100`, `DPR 79.4% top-20` |
| the same rows as tab-separated cells under a `NQ \| TriviaQA \| WQ \| TREC \| SQuAD` header | `DPR 78.4` — correct — and BM25 dropped entirely |
| cells written out as `BM25 = 59.1%` / `DPR (single-dataset) = 78.4%` | both facts correct, both cited |
| the same labelled cells with the two values **swapped** as a control | follows the labels: `BM25 78.4%`, `DPR 59.1%` |

The control is the part that matters. The model is not remembering this paper and it is not
guessing: it answers whatever the labels say, and it answers correctly when every cell carries
its row name and column name. A raw row like `None BM25 59.1 66.9 55.0 70.9 68.8` is
ten floats with no delimiter and two header levels above them, so 68.8 (TREC) and 79.4
(Multi DPR) are not mistakes in reading prose — they are a column-alignment failure. That
makes the remaining lever a table extraction step (recover `(row, column, value)` triples and
render them as labelled cells), not a prompt and not a model, and it is the only one of the
four attempts here that a measurement says would work.

The honest stop remains 2/3 on the three table-adjacent questions until that extractor
exists.

**Three questions cannot pin a rate, so the set is ten now.** 2/3 is ±33 points: a single
answer moves the number by a third, and the gate's own band for a 10-question denominator is
two questions. Seven more two-fact rows were added, each asking for two facts that print in
**prose** rather than in a table cell, and every label went through `--verify`
(`labels clean` first try): DPR's `1% to 12%` exact-match range with GraphRAG's `58.1%`
small-window win rate, RAG's `71%` / `90%` retrieval-hit shares, its `42.7%` / `7.1%`
human-factual pair, GraphRAG's `78%` / `69-70%` label agreement and its `33%` / `39%`
non-tie shares, Self-RAG's `20%` / `150k`, and DPR's `59k` / `1% to 12%`. The original
three stay, because a set of only prose facts would stop measuring the table problem the
cell probe just isolated.

Result, same configuration (split on, quota 16, three blocks per clause, budget 1400,
`reports/real_multihop_10.json`, 719 s):

| | |
|---|---|
| accuracy | **7/10 = 0.700** |
| prose pairs | 6/7 |
| table pairs | 1/3 |
| first three (old set) | 2/3, as before |

The three failures are two different things and neither is retrieval. `multi-rag-vs-dpr`
is the old table row: `78.1%` and `65.0%`, Table 5 again. The two GraphRAG rows fail
*against each other* — both numbers sit in one paragraph, `33%` and `39%` are how many
comparisons were not ties, `78%` and `69-70%` are how often the labels agreed, and the model
answers `33%` when asked for agreement and `69-70%` when asked for the non-tie share. That
is number-to-label attribution inside a single paragraph, the prose version of the table
problem, and it is now measured on two questions instead of being invisible in a 3-question
set.

**The extractor exists now, and it moves two questions.** `gate/tables.py` recovers
`(row, column, value)` from a printed table without any OCR or layout model: PyMuPDF word
boxes are grouped into visual rows by baseline, a row of pure numbers is data, the label row
above it names the columns, a row above that carries the group name (`Top-20`, `Top-100`),
and a training-scheme word (`Single`, `Multi`, `None`) that stands alone in the label column
applies downward to the rows beneath it. Captions are matched to the data they belong to by
distance, above or below. Seven tests draw their own PDF at known coordinates, so the
geometry is tested rather than a paragraph of a paper quoted as a fixture.

Rendering the cells into the block text is where the work actually was, and three rules each
came from a single-question failure:

| rule | what it fixed |
|---|---|
| a table whose caption names a different split (dev) is dropped for a question that names the test split | `78.1%` from Table 5 stopped being an option |
| combined rows (`Single BM25 + DPR`) are dropped unless the question asks for a combination | the model stopped answering with the 76.6 hybrid row |
| a question that names a dataset keeps only that dataset's columns, with `top`/`20`/`100` stripped before matching | the `73.2` that got quoted as DPR's own number came from the WQ column |
| percentage tables get the sign from the caption (`accuracy`, `percent`) | `78.4` became `78.4%`, which is what the label requires |

Result, same configuration as the 7/10 run, `--tables` on (`reports/real_multihop_10_tables3.json`,
781 s, 41 tests green):

| | without cells | with cells |
|---|---|---|
| accuracy | 7/10 = 0.700 | **9/10 = 0.900** |
| prose pairs | 6/7 | 7/7 |
| table pairs | 1/3 | 3/3 |
| runs | `real_multihop_10_final.json` | `real_multihop_10_tables3.json` |

Both flips are on the table side: `multi-rag-vs-dpr` now answers `78.4%` and `59.1%` from
labelled cells, and `multi-graphrag-nontie-share` (which had been answering `69-70%`) comes
back right. The one remaining failure is `multi-graphrag-label-agreement`, and it is not a
table: asked for the `78%` agreement rate it answers `33%` of non-tie comparisons and
`39%–70%` diversity, merging two neighbouring shares in one paragraph. The prose version of
the same failure the cells just fixed, still open.

Two caveats, stated rather than buried. The flag is **opt-in** (`--tables`, `tables: true` in
the report config), and on the 21 answerable questions it changes nothing at the set level:
accuracy 0.7143, citation support 0.6667, hit rate 0.8571 and MRR 0.7897 are identical with
the cells on (`reports/real_answerable_tables.json`), the same six questions fail, one of
them switching from a wrong answer to a refusal. So the reason it is still not the default is
the size of the multihop set (ten questions, two flips), not a regression. And the
extraction is tuned to the two-level header shape these eight papers use; a table with a
spanning header cell or a rotated column label would fall back to no cells, which costs
nothing but gains nothing either.



## The gate: a band per metric, not one tolerance

The first version compared every metric against a single tolerance of 0.08. That number is
indefensible on a labelled set: one question is 1/40 = 0.025 on accuracy but 1/10 = 0.100 on
abstention and multi-hop, so 0.08 means "fails on a single multi-hop question, cannot see two
accuracy questions" — one threshold pretending all metrics have the same resolution.
`metrics.band()` now derives a threshold per metric from its denominator, in units of
questions:

| metric | denominator | band (2 questions) |
|---|---|---|
| `answer.accuracy` | 40 | 0.050 |
| `answer.false_abstention_rate` | 40 | 0.050 |
| `abstention.recall` / `hallucination_rate` | 10 | 0.200 |
| `citation.support_rate` / `any_citation_rate` | 40 correct / 40 answered | 0.056 |
| `multihop.accuracy` | 10 | 0.200 |

Two questions, not one: the measured run-to-run noise on this fixture is **0 of 60** (the
depth-24 pair is identical verdict by verdict), and the earlier 36-question configuration
flipped one question. So two is not "the noise level" — it is deliberately wider than the
noise this machine produces, because a rerun on another laptop, or a model swap with
`temperature 0.2`, is not the same experiment as two back-to-back runs, and a band that
only covers back-to-back runs would be a band that pretends to know more than it does.
With it, the noisy comparison reads honestly — the depth-12 → depth-24 run *loses* one
multi-hop question (0.600 → 0.500, band 0.200) while gaining four answerable ones, and the
gate prints that line as noise inside the band rather than a regression:

```
vs run_3b_1.json (band = 2.0 questions of each metric's resolution):
  retrieval.hit_rate               0.900 -> 1.000  (+0.100, band 0.050) improvement
  answer.accuracy                  0.900 -> 1.000  (+0.100, band 0.050) improvement
  answer.false_abstention_rate     0.100 -> 0.000  (-0.100, band 0.050) improvement
  abstention.recall                0.700 -> 0.700  (+0.000, band 0.200)
  citation.support_rate            1.000 -> 1.000  (+0.000, band 0.056)
  multihop.accuracy                0.600 -> 0.500  (-0.100, band 0.200)
gate: PASS
```

and a model swap that a correctness-only benchmark would wave through:

```
  answer.accuracy                  1.000 -> 1.000  (+0.000, band 0.050)
  abstention.hallucination_rate    0.300 -> 0.100  (-0.200, band 0.200) improvement
  citation.support_rate            1.000 -> 0.550  (-0.450, band 0.050) REGRESSION
  citation.any_citation_rate       1.000 -> 0.575  (-0.425, band 0.050) REGRESSION
gate: FAIL
```

**Metrics have a direction.** `abstention.hallucination_rate` and
`answer.false_abstention_rate` are error rates, so a *rise* is the regression. The first
version of `compare()` did not know that and reported a hallucination drop as a REGRESSION
next to a real one — a gate that fails the build for an improvement gets disabled the first
week, and then it measures nothing. `LOWER_IS_BETTER` declares the direction per metric and
`test_compare_judges_error_rates_in_the_right_direction` pins both directions.

## Three scores, kept apart

`gate/metrics.py` scores one question three ways, and they disagree by design:

- **hit** — the chunk on the gold page is among the `k` blocks sent to the model;
- **correct** — the gold string appears in the answer (word boundaries for short golds, so
  "no" cannot match inside "not");
- **supported** — the *cited* block is the gold chunk. Citing page 2 for a page-3 fact is a
  failure this score sees and the other two do not.

`citation support` is conditional on being correct: it answers "when it was right, did it
say where the fact lives", not "how often is a citation right". On the 3B runs it is 1.000 on
all 40 — the model never cited a block it had not been given, and it cited the page that
states the fact every time. The `1.5b` run is where the score earns its keep: identical
accuracy, 0.550 support.

## Two scorer fixes, both applied to committed reports

**A refusal in words the regex did not know.** The 1.5B model refuses with phrasing the 3B
model never uses — "It is not specified for any particular warranty period in the given
documents", "carries no specific warranty period mentioned in the provided information" —
while the pattern list knew only `not stated / not mentioned / no information / do not know`.
Two real refusals were scored as hallucinations, making the smaller model look worse at
abstention than it is. The list now covers `not specified`, `no specific`, `not provided`,
`does not state` and friends, with a test that also asserts a product sentence ("is specified
for continuous duty") is *not* a refusal.

**A superlative answered about the wrong pump.** Asked "which pump is the lightest?", the
1.5B model wrote "The PX-54 is the lightest among the models listed … heavier than the
PX-12". The answer names the right model in the wrong sentence and the old check — "does the
gold string appear anywhere" — scored it correct. Multi-hop rows now carry an anchor word
(`lightest`), and a named model counts only if it shares a sentence with that word, which is
the test a reader applies. One verdict changed (`multi-03`), the 3B reports were untouched,
and the rule is pinned by `test_multihop_superlative_needs_the_model_in_the_claim_sentence`.

Both fixes were applied with `python -m gate.rescore <report> --write`: every report stores
its answers, so a corrected scorer re-derives the verdicts without a model call, keeps
`previous_status` next to the new verdict, and leaves the diff in the file instead of
inviting a quiet re-run until the number looks right.

## Tools

```bash
python -m gate.run_eval --out reports/run_3b_1.json                     # baseline, depth 12
python -m gate.run_eval --retrieve-k 24 --out reports/run_3b_2.json \   # same run, deeper recall
    --baseline reports/run_3b_1.json
python -m gate.run_eval --model qwen2.5:1.5b --retrieve-k 24 \
    --out reports/run_1p5b.json --baseline reports/run_3b_2.json        # model swap
python -m gate.compare reports/run_3b_2.json reports/run_1p5b.json      # compare stored reports
python -m gate.merge reports/_b0.json reports/_b1.json --out run.json   # join sliced runs
python -m gate.rescore reports/run_1p5b.json --write                    # re-derive verdicts
```

`--offset`/`--limit` run a slice; `gate.merge` checks that the slices line up with the corpus
before concatenating and recomputes the aggregate. Every run in this repo was produced that
way (five slices of 12) because a single 22-minute CPU process on a laptop gets killed by a
sleep or a disconnect, and re-running 60 questions to recover slice 4 is not a plan.

## Design decisions worth defending

- **The corpus is generated, not downloaded.** A real PDF corpus cannot say which page should
  have been cited; a generated one can, and the gate is about citation. The cost is a
  template-like, English-only, three-page fixture — see limits.
- **Every fact-bearing page names its model.** Page 3 used to say "Shaft seal material: PTFE"
  with no model code, so a page-level system could not tell one pump's installation page from
  another's. That was a fixture bug, not a system finding: after adding the model to the
  line, the seal questions ranked 1. The same class of bug then appeared at the recall stage,
  which is the depth-12 finding above.
- **Abstention is its own class.** Scoring an unanswerable question as "wrong answer" hides
  the difference between a refusal, an invention and a true statement about the wrong fact.
- **Multi-hop gold lists every token, and checks the claim sentence.** "PX-12, PX-30, PX-48"
  is checked token by token; an answer naming two of three is wrong. For superlatives the
  token must sit in the sentence that makes the claim.
- **The threshold is derived, not tuned.** A band per metric in questions-worth of resolution,
  compared against a measured same-configuration flip rate, and where the two disagree the
  README says which one to believe instead of moving the threshold until the build is green.
- **Reports store answers.** A scorer that cannot be corrected retroactively invites re-runs
  until the number looks right; this one leaves a diff and a `previous_status`.

## Limits

- 60 questions: one question is 2.5 points of an accuracy rate and 10 points of a multi-hop
  rate. The band hides ±2 questions, so a real 3-point accuracy regression is invisible here —
  the fixture is a smoke test with labelled provenance, not a benchmark with statistical
  power.
- Correctness is string containment, not entailment. An answer can contain the gold string
  and still be wrong in a way this scorer cannot see; the superlative fix closed one instance
  of that class, not the class.
- "Which models…" is a recall check: extra model codes are not penalised. `multi-05` ("PX-48,
  PX-12, PX-30 **and PX-54** use PTFE") scores correct although PX-54 does not; making it a
  set-equality check would fail legitimate answers that name a model for contrast.
- Abstention is a regex, and a regex only knows the refusals someone thought of. Every new
  model brings new phrasing, and each is a silent false positive until someone reads the
  transcripts.
- Citation granularity is the page, not the sentence. Two facts on the same page are
  indistinguishable to the support check — which is why the answerable questions are split
  across pages on purpose.
- One machine, no GPU, English corpus, `temperature 0.2` fixed. Four models were compared
  (0.5B, 1.5B and 3B `qwen2.5`, plus `llama3.2:1b`, all Q4_K_M on Ollama); nothing here measures
  a hosted 70B model, a non-Q4 quantisation or a multilingual corpus. The `llama3.2:1b` number
  is also one family's prompt template, not a controlled instruction-following comparison.
- Each comparison rests on one run per side, but the repeat is in the repo: two back-to-back
  depth-24 runs agree on all 60 verdicts, so the depth-12 → depth-24 delta is a config effect
  measured against a zero-noise control, not a comparison of two single samples.
- The embedder ablation rests on 50 labelled questions and a fixture that is 24 chunks, i.e.
  one index whose candidate window can hold the whole corpus. On a real corpus the dense
  stage has to earn its place, and a 0.125 dense hit-rate gap would matter much more than it
  does here.
- The real-corpus column is 21 answerable and 4 unanswerable questions — one question is
  0.048 on accuracy and 0.25 on refusal recall, so the 0.700 → 0.500 refusal drop is two
  questions, not five. It is a signal strong enough to name a failure mode, not an estimate.
  The 900-vs-250 window comparison rests on the same 21 answerable questions: the 0.095
  accuracy move is exactly at the band, so it is reported as two questions and read together
  with the per-question flips, not as a rate difference.
- Two-fact accuracy on the real set is **1 of 3**: one question is 0.333, so "multi-hop
  fails on real papers" is a claim about two failures, each of which is readable in the
  committed report. The k=4 vs k=8 comparison is three questions at two settings, enough to
  show that doubling context did not add the missing paper, not enough to bound the effect.
  The per-document quota is the same three questions at a third setting (`k=4`, quota 3),
  so "1/3 → 1/3 with four papers in the prompt" is a statement about those three
  questions: one of them is same-paper by construction, and the other two moved from one
  wrong answer to another. The ranks in the diagnosis table are measured, not estimated,
  and they are the part meant to be reusable.
- The two corpora are not comparable runs: `budget` is 900 characters instead of 250 and
  `retrieve_k=24` is drawn from 1,005 chunks instead of from the whole corpus. The page-level
  citation check also means something different at 154 pages than at 24: a neighbouring page
  is harmless in a datasheet and is a different paper in a survey.
- The arXiv labels were written by reading the extracted text, so a label is as good as
  `pypdf`'s extraction: tables arrive as inline numbers (`p9: Accuracy ... 84.3`), and a
  question about a table cell is asking about something the model never sees as a grid.
  `--verify` checks that the quote prints on the page; it cannot check that the sentence
  meant what the question implies.

## Reproduce

```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt          # pytest only; the system under test is the RAG project's
pytest -q                                # 34 tests: 26 scoring, no model; 5 check that a
                                         # required number sits near its own system; 3 re-read
                                         # the arXiv labels (skipped without pypdf)

# real runs borrow the RAG project's interpreter (torch, chromadb, sentence-transformers)
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --index --out reports\run_3b_1.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --retrieve-k 24 --out reports\run_3b_2.json --baseline reports\run_3b_1.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --model qwen2.5:1.5b --retrieve-k 24 --out reports\run_1p5b.json --baseline reports\run_3b_2.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --model qwen2.5:0.5b --retrieve-k 24 --out reports\run_0p5b.json --baseline reports\run_3b_2.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --model llama3.2:1b --retrieve-k 24 --out reports\run_llama1b.json --baseline reports\run_3b_2.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --kind multihop --k 8 --out reports\multihop_k8.json
python -m gate.rescore reports\run_1p5b.json --write

# embedder ablation: retrieval only, one subprocess per model, about two minutes
..\rag-document-assistant\venv\Scripts\python.exe -m gate.embedder_ablation --modes "dense:24,full:24,full:12" --out reports\embedder_ablation.json

# the real corpus: eight arXiv papers, ~12 MB, downloaded rather than committed
..\rag-document-assistant\venv\Scripts\python.exe -m gate.real_corpus --download
..\rag-document-assistant\venv\Scripts\python.exe -m gate.real_corpus --verify   # labels clean?
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --index --out reports\real_run_3b.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --kind multihop --out reports\real_multihop.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --kind multihop --k 8 --out reports\real_multihop_k8.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --kind multihop --source-quota 3 --out reports\real_multihop_quota3.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --kind multihop --budget 1400 --out reports\real_multihop_10_final.json
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --kind multihop --budget 1400 --tables --out reports\real_multihop_10_tables3.json   # both with QUERY_SPLIT=1 CLAUSE_QUOTA=16 CLAUSE_BLOCKS=3
..\rag-document-assistant\venv\Scripts\python.exe -m gate.run_eval --set real --budget 250 --out reports\real_run_3b_b250.json
python -m gate.compare reports\real_run_3b.json reports\real_run_3b_b250.json --out reports\real_run_3b_b250.compare.json
python -m gate.rescore reports\real_run_3b.json --diff                            # scorer changed? re-score, don't re-run
```

`--set real` picks the real corpus, its own `chroma_real/` collection and `budget=900`;
`--set fixture` is the default and keeps 250. The papers are not committed (12 MB of
third-party PDFs is a redistribution question), so `tests/test_real_corpus.py` skips while
they are absent and CI downloads them first. The real run is 25 questions at ~52 s each.

Needs `ollama serve` with the models pulled: `ollama pull qwen2.5:3b qwen2.5:1.5b
qwen2.5:0.5b llama3.2:1b` (1.9 GB + 986 MB + 397 MB + 1.3 GB; the 0.5B run is four minutes,
the 3B run twenty-two). `--index` writes the eight PDFs into `corpus/` and embeds them into
this repo's own `chroma_db`, so the gate never touches the RAG project's collection. The
ablation embeds into `chroma_ablation/`, one collection per cell, and needs no model at all.
## Licence

MIT. See `LICENSE`.
