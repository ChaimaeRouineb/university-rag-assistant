# University RAG assistant

A retrieval-augmented assistant that answers students' questions (enrolment, exams, library,
housing, internships...) from a university's web pages, and cites the pages it used.

It is a **reconstruction** of my Master 2 BDIA project (Université Bourgogne Europe, 2025-2026):
the original code was lost, so this repository re-implements the documented design with tests,
CI and an honest evaluation. See [what is original and what is reconstructed](docs/RECONSTRUCTION.md)
and the [original project's historical results](docs/HISTORY.md).

![Architecture](docs/architecture.png)

## Two modes

| | `full` (original architecture) | `lite` (default, runs anywhere) |
|---|---|---|
| Embeddings | `paraphrase-multilingual-mpnet-base-v2`, 768 dims | hashed word and character n-grams |
| Vector index | FAISS `IndexFlatIP` (cosine) | exact NumPy search |
| Reranker | BGE cross-encoder | IDF-weighted share of the question's words found in the chunk |
| Answer | Mistral-7B-Instruct, prompted to cite `[Source n]` | best-matching sentences, each with its `[Source n]` |
| Needs | GPU recommended, model downloads | NumPy and scikit-learn |

Both modes share the same pipeline: chunks of **500** characters with **80** of overlap, **top 50**
by cosine similarity, reranking, **25** kept, **3 to 5** chunks used for the answer, and a refusal
when the best reranked chunk is not relevant enough.

## Quick start (lite mode)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .

python -m uniassist build-index                 # 10 demo pages -> 12 chunks
python -m uniassist ask "Quels sont les horaires de la bibliothèque ?"
uvicorn uniassist.api:app --port 8000           # POST /ask, GET /health, GET /stats
pytest                                          # 34 tests
```

```text
La bibliothèque universitaire est ouverte du lundi au vendredi de 8 h à 22 h et le samedi de 9 h à 18 h. [Source 1] ...
  [Source 1] Bibliothèque universitaire - https://www.universite-exemple.example/vie-etudiante/bibliotheque
```

Interface: `pip install streamlit requests` then `streamlit run app/streamlit_app.py`
(set `UNIASSIST_API_URL=http://localhost:8000` to go through the API).
Docker: `docker compose up --build`.

## Full mode

```bash
pip install -r requirements-full.txt && pip install -e .
export UNIASSIST_MODE=full
scrapy runspider src/uniassist/ingest/crawler.py -a start_url=https://your-university.example -o data/raw/pages.jsonl
UNIASSIST_CORPUS_PATH=data/raw/pages.jsonl python -m uniassist build-index
uvicorn uniassist.api:app --port 8000
```

The full-mode code paths have **not been executed** in this reconstruction (no GPU or model
downloads where it was written); recalibrate `UNIASSIST_MIN_RERANK_SCORE` for the BGE reranker
before relying on refusals. Respect the crawled site's robots.txt and terms of use. All settings
are environment variables, listed in [.env.example](.env.example).

## Evaluation (lite mode, measured)

`python -m uniassist evaluate` runs 26 labelled questions on the 10 demo pages: 22 answerable
(21 in French, 1 in English) and 4 the pages cannot answer. Full output with every answer:
[docs/eval_results_lite.json](docs/eval_results_lite.json).

| Metric | Vector search only | After reranking |
|---|---|---|
| Hit@1 (gold page ranked first) | 0.864 | 0.955 |
| Hit@3 | 0.955 | 1.000 |
| MRR | 0.920 | 0.970 |

| Answer metric | Value |
|---|---|
| Answer contains the expected fact | 0.773 (17 of 22) |
| Citations pointing to a provided source | 1.000 |
| Refusal precision / recall (4 unanswerable questions) | 0.75 / 0.75 |
| Median latency per question, CPU | about 1.4 ms |

What these numbers do and do not say:

* The corpus is tiny (12 chunks), so retrieval is easy; these figures test that the pipeline is
  wired correctly, not how it would do on 18,000 chunks.
* The lexical lite components miss paraphrases: "payer" does not match "paiement", "gardée" does
  not match "conservée", and the English question is refused because the lite embedder is not
  multilingual. That is what the multilingual embedder and the cross-encoder are for in full mode.
* The refusal threshold (0.4) and the sentence-selection rules were adjusted after looking at
  failures on this same question set, so the scores are optimistic. A separate test set would be
  needed for an unbiased estimate.
* They are **not comparable** with the original project's LLM-judge scores (relevance 4.2/5,
  faithfulness 4.0/5, about 14.8 s per answer on 10 questions), which are historical and were not
  reproduced; see [HISTORY.md](docs/HISTORY.md).

## Project layout

```text
src/uniassist/
  config.py          settings from UNIASSIST_* environment variables
  ingest/            crawler (Scrapy), HTML cleaning and loading, recursive splitter
  embeddings.py      sentence-transformers (full) / hashing (lite)
  index.py           FAISS or NumPy index, save and load
  rerank.py          BGE cross-encoder (full) / lexical (lite)
  generate.py        Mistral-7B with [Source n] prompt (full) / extractive (lite), citation checks
  pipeline.py        retrieval funnel, refusal, timings
  api.py             FastAPI service
  evaluate.py        Hit@k, MRR, answer support, citations, refusals, latency
app/streamlit_app.py chat interface with clickable sources
data/                fictional demo pages and the labelled questions
tests/               unit and API tests
```

## Limitations

* Demo data only: the pages describe a **fictional** university. The original crawl of a real
  university website is not published.
* PostgreSQL storage from the original project is not reconstructed (JSONL + saved index instead).
* No conversation memory: every question is answered on its own.
* Answers can be outdated if the website changes; rebuild the index after each crawl.
* Generated answers can still be wrong; students should confirm with the relevant office.

## License

MIT. Model weights used in full mode keep their own licenses (Mistral-7B-Instruct: Apache 2.0;
check the reranker and embedding model cards).
