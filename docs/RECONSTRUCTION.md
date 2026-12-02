# What is original and what is reconstructed

The original source code of the Master 2 project was lost. This repository is a **new
implementation written in 2026 from the project's documented design** (architecture, models,
parameters and results recorded in the project report). It does not contain any original code,
and its git history starts with this reconstruction.

## Kept from the original design

* The retrieval funnel and its parameters: chunks of 500 characters with 80 of overlap, top 50 by
  cosine similarity, reranking, 25 kept, 3 to 5 chunks sent to the model.
* The models, used in `full` mode: `paraphrase-multilingual-mpnet-base-v2`, a BGE reranker,
  Mistral-7B-Instruct.
* Answers that cite their sources as `[Source n]`, and an interface whose sources are clickable.
* FastAPI, Streamlit, Scrapy and Docker as the delivery stack.

## Changed or added in the reconstruction

| Topic | Reconstruction |
|---|---|
| Lite mode | New. Hashing embeddings, NumPy index, lexical reranker and extractive answers, so tests and CI run without downloading models. |
| Refusal | New. The assistant refuses when the best reranked chunk scores below a threshold. |
| Splitter | Reimplemented without LangChain, same recursive character strategy. |
| Storage | PostgreSQL is **not** reconstructed. The crawler writes JSONL and the index is saved to disk (vectors, chunk metadata, embedder name). |
| BGE checkpoint | The exact checkpoint used originally is not recorded; `BAAI/bge-reranker-base` is the default and can be changed in configuration. |
| Mistral version | Same: `mistralai/Mistral-7B-Instruct-v0.2` by default, configurable. |
| Evaluation | New labelled question set with automatic metrics (Hit@k, MRR, answer support, citation validity, refusal). The original LLM-judge protocol is documented, not re-run. |
| Tests, CI, logging, configuration | New. |
| Corpus | The original crawl is not published (it was a copy of a real university website). The demo uses 10 **fictional** pages about a fictional university. |

## What has and has not been run

* `lite` mode: run end to end, tested in CI, measured (README).
* `full` mode: the code paths for sentence-transformers, FAISS, the BGE cross-encoder and Mistral
  are written against those libraries' public APIs but **have not been executed in this
  reconstruction** (no GPU or model downloads in the environment where it was written). The
  refusal threshold must also be recalibrated for the BGE reranker's scores before use.
