# Original project: historical record

This page describes the project as it was built and evaluated during the **Master 2 Big Data and
Artificial Intelligence (BDIA), Université Bourgogne Europe, September 2025 to March 2026**, and
presented to a jury in January 2026.

**The numbers on this page are historical.** They come from the original project's report.
The original code, index and crawled pages are no longer available, so these numbers
**were not reproduced** with the code in this repository. They are kept here, separate from the
measurements in the README, so that the two are never mixed.

## Original system

| Stage | Original choice |
|---|---|
| Collection | Scrapy crawl of the university's public website |
| Storage | PostgreSQL for pages and metadata |
| Chunking | LangChain recursive splitter, chunk size 500, overlap 80 |
| Embeddings | `paraphrase-multilingual-mpnet-base-v2` (Sentence Transformers, 768 dimensions) |
| Vector search | FAISS, cosine similarity, top 50 |
| Reranking | BGE reranker, top 25 kept |
| Generation | Mistral-7B-Instruct (Hugging Face Transformers) with the 3 to 5 best chunks, answers citing `[Source n]` |
| Serving | FastAPI back end, Streamlit interface with clickable sources, reset button and metrics |
| Packaging | Docker |

## Historical figures (not reproduced)

| Figure | Value reported in the original project |
|---|---|
| Pages indexed | 2,676 |
| Chunks | 18,201 |
| Answer relevance | about 4.2 / 5 |
| Faithfulness to sources | about 4.0 / 5 |
| Average latency per answer | about 14.8 s |
| Evaluation set | 10 questions, scored by FLAN-T5-Large used as a judge |

How to read them: 10 questions is a small sample, and a 1-5 score from a small judge model is
noisy, so these figures indicate that the prototype worked, not a precise quality level. The
14.8 s latency is dominated by generation with a 7B model.
