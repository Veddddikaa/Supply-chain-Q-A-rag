# 📦 Supply Chain Document Q&A Assistant (RAG)

A fully local Retrieval-Augmented Generation chatbot that answers questions over
supply chain reports and cites the source document and page for every answer.
No API keys or paid services required.

![Demo](docs/App.png)

## Problem
Supply chain reports are long and dense. This tool lets you ask questions in plain
language and get grounded, cited answers instead of reading hundreds of pages.

## How it works
PDFs - chunk (800 chars, 100 overlap) - embed (all-MiniLM-L6-v2) - Chroma -
top-5 similarity retrieval - local LLM via Ollama answers using only the retrieved
context - sources shown with document and page.

If the context doesn't contain the answer, the model is instructed to say so
instead of guessing.

## Tech stack
Python, LangChain, Chroma, sentence-transformers, Ollama (Llama 3.1 / Llama 3.2),
Streamlit, pandas

## Data
5 public reports (156 pages, 538 chunks): BCG, Deloitte, Supply Technologies, WTW
and the WTO. See [data/SOURCES.md](data/SOURCES.md). PDFs are not included in the
repo; download them from the links provided.

An EDA script (`src/eda.py`) checks page counts, text density, empty pages and chunk
length distribution before indexing. Output: `docs/eda_overview.png`.

## Setup
1. Install [Ollama](https://ollama.com) and pull the model:
   ```bash
   ollama pull llama3.1
   ```
2. Install and run:
   ```bash
   git clone https://github.com/Veddddikaa/supply-chain-rag.git
   cd supply-chain-rag
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   Windows: Copy-Item .env.example .env
   # place the PDFs from data/SOURCES.md into data/pdfs/
   python src/ingest.py
   streamlit run app.py
   ```
3. Run the evaluation (optional):
   ```bash
   python -m eval.evaluate
   ```
   Switch models with `OLLAMA_MODEL=llama3.2:3b` in `.env`.

## Evaluation
10 hand-written questions (8 in-scope across 5 reports, 2 out-of-scope), scored by
manual review of each answer against the source PDF.

| Model | Retrieval hit rate | Correct answers | Out-of-scope handled | Avg response time |
|-------|--------------------|-----------------|----------------------|-------------------|
| llama3.1 (8B) | 8/8 | 7/10 | 2/2 | 79.7s |
| llama3.2 (3B) | 8/8 | 8/10 | 2/2 | 37.7s |

Timings are from a CPU-only laptop.

**Findings**
- Retrieval found the correct report for every in-scope question with both models.
- Both models correctly refused the two out-of-scope questions with the exact
  fallback sentence instead of hallucinating.
- The 3B model delivered comparable accuracy at roughly half the latency. With only
  10 questions, the 1-point difference is within noise.
- Both models failed the same two questions (BCG and Deloitte priorities), which
  points to a context limitation rather than a model-size problem.
- An automatic keyword check disagreed with manual scoring in both directions, so
  all reported accuracy is manually scored.

## Limitations and next steps
- Text-only extraction: numbers that live only in charts and figures are not
  retrieved (no OCR or chart parsing).
- List-style questions whose answers are spread across several chunks are answered
  loosely by small local models. Next: a reranker and hybrid (BM25 + vector) search.
- No conversation memory, so each question must be self-contained.
- Slow on CPU-only machines. Streaming output keeps the UI responsive.
- Small evaluation set (10 questions). Next: a larger set and an automated
  answer-grading step.

## Project structure
```
src/    EDA, ingestion, RAG chain
eval/   test questions, evaluation script, results per model
app.py  Streamlit chat UI
data/   source list (PDFs are gitignored)
docs/   screenshots and EDA plot
```