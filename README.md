# 🏥 Clinical RAG Copilot

Role-aware, cited and measurable Retrieval Augmented Generation for hospital policy questions.

> Portfolio demo on **fictional** data. It is not a medical device and is not certified for HIPAA, GDPR or clinical use.

## Architecture
```mermaid
flowchart LR
  D[Policy documents] --> C[Context-aware chunking] --> E[Embeddings] --> V[(Qdrant)]
  C --> B[BM25 index]
  U[Staff question] --> S[PII redaction and guardrails] --> F[Role filter]
  F --> V & B --> R[RRF and optional reranker] --> G{Enough evidence?}
  G -- no --> X[Expand query, then abstain]
  G -- yes --> L[LLM or extractive answer] --> A[Cited answer]
  A --> T[(Traces)] --> UI[Dashboard]
```

## Features
- Hybrid search (BM25 + vectors) with Reciprocal Rank Fusion and optional cross-encoder reranking
- Role-based access control applied before ranking
- Citations, abstention, emergency and prompt-injection rules, PII redaction
- Corrective retrieval step (rule-based query expansion)
- Evaluation: Recall@4, MRR, Precision@4, abstention accuracy
- Streamlit dashboard, FastAPI service, Docker, CI tests

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Tests: `pytest -q`. Evaluation: `PYTHONPATH=src python -m clinrag.evaluate`

API: set `API_KEYS`, then `uvicorn api:app`, and open `/docs`.

## Modes
| Setting | Effect |
|---|---|
| default | offline hashing vectors (word-based, **not semantic**), extractive answers |
| `EMBEDDER=st` | semantic embeddings (install `requirements-ml.txt`) |
| `RERANK=1` | cross-encoder reranking (same install) |
| `LLM_API_KEY`, `LLM_MODEL` | generated answers from any OpenAI-compatible API |

## Limitations and next steps
Small synthetic dataset, pattern-based safety rules, demo role selector (no real login), in-memory vector index, no automated faithfulness scoring yet.
