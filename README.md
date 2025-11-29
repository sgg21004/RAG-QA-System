# Retrieval-Augmented Generation: Grounded QA with Lightweight Components

## Abstract
This repository implements a minimal Retrieval-Augmented Generation (RAG) pipeline for grounded question answering. A small document corpus is chunked, embedded with a sentence transformer, searched with cosine similarity, and conditioned into a text-to-text LLM for answer generation. The project illustrates the core pattern behind production RAG systems: retrieve relevant context, then let the LLM reason with it, reducing hallucinations and improving factuality.

## 1. Introduction

### 1.1 The Retrieval Gap
LLMs are powerful but prone to hallucinations when knowledge is missing or outdated. RAG augments an LLM with an external knowledge store, letting it fetch supporting passages before answering.

### 1.2 Why This Matters
- **Factuality**: Answers cite retrieved context, reducing fabricated claims.
- **Freshness**: Updating the corpus updates responses without model retraining.
- **Efficiency**: Smaller models (e.g., FLAN-T5) can perform better when given the right context.

## 2. Background

### 2.1 Retrieval-Augmented Generation
RAG combines two steps:
- **Retrieve**: Encode query and documents into a shared vector space; select top-k by similarity.
- **Generate**: Feed the retrieved text to an LLM with the question to craft an answer.

### 2.2 Embeddings and Similarity
- Embedding model: `all-MiniLM-L6-v2` (384-dim, SentenceTransformers)
- Similarity: Cosine similarity (dot product on L2-normalized vectors)

### 2.3 Generation Model
- Text generator: `google/flan-t5-base` via `transformers` pipeline
- Prompt: "Answer the question based on this context: ... Question: ..."

## 3. Architecture

### 3.1 System Overview
```
┌─────────────────────────────┐
│  Documents (text)           │
└──────────────┬──────────────┘
               │ chunk + embed
┌──────────────▼──────────────┐
│  Chunk Store + Embeddings   │
└──────────────┬──────────────┘
               │ retrieve top-k (cosine)
┌──────────────▼──────────────┐
│   Retrieved Chunks          │
└──────────────┬──────────────┘
               │ build context
┌──────────────▼──────────────┐
│  Generator (FLAN-T5)        │
└──────────────┬──────────────┘
               │ answer + sources
```

### 3.2 Components
- Chunker: fixed-size word windows with overlap
- Retriever: dense embeddings + cosine similarity
- Generator: text-to-text LLM conditioned on context
- Glue: `RAGEngine` wraps stateful corpus, embeddings, retrieval, and generation

## 4. Implementation Highlights
```python
engine = build_default_engine()          # loads models, embeds default docs
results = engine.retrieve(query, 2)      # cosine search
context = " ".join([r["chunk"] for r in results])[:1500]  # truncate context
answer = engine.generate_answer(query, context)
```
- Guard rails: empty corpus returns a safe message; context is length-capped.
- CLI: `rag.py --demo` or `rag.py -q "your question" --top-k 2`.
- Tests: `test_rag_smoke.py` covers retrieval ordering, answer presence, empty corpus.
- Eval: `eval_retrieval.py` scores a tiny retrieval set in `tests/retrieval_eval.jsonl`.

## 5. Usage

### Installation
```bash
pip install sentence-transformers transformers numpy
```

### Run demo / single question
```bash
python rag.py --demo
python rag.py -q "What is a transformer?" --top-k 2
```

### Run smoke tests
```bash
python -m unittest test_rag_smoke.py
```

### Run retrieval eval
```bash
python eval_retrieval.py --eval-file tests/retrieval_eval.jsonl --top-k 1
```

## 6. Results (Expected)
- Retrieval eval (default corpus, top-1): should hit 3/3 given the toy dataset.
- Smoke tests: ensure transformer query ranks the transformer chunk highest and empty corpus paths are handled.

## 7. Discussion
- **Strengths**: Clear separation of retrieve/generate; small, explainable code; supports swapping models.  
- **Limitations**: In-memory store only; no normalization/token budget beyond a simple char cap; no reranking or citation-grounded answer formatting.  
- **Next Steps**: Add FAISS/vector DB, add citation-marked answers, expose model names via CLI/env for offline use, and expand eval set with harder negatives.

## References
1. Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*.  
2. Reimers & Gurevych (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP*.  
3. Chung et al. (2022). Scaling Instruction-Finetuned Language Models. *arXiv* (FLAN-T5).
