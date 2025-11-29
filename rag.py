# rag.py

import argparse
from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline


DEFAULT_DOCUMENTS: List[Dict[str, str]] = [
    {
        "title": "What is Machine Learning",
        "content": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves. The process begins with observations or data, such as examples, direct experience, or instruction. It looks for patterns in data and makes better decisions in the future based on the examples provided. The primary aim is to allow computers to learn automatically without human intervention."
    },
    {
        "title": "Neural Networks Explained",
        "content": "Neural networks are computing systems inspired by biological neural networks in the human brain. They consist of interconnected nodes or neurons organized in layers. The input layer receives data, hidden layers process it, and the output layer produces results. Each connection has a weight that adjusts during training. Neural networks excel at pattern recognition, image classification, and natural language processing. Deep learning uses neural networks with many hidden layers to learn complex patterns."
    },
    {
        "title": "Natural Language Processing",
        "content": "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and manipulate human language. NLP combines computational linguistics with machine learning and deep learning models. Common NLP tasks include sentiment analysis, named entity recognition, machine translation, and text summarization. Modern NLP relies heavily on transformer architectures like BERT and GPT. These models are pretrained on large text corpora and can be fine-tuned for specific tasks."
    },
    {
        "title": "Transformers Architecture",
        "content": "The Transformer architecture was introduced in 2017 in the paper 'Attention Is All You Need'. Unlike RNNs, transformers process all positions simultaneously using self-attention mechanisms. The architecture consists of an encoder and decoder, each with multiple layers of multi-head attention and feed-forward networks. Transformers have become the foundation for models like BERT, GPT, and T5. They excel at capturing long-range dependencies in sequences and have revolutionized NLP."
    },
    {
        "title": "Large Language Models",
        "content": "Large Language Models (LLMs) are neural networks trained on massive amounts of text data. They can generate human-like text, answer questions, write code, and perform various language tasks. Examples include GPT-4, Claude, LLaMA, and PaLM. LLMs use the transformer architecture and are trained using self-supervised learning on internet text. They demonstrate emergent capabilities at scale, including reasoning, in-context learning, and instruction following. Fine-tuning and RLHF improve their helpfulness and safety."
    }
]


class RAGEngine:
    def __init__(
        self,
        embed_model_name: str = "all-MiniLM-L6-v2",
        gen_model_name: str = "google/flan-t5-base",
        chunk_size: int = 200,
        overlap: int = 50,
        max_context_chars: int = 1500,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_context_chars = max_context_chars
        self.documents: List[Dict[str, str]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.chunk_embeddings = None

        try:
            self.embed_model = SentenceTransformer(embed_model_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to load embedding model '{embed_model_name}': {exc}") from exc

        try:
            self.generator = pipeline("text2text-generation", model=gen_model_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to load generation model '{gen_model_name}': {exc}") from exc

    def _chunk_document(self, doc: Dict[str, str]) -> List[Dict[str, str]]:
        text = doc["content"]
        words = text.split()
        chunks: List[Dict[str, str]] = []

        step = max(1, self.chunk_size - self.overlap)
        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            if len(chunk_words) < 20:
                continue
            chunk_text = " ".join(chunk_words)
            chunks.append({
                "title": doc["title"],
                "chunk": chunk_text,
                "chunk_id": f"{doc['title']}_{len(chunks)}"
            })

        return chunks

    def _rebuild_chunks(self) -> None:
        self.chunks = []
        for doc in self.documents:
            self.chunks.extend(self._chunk_document(doc))
        self._embed_chunks()

    def _embed_chunks(self) -> None:
        if not self.chunks:
            self.chunk_embeddings = None
            return
        chunk_texts = [chunk["chunk"] for chunk in self.chunks]
        self.chunk_embeddings = self.embed_model.encode(chunk_texts)

    def add_documents(self, docs: List[Dict[str, str]]) -> None:
        self.documents.extend(docs)
        self._rebuild_chunks()

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        if not self.chunk_embeddings or not self.chunks:
            return []

        query_embedding = self.embed_model.encode(query)
        similarities = np.dot(self.chunk_embeddings, query_embedding) / (
            np.linalg.norm(self.chunk_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )

        available = len(self.chunks)
        k = min(top_k, available)
        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            results.append({
                "title": self.chunks[idx]["title"],
                "chunk": self.chunks[idx]["chunk"],
                "score": float(similarities[idx]),
            })

        return results

    def _build_context(self, results: List[Dict[str, Any]]) -> str:
        context = " ".join([r["chunk"] for r in results])
        if len(context) > self.max_context_chars:
            context = context[:self.max_context_chars]
        return context

    def generate_answer(self, query: str, context: str) -> str:
        if not context:
            return "No relevant context found to answer the question."

        prompt = f"Answer the question based on this context: {context}\n\nQuestion: {query}"
        try:
            response = self.generator(prompt, max_new_tokens=100, do_sample=False)[0]["generated_text"]
        except Exception as exc:
            return f"Failed to generate answer: {exc}"
        return response

    def rag(self, query: str, top_k: int = 2) -> Dict[str, Any]:
        results = self.retrieve(query, top_k)
        context = self._build_context(results)
        answer = self.generate_answer(query, context)

        return {
            "query": query,
            "answer": answer,
            "sources": [r["title"] for r in results],
            "context": context,
        }


def build_default_engine() -> RAGEngine:
    engine = RAGEngine()
    engine.add_documents(DEFAULT_DOCUMENTS)
    return engine


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Minimal RAG demo.")
    parser.add_argument("-q", "--query", type=str, help="Question to ask the RAG system.")
    parser.add_argument("--top-k", type=int, default=2, help="Number of chunks to retrieve.")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo questions.")
    args = parser.parse_args()

    engine = build_default_engine()

    if args.demo:
        test_queries = [
            "How do neural networks learn?",
            "What is a transformer?",
            "What can large language models do?",
        ]
        for q in test_queries:
            result = engine.rag(q, top_k=args.top_k)
            print(f"\nQ: {result['query']}")
            print(f"A: {result['answer']}")
            print(f"Sources: {result['sources']}")
        return

    if not args.query:
        parser.print_help()
        return

    result = engine.rag(args.query, top_k=args.top_k)
    print(f"Q: {result['query']}")
    print(f"A: {result['answer']}")
    print(f"Sources: {result['sources']}")


if __name__ == "__main__":
    run_cli()