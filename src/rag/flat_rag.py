"""Flat RAG baseline using local embeddings with TF-IDF fallback."""

from __future__ import annotations

import os
import uuid

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.llm_client import LLMClient
from src.utils import config


class FlatRAG:
    """Retrieve raw corpus chunks and answer from the best context."""

    def __init__(self, documents: list[str], llm_client: LLMClient | None = None) -> None:
        """Build a local embedding index, falling back to TF-IDF when needed."""

        self.documents = documents
        needs_openai_embeddings = (
            config.RETRIEVAL_BACKEND in {"openai", "openai_embeddings"} and config.USE_OPENAI_EMBEDDINGS
        )
        self.llm_client = llm_client or (LLMClient() if config.USE_LLM_ANSWER or needs_openai_embeddings else None)
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.embedding_model = None
        self.chroma_collection = None
        self.retrieval_mode = "tfidf"
        self.vector_store_backend = "sklearn"
        self.embedding_model_name = "sklearn:TfidfVectorizer"
        self.embedding_dimension = 0

        if config.RETRIEVAL_BACKEND in {"openai", "openai_embeddings"} and config.USE_OPENAI_EMBEDDINGS:
            if self._build_openai_embedding_index():
                return
            print("[WARNING] OpenAI embedding backend failed; falling back to local/TF-IDF.")
        elif config.RETRIEVAL_BACKEND in {"openai", "openai_embeddings"}:
            print("[WARNING] RETRIEVAL_BACKEND=openai ignored because USE_OPENAI_EMBEDDINGS=false; using local embeddings.")

        if config.RETRIEVAL_BACKEND in {"auto", "local", "sentence-transformers", "sentence_transformers", "openai", "openai_embeddings"}:
            if self._build_local_embedding_index():
                return
            if config.RETRIEVAL_BACKEND in {"local", "sentence-transformers", "sentence_transformers"}:
                print("[WARNING] Local embedding backend failed; falling back to TF-IDF.")
        self._build_tfidf_index()

    def _build_local_embedding_index(self) -> bool:
        """Build a SentenceTransformers index from locally cached model files."""

        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(config.LOCAL_EMBEDDING_MODEL, local_files_only=True)
            except TypeError:
                model = SentenceTransformer(config.LOCAL_EMBEDDING_MODEL)
            embeddings = model.encode(
                self.documents,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self.embedding_model = model
            self.matrix = embeddings
            self.embedding_model_name = config.LOCAL_EMBEDDING_MODEL
            self.embedding_dimension = int(embeddings.shape[1]) if len(embeddings.shape) == 2 else 0
            if self._build_chroma_index(embeddings):
                self.retrieval_mode = "chroma_local_sentence_transformers"
                self.vector_store_backend = "chromadb_ephemeral"
            else:
                self.retrieval_mode = "local_sentence_transformers_numpy"
                self.vector_store_backend = "numpy_cosine"
            return True
        except Exception as exc:
            print(f"[WARNING] Could not initialize local embedding model '{config.LOCAL_EMBEDDING_MODEL}': {exc}")
            return False

    def _build_openai_embedding_index(self) -> bool:
        """Build a ChromaDB index using real OpenAI embeddings."""

        if not (self.llm_client and self.llm_client.available):
            print("[WARNING] OPENAI_API_KEY is not available for OpenAI embeddings.")
            return False
        embeddings = self.llm_client.embed_texts(self.documents)
        if not embeddings:
            return False
        matrix = np.array(embeddings, dtype=float)
        self.matrix = matrix
        self.embedding_model_name = self.llm_client.embedding_model
        self.embedding_dimension = int(matrix.shape[1]) if len(matrix.shape) == 2 else 0
        if self._build_chroma_index(matrix):
            self.retrieval_mode = "chroma_openai_embeddings"
            self.vector_store_backend = "chromadb_ephemeral"
            return True
        self.retrieval_mode = "openai_embeddings_numpy"
        self.vector_store_backend = "numpy_cosine"
        return True

    def _build_chroma_index(self, embeddings: np.ndarray) -> bool:
        """Build an in-memory ChromaDB collection from local embeddings."""

        if config.VECTOR_STORE_BACKEND not in {"auto", "chroma", "chromadb"}:
            return False
        try:
            import chromadb

            client = chromadb.EphemeralClient()
            collection_name = f"lab19_flat_rag_{uuid.uuid4().hex[:12]}"
            self.chroma_collection = client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            ids = [f"doc-{index:03d}" for index in range(len(self.documents))]
            self.chroma_collection.add(
                ids=ids,
                documents=self.documents,
                embeddings=embeddings.astype(float).tolist(),
            )
            return True
        except Exception as exc:
            print(f"[WARNING] ChromaDB vector store unavailable; using numpy cosine fallback. Reason: {exc}")
            return False

    def _build_tfidf_index(self) -> None:
        """Build a TF-IDF fallback index over corpus chunks."""

        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.documents)
        self.retrieval_mode = "tfidf"
        self.vector_store_backend = "sklearn"
        self.embedding_model_name = "sklearn:TfidfVectorizer(ngram_range=(1,2))"
        self.embedding_dimension = int(self.matrix.shape[1])

    def retrieve(self, question: str, top_k: int = 3) -> list[str]:
        """Return top-k most similar chunks."""

        if self.retrieval_mode in {"chroma_openai_embeddings", "openai_embeddings_numpy"}:
            if not self.llm_client:
                return []
            query_embeddings = self.llm_client.embed_texts([question])
            if not query_embeddings:
                return []
            query_vec = np.array(query_embeddings, dtype=float)
            query_vec = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)
            matrix = self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)
            if self.chroma_collection is not None:
                result = self.chroma_collection.query(
                    query_embeddings=query_vec.astype(float).tolist(),
                    n_results=top_k,
                    include=["documents"],
                )
                return [doc for doc in result.get("documents", [[]])[0] if doc]
            scores = np.dot(query_vec, matrix.T).ravel()
        elif self.retrieval_mode in {"chroma_local_sentence_transformers", "local_sentence_transformers_numpy"} and self.embedding_model is not None:
            query_vec = self.embedding_model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            if self.chroma_collection is not None:
                result = self.chroma_collection.query(
                    query_embeddings=query_vec.astype(float).tolist(),
                    n_results=top_k,
                    include=["documents"],
                )
                return [doc for doc in result.get("documents", [[]])[0] if doc]
            scores = np.dot(query_vec, self.matrix.T).ravel()
        else:
            if self.vectorizer is None:
                self._build_tfidf_index()
            query_vec = self.vectorizer.transform([question])
            scores = cosine_similarity(query_vec, self.matrix).ravel()
        order = np.argsort(scores)[::-1][:top_k]
        return [self.documents[index] for index in order if scores[index] > 0]

    def answer(self, question: str) -> dict:
        """Return an answer object with retrieved chunks and context."""

        chunks = self.retrieve(question)
        context = "\n".join(chunks)
        if config.USE_LLM_ANSWER and self.llm_client and self.llm_client.available:
            answer = self.llm_client.answer(question, context)
        else:
            answer = chunks[0] if chunks else "I don't know based on the provided context."
        return {
            "question": question,
            "answer": answer,
            "context": context,
            "retrieved_facts": chunks,
            "method": "FlatRAG",
            "retrieval_mode": self.retrieval_mode,
            "vector_store_backend": self.vector_store_backend,
            "embedding_model": self.embedding_model_name,
        }


FlatRAGQueryEngine = FlatRAG
