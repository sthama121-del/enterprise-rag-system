"""
tests/test_vector_store.py — Vector Store Tests (In-Memory)
============================================================
Tests use the InMemoryVectorStore backend (no external dependencies required).
"""

import pytest
import asyncio
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_store import VectorStore, InMemoryVectorStore, VectorSearchResult
from chunking import Chunk


def make_random_embedding(dims: int = 64) -> list[float]:
    """Generate a normalised random embedding for testing."""
    v = np.random.randn(dims).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def make_chunk(chunk_id: str, text: str, doc_id: str = "doc1") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        text=text,
        chunk_index=0,
        chunk_strategy="fixed_token",
        metadata={"title": "Test Document", "access_level": "general"},
    )


@pytest.fixture
def store():
    s = InMemoryVectorStore()
    return s


class TestInMemoryVectorStore:
    def test_upsert_and_search(self, store):
        chunk = make_chunk("c1", "Databricks ETL pipeline billing batch job timeout error")
        embedding = make_random_embedding()
        store.upsert([chunk], [embedding], "telecom", "doc1", "hash1")
        
        results = store.semantic_search(embedding, "telecom", top_k=5)
        assert len(results) > 0
        assert results[0].chunk_id == "c1"

    def test_namespace_isolation(self, store):
        chunk_t = make_chunk("t1", "Telecom billing batch job")
        chunk_f = make_chunk("f1", "Credit card payment policy")
        emb_t = make_random_embedding()
        emb_f = make_random_embedding()

        store.upsert([chunk_t], [emb_t], "telecom", "doc1", "hash1")
        store.upsert([chunk_f], [emb_f], "finance", "doc2", "hash2")

        telecom_results = store.semantic_search(emb_t, "telecom", top_k=5)
        finance_results = store.semantic_search(emb_f, "finance", top_k=5)

        telecom_ids = [r.chunk_id for r in telecom_results]
        finance_ids = [r.chunk_id for r in finance_results]

        assert "t1" in telecom_ids
        assert "f1" not in telecom_ids
        assert "f1" in finance_ids
        assert "t1" not in finance_ids

    def test_document_deduplication(self, store):
        chunk = make_chunk("c1", "Some content")
        emb = make_random_embedding()
        store.upsert([chunk], [emb], "telecom", "doc1", "hash_abc")

        assert store.document_exists("hash_abc") is True
        assert store.document_exists("hash_xyz") is False

    def test_keyword_search(self, store):
        chunk = make_chunk("c1", "Databricks ETL pipeline timeout error code 4503")
        emb = make_random_embedding()
        store.upsert([chunk], [emb], "telecom", "doc1", "hash1")

        results = store.keyword_search("ETL pipeline timeout", "telecom", top_k=5)
        assert len(results) > 0
        assert results[0].chunk_id == "c1"

    def test_top_k_respected(self, store):
        chunks = [make_chunk(f"c{i}", f"Document chunk number {i} about billing") for i in range(10)]
        embeddings = [make_random_embedding() for _ in range(10)]
        store.upsert(chunks, embeddings, "telecom", "doc1", "hash1")

        results = store.semantic_search(embeddings[0], "telecom", top_k=3)
        assert len(results) <= 3

    def test_fetch_by_id(self, store):
        chunk = make_chunk("parent_001", "This is the parent chunk with full context")
        emb = make_random_embedding()
        store.upsert([chunk], [emb], "telecom", "doc1", "hash1")

        result = store.fetch_by_id("parent_001", "telecom")
        assert result is not None
        assert result.chunk_id == "parent_001"
        assert "parent chunk" in result.text

    def test_empty_namespace_returns_empty(self, store):
        emb = make_random_embedding()
        results = store.semantic_search(emb, "nonexistent_namespace", top_k=5)
        assert results == []

    def test_cosine_similarity_ordering(self, store):
        """The most similar chunk should be ranked highest."""
        query_emb = np.array([1.0, 0.0, 0.0] + [0.0] * 61, dtype=np.float32)
        query_emb = (query_emb / np.linalg.norm(query_emb)).tolist()

        # Chunk A: very similar to query
        emb_a = np.array([0.99, 0.1, 0.0] + [0.0] * 61, dtype=np.float32)
        emb_a = (emb_a / np.linalg.norm(emb_a)).tolist()

        # Chunk B: very different from query
        emb_b = np.array([0.0, 0.0, 1.0] + [0.0] * 61, dtype=np.float32)
        emb_b = (emb_b / np.linalg.norm(emb_b)).tolist()

        chunk_a = make_chunk("similar_chunk", "Similar content")
        chunk_b = make_chunk("different_chunk", "Different content")
        store.upsert([chunk_a, chunk_b], [emb_a, emb_b], "test", "doc1", "hash1")

        results = store.semantic_search(query_emb, "test", top_k=2)
        assert results[0].chunk_id == "similar_chunk", "Most similar chunk should rank first"


class TestVectorStoreAsync:
    @pytest.mark.asyncio
    async def test_connect_in_memory_fallback(self):
        """Without Pinecone credentials, should fall back to in-memory."""
        store = VectorStore()
        await store.connect()
        assert store._client is not None

    @pytest.mark.asyncio
    async def test_document_exists_after_upsert(self):
        store = VectorStore()
        await store.connect()

        chunk = make_chunk("c1", "Test content")
        emb = make_random_embedding()

        doc_id = await store.upsert_chunks(
            chunks=[chunk],
            embeddings=[emb],
            namespace="telecom",
            content_hash="unique_hash_123",
        )
        assert doc_id is not None
        exists = await store.document_exists("unique_hash_123")
        assert exists is True
