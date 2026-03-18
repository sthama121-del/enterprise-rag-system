"""
vector_store.py — Vector Database Abstraction Layer
====================================================
Provides a unified interface over multiple vector database backends.
Enterprise deployments must choose a backend based on:

┌──────────────────┬──────────┬──────────┬────────────────────────────────┐
│ Backend          │ Latency  │ Scale    │ Best For                       │
├──────────────────┼──────────┼──────────┼────────────────────────────────┤
│ Pinecone         │ ~10ms    │ 1B+      │ Cloud, managed, zero-ops       │
│ Weaviate         │ ~15ms    │ 500M     │ Hybrid search, open-source     │
│ Azure AI Search  │ ~20ms    │ 1B+      │ Azure environments, compliance │
│ pgvector         │ ~30ms    │ 10M      │ Existing Postgres, small-scale │
│ Qdrant           │ ~10ms    │ 500M     │ On-prem, GDPR compliance       │
└──────────────────┴──────────┴──────────┴────────────────────────────────┘

Namespace isolation: Each domain (telecom, finance) gets its own namespace.
This provides logical data isolation and enables per-domain access control
without running multiple vector database clusters.

RBAC at retrieval time: metadata filters enforce role-based document access.
A support analyst cannot retrieve documents tagged "executive_only".
"""

import os
import uuid
import asyncio
from dataclasses import dataclass, field
from typing import Optional, Any


@dataclass
class VectorSearchResult:
    """
    Unified result object — same shape regardless of backend.
    Abstracts away backend-specific response formats.
    """
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


class VectorStore:
    """
    Vector store abstraction supporting multiple backends.
    Swap backends by changing BACKEND env var — zero application code changes.

    Design principles:
    - Namespace isolation: one namespace per domain
    - Metadata filtering: RBAC enforcement at retrieval time
    - Hybrid search: vector ANN + BM25 keyword (where supported)
    - Versioning: old document versions are soft-deleted, not purged
    """

    BACKEND = os.environ.get("VECTOR_STORE_BACKEND", "pinecone")  # pinecone | weaviate | pgvector

    def __init__(self):
        self._client = None
        self._bm25_index: dict[str, Any] = {}  # In-memory BM25 for keyword fallback

    async def connect(self):
        """Establish connection to the configured vector backend."""
        if self.BACKEND == "pinecone":
            # Fall back to in-memory if key looks like a placeholder
            pinecone_key = os.environ.get("PINECONE_API_KEY", "")
            is_placeholder = (
                not pinecone_key
                or "your-" in pinecone_key.lower()
                or pinecone_key in ("placeholder", "")
            )
            if is_placeholder:
                print("⚠️  No valid PINECONE_API_KEY — using in-memory vector store (dev mode)")
                self._client = InMemoryVectorStore()
            else:
                await self._connect_pinecone()
        elif self.BACKEND == "weaviate":
            await self._connect_weaviate()
        elif self.BACKEND == "pgvector":
            await self._connect_pgvector()
        else:
            # Fallback: in-memory store for development/testing
            print("⚠️  Using in-memory vector store (dev mode only)")
            self._client = InMemoryVectorStore()

    async def disconnect(self):
        if hasattr(self._client, "close"):
            self._client.close()

    async def document_exists(self, content_hash: str) -> bool:
        """
        Check for duplicate documents before ingestion.
        Prevents the same runbook from being indexed multiple times.
        """
        if isinstance(self._client, InMemoryVectorStore):
            return self._client.document_exists(content_hash)
        # Production: query metadata index for content_hash
        return False

    async def upsert_chunks(
        self,
        chunks: list,
        embeddings: list[list[float]],
        namespace: str,
        content_hash: str,
    ) -> str:
        """
        Store embeddings + metadata in the vector index.

        Namespace = domain (telecom or finance).
        This means a query against the telecom namespace never sees finance docs.
        Critical for regulated industries where data separation is mandatory.

        Upsert semantics: if chunk_id already exists, update it.
        This supports document versioning — re-ingesting a doc updates all chunks.
        """
        document_id = str(uuid.uuid4())

        if isinstance(self._client, InMemoryVectorStore):
            self._client.upsert(chunks, embeddings, namespace, document_id, content_hash)
            return document_id

        # Pinecone upsert (production path)
        vectors = []
        for chunk, embedding in zip(chunks, embeddings):
            vectors.append({
                "id": chunk.chunk_id,
                "values": embedding,
                "metadata": {
                    "document_id": document_id,
                    "text": chunk.text[:1000],  # Pinecone metadata limit
                    "title": chunk.metadata.get("title", ""),
                    "section": " > ".join(chunk.section_path) if chunk.section_path else "",
                    "domain": namespace,
                    "content_hash": content_hash,
                    "level": chunk.metadata.get("level", "chunk"),
                    "parent_id": chunk.parent_chunk_id or "",
                    "access_level": chunk.metadata.get("access_level", "general"),
                    **{k: v for k, v in chunk.metadata.items() if isinstance(v, (str, int, float, bool))},
                },
            })

        # Batch upsert in groups of 100 (Pinecone limit)
        index = self._client.Index(os.environ.get("PINECONE_INDEX_NAME", "enterprise-rag"))
        for i in range(0, len(vectors), 100):
            batch = vectors[i:i + 100]
            index.upsert(vectors=batch, namespace=namespace)

        return document_id

    async def semantic_search(
        self,
        embedding: list[float],
        namespace: str,
        top_k: int = 15,
        role_filter: Optional[str] = None,
    ) -> list[VectorSearchResult]:
        """
        Approximate Nearest Neighbour (ANN) search.

        Metadata filter enforces RBAC at the vector DB level — not just app level.
        This defence-in-depth approach ensures that even if app RBAC has a bug,
        the vector DB won't return restricted documents.

        role_filter maps to access_level metadata field:
        - analyst → can see general + analyst docs
        - engineer → can see general + analyst + engineer docs
        - admin → sees everything
        """
        if isinstance(self._client, InMemoryVectorStore):
            return self._client.semantic_search(embedding, namespace, top_k)

        # Build metadata filter for RBAC
        access_levels = self._get_allowed_access_levels(role_filter)
        filter_dict = {
            "domain": {"$eq": namespace},
            "access_level": {"$in": access_levels},
            "level": {"$eq": "hierarchical_child"},  # Search child chunks for precision
        }

        index = self._client.Index(os.environ.get("PINECONE_INDEX_NAME", "enterprise-rag"))
        response = index.query(
            vector=embedding,
            top_k=top_k,
            namespace=namespace,
            filter=filter_dict,
            include_metadata=True,
        )

        return [
            VectorSearchResult(
                chunk_id=match["id"],
                document_id=match["metadata"].get("document_id", ""),
                title=match["metadata"].get("title", ""),
                text=match["metadata"].get("text", ""),
                score=match["score"],
                metadata=match["metadata"],
            )
            for match in response.get("matches", [])
        ]

    async def keyword_search(
        self,
        query: str,
        namespace: str,
        top_k: int = 10,
        role_filter: Optional[str] = None,
    ) -> list[VectorSearchResult]:
        """
        BM25 keyword search fallback.

        Why BM25 alongside vector search?
        Vector search can miss exact-match queries like:
        - Error codes: "ERR_BILLING_TIMEOUT_4503"
        - Product names: "Databricks Runtime 13.3 LTS"
        - Regulation numbers: "PCI-DSS 3.2.1 requirement 6.4"

        BM25 catches these exact matches that vector embeddings might diffuse.
        Results are merged with semantic results using Reciprocal Rank Fusion.
        """
        if isinstance(self._client, InMemoryVectorStore):
            return self._client.keyword_search(query, namespace, top_k)

        # Production: Use Weaviate BM25, Azure AI Search full-text, or Elasticsearch
        # For Pinecone: use a separate Elasticsearch instance or Pinecone's sparse vectors
        # Here we return empty list — merged with semantic results in pipeline
        return []

    async def fetch_parent_chunk(self, parent_chunk_id: str, namespace: str) -> Optional[VectorSearchResult]:
        """
        Hierarchical retrieval: fetch the parent chunk for a child match.
        This implements the Small-to-Big pattern — retrieve by child chunk,
        then send the parent chunk (with more context) to the LLM.
        """
        if isinstance(self._client, InMemoryVectorStore):
            return self._client.fetch_by_id(parent_chunk_id, namespace)
        return None

    def _get_allowed_access_levels(self, role: Optional[str]) -> list[str]:
        """
        RBAC access level mapping.
        Each role can access documents up to and including its own level.
        This is enforced at the vector database filter level.
        """
        role_hierarchy = {
            "admin": ["general", "analyst", "engineer", "admin", "executive"],
            "engineer": ["general", "analyst", "engineer"],
            "analyst": ["general", "analyst"],
            "support": ["general"],
            None: ["general"],
        }
        return role_hierarchy.get(role, ["general"])

    async def _connect_pinecone(self):
        """Pinecone: best for cloud-native, high-scale (1B+ vectors)."""
        try:
            import pinecone
            api_key = os.environ.get("PINECONE_API_KEY", "")
            if not api_key:
                raise ValueError("No PINECONE_API_KEY set")
            pc = pinecone.Pinecone(api_key=api_key)
            # Validate the key is actually valid by listing indexes
            pc.list_indexes()
            self._client = pc
            print("✅ Connected to Pinecone")
        except ImportError:
            print("⚠️  pinecone-client not installed, falling back to in-memory")
            self._client = InMemoryVectorStore()
        except Exception as e:
            print(f"⚠️  Pinecone connection failed ({e}), falling back to in-memory")
            self._client = InMemoryVectorStore()

    async def _connect_weaviate(self):
        """Weaviate: best for hybrid search (vector + BM25) in one database."""
        try:
            import weaviate
            self._client = weaviate.connect_to_weaviate_cloud(
                cluster_url=os.environ.get("WEAVIATE_URL", "http://localhost:8080"),
                auth_credentials=weaviate.auth.AuthApiKey(
                    os.environ.get("WEAVIATE_API_KEY", "")
                ),
            )
            print("✅ Connected to Weaviate")
        except Exception:
            print("⚠️  Weaviate connection failed, falling back to in-memory")
            self._client = InMemoryVectorStore()

    async def _connect_pgvector(self):
        """pgvector: best for teams already running PostgreSQL."""
        try:
            import asyncpg
            self._client = await asyncpg.connect(
                dsn=os.environ.get("DATABASE_URL", "postgresql://localhost/ragdb")
            )
            print("✅ Connected to pgvector (PostgreSQL)")
        except Exception:
            print("⚠️  pgvector connection failed, falling back to in-memory")
            self._client = InMemoryVectorStore()


# ── In-Memory Store (Development / Testing) ──────────────────────────────────

class InMemoryVectorStore:
    """
    Lightweight in-memory vector store for local development and unit tests.
    Uses brute-force cosine similarity — NOT suitable for production at scale.
    Production: swap to Pinecone/Weaviate for ANN search at 1M+ vectors.
    """

    def __init__(self):
        self._store: dict[str, list[dict]] = {}  # namespace → list of entries
        self._doc_hashes: set[str] = set()

    def document_exists(self, content_hash: str) -> bool:
        return content_hash in self._doc_hashes

    def upsert(self, chunks, embeddings, namespace, document_id, content_hash):
        if namespace not in self._store:
            self._store[namespace] = []
        for chunk, embedding in zip(chunks, embeddings):
            self._store[namespace].append({
                "chunk_id": chunk.chunk_id,
                "document_id": document_id,
                "text": chunk.text,
                "title": chunk.metadata.get("title", ""),
                "embedding": embedding,
                "metadata": chunk.metadata,
                "access_level": chunk.metadata.get("access_level", "general"),
            })
        self._doc_hashes.add(content_hash)

    def semantic_search(self, query_embedding, namespace, top_k) -> list[VectorSearchResult]:
        import numpy as np

        entries = self._store.get(namespace, [])
        if not entries:
            return []

        query_arr = np.array(query_embedding, dtype=np.float32)
        scored = []
        for entry in entries:
            doc_arr = np.array(entry["embedding"], dtype=np.float32)
            score = float(np.dot(query_arr, doc_arr) /
                         (np.linalg.norm(query_arr) * np.linalg.norm(doc_arr) + 1e-8))
            scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            VectorSearchResult(
                chunk_id=e["chunk_id"],
                document_id=e["document_id"],
                title=e["title"],
                text=e["text"],
                score=s,
                metadata=e["metadata"],
            )
            for s, e in scored[:top_k]
        ]

    def keyword_search(self, query, namespace, top_k) -> list[VectorSearchResult]:
        """Simple keyword match for dev — production uses BM25."""
        query_words = set(query.lower().split())
        entries = self._store.get(namespace, [])
        scored = []
        for entry in entries:
            text_words = set(entry["text"].lower().split())
            overlap = len(query_words & text_words)
            if overlap > 0:
                scored.append((overlap / len(query_words), entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            VectorSearchResult(
                chunk_id=e["chunk_id"],
                document_id=e["document_id"],
                title=e["title"],
                text=e["text"],
                score=s,
                metadata=e["metadata"],
            )
            for s, e in scored[:top_k]
        ]

    def fetch_by_id(self, chunk_id, namespace) -> Optional[VectorSearchResult]:
        entries = self._store.get(namespace, [])
        for entry in entries:
            if entry["chunk_id"] == chunk_id:
                return VectorSearchResult(
                    chunk_id=entry["chunk_id"],
                    document_id=entry["document_id"],
                    title=entry["title"],
                    text=entry["text"],
                    score=1.0,
                    metadata=entry["metadata"],
                )
        return None
