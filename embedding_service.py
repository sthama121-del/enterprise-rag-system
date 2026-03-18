"""
embedding_service.py — Enterprise Embedding Strategy
=====================================================
Embeddings convert text into dense vectors for semantic search.
The embedding model is the most critical quality determinant in RAG —
a poor embedding model makes retrieval strategy irrelevant.

Embedding model tradeoffs:
┌─────────────────────────────┬──────────┬───────────┬──────────────────┐
│ Model                       │ Dims     │ Latency   │ Best For         │
├─────────────────────────────┼──────────┼───────────┼──────────────────┤
│ text-embedding-3-large      │ 3072     │ ~100ms    │ General + prod   │
│ text-embedding-3-small      │ 1536     │ ~40ms     │ High throughput  │
│ BAAI/bge-large-en-v1.5      │ 1024     │ ~20ms GPU │ On-prem/private  │
│ intfloat/e5-large-v2        │ 1024     │ ~20ms GPU │ Domain-adapted   │
│ sentence-transformers/...   │ 768      │ ~10ms GPU │ Fast local       │
└─────────────────────────────┴──────────┴───────────┴──────────────────┘

For regulated industries (telecom/finance):
- OpenAI: fastest to production, data leaves your environment
- BGE/E5: can run on-prem, HIPAA/SOC2 compliant if self-hosted
- Domain-adapted: fine-tune BGE on your proprietary docs for 15-30% recall gain

Dimensionality note:
Higher dims → better semantic separation but higher storage and latency.
For 10M+ chunks, prefer 1024-dim models with quantization.
"""

import asyncio
import os
from typing import Optional
import numpy as np

from chunking import Chunk


class EmbeddingService:
    """
    Async embedding service supporting:
    - OpenAI API embeddings (cloud)
    - Local sentence-transformers (on-prem)
    - Batch processing with retry and rate limiting

    Why batching?
    OpenAI allows 2048 items per batch request. Sending one at a time
    would cost ~50x more API calls and saturate rate limits at scale.
    """

    OPENAI_MODEL = "text-embedding-3-large"
    OPENAI_DIMS = 3072
    LOCAL_MODEL = "BAAI/bge-large-en-v1.5"
    BATCH_SIZE = 100  # Safe batch size for OpenAI; reduce if hitting token limits
    MAX_RETRIES = 3
    RETRY_DELAY = 1.0  # seconds

    def __init__(self, use_local: bool = False):
        """
        use_local=True: use local sentence-transformers model (on-prem, no data egress)
        use_local=False: use OpenAI API (simpler, requires OPENAI_API_KEY)
        """
        self.use_local = use_local
        self._openai_client = None
        self._local_model = None
        self._embedding_cache: dict[str, list[float]] = {}  # Simple in-process cache

    async def load_model(self):
        """
        Load the embedding model at startup.
        This is called once by the pipeline lifespan handler.
        Loading on first request would add 2-10s latency to the first query.
        """
        if self.use_local:
            # Load BGE model — runs on CPU or GPU
            from sentence_transformers import SentenceTransformer
            # Run in executor to avoid blocking the event loop during model load
            loop = asyncio.get_event_loop()
            self._local_model = await loop.run_in_executor(
                None,
                lambda: SentenceTransformer(self.LOCAL_MODEL)
            )
            print(f"✅ Local embedding model loaded: {self.LOCAL_MODEL}")
        else:
            import openai
            self._openai_client = openai.AsyncOpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "sk-placeholder")
            )
            print(f"✅ OpenAI embedding client ready: {self.OPENAI_MODEL}")

    async def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query string.
        Queries use the same model as documents to ensure vector space alignment.

        BGE models require a special query prefix for best performance:
        "Represent this sentence for searching relevant passages: {query}"
        """
        if self.use_local:
            return await self._embed_local([query])[0]

        cache_key = f"q:{hash(query)}"
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        embedding = await self._embed_openai_single(query)
        self._embedding_cache[cache_key] = embedding
        return embedding

    async def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """
        Embed all chunks in batches with retry logic.

        Batching strategy:
        - Group chunks into batches of BATCH_SIZE
        - Process batches concurrently (up to 5 parallel requests)
        - Retry failed batches with exponential backoff

        Why not one request per chunk?
        At 10,000 chunks/document, sequential requests would take ~17 minutes.
        Batched concurrent requests: ~30 seconds.
        """
        texts = [chunk.text for chunk in chunks]
        all_embeddings = []

        # Split into batches
        batches = [texts[i:i + self.BATCH_SIZE] for i in range(0, len(texts), self.BATCH_SIZE)]

        # Process batches with controlled concurrency (semaphore prevents rate limit)
        semaphore = asyncio.Semaphore(5)

        async def embed_batch_safe(batch: list[str]) -> list[list[float]]:
            async with semaphore:
                return await self._embed_batch_with_retry(batch)

        batch_results = await asyncio.gather(*[embed_batch_safe(b) for b in batches])

        for result in batch_results:
            all_embeddings.extend(result)

        return all_embeddings

    async def _embed_batch_with_retry(self, texts: list[str]) -> list[list[float]]:
        """Retry with exponential backoff on API errors or rate limits."""
        for attempt in range(self.MAX_RETRIES):
            try:
                if self.use_local:
                    return await self._embed_local(texts)
                else:
                    return await self._embed_openai_batch(texts)
            except Exception as e:
                if attempt == self.MAX_RETRIES - 1:
                    raise
                wait = self.RETRY_DELAY * (2 ** attempt)
                print(f"⚠️  Embedding attempt {attempt+1} failed: {e}. Retrying in {wait}s")
                await asyncio.sleep(wait)
        return []

    async def _embed_openai_single(self, text: str) -> list[float]:
        response = await self._openai_client.embeddings.create(
            model=self.OPENAI_MODEL,
            input=[text],
            dimensions=self.OPENAI_DIMS,
        )
        return response.data[0].embedding

    async def _embed_openai_batch(self, texts: list[str]) -> list[list[float]]:
        """
        OpenAI batch embedding.
        Normalise embeddings before storage — normalised vectors allow
        cosine similarity to be computed as a dot product (faster ANN search).
        """
        response = await self._openai_client.embeddings.create(
            model=self.OPENAI_MODEL,
            input=texts,
            dimensions=self.OPENAI_DIMS,
        )
        embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
        return [self._l2_normalize(e) for e in embeddings]

    async def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """
        Local SentenceTransformer embedding.
        Runs in a thread pool executor to avoid blocking the async event loop.
        GPU-accelerated if CUDA is available.
        """
        loop = asyncio.get_event_loop()
        # BGE query prefix improves retrieval by 5-10%
        prefixed = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]

        embeddings = await loop.run_in_executor(
            None,
            lambda: self._local_model.encode(
                prefixed,
                normalize_embeddings=True,  # L2 normalise for cosine similarity
                batch_size=32,
                show_progress_bar=False,
            )
        )
        return embeddings.tolist()

    @staticmethod
    def _l2_normalize(vector: list[float]) -> list[float]:
        """
        L2 normalisation ensures all vectors lie on the unit hypersphere.
        This makes cosine similarity equivalent to dot product — 
        enabling faster approximate nearest neighbour (ANN) searches.
        """
        arr = np.array(vector, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm == 0:
            return vector
        return (arr / norm).tolist()

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Utility: compute cosine similarity between two embeddings."""
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr) + 1e-8))
