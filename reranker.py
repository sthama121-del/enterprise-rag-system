"""
reranker.py — Cross-Encoder Reranking
======================================
Reranking is Stage 2 of the retrieval pipeline.

Why rerank?
Vector search (Stage 1) uses bi-encoders: query and document are encoded
independently. This is fast but loses joint query-document interaction.

Cross-encoders process (query, document) together, capturing:
- Exact phrase matches
- Semantic relationships missed by independent encoding
- Question-answer compatibility

This two-stage approach is superior to either alone:
- Stage 1 (bi-encoder): fast candidate retrieval from millions of chunks
- Stage 2 (cross-encoder): expensive but precise scoring of ~15-50 candidates

Performance impact: reranking typically improves NDCG@5 by 15-25%.

Models available:
┌────────────────────────────────────────┬──────────┬────────────────────┐
│ Model                                  │ Latency  │ Quality            │
├────────────────────────────────────────┼──────────┼────────────────────┤
│ cross-encoder/ms-marco-MiniLM-L-6-v2   │ ~50ms    │ Good (fast)        │
│ cross-encoder/ms-marco-MiniLM-L-12-v2  │ ~100ms   │ Better             │
│ BAAI/bge-reranker-large                │ ~150ms   │ Best quality       │
│ Cohere Rerank API                      │ ~200ms   │ Excellent (cloud)  │
└────────────────────────────────────────┴──────────┴────────────────────┘
"""

import asyncio
import os
from dataclasses import dataclass
from typing import Optional

from vector_store import VectorSearchResult


class Reranker:
    """
    Pluggable reranker supporting:
    1. Local cross-encoder (on-prem, no data egress)
    2. Cohere Rerank API (cloud, highest quality)
    3. LLM-based reranking (GPT-4 as a judge — highest quality, highest cost)

    Selection is controlled by RERANKER_BACKEND env var.
    """

    BACKEND = os.environ.get("RERANKER_BACKEND", "local")  # local | cohere | llm
    LOCAL_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"

    def __init__(self):
        self._cross_encoder = None
        self._cohere_client = None

    async def _load_local_model(self):
        """Lazy-load cross-encoder model to avoid startup cost if not used."""
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder
            loop = asyncio.get_event_loop()
            self._cross_encoder = await loop.run_in_executor(
                None, lambda: CrossEncoder(self.LOCAL_MODEL)
            )

    async def rerank(
        self,
        query: str,
        candidates: list[VectorSearchResult],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """
        Rerank candidate chunks by query relevance.
        Returns top_k most relevant chunks sorted by rerank score.
        """
        if not candidates:
            return candidates

        if self.BACKEND == "cohere":
            return await self._rerank_cohere(query, candidates, top_k)
        elif self.BACKEND == "llm":
            return await self._rerank_llm(query, candidates, top_k)
        else:
            return await self._rerank_local(query, candidates, top_k)

    async def _rerank_local(
        self,
        query: str,
        candidates: list[VectorSearchResult],
        top_k: int,
    ) -> list[VectorSearchResult]:
        """
        Local cross-encoder reranking.
        Runs in a thread pool to avoid blocking the async event loop.
        CPU-bound; benefits significantly from GPU acceleration.
        """
        await self._load_local_model()

        pairs = [(query, c.text) for c in candidates]

        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(
            None,
            lambda: self._cross_encoder.predict(pairs, show_progress_bar=False)
        )

        # Attach scores and sort
        scored = list(zip(scores, candidates))
        scored.sort(key=lambda x: x[0], reverse=True)

        result = []
        for score, chunk in scored[:top_k]:
            chunk.score = float(score)
            result.append(chunk)

        return result

    async def _rerank_cohere(
        self,
        query: str,
        candidates: list[VectorSearchResult],
        top_k: int,
    ) -> list[VectorSearchResult]:
        """
        Cohere Rerank API — highest quality commercial reranker.
        Sends text to Cohere's API; not suitable for air-gapped environments.
        
        Cohere Rerank 3 supports up to 500 documents per call and handles
        long documents (up to 4096 tokens) without truncation issues.
        """
        try:
            import cohere
            if not self._cohere_client:
                self._cohere_client = cohere.AsyncClient(
                    api_key=os.environ.get("COHERE_API_KEY", "")
                )

            documents = [c.text for c in candidates]
            response = await self._cohere_client.rerank(
                model="rerank-english-v3.0",
                query=query,
                documents=documents,
                top_n=top_k,
                return_documents=False,
            )

            reranked = []
            for result in response.results:
                chunk = candidates[result.index]
                chunk.score = result.relevance_score
                reranked.append(chunk)

            return reranked

        except Exception as e:
            print(f"⚠️  Cohere reranking failed: {e}, falling back to local reranker")
            return await self._rerank_local(query, candidates, top_k)

    async def _rerank_llm(
        self,
        query: str,
        candidates: list[VectorSearchResult],
        top_k: int,
    ) -> list[VectorSearchResult]:
        """
        LLM-based reranking (GPT-4 as a relevance judge).

        Strategy: Sliding Window Reranking
        - Present the LLM with a window of 4 candidates at a time
        - Ask it to rank them by relevance to the query
        - Aggregate rankings across windows

        When to use LLM reranking:
        - When answer quality is critical and latency budget allows (~500ms+)
        - When domain-specific relevance is hard to capture with cross-encoders
        - For high-stakes queries (compliance, financial decisions)

        Cost: ~$0.01-0.05 per query depending on context length.
        Latency: 300-800ms additional per query.
        """
        import openai
        import json

        client = openai.AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
        window_size = 4
        scored: dict[str, float] = {c.chunk_id: 0.0 for c in candidates}

        # Sliding window comparison
        for i in range(0, min(len(candidates), 20), window_size):
            window = candidates[i:i + window_size]
            context_str = "\n\n".join([
                f"[{j+1}] {c.text[:500]}" for j, c in enumerate(window)
            ])

            prompt = f"""You are a relevance judge for enterprise documentation search.

Query: "{query}"

Rank the following passages from MOST to LEAST relevant to the query.
Return ONLY a JSON array of integers representing the ranking order.
Example: [3, 1, 4, 2] means passage 3 is most relevant, then 1, then 4, then 2.

Passages:
{context_str}

Ranking (JSON array only):"""

            try:
                response = await client.chat.completions.create(
                    model="gpt-4o-mini",  # Use mini for cost efficiency in reranking
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=50,
                )
                ranking = json.loads(response.choices[0].message.content.strip())
                for rank, pos in enumerate(ranking):
                    if 1 <= pos <= len(window):
                        chunk_id = window[pos - 1].chunk_id
                        # Higher score for higher rank (closer to position 0)
                        scored[chunk_id] = scored.get(chunk_id, 0) + (len(window) - rank)
            except Exception:
                pass  # Window failed — continue with other windows

        # Sort by accumulated score
        for chunk in candidates:
            chunk.score = scored.get(chunk.chunk_id, 0.0)

        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]
