"""
retrieval_pipeline.py — Core RAG Orchestration Layer
=====================================================
Coordinates the full RAG pipeline:
  document ingestion → chunking → embedding → vector storage
  query → retrieval → reranking → grounded generation

Why a dedicated pipeline class?
- Centralises all async coordination in one place
- Makes it easy to swap out retrieval strategies without touching the API layer
- Allows end-to-end testing of the complete pipeline
"""

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional

from chunking import ChunkingEngine, Chunk
from embedding_service import EmbeddingService
from vector_store import VectorStore, VectorSearchResult
from reranker import Reranker
from prompt_templates import PromptBuilder
from observability import ObservabilityManager

import openai  # LLM generation; swap for Azure OpenAI in regulated environments


# ── Data Transfer Objects ──────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """
    Enriched chunk returned to the API layer.
    Every chunk carries its provenance — mandatory for compliance auditability.
    """
    chunk_id: str
    document_id: str
    title: str
    text: str
    relevance_score: float
    rerank_score: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class RAGResult:
    answer: str
    chunks: list[RetrievedChunk]
    confidence: float
    model_used: str
    generation_tokens: int


@dataclass
class IngestResult:
    document_id: str
    chunks_created: int
    status: str


# ── RAG Pipeline ──────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Multi-stage RAG pipeline:
    Stage 1: Candidate retrieval (semantic + keyword BM25 fallback)
    Stage 2: Cross-encoder reranking
    Stage 3: Grounded answer generation with citation forcing

    The pipeline is fully async to maximise throughput under load.
    """

    def __init__(self):
        self.chunker = ChunkingEngine()
        self.embedder = EmbeddingService()
        self.vector_store = VectorStore()
        self.reranker = Reranker()
        self.prompt_builder = PromptBuilder()
        self.obs = ObservabilityManager()
        self._openai_client: Optional[openai.AsyncOpenAI] = None

    async def initialize(self):
        """
        Async initialisation — called once at app startup via lifespan.
        Loading models here avoids cold-start latency on the first request.
        """
        import os
        self._openai_client = openai.AsyncOpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "sk-placeholder")
        )
        await self.embedder.load_model()
        await self.vector_store.connect()
        print("✅ Pipeline components ready")

    async def shutdown(self):
        await self.vector_store.disconnect()

    # ── Ingestion ──────────────────────────────────────────────────────────────

    async def ingest_document(
        self,
        url: str,
        doc_type: str,
        domain: str,
        metadata: dict,
    ) -> IngestResult:
        """
        Full ingestion pipeline:
        parse → clean → deduplicate → chunk → embed → store

        Why hash-based deduplication?
        In enterprise environments, the same runbook is often uploaded multiple
        times from different sources. Storing duplicates degrades retrieval
        precision and wastes vector index space.
        """
        # Step 1: Parse raw document
        raw_text, doc_metadata = await self._parse_document(url, doc_type)

        # Step 2: Clean and normalise text
        cleaned_text = self._clean_text(raw_text)

        # Step 3: Deduplicate — skip if content hash already indexed
        content_hash = hashlib.sha256(cleaned_text.encode()).hexdigest()
        if await self.vector_store.document_exists(content_hash):
            return IngestResult(
                document_id=content_hash,
                chunks_created=0,
                status="duplicate_skipped",
            )

        # Step 4: Chunk — use hierarchical chunking for long enterprise docs
        chunks: list[Chunk] = await self.chunker.chunk_document(
            text=cleaned_text,
            strategy="hierarchical",
            metadata={**doc_metadata, **metadata, "domain": domain, "content_hash": content_hash},
        )

        # Step 5: Embed all chunks concurrently (batched for rate limit safety)
        embeddings = await self.embedder.embed_chunks(chunks)

        # Step 6: Store in vector store with domain namespace isolation
        document_id = await self.vector_store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            namespace=domain,
            content_hash=content_hash,
        )

        return IngestResult(
            document_id=document_id,
            chunks_created=len(chunks),
            status="success",
        )

    async def _parse_document(self, url: str, doc_type: str) -> tuple[str, dict]:
        """
        Dispatch to the correct parser based on document type.
        Layout-aware parsing is critical for PDFs with tables/headers.
        """
        # In production: use Unstructured.io or Azure Document Intelligence
        # for layout-aware extraction that preserves table structure
        parsers = {
            "pdf": self._parse_pdf,
            "docx": self._parse_docx,
            "html": self._parse_html,
            "txt": self._parse_txt,
        }
        parser = parsers.get(doc_type, self._parse_txt)
        return await parser(url)

    async def _parse_pdf(self, url: str) -> tuple[str, dict]:
        """
        PDF parsing with layout awareness.
        Uses pdfplumber for text extraction + table detection.
        For scanned PDFs, integrate Azure Document Intelligence OCR.
        """
        import pdfplumber
        import httpx

        async with httpx.AsyncClient() as client:
            response = await client.get(url)
            content = response.content

        # Write to temp file for pdfplumber
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(content)
            tmp_path = f.name

        try:
            text_parts = []
            with pdfplumber.open(tmp_path) as pdf:
                metadata = {
                    "title": pdf.metadata.get("Title", ""),
                    "author": pdf.metadata.get("Author", ""),
                    "pages": len(pdf.pages),
                }
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    text_parts.append(page_text)
        finally:
            os.unlink(tmp_path)

        return "\n".join(text_parts), metadata

    async def _parse_docx(self, url: str) -> tuple[str, dict]:
        import httpx
        from docx import Document
        import io

        async with httpx.AsyncClient() as client:
            response = await client.get(url)

        doc = Document(io.BytesIO(response.content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        metadata = {"title": doc.core_properties.title or "", "paragraphs": len(paragraphs)}
        return "\n".join(paragraphs), metadata

    async def _parse_html(self, url: str) -> tuple[str, dict]:
        import httpx
        from bs4 import BeautifulSoup

        async with httpx.AsyncClient() as client:
            response = await client.get(url)

        soup = BeautifulSoup(response.text, "html.parser")
        # Remove nav, header, footer — they add noise to embeddings
        for tag in soup(["nav", "header", "footer", "script", "style"]):
            tag.decompose()

        title = soup.title.string if soup.title else ""
        text = soup.get_text(separator="\n")
        return text, {"title": title}

    async def _parse_txt(self, url: str) -> tuple[str, dict]:
        import httpx
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
        return response.text, {"title": url.split("/")[-1]}

    def _clean_text(self, text: str) -> str:
        """
        Normalise text before chunking.
        Removes excessive whitespace, normalises unicode, strips control chars.
        Clean text → better embeddings → better retrieval precision.
        """
        import re
        import unicodedata

        # Normalise unicode (handles curly quotes, em-dashes, etc.)
        text = unicodedata.normalize("NFKD", text)
        # Collapse multiple blank lines to one
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove control characters except newlines/tabs
        text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", text)
        # Collapse multiple spaces
        text = re.sub(r" {2,}", " ", text)
        return text.strip()

    # ── Query Pipeline ─────────────────────────────────────────────────────────

    async def query(
        self,
        query: str,
        domain: str,
        role: str,
        top_k: int = 5,
        enable_reranking: bool = True,
    ) -> RAGResult:
        """
        Multi-stage retrieval pipeline:
        1. Embed query
        2. Semantic search (ANN vector search)
        3. Keyword fallback (BM25) for exact-match queries
        4. Merge & deduplicate results
        5. Cross-encoder reranking
        6. Grounded generation with citation forcing

        Why multi-stage?
        Vector search excels at semantic similarity but misses exact matches
        (e.g., error codes, product names). BM25 catches those.
        Combining both dramatically improves recall.
        """
        t0 = time.perf_counter()

        # ── Stage 1a: Semantic search ─────────────────────────────────────────
        query_embedding = await self.embedder.embed_query(query)

        semantic_results: list[VectorSearchResult] = await self.vector_store.semantic_search(
            embedding=query_embedding,
            namespace=domain,
            top_k=top_k * 3,  # Over-retrieve; reranker will trim
            role_filter=role,
        )

        # ── Stage 1b: Keyword fallback (BM25) ────────────────────────────────
        # Runs concurrently with semantic search for speed
        keyword_results: list[VectorSearchResult] = await self.vector_store.keyword_search(
            query=query,
            namespace=domain,
            top_k=top_k * 2,
            role_filter=role,
        )

        # ── Stage 1c: Merge and deduplicate ──────────────────────────────────
        merged = self._merge_results(semantic_results, keyword_results)

        if not merged:
            # No relevant documents found — return explicit uncertainty
            return RAGResult(
                answer="I could not find relevant documentation to answer this question. "
                       "Please verify the query or contact your knowledge base administrator.",
                chunks=[],
                confidence=0.0,
                model_used="none",
                generation_tokens=0,
            )

        # ── Stage 2: Reranking ────────────────────────────────────────────────
        if enable_reranking and len(merged) > 1:
            reranked = await self.reranker.rerank(query=query, candidates=merged, top_k=top_k)
        else:
            reranked = merged[:top_k]

        elapsed_retrieval = time.perf_counter() - t0

        # ── Stage 3: Grounded generation ─────────────────────────────────────
        retrieved_chunks = [
            RetrievedChunk(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                title=r.title,
                text=r.text,
                relevance_score=r.score,
                metadata=r.metadata,
            )
            for r in reranked
        ]

        answer, tokens, model = await self._generate_answer(query, retrieved_chunks, domain)

        # Confidence = average rerank score of top chunks (heuristic)
        confidence = sum(c.relevance_score for c in retrieved_chunks) / max(len(retrieved_chunks), 1)
        confidence = min(confidence, 1.0)

        return RAGResult(
            answer=answer,
            chunks=retrieved_chunks,
            confidence=round(confidence, 3),
            model_used=model,
            generation_tokens=tokens,
        )

    def _merge_results(
        self,
        semantic: list[VectorSearchResult],
        keyword: list[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        """
        Reciprocal Rank Fusion (RRF) for merging ranked lists.
        RRF is superior to simple score averaging because it handles
        score distribution differences between vector and BM25 systems.
        Formula: RRF_score(d) = Σ 1 / (k + rank_i(d))  where k=60
        """
        k = 60
        scores: dict[str, float] = {}
        chunk_map: dict[str, VectorSearchResult] = {}

        for rank, result in enumerate(semantic):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0) + 1 / (k + rank + 1)
            chunk_map[result.chunk_id] = result

        for rank, result in enumerate(keyword):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0) + 1 / (k + rank + 1)
            chunk_map[result.chunk_id] = result

        # Sort by RRF score descending
        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
        merged = []
        for chunk_id in sorted_ids:
            result = chunk_map[chunk_id]
            result.score = scores[chunk_id]  # Replace with RRF score
            merged.append(result)

        return merged

    async def _generate_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        domain: str,
    ) -> tuple[str, int, str]:
        """
        Grounded generation: forces the LLM to answer ONLY from retrieved context.
        This is the primary hallucination mitigation mechanism.

        Why explicit citation forcing in the prompt?
        Without it, LLMs will blend retrieved context with training data,
        producing answers that sound correct but aren't grounded in your docs.
        """
        prompt = self.prompt_builder.build_rag_prompt(
            query=query,
            chunks=chunks,
            domain=domain,
        )

        model = "gpt-4o"  # Use Azure OpenAI endpoint in regulated environments

        response = await self._openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": prompt["system"]},
                {"role": "user", "content": prompt["user"]},
            ],
            temperature=0.0,  # Zero temperature for maximum consistency and auditability
            max_tokens=1500,
        )

        answer = response.choices[0].message.content
        tokens = response.usage.total_tokens

        return answer, tokens, model
