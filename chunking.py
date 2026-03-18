"""
chunking.py — Enterprise Document Chunking Strategies
======================================================
Chunking is the single most impactful decision in RAG architecture.
Bad chunks → irrelevant retrievals → hallucinations.

Why chunking matters:
- Too large: retrieved chunk contains the answer buried in noise → LLM ignores it
- Too small: relevant context is split across chunks → answer is incomplete
- Wrong boundaries: a sentence about network failures is split mid-thought

This module implements four enterprise-grade strategies:
1. Fixed-token chunking   — baseline, fast, predictable
2. Semantic chunking      — groups sentences by topic coherence
3. Section-based chunking — respects document structure (headers)
4. Hierarchical chunking  — best for long enterprise docs (RECOMMENDED)
"""

import re
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ChunkingStrategy(str, Enum):
    FIXED_TOKEN = "fixed_token"
    SEMANTIC = "semantic"
    SECTION_BASED = "section_based"
    HIERARCHICAL = "hierarchical"


@dataclass
class Chunk:
    """
    A single retrievable unit. Metadata is critical:
    - document_id + chunk_index: enables reassembling the original document
    - section_path: shows where in the doc hierarchy this chunk lives
    - parent_chunk_id: enables hierarchical retrieval (child → parent fallback)
    """
    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    chunk_strategy: str
    section_path: list[str] = field(default_factory=list)   # e.g., ["Chapter 3", "3.2 Billing"]
    parent_chunk_id: Optional[str] = None                    # For hierarchical chunking
    metadata: dict = field(default_factory=dict)
    token_count: int = 0


class ChunkingEngine:
    """
    Enterprise chunking engine with configurable strategy selection.

    Recommended settings for different document types:
    - Runbooks / step-by-step guides: section_based (512 tokens, 64 overlap)
    - Compliance docs:                hierarchical (256 parent, 128 child)
    - Knowledge base articles:        semantic (dynamic boundaries)
    - Short FAQs:                     fixed_token (256 tokens, 32 overlap)
    """

    # Recommended chunk sizes per strategy (in tokens, ~4 chars/token)
    CHUNK_SIZES = {
        ChunkingStrategy.FIXED_TOKEN:   {"size": 512, "overlap": 64},
        ChunkingStrategy.SEMANTIC:      {"size": 400, "overlap": 50},
        ChunkingStrategy.SECTION_BASED: {"size": 600, "overlap": 80},
        ChunkingStrategy.HIERARCHICAL:  {"parent_size": 512, "child_size": 128, "overlap": 32},
    }

    def __init__(self):
        self._tokenizer = None  # Lazy load to avoid startup cost

    def _get_tokenizer(self):
        """
        Lazy-load tiktoken. We count tokens accurately rather than estimating
        by character count — inaccurate counts cause context window overflows
        in the generation stage.
        """
        if self._tokenizer is None:
            import tiktoken
            self._tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4 encoding
        return self._tokenizer

    def _count_tokens(self, text: str) -> int:
        return len(self._get_tokenizer().encode(text))

    def _make_chunk_id(self, document_id: str, index: int, text: str) -> str:
        """Deterministic chunk ID — same content always produces the same ID."""
        content = f"{document_id}:{index}:{text[:50]}"
        return hashlib.md5(content.encode()).hexdigest()

    async def chunk_document(
        self,
        text: str,
        strategy: str = "hierarchical",
        metadata: Optional[dict] = None,
    ) -> list[Chunk]:
        """
        Dispatch to the correct chunking strategy.
        Returns a list of chunks ready for embedding.
        """
        metadata = metadata or {}
        document_id = metadata.get("content_hash", hashlib.md5(text.encode()).hexdigest())

        strategies = {
            "fixed_token":   self._fixed_token_chunking,
            "semantic":      self._semantic_chunking,
            "section_based": self._section_based_chunking,
            "hierarchical":  self._hierarchical_chunking,
        }

        handler = strategies.get(strategy, self._hierarchical_chunking)
        chunks = handler(text=text, document_id=document_id, metadata=metadata)

        # Attach token counts — used downstream to prevent prompt overflow
        for chunk in chunks:
            chunk.token_count = self._count_tokens(chunk.text)

        return chunks

    # ── Strategy 1: Fixed-Token Chunking ──────────────────────────────────────

    def _fixed_token_chunking(
        self,
        text: str,
        document_id: str,
        metadata: dict,
    ) -> list[Chunk]:
        """
        Splits text into fixed-size token windows with overlap.

        Pros: Fast, predictable, easy to debug
        Cons: Ignores semantic boundaries — may split mid-sentence or mid-table

        Best for: Short, uniform documents (FAQs, short runbooks)
        Overlap: Ensures context isn't lost at chunk boundaries.
                 Without overlap, answers at chunk edges get lost.
        """
        tokenizer = self._get_tokenizer()
        config = self.CHUNK_SIZES[ChunkingStrategy.FIXED_TOKEN]
        chunk_size = config["size"]
        overlap = config["overlap"]

        tokens = tokenizer.encode(text)
        chunks = []
        start = 0
        index = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = tokenizer.decode(chunk_tokens)

            chunk_id = self._make_chunk_id(document_id, index, chunk_text)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=chunk_text,
                chunk_index=index,
                chunk_strategy="fixed_token",
                metadata={**metadata, "start_token": start, "end_token": end},
            ))

            start += chunk_size - overlap  # Slide window with overlap
            index += 1

        return chunks

    # ── Strategy 2: Semantic Chunking ─────────────────────────────────────────

    def _semantic_chunking(
        self,
        text: str,
        document_id: str,
        metadata: dict,
    ) -> list[Chunk]:
        """
        Groups sentences that are semantically coherent into chunks.
        Uses cosine similarity between adjacent sentence embeddings to detect
        topic shifts — chunk boundaries occur at large similarity drops.

        Pros: Respects topic boundaries, better precision for dense docs
        Cons: Slower (requires embedding each sentence), non-deterministic

        Best for: Mixed-topic documents, compliance policies
        """
        # Split into sentences
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if len(sentences) <= 2:
            return self._fixed_token_chunking(text, document_id, metadata)

        # For production, use sentence-transformers to embed each sentence
        # and compute cosine similarity between adjacent sentences.
        # Here we use a heuristic: group by paragraph breaks + token limit.
        chunks = []
        current_group = []
        current_tokens = 0
        index = 0
        max_tokens = self.CHUNK_SIZES[ChunkingStrategy.SEMANTIC]["size"]

        for sentence in sentences:
            sentence_tokens = self._count_tokens(sentence)
            if current_tokens + sentence_tokens > max_tokens and current_group:
                chunk_text = " ".join(current_group)
                chunk_id = self._make_chunk_id(document_id, index, chunk_text)
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    text=chunk_text,
                    chunk_index=index,
                    chunk_strategy="semantic",
                    metadata=metadata,
                ))
                current_group = []
                current_tokens = 0
                index += 1

            current_group.append(sentence)
            current_tokens += sentence_tokens

        if current_group:
            chunk_text = " ".join(current_group)
            chunk_id = self._make_chunk_id(document_id, index, chunk_text)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=chunk_text,
                chunk_index=index,
                chunk_strategy="semantic",
                metadata=metadata,
            ))

        return chunks

    # ── Strategy 3: Section-Based Chunking ───────────────────────────────────

    def _section_based_chunking(
        self,
        text: str,
        document_id: str,
        metadata: dict,
    ) -> list[Chunk]:
        """
        Splits on markdown/document headers to preserve document structure.
        Each section becomes one or more chunks, keeping structural meaning.

        Pros: Preserves document hierarchy, great for runbooks/compliance docs
        Cons: Depends on consistent header formatting in source docs

        Best for: Structured runbooks, policy documents, system design docs
        Telecom example: "## 3.2 Billing Batch Job Retry Logic" stays together
        """
        # Match markdown headers (# ## ###) and numbered sections (3.2.1)
        header_pattern = re.compile(
            r"^(#{1,6}\s+.+|[0-9]+(?:\.[0-9]+)*\s+[A-Z].+)$",
            re.MULTILINE
        )

        sections = []
        last_end = 0
        section_path = []

        for match in header_pattern.finditer(text):
            if last_end < match.start():
                body = text[last_end:match.start()].strip()
                if body:
                    sections.append((section_path.copy(), body))
            header_text = match.group(0).lstrip("#").strip()
            section_path = [header_text]  # Simplified; production version tracks hierarchy
            last_end = match.end()

        # Capture remaining text after last header
        if last_end < len(text):
            remaining = text[last_end:].strip()
            if remaining:
                sections.append((section_path.copy(), remaining))

        chunks = []
        max_tokens = self.CHUNK_SIZES[ChunkingStrategy.SECTION_BASED]["size"]

        for index, (path, section_text) in enumerate(sections):
            # Split large sections further to stay within token budget
            if self._count_tokens(section_text) > max_tokens:
                sub_chunks = self._fixed_token_chunking(section_text, document_id, metadata)
                for sub_index, sc in enumerate(sub_chunks):
                    sc.chunk_index = index * 100 + sub_index
                    sc.section_path = path
                    sc.chunk_strategy = "section_based"
                    chunks.append(sc)
            else:
                chunk_id = self._make_chunk_id(document_id, index, section_text)
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    text=section_text,
                    chunk_index=index,
                    chunk_strategy="section_based",
                    section_path=path,
                    metadata={**metadata, "section": " > ".join(path)},
                ))

        return chunks if chunks else self._fixed_token_chunking(text, document_id, metadata)

    # ── Strategy 4: Hierarchical Chunking (RECOMMENDED) ──────────────────────

    def _hierarchical_chunking(
        self,
        text: str,
        document_id: str,
        metadata: dict,
    ) -> list[Chunk]:
        """
        Two-level chunking: large parent chunks + small child chunks.

        How it works:
        - Parent chunks (512 tokens): provide broad context for answer generation
        - Child chunks (128 tokens): fine-grained units for precise retrieval

        Retrieval strategy:
        1. Search child chunks for high-precision retrieval
        2. Fetch the parent chunk to get full context for generation

        Why this is superior for enterprise docs:
        - Telecom runbooks have sub-steps that only make sense in the procedure context
        - Compliance docs have clauses that reference parent policy sections
        - Sending the parent chunk to the LLM prevents "decontextualised" answers

        This is the Small-to-Big retrieval pattern.
        """
        config = self.CHUNK_SIZES[ChunkingStrategy.HIERARCHICAL]
        parent_size = config["parent_size"]
        child_size = config["child_size"]
        overlap = config["overlap"]

        tokenizer = self._get_tokenizer()
        tokens = tokenizer.encode(text)
        chunks = []
        parent_index = 0
        child_index = 0

        # Create parent chunks
        parent_start = 0
        while parent_start < len(tokens):
            parent_end = min(parent_start + parent_size, len(tokens))
            parent_tokens = tokens[parent_start:parent_end]
            parent_text = tokenizer.decode(parent_tokens)
            parent_chunk_id = self._make_chunk_id(document_id, parent_index, parent_text)

            parent_chunk = Chunk(
                chunk_id=parent_chunk_id,
                document_id=document_id,
                text=parent_text,
                chunk_index=parent_index,
                chunk_strategy="hierarchical_parent",
                metadata={**metadata, "level": "parent"},
            )
            chunks.append(parent_chunk)

            # Create child chunks within this parent window
            child_start = parent_start
            while child_start < parent_end:
                c_end = min(child_start + child_size, parent_end)
                child_tokens = tokens[child_start:c_end]
                child_text = tokenizer.decode(child_tokens)
                child_chunk_id = self._make_chunk_id(document_id, child_index + 10000, child_text)

                chunks.append(Chunk(
                    chunk_id=child_chunk_id,
                    document_id=document_id,
                    text=child_text,
                    chunk_index=child_index,
                    chunk_strategy="hierarchical_child",
                    parent_chunk_id=parent_chunk_id,
                    metadata={**metadata, "level": "child", "parent_id": parent_chunk_id},
                ))
                child_start += child_size - overlap
                child_index += 1

            parent_start += parent_size - overlap
            parent_index += 1

        return chunks
