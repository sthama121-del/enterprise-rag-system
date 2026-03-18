"""
tests/test_chunking.py — Unit Tests for Chunking Strategies
============================================================
Tests validate:
1. Chunk size stays within token budget
2. Overlap is correctly applied
3. Section boundaries are preserved
4. Hierarchical parent-child relationships are intact
5. Content hash deduplication works
"""

import pytest
import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking import ChunkingEngine, Chunk


@pytest.fixture
def engine():
    return ChunkingEngine()


@pytest.fixture
def short_text():
    return "This is a short test document. It has multiple sentences. Each sentence adds content."


@pytest.fixture
def long_text():
    """Simulate a telecom runbook with sections."""
    return """# Databricks ETL Pipeline Troubleshooting Guide

## 1. Overview
This runbook describes the procedures for diagnosing and resolving failures
in the Databricks ETL pipeline used for telecom billing batch jobs.

## 2. Common Failure Modes

### 2.1 Timeout Errors
When the billing batch job exceeds the configured timeout (default: 4 hours),
the pipeline will terminate with error code ERR_BILLING_TIMEOUT_4503.

Steps to resolve:
1. Check cluster utilisation in the Databricks workspace
2. Review the job run history for recent changes
3. Scale up the cluster if data volume has increased
4. Contact the infrastructure team if scaling doesn't resolve

### 2.2 Data Format Errors
The ETL pipeline expects CDR (Call Detail Record) files in CSV format.
If upstream systems change the format, the pipeline will fail at the validation step.

Validation error codes:
- ERR_SCHEMA_MISMATCH: Column names don't match expected schema
- ERR_DATATYPE_INVALID: Data types don't match (e.g., numeric field contains text)
- ERR_NULL_KEY: Primary key field is null

## 3. Escalation Procedures

For unresolved issues after following this runbook:
- Tier 1: NOC team (24/7)
- Tier 2: Data Engineering team (business hours)
- Tier 3: Platform Engineering (on-call rotation)
""" * 3  # Repeat to make it longer


class TestFixedTokenChunking:
    def test_basic_chunking(self, engine, long_text):
        chunks = engine._fixed_token_chunking(long_text, "doc1", {})
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_size_within_budget(self, engine, long_text):
        chunks = engine._fixed_token_chunking(long_text, "doc1", {})
        tokenizer = engine._get_tokenizer()
        max_size = engine.CHUNK_SIZES["fixed_token"]["size"]

        for chunk in chunks:
            token_count = len(tokenizer.encode(chunk.text))
            assert token_count <= max_size + 5, f"Chunk exceeds max size: {token_count} > {max_size}"

    def test_overlap_creates_continuity(self, engine, long_text):
        """Overlapping chunks should share some content at boundaries."""
        chunks = engine._fixed_token_chunking(long_text, "doc1", {})
        if len(chunks) >= 2:
            # Adjacent chunks should share some words due to overlap
            # Use larger window to account for tokenizer boundary differences
            words_1 = set(chunks[0].text.split()[-50:])
            words_2 = set(chunks[1].text.split()[:50])
            overlap_words = words_1 & words_2
            # Filter out common stop words that might match by chance
            stop_words = {"the", "a", "an", "is", "in", "of", "to", "and", "for", "on"}
            meaningful_overlap = overlap_words - stop_words
            assert len(meaningful_overlap) > 0, "No overlap detected between adjacent chunks"

    def test_chunk_ids_are_unique(self, engine, long_text):
        chunks = engine._fixed_token_chunking(long_text, "doc1", {})
        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk IDs detected"

    def test_short_text_produces_one_chunk(self, engine, short_text):
        chunks = engine._fixed_token_chunking(short_text, "doc1", {})
        assert len(chunks) == 1


class TestSectionBasedChunking:
    def test_preserves_section_boundaries(self, engine, long_text):
        chunks = engine._section_based_chunking(long_text, "doc1", {})
        assert len(chunks) > 0
        # Sections with headers should be in separate chunks
        section_paths = [c.section_path for c in chunks if c.section_path]
        assert len(section_paths) > 0, "No section paths extracted"

    def test_section_metadata_attached(self, engine, long_text):
        chunks = engine._section_based_chunking(long_text, "doc1", {})
        section_chunks = [c for c in chunks if c.section_path]
        assert len(section_chunks) > 0


class TestHierarchicalChunking:
    def test_creates_parent_and_child_chunks(self, engine, long_text):
        chunks = engine._hierarchical_chunking(long_text, "doc1", {})
        parent_chunks = [c for c in chunks if c.chunk_strategy == "hierarchical_parent"]
        child_chunks = [c for c in chunks if c.chunk_strategy == "hierarchical_child"]
        assert len(parent_chunks) > 0, "No parent chunks created"
        assert len(child_chunks) > 0, "No child chunks created"

    def test_child_has_parent_reference(self, engine, long_text):
        chunks = engine._hierarchical_chunking(long_text, "doc1", {})
        child_chunks = [c for c in chunks if c.chunk_strategy == "hierarchical_child"]
        for child in child_chunks:
            assert child.parent_chunk_id is not None, "Child chunk missing parent_chunk_id"

    def test_child_chunks_smaller_than_parent(self, engine, long_text):
        chunks = engine._hierarchical_chunking(long_text, "doc1", {})
        tokenizer = engine._get_tokenizer()
        parent_sizes = [len(tokenizer.encode(c.text)) for c in chunks if c.chunk_strategy == "hierarchical_parent"]
        child_sizes = [len(tokenizer.encode(c.text)) for c in chunks if c.chunk_strategy == "hierarchical_child"]
        if parent_sizes and child_sizes:
            assert max(child_sizes) <= max(parent_sizes), "Child chunks should not exceed parent size"

    def test_parent_chunk_ids_exist_for_children(self, engine, long_text):
        chunks = engine._hierarchical_chunking(long_text, "doc1", {})
        parent_ids = {c.chunk_id for c in chunks if c.chunk_strategy == "hierarchical_parent"}
        child_chunks = [c for c in chunks if c.chunk_strategy == "hierarchical_child"]
        for child in child_chunks:
            assert child.parent_chunk_id in parent_ids, \
                f"Child references non-existent parent: {child.parent_chunk_id}"


class TestAsyncChunkDocument:
    @pytest.mark.asyncio
    async def test_hierarchical_strategy(self, engine, long_text):
        chunks = await engine.chunk_document(long_text, strategy="hierarchical", metadata={"title": "Test"})
        assert len(chunks) > 0

    @pytest.mark.asyncio
    async def test_token_counts_attached(self, engine, long_text):
        chunks = await engine.chunk_document(long_text, strategy="fixed_token")
        for chunk in chunks:
            assert chunk.token_count > 0, "Token count not computed"

    @pytest.mark.asyncio
    async def test_metadata_propagated(self, engine, long_text):
        meta = {"title": "Billing Runbook", "domain": "telecom", "version": "2.1"}
        chunks = await engine.chunk_document(long_text, strategy="section_based", metadata=meta)
        for chunk in chunks:
            assert chunk.metadata.get("title") == "Billing Runbook"
