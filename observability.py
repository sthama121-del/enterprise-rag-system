"""
observability.py — RAG System Monitoring & Tracing
===================================================
In regulated industries, observability is not optional — it's a compliance requirement.
Every query must be logged for audit, and retrieval quality must be continuously monitored.

Key observability pillars for RAG:
1. Query Logging — who asked what, when, what was returned
2. Retrieval Quality — are we finding the right chunks?
3. Generation Quality — are answers faithful to context?
4. Latency Metrics — where is time being spent? (embedding? reranking? generation?)
5. Token Usage — cost tracking and budget alerts
6. Hallucination Detection — post-hoc faithfulness monitoring

Integration points:
- LangSmith: end-to-end LLM chain tracing
- Prometheus + Grafana: latency, throughput, error rate dashboards
- Structured JSON logs → Splunk/Elasticsearch → SIEM alerts
- OpenTelemetry: vendor-neutral distributed tracing
"""

import asyncio
import json
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class QueryLog:
    """
    Immutable audit record for every RAG query.
    In regulated industries, these logs must be retained for 7+ years
    and must be tamper-evident (write to append-only storage or WORM).
    """
    log_id: str
    request_id: str
    timestamp: str
    query: str
    domain: str
    role: str = "unknown"
    latency_ms: float = 0.0
    retrieved_chunks: int = 0
    confidence: float = 0.0
    tokens_used: int = 0
    model: str = ""
    error: Optional[str] = None
    session_id: Optional[str] = None


@dataclass
class RetrievalMetrics:
    """Rolling metrics for retrieval quality monitoring."""
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    avg_latency_ms: float = 0.0
    avg_confidence: float = 0.0
    avg_chunks_retrieved: float = 0.0
    zero_result_queries: int = 0  # Queries that found no relevant docs
    total_tokens_used: int = 0
    queries_last_hour: int = 0


class ObservabilityManager:
    """
    Centralised observability for the RAG pipeline.

    Dual-write strategy:
    1. Structured JSON logs (for Splunk/ELK ingestion)
    2. In-memory rolling metrics (for Prometheus scraping)

    Why async logging?
    Logging should NEVER add latency to the query path.
    All log writes are fire-and-forget background tasks.
    """

    def __init__(self):
        self._metrics = RetrievalMetrics()
        self._query_log: deque[QueryLog] = deque(maxlen=10000)  # Rolling window
        self._latency_window: deque[float] = deque(maxlen=1000)
        self._confidence_window: deque[float] = deque(maxlen=1000)
        self._langsmith_enabled = bool(os.environ.get("LANGSMITH_API_KEY"))
        self._log_file = os.environ.get("RAG_LOG_FILE", "logs/rag_queries.jsonl")
        self._lock = asyncio.Lock()

    async def log_query(
        self,
        request_id: str,
        query: str,
        domain: str,
        latency_ms: float,
        retrieved_chunks: int,
        confidence: float,
        role: str = "unknown",
        tokens_used: int = 0,
        model: str = "",
        error: Optional[str] = None,
        session_id: Optional[str] = None,
    ):
        """
        Async query logging — called as a background task, never blocks response.
        Writes to:
        1. In-memory metrics store (for real-time dashboards)
        2. JSONL file (for Splunk/ELK ingestion or audit archival)
        3. LangSmith (if configured, for LLM chain tracing)
        """
        log_entry = QueryLog(
            log_id=str(uuid.uuid4()),
            request_id=request_id,
            timestamp=datetime.utcnow().isoformat(),
            query=query,
            domain=domain,
            role=role,
            latency_ms=round(latency_ms, 2),
            retrieved_chunks=retrieved_chunks,
            confidence=round(confidence, 4),
            tokens_used=tokens_used,
            model=model,
            error=error,
            session_id=session_id,
        )

        # Update in-memory metrics (thread-safe via lock)
        async with self._lock:
            self._metrics.total_queries += 1
            if error:
                self._metrics.failed_queries += 1
            else:
                self._metrics.successful_queries += 1

            if retrieved_chunks == 0:
                self._metrics.zero_result_queries += 1

            self._latency_window.append(latency_ms)
            self._confidence_window.append(confidence)
            self._metrics.avg_latency_ms = sum(self._latency_window) / len(self._latency_window)
            self._metrics.avg_confidence = sum(self._confidence_window) / len(self._confidence_window)
            self._metrics.total_tokens_used += tokens_used
            self._query_log.append(log_entry)

        # Write to JSONL log file (async file I/O)
        await self._write_log_async(log_entry)

        # Send to LangSmith if configured
        if self._langsmith_enabled:
            await self._trace_langsmith(log_entry)

    async def _write_log_async(self, log_entry: QueryLog):
        """
        Append-only JSONL log for audit compliance.
        Each line is a complete JSON record — easily parsed by log aggregators.
        In production: write to S3 with Object Lock for WORM compliance.
        """
        try:
            import aiofiles
            os.makedirs(os.path.dirname(self._log_file) or ".", exist_ok=True)
            async with aiofiles.open(self._log_file, mode="a") as f:
                await f.write(json.dumps(asdict(log_entry)) + "\n")
        except Exception as e:
            # Never let logging failures crash the application
            print(f"⚠️  Log write failed: {e}")

    async def _trace_langsmith(self, log_entry: QueryLog):
        """
        Send trace to LangSmith for LLM chain visualisation.
        LangSmith provides:
        - End-to-end request tracing (retrieval → reranking → generation)
        - Prompt/response inspection
        - Latency breakdown by pipeline stage
        - Dataset management for evaluation
        """
        try:
            from langsmith import Client
            client = Client(api_key=os.environ.get("LANGSMITH_API_KEY"))
            # In production: use LangSmith's run tracking API
            # client.create_run(...)
            pass
        except Exception:
            pass  # LangSmith is optional — don't crash if unavailable

    async def get_metrics_summary(self) -> dict:
        """
        Real-time metrics snapshot for Prometheus scraping or API dashboards.
        This endpoint is polled by Grafana dashboards every 30s.
        """
        async with self._lock:
            recent_logs = list(self._query_log)[-100:]

        # Calculate zero-result rate — high rate indicates retrieval problems
        zero_result_rate = 0.0
        if self._metrics.total_queries > 0:
            zero_result_rate = self._metrics.zero_result_queries / self._metrics.total_queries

        # P95 latency from rolling window
        sorted_latencies = sorted(self._latency_window)
        p95_latency = sorted_latencies[int(len(sorted_latencies) * 0.95)] if sorted_latencies else 0

        return {
            "total_queries": self._metrics.total_queries,
            "success_rate": (self._metrics.successful_queries / max(self._metrics.total_queries, 1)),
            "avg_latency_ms": round(self._metrics.avg_latency_ms, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "avg_confidence": round(self._metrics.avg_confidence, 4),
            "zero_result_rate": round(zero_result_rate, 4),
            "total_tokens_used": self._metrics.total_tokens_used,
            "estimated_cost_usd": self._metrics.total_tokens_used * 0.00001,  # GPT-4o pricing
            "recent_query_count": len(recent_logs),
        }

    async def get_retrieval_health(self) -> dict:
        """
        Retrieval health assessment — used by SRE dashboards.
        Triggers alerts when quality metrics degrade.

        Alert thresholds (adjust based on your SLA):
        - avg_confidence < 0.5 → retrieval quality degraded
        - zero_result_rate > 0.1 → 10%+ queries finding no docs → index problem
        - avg_latency_ms > 5000 → p95 latency SLA breach
        """
        metrics = await self.get_metrics_summary()

        alerts = []
        if metrics["avg_confidence"] < 0.5 and self._metrics.total_queries > 100:
            alerts.append("LOW_CONFIDENCE: Average answer confidence below 50%")
        if metrics["zero_result_rate"] > 0.1:
            alerts.append("HIGH_ZERO_RESULT_RATE: >10% of queries returning no documents")
        if metrics["p95_latency_ms"] > 5000:
            alerts.append("HIGH_LATENCY: P95 latency exceeds 5 seconds")

        return {
            **metrics,
            "health_status": "DEGRADED" if alerts else "HEALTHY",
            "alerts": alerts,
            "checked_at": datetime.utcnow().isoformat(),
        }

    async def get_query_audit_log(
        self,
        domain: Optional[str] = None,
        hours: int = 24,
        limit: int = 1000,
    ) -> list[dict]:
        """
        Retrieve audit log for compliance review.
        Supports filtering by domain and time window.

        In production: query from immutable append-only storage (S3, Azure Blob).
        This in-memory version is for development only.
        """
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        async with self._lock:
            logs = list(self._query_log)

        filtered = []
        for log in logs:
            log_time = datetime.fromisoformat(log.timestamp)
            if log_time < cutoff:
                continue
            if domain and log.domain != domain:
                continue
            filtered.append(asdict(log))

        return filtered[-limit:]

    def record_retrieval_quality(
        self,
        query: str,
        retrieved_chunk_ids: list[str],
        reranked_scores: list[float],
    ):
        """
        Record per-query retrieval quality signals for offline analysis.
        These signals feed the evaluation framework and help identify:
        - Queries consistently getting low rerank scores (retrieval gaps)
        - Documents never retrieved (dead content)
        - Semantic drift between queries and indexed content
        """
        # In production: write to time-series DB (InfluxDB, TimescaleDB)
        # for trending analysis and anomaly detection
        pass
