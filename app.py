"""
app.py — Enterprise RAG System Entry Point
==========================================
FastAPI application that exposes the RAG pipeline as a REST API.
Designed for regulated industries: telecom (AT&T-style) and financial (AMEX-style).

Why FastAPI?
- Async-native: handles high concurrency without blocking
- Automatic OpenAPI docs for enterprise API governance
- Pydantic validation enforces strict input/output contracts
"""

import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Security, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from retrieval_pipeline import RAGPipeline
from guardrails import GuardrailsEngine
from observability import ObservabilityManager
from evaluation import RAGEvaluator

# ── Lifespan: initialise heavy resources once at startup ──────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager replaces deprecated on_event handlers.
    Initialises pipeline components once and tears them down on shutdown.
    This avoids re-loading embedding models on every request.
    """
    app.state.pipeline = RAGPipeline()
    app.state.guardrails = GuardrailsEngine()
    app.state.observability = ObservabilityManager()
    app.state.evaluator = RAGEvaluator()
    await app.state.pipeline.initialize()
    print("✅ RAG Pipeline initialized")
    yield
    # Cleanup on shutdown
    await app.state.pipeline.shutdown()
    print("🛑 RAG Pipeline shut down")


app = FastAPI(
    title="Enterprise RAG System",
    description="Production-grade Retrieval Augmented Generation for regulated industries",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — restrict in production to known internal origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://internal.corp.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

security = HTTPBearer()


# ── Pydantic Schemas ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Input contract for every RAG query.
    domain: isolates retrieval to the correct namespace (telecom vs finance)
    role: drives RBAC — some documents are role-gated
    """
    query: str = Field(..., min_length=3, max_length=2000, description="User question")
    domain: str = Field(..., pattern="^(telecom|finance|general)$")
    role: str = Field(default="analyst", description="RBAC role of the caller")
    session_id: Optional[str] = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=20)
    enable_reranking: bool = Field(default=True)


class CitedSource(BaseModel):
    document_id: str
    title: str
    chunk_id: str
    relevance_score: float
    excerpt: str


class QueryResponse(BaseModel):
    """
    Output contract. Every answer ships with citations for auditability.
    In regulated industries (telecom/finance), every answer must be traceable
    to its source document for compliance review.
    """
    request_id: str
    answer: str
    citations: list[CitedSource]
    confidence: float
    latency_ms: float
    domain: str
    model_used: str
    retrieved_chunks: int
    timestamp: str


class IngestRequest(BaseModel):
    document_url: str
    document_type: str = Field(..., pattern="^(pdf|docx|html|txt)$")
    domain: str
    metadata: dict = Field(default_factory=dict)


# ── Auth Dependency ────────────────────────────────────────────────────────────

async def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """
    Enterprise JWT verification.
    In production: validate against your IdP (Okta, Azure AD, etc.)
    The role claim in the JWT maps to RBAC rules in the guardrails engine.
    """
    token = credentials.credentials
    # TODO: Replace with real JWT decode + IdP validation
    if not token or len(token) < 10:
        raise HTTPException(status_code=401, detail="Invalid authentication token")
    return {"user_id": "verified_user", "role": "analyst"}


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/v1/query", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    auth: dict = Depends(verify_token),
):
    """
    Primary RAG query endpoint.

    Flow:
    1. Guardrails: detect prompt injection, validate input
    2. Retrieve: semantic + keyword search with metadata filtering
    3. Rerank: cross-encoder reranking for relevance precision
    4. Generate: grounded answer with forced citations
    5. Log: async observability to avoid adding latency
    """
    start_time = asyncio.get_event_loop().time()
    request_id = str(uuid.uuid4())

    pipeline: RAGPipeline = app.state.pipeline
    guardrails: GuardrailsEngine = app.state.guardrails
    obs: ObservabilityManager = app.state.observability

    # ── Step 1: Guardrails ────────────────────────────────────────────────────
    guard_result = await guardrails.validate_input(
        query=request.query,
        role=auth["role"],
        domain=request.domain,
    )
    if not guard_result.is_safe:
        raise HTTPException(status_code=400, detail=f"Input rejected: {guard_result.reason}")

    # ── Step 2–4: RAG Pipeline ────────────────────────────────────────────────
    try:
        result = await pipeline.query(
            query=request.query,
            domain=request.domain,
            role=auth["role"],
            top_k=request.top_k,
            enable_reranking=request.enable_reranking,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    latency_ms = (asyncio.get_event_loop().time() - start_time) * 1000

    # ── Step 5: Async logging — does NOT block response ───────────────────────
    background_tasks.add_task(
        obs.log_query,
        request_id=request_id,
        query=request.query,
        domain=request.domain,
        latency_ms=latency_ms,
        retrieved_chunks=len(result.chunks),
        confidence=result.confidence,
    )

    return QueryResponse(
        request_id=request_id,
        answer=result.answer,
        citations=[
            CitedSource(
                document_id=c.document_id,
                title=c.title,
                chunk_id=c.chunk_id,
                relevance_score=c.relevance_score,
                excerpt=c.text[:300],
            )
            for c in result.chunks
        ],
        confidence=result.confidence,
        latency_ms=round(latency_ms, 2),
        domain=request.domain,
        model_used=result.model_used,
        retrieved_chunks=len(result.chunks),
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/v1/ingest")
async def ingest_document(
    request: IngestRequest,
    auth: dict = Depends(verify_token),
):
    """
    Document ingestion endpoint.
    Parses, chunks, embeds, and stores documents in the vector store.
    Only admins/engineers can ingest — enforced by RBAC.
    """
    if auth["role"] not in ["admin", "engineer"]:
        raise HTTPException(status_code=403, detail="Insufficient permissions to ingest documents")

    pipeline: RAGPipeline = app.state.pipeline
    result = await pipeline.ingest_document(
        url=request.document_url,
        doc_type=request.document_type,
        domain=request.domain,
        metadata=request.metadata,
    )
    return {"status": "ingested", "document_id": result.document_id, "chunks_created": result.chunks_created}


@app.get("/v1/health")
async def health_check():
    """Liveness probe for Kubernetes. Returns 200 if the service is ready."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/v1/metrics")
async def get_metrics(auth: dict = Depends(verify_token)):
    """Exposes RAG quality metrics for dashboards and alerting."""
    obs: ObservabilityManager = app.state.observability
    return await obs.get_metrics_summary()


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False, workers=4)
