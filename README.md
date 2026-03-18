# Enterprise RAG System
### Production-Grade Retrieval Augmented Generation for Regulated Industries

Designed for **telecom (AT&T-style)** and **financial services (AMEX-style)** environments.
Prioritises correctness, auditability, and security over raw speed.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENT LAYER                            │
│            Engineers · NOC Analysts · Support Teams             │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTPS + JWT Auth
┌────────────────────────────▼────────────────────────────────────┐
│                      FastAPI REST API                           │
│         /v1/query  ·  /v1/ingest  ·  /v1/health                │
└──────┬──────────┬─────────────────────────────────┬────────────┘
       │          │                                 │
┌──────▼───┐ ┌────▼──────┐                  ┌──────▼──────┐
│Guardrails│ │Observability│                 │  Evaluator  │
│  Engine  │ │  Manager   │                  │  (RAGAS)    │
└──────┬───┘ └────────────┘                  └─────────────┘
       │
┌──────▼────────────────────────────────────────────────────────┐
│                     RAG PIPELINE                               │
│                                                                │
│  INGESTION PATH                   QUERY PATH                   │
│  ──────────────                   ────────────                 │
│  Document Parser                  Query Embedding              │
│       ↓                                ↓                       │
│  Text Cleaner + PII Masker       Stage 1: Semantic Search      │
│       ↓                          Stage 1: Keyword Search (BM25)│
│  Chunking Engine                       ↓                       │
│  ├── Fixed Token                  RRF Merge & Deduplicate      │
│  ├── Semantic                          ↓                       │
│  ├── Section-Based               Stage 2: Cross-Encoder Rerank │
│  └── Hierarchical (default)            ↓                       │
│       ↓                          Grounded Answer Generation    │
│  Embedding Service                     ↓                       │
│  (OpenAI / BGE)               Cited Answer + Sources          │
│       ↓                                                        │
│  Vector Store                                                  │
│  (Pinecone/pgvector)                                           │
└────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites
- Python 3.11.9
- Windows PowerShell (your environment) or bash
- OpenAI API key (minimum requirement)

### 1. Clone and Set Up

```powershell
cd C:\Users\srikr\Documents\github
# (Already extracted enterprise-rag-system here)
cd enterprise-rag-system

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
```

### 2. Configure Environment

```powershell
Copy-Item .env.example .env
# Edit .env and add your OPENAI_API_KEY
notepad .env
```

### 3. Run Tests (No API Keys Required)

```powershell
pytest tests/ -v --tb=short
```

Tests use the in-memory vector store — no external services needed.

### 4. Start the API Server

```powershell
python app.py
```

API available at: http://localhost:8000
Docs available at: http://localhost:8000/docs

### 5. Example Queries

**Telecom query:**
```powershell
curl -X POST http://localhost:8000/v1/query `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer your-jwt-token" `
  -d '{
    "query": "Why did a Databricks ETL pipeline fail during a telecom billing batch job?",
    "domain": "telecom",
    "role": "analyst",
    "top_k": 5
  }'
```

**Finance query:**
```powershell
curl -X POST http://localhost:8000/v1/query `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer your-jwt-token" `
  -d '{
    "query": "What happens if a customer misses a credit card payment?",
    "domain": "finance",
    "role": "analyst",
    "top_k": 5
  }'
```

---

## Project Structure

```
enterprise-rag-system/
├── app.py                  # FastAPI entry point, lifespan, endpoints
├── retrieval_pipeline.py   # Core RAG orchestration (ingest + query)
├── chunking.py             # 4 chunking strategies (hierarchical recommended)
├── embedding_service.py    # OpenAI + local BGE embeddings, batching
├── vector_store.py         # Vector DB abstraction (Pinecone/pgvector/in-memory)
├── reranker.py             # Cross-encoder + Cohere + LLM reranking
├── prompt_templates.py     # Grounded prompts with citation forcing
├── guardrails.py           # Security: injection detection, PII, RBAC
├── observability.py        # Query logging, metrics, LangSmith tracing
├── evaluation.py           # RAGAS evaluation framework
├── tests/
│   ├── conftest.py         # Shared fixtures (sample docs)
│   ├── test_chunking.py    # Chunking strategy tests
│   ├── test_guardrails.py  # Security guardrails tests
│   └── test_vector_store.py # Vector store tests
├── scripts/
│   └── init_pgvector.sql   # PostgreSQL schema with vector extension
├── requirements.txt         # Production dependencies
├── requirements-dev.txt     # Dev + test dependencies
├── Dockerfile               # Multi-stage production Docker image
├── docker-compose.yml       # Local dev stack (API + Postgres + Redis)
└── .env.example             # Environment variable template
```

---

## Configuration Guide

### Vector Store Selection

| Backend   | Best For                        | Setup                          |
|-----------|---------------------------------|--------------------------------|
| Pinecone  | Cloud-native, 1B+ vectors       | Set `VECTOR_STORE_BACKEND=pinecone` |
| Weaviate  | Hybrid search, open-source      | Set `VECTOR_STORE_BACKEND=weaviate` |
| pgvector  | Existing Postgres, <10M vectors | Set `VECTOR_STORE_BACKEND=pgvector` |
| In-memory | Development, testing            | Default (no config needed)     |

### Chunking Strategy Selection

| Document Type              | Recommended Strategy | Chunk Size |
|----------------------------|---------------------|------------|
| Runbooks, step-by-step     | `section_based`     | 512 tokens |
| Compliance documents       | `hierarchical`      | 512 parent, 128 child |
| Mixed-topic knowledge base | `semantic`          | 400 tokens |
| Short FAQs                 | `fixed_token`       | 256 tokens |

### Reranker Selection

| Backend  | Latency  | Quality  | Data Privacy        |
|----------|----------|----------|---------------------|
| `local`  | ~100ms   | Good     | ✅ On-prem, no egress |
| `cohere` | ~200ms   | Excellent | ⚠️ Data sent to Cohere |
| `llm`    | ~500ms   | Best     | ⚠️ Data sent to OpenAI |

---

## Security Architecture

### Defence-in-Depth Layers

```
Layer 1: Input Validation (guardrails.py)
  ├── Prompt injection pattern detection (30+ patterns)
  ├── Malicious content filtering (XSS, SQLi, path traversal)
  ├── PII detection before logging
  └── Rate limiting (identical query detection)

Layer 2: Vector DB Filtering (vector_store.py)
  ├── Namespace isolation (telecom ≠ finance)
  └── RBAC metadata filters (access_level per role)

Layer 3: Prompt Hardening (prompt_templates.py)
  ├── Hard constraint: "answer ONLY from provided context"
  ├── Forced citation requirement
  └── Explicit uncertainty instruction

Layer 4: Output Validation (guardrails.py)
  ├── PII detection in generated answers
  └── Role-gated output (admin sees more than analyst)

Layer 5: Audit Logging (observability.py)
  ├── Every query logged with full provenance
  └── Append-only audit trail for compliance
```

### RBAC Roles

| Role      | Access Level           | Can Ingest? |
|-----------|------------------------|-------------|
| `support` | General docs only      | No          |
| `analyst` | General + Analyst docs | No          |
| `engineer`| All except Executive   | Yes         |
| `admin`   | All documents          | Yes         |

---

## RAG Pipeline Deep Dive

### Stage 1: Candidate Retrieval

```
Query → Embed Query → Semantic ANN Search  ┐
                   → BM25 Keyword Search    ├→ RRF Merge → Candidates
```

**Reciprocal Rank Fusion (RRF)** combines vector and keyword results:
```
RRF_score(doc) = Σ 1 / (k + rank_i(doc))   where k=60
```

### Stage 2: Cross-Encoder Reranking

Reranker takes (query, document) pairs and scores joint relevance.
Improves NDCG@5 by ~15-25% over vector search alone.

### Stage 3: Grounded Generation

The system prompt enforces:
- "Answer ONLY from the provided context documents"
- "Every claim MUST be followed by a citation [Source N]"
- "If the context is insufficient, say so explicitly"
- `temperature=0.0` for maximum consistency

---

## Evaluation Framework (RAGAS)

Run a full evaluation:
```python
from evaluation import RAGEvaluator, EvaluationSample

evaluator = RAGEvaluator()
dataset = [
    EvaluationSample(
        question="Why did the billing ETL job fail?",
        ground_truth_answer="The job timed out after 4 hours due to increased data volume.",
        domain="telecom",
    ),
]
report = await evaluator.run_ragas_evaluation(dataset, pipeline, domain="telecom")
print(f"Faithfulness: {report.avg_faithfulness:.2f}")
print(f"Overall Score: {report.avg_overall_score:.2f}")
```

**Metric thresholds for production alerts:**
- Faithfulness < 0.7 → Hallucination risk — review prompt
- Context Precision < 0.6 → Retrieval noise — review chunking
- Zero-result rate > 10% → Index coverage gap — review ingestion

---

## Scalability Architecture

### Kubernetes Deployment (Production)

```yaml
# Scale stateless API pods horizontally
kubectl scale deployment rag-api --replicas=10

# Vector DB: use managed services (Pinecone, Weaviate Cloud)
# No stateful vector DB in Kubernetes = simpler ops
```

### Performance Characteristics

| Component      | Latency (p95) | Bottleneck         |
|----------------|---------------|--------------------|
| Embedding      | ~100ms        | OpenAI API latency |
| Vector Search  | ~15ms         | Index size + ANN   |
| Reranking      | ~100ms        | Cross-encoder CPU  |
| Generation     | ~1500ms       | GPT-4o latency     |
| **Total**      | **~1800ms**   |                    |

**Optimisations for sub-1s latency:**
- Cache embeddings for frequent queries (Redis TTL: 1 hour)
- Use `text-embedding-3-small` + local BGE reranker
- Pre-warm embedding model in a dedicated service

---

## Observability

Access metrics: `GET /v1/metrics` (requires auth)

Key metrics monitored:
- `avg_confidence`: Track retrieval quality trends
- `zero_result_rate`: Detect index coverage gaps
- `p95_latency_ms`: SLA monitoring
- `total_tokens_used`: Cost tracking

LangSmith tracing: Set `LANGSMITH_API_KEY` to enable end-to-end chain traces.

---

## Risks and Limitations

| Risk                         | Mitigation                                              |
|------------------------------|---------------------------------------------------------|
| Hallucination                | Forced citations + faithfulness evaluation              |
| Prompt injection via docs    | Chunk sanitisation + pattern detection                  |
| Index staleness              | Versioned upserts + document hash deduplication         |
| Chunking boundary artifacts  | Hierarchical chunking + overlap                         |
| Embedding model drift        | Pin model version; re-embed on model upgrade            |
| OpenAI rate limits           | Exponential backoff + concurrency semaphores            |
| PII leakage                  | Pre-ingestion masking + output scanning                 |
| Access control bypass        | Defence-in-depth: app RBAC + vector DB metadata filters |

---

## Development

```powershell
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html

# Lint
ruff check .
black --check .
```

---

## License

Internal use only — not for external distribution.
