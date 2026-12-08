"""
app/main.py

FastAPI service exposing the RAG pipeline: ingest documents, query with
hybrid retrieval + reranking, and an eval endpoint reporting retrieval
metrics against a stored ground-truth set. Set USE_REAL_MODELS=true to
use genuine semantic embeddings (sentence-transformers) and a real
cross-encoder reranker; defaults to the verified TF-IDF/mock stand-ins
otherwise. See docs/architecture.md for the full honest breakdown of
what's verified locally versus what needs network access to confirm.

Per-document visibility classification (U/S/TS) added to support real
integration with the Multi-Agent Security Operations Platform's Threat
Intel Agent — see that project's docs/incidents.md for the full
reasoning. Deliberately scoped: this service LABELS each ingested
document and returns that label on every retrieved chunk, but does NOT
itself enforce clearance-based filtering — this service has no
per-user authorization concept at all (a single hardcoded demo user),
and building one would be a substantial, separate feature addition.
Enforcement is the calling system's responsibility, exactly mirroring
how Project 6 (Secure Data Fusion Platform)'s Fusion Agent integration
already works: the source system returns labeled data, and the
Multi-Agent Security Platform's own authorization layer
(agents/authorization.py there) decides what a given session is
actually cleared to use.
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ingestion.chunker import chunk_document
from ingestion.embeddings import TfidfEmbedder, SentenceTransformerEmbedder
from retrieval.bm25 import BM25
from retrieval.vector_store import NumpyVectorStore, FaissVectorStore
from retrieval.hybrid import hybrid_search
from retrieval.reranker import MockReranker, CrossEncoderReranker
from eval.metrics import evaluate_retrieval
from app.auth import authenticate_user, create_access_token, get_current_user, Token
from app.generation import GatewayClient, GatewayError, highest_classification
from app import tracing

USE_REAL_MODELS = os.environ.get("USE_REAL_MODELS", "false").lower() == "true"
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2's output dimension, only used when USE_REAL_MODELS=true

# In-memory index — a real deployment would persist this; kept simple
# and explicit here since the point of this service is demonstrating
# the retrieval pipeline, not building a full document-management system.
_documents: dict[str, str] = {}   # chunk_id -> text
_document_visibility: dict[str, str] = {}   # chunk_id -> visibility label (e.g. "U", "S", "TS")
_embedder = None
_vector_store = None
_bm25: BM25 | None = None

# Reranker is stateless (no corpus-specific fitting needed), so it can
# be constructed once at import time rather than rebuilt per-ingest.
_reranker = CrossEncoderReranker() if USE_REAL_MODELS else MockReranker()


def _rebuild_indexes():
    global _embedder, _vector_store, _bm25
    if not _documents:
        _embedder, _vector_store, _bm25 = None, None, None
        return

    chunk_ids = list(_documents.keys())
    texts = list(_documents.values())

    if USE_REAL_MODELS:
        _embedder = SentenceTransformerEmbedder()
        vectors = _embedder.embed(texts)
        _vector_store = FaissVectorStore(dim=EMBEDDING_DIM)
    else:
        _embedder = TfidfEmbedder().fit(texts)
        vectors = _embedder.embed(texts)
        _vector_store = NumpyVectorStore()

    _vector_store.add(vectors, ids=chunk_ids)
    _bm25 = BM25().fit(texts)


# Grounded answers through the self-hosted LLM gateway (app/generation.py).
# None when LLM_GATEWAY_URL / LLM_GATEWAY_CLIENT_SECRET are unset: /ask then
# returns 503 and everything else works as before.
_gateway: GatewayClient | None = GatewayClient.from_env()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="Enterprise RAG Platform — Security Knowledge Base", lifespan=lifespan)
# Traces for /ask when OTEL_EXPORTER_OTLP_ENDPOINT is set (app/tracing.py).
tracing.setup(app)


class IngestRequest(BaseModel):
    source_id: str
    text: str
    visibility: str = "U"


class IngestResponse(BaseModel):
    source_id: str
    chunks_created: int


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    candidates_before_rerank: int = 20


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    visibility: str


class QueryResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    backend: str


@app.get("/")
def read_root():
    return {
        "message": "Enterprise RAG Platform is running",
        "backend": "real (sentence-transformers + cross-encoder)" if USE_REAL_MODELS else "verified local stand-in (TF-IDF + mock reranker)",
        "documents_indexed": len(_documents),
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/token", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/ingest", response_model=IngestResponse, status_code=201)
def ingest(payload: IngestRequest, current_user: str = Depends(get_current_user)):
    chunks = chunk_document(payload.text, source_id=payload.source_id)
    for chunk in chunks:
        chunk_id = f"{chunk.source_id}::{chunk.chunk_index}"
        _documents[chunk_id] = chunk.text
        _document_visibility[chunk_id] = payload.visibility

    _rebuild_indexes()
    return IngestResponse(source_id=payload.source_id, chunks_created=len(chunks))


def _do_query(payload: QueryRequest) -> QueryResponse:
    """The actual retrieval logic, extracted from the /query endpoint
    so /eval can call it directly as a plain function without going
    through FastAPI's dependency injection (which only resolves
    Depends() for real HTTP requests, not direct Python calls)."""
    if not _documents or _vector_store is None or _bm25 is None:
        raise HTTPException(status_code=400, detail="No documents ingested yet — call /ingest first")

    chunk_ids = list(_documents.keys())

    query_vec = _embedder.embed_one(payload.query)
    vector_results = _vector_store.search(query_vec, top_k=payload.candidates_before_rerank)
    vector_ranking = [chunk_ids.index(cid) for cid, score in vector_results]

    bm25_results = _bm25.search(payload.query, top_k=payload.candidates_before_rerank)
    bm25_ranking = [idx for idx, score in bm25_results]

    fused_indices = hybrid_search(bm25_ranking, vector_ranking, top_k=payload.candidates_before_rerank)
    candidates = [(chunk_ids[i], _documents[chunk_ids[i]]) for i in fused_indices]

    reranked = _reranker.rerank(payload.query, candidates, top_k=payload.top_k)

    return QueryResponse(
        query=payload.query,
        results=[
            RetrievedChunk(
                chunk_id=r.doc_id,
                text=r.text,
                score=r.score,
                visibility=_document_visibility.get(r.doc_id, "U"),
            )
            for r in reranked
        ],
        backend=_backend_name(),
    )


def _backend_name() -> str:
    return "tfidf+mock" if not USE_REAL_MODELS else "sentence-transformers+cross-encoder"


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest, current_user: str = Depends(get_current_user)):
    return _do_query(payload)


class EvalRequest(BaseModel):
    queries: list[str]
    relevant_chunk_ids: list[list[str]]  # ground truth per query
    k_values: list[int] = [1, 3, 5]


@app.post("/eval")
def run_eval(payload: EvalRequest, current_user: str = Depends(get_current_user)):
    if len(payload.queries) != len(payload.relevant_chunk_ids):
        raise HTTPException(status_code=400, detail="queries and relevant_chunk_ids must be the same length")

    all_retrieved = []
    for q in payload.queries:
        result = _do_query(QueryRequest(query=q, top_k=max(payload.k_values)))
        all_retrieved.append([r.chunk_id for r in result.results])

    all_relevant = [set(ids) for ids in payload.relevant_chunk_ids]
    report = evaluate_retrieval(all_retrieved, all_relevant, k_values=payload.k_values)
    return report


class AskRequest(BaseModel):
    query: str
    top_k: int = 4
    max_tokens: int = 400


class AskResponse(BaseModel):
    query: str
    answer: str
    citations: list[RetrievedChunk]
    classification: str   # highest label among the cited chunks; decides where the prompt may go
    served_by: str        # "self_hosted" or "anthropic", as reported by the gateway
    route: str | None     # which gateway policy rule decided, e.g. "pin:classification:TS"
    model: str
    cost_usd: float | None
    latency_ms: int | None


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, current_user: str = Depends(get_current_user)):
    """Retrieve, then answer from the retrieved chunks only, via the LLM gateway.

    The prompt is tagged with the chunks' highest classification, so S/TS
    context is answered by the self-hosted model only (app/generation.py)."""
    if _gateway is None:
        raise HTTPException(status_code=503, detail="Answer generation is not configured: set LLM_GATEWAY_URL and LLM_GATEWAY_CLIENT_SECRET")
    with tracing.span("retrieval", **{"rag.top_k": payload.top_k, "rag.backend": _backend_name()}) as s:
        retrieved = _do_query(QueryRequest(query=payload.query, top_k=payload.top_k))
        if s is not None:
            s.set_attribute("rag.chunks", len(retrieved.results))
            s.set_attribute("rag.classification", highest_classification(c.visibility for c in retrieved.results))
    try:
        a = _gateway.answer(payload.query, retrieved.results, max_tokens=payload.max_tokens)
    except GatewayError as exc:
        headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
        return JSONResponse(status_code=exc.status, content={"detail": exc.detail}, headers=headers)
    return AskResponse(
        query=payload.query, answer=a.text, citations=retrieved.results, classification=a.classification,
        served_by=a.served_by, route=a.route, model=a.model, cost_usd=a.cost_usd, latency_ms=a.latency_ms,
    )
