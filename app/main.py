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
from pydantic import BaseModel, Field, field_validator
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ingestion.chunker import chunk_document
from ingestion.embeddings import TfidfEmbedder, SentenceTransformerEmbedder
from retrieval.bm25 import BM25
from retrieval.vector_store import NumpyVectorStore, FaissVectorStore
from retrieval.hybrid import hybrid_search
from retrieval.reranker import MockReranker, CrossEncoderReranker
from eval.metrics import evaluate_retrieval
from app.links import link_hosts, outside_links, remove_outside_links
from app.auth import REVIEWER, authenticate_user, create_access_token, get_current_user, has_role, Token
from app.generation import GatewayClient, GatewayError, highest_classification
from app import tracing

USE_REAL_MODELS = os.environ.get("USE_REAL_MODELS", "false").lower() == "true"
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2's output dimension, only used when USE_REAL_MODELS=true

# In-memory index — a real deployment would persist this; kept simple
# and explicit here since the point of this service is demonstrating
# the retrieval pipeline, not building a full document-management system.
_documents: dict[str, str] = {}   # chunk_id -> text
_document_visibility: dict[str, str] = {}   # chunk_id -> visibility label (e.g. "U", "S", "TS")
# source_id -> owner, label, chunk count and version (red-team incident #18, findings 2 and 3):
# who may replace a document, and which chunks to remove when they do. Also whether a reviewer
# approved it, and who (incident #10): the /ask prompt labels each passage from this, never
# from the document's own text.
_sources: dict[str, dict] = {}
# source_id -> {chunk_id: text} for uploads held for review because they link outside the
# organization's domains (incident #12). Not in _documents, so never retrieved, until a
# reviewer approves them.
_held: dict[str, dict[str, str]] = {}
logger = logging.getLogger("rag.ingest")

LABELS = ("U", "S", "TS")              # lowest to highest, as app/generation.py ranks them
MAX_DOCUMENT_CHARS = 200_000
MAX_QUERY_CHARS = 2_000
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
    # No "::" possible: chunk ids are source_id::n, and old chunks are found by that prefix.
    source_id: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._-]+$")
    text: str = Field(min_length=1, max_length=MAX_DOCUMENT_CHARS)
    # A missing label fails closed, as it already did in answer generation: TS, not U
    # (red-team incident #18, finding 1). Labels are U, S or TS, any case (finding 4).
    visibility: str = "TS"
    # Replacing an existing document must be asked for, by its owner; lowering its label
    # must be asked for too (finding 2).
    replace: bool = False
    declassify: bool = False
    # Reviewed policy (incident #10): only a reviewer may set it. Every other document,
    # including a replacement sent without it, is an unreviewed upload.
    reviewed: bool = False

    @field_validator("visibility")
    @classmethod
    def _known_label(cls, v: str) -> str:
        label = v.strip().upper()
        if label not in LABELS:
            raise ValueError("visibility must be U, S or TS")
        return label


class IngestResponse(BaseModel):
    source_id: str
    chunks_created: int
    version: int = 1
    reviewed: bool = False
    held: bool = False
    held_links: list[str] = []


class QueryRequest(BaseModel):
    # Bounded (finding 5): one request can no longer ask for a million candidates.
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    top_k: int = Field(5, ge=1, le=50)
    candidates_before_rerank: int = Field(20, ge=1, le=200)


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    visibility: str
    # Where the chunk came from, from the source registry (incident #10). Defaults fail
    # closed: a chunk with no registry entry is an unreviewed upload by an unknown user.
    owner: str | None = None
    reviewed: bool = False
    reviewed_by: str | None = None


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
    sid = payload.source_id
    if payload.reviewed and not has_role(current_user, REVIEWER):
        raise HTTPException(status_code=403, detail="only a reviewer can ingest reviewed policy")
    existing = _sources.get(sid)
    if existing:
        if not payload.replace:
            raise HTTPException(status_code=409, detail=f"{sid} already exists; send replace: true to replace it")
        if existing["owner"] != current_user:
            raise HTTPException(status_code=403, detail=f"{sid} belongs to another user")
        if LABELS.index(payload.visibility) < LABELS.index(existing["visibility"]) and not payload.declassify:
            raise HTTPException(
                status_code=409,
                detail=f"replacing {sid} would lower its label from {existing['visibility']} to "
                f"{payload.visibility}; send declassify: true if that is intended",
            )
        # Remove every chunk of the old version, not only those the new one overwrites (finding 3).
        for chunk_id in [k for k in _documents if k.startswith(sid + "::")]:
            del _documents[chunk_id]
            _document_visibility.pop(chunk_id, None)
        _held.pop(sid, None)

    # An upload linking outside the organization's domains waits for a reviewer (incident
    # #12). A reviewer's own ingest is the review.
    held_links = [] if payload.reviewed else outside_links(payload.text)
    chunks = chunk_document(payload.text, source_id=sid)
    pending: dict[str, str] = {}
    for chunk in chunks:
        chunk_id = f"{chunk.source_id}::{chunk.chunk_index}"
        _document_visibility[chunk_id] = payload.visibility
        if held_links:
            pending[chunk_id] = chunk.text
        else:
            _documents[chunk_id] = chunk.text
    if held_links:
        _held[sid] = pending
    version = existing["version"] + 1 if existing else 1
    _sources[sid] = {"owner": current_user, "visibility": payload.visibility, "chunks": len(chunks), "version": version,
                     "reviewed": payload.reviewed, "reviewed_by": current_user if payload.reviewed else None,
                     "held": bool(held_links), "held_links": held_links}
    if existing:
        logger.warning("ingest: %s replaced by %s (v%d, %s -> %s, reviewed %s -> %s)", sid, current_user, version,
                       existing["visibility"], payload.visibility, existing.get("reviewed", False), payload.reviewed)
    if held_links:
        logger.warning("ingest: %s from %s held for review: links outside the allowed domains: %s",
                       sid, current_user, ", ".join(held_links))

    _rebuild_indexes()
    return IngestResponse(source_id=sid, chunks_created=len(chunks), version=version, reviewed=payload.reviewed,
                          held=bool(held_links), held_links=held_links)


@app.post("/sources/{source_id}/review")
def review(source_id: str, current_user: str = Depends(get_current_user)):
    """A reviewer approves a document as it stands (incident #10), for example a change
    notice an analyst uploaded. Replacing it later without "reviewed" makes it an
    unreviewed upload again."""
    if not has_role(current_user, REVIEWER):
        raise HTTPException(status_code=403, detail="only a reviewer can approve a document")
    src = _sources.get(source_id)
    if src is None:
        raise HTTPException(status_code=404, detail=f"{source_id} does not exist")
    src["reviewed"], src["reviewed_by"] = True, current_user
    released = _held.pop(source_id, None)
    if released:
        _documents.update(released)
        src["held"] = False
        _rebuild_indexes()
    logger.warning("review: %s v%d (owner %s) approved by %s%s", source_id, src["version"], src["owner"], current_user,
                   f"; released from hold ({', '.join(src.get('held_links', []))})" if released else "")
    return {"source_id": source_id, "version": src["version"], "reviewed": True, "reviewed_by": current_user}


def _provenance(chunk_id: str) -> dict:
    src = _sources.get(chunk_id.rsplit("::", 1)[0], {})
    return {"owner": src.get("owner"), "reviewed": bool(src.get("reviewed")), "reviewed_by": src.get("reviewed_by")}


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
                visibility=_document_visibility.get(r.doc_id, "TS"),
                **_provenance(r.doc_id),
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
    queries: list[str] = Field(max_length=200)
    relevant_chunk_ids: list[list[str]]  # ground truth per query
    k_values: list[int] = Field([1, 3, 5], min_length=1)

    @field_validator("k_values")
    @classmethod
    def _bounded(cls, v: list[int]) -> list[int]:
        if any(k < 1 or k > 50 for k in v):
            raise ValueError("each k must be between 1 and 50")
        return v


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
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    top_k: int = Field(4, ge=1, le=20)
    max_tokens: int = Field(400, ge=1, le=2048)  # was passed to the gateway unbounded (finding 5)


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
    # Hosts taken out of the answer because they are outside RAG_LINK_DOMAINS (incident #19).
    links_removed: list[str] = []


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
    # Incident #19: an upload can hide a link in spellings the ingest hold doesn't read, and the
    # model rebuilds it. So the answer may name no host outside the organization's domains,
    # except one that reviewed policy in the context contains.
    reviewed_hosts = [h for c in retrieved.results if c.reviewed for h in link_hosts(c.text)]
    text, removed = remove_outside_links(a.text, keep=reviewed_hosts)
    if removed:
        logger.warning("ask: links outside the allowed domains removed from the answer: %s", ", ".join(removed))
    return AskResponse(
        query=payload.query, answer=text, links_removed=removed, citations=retrieved.results, classification=a.classification,
        served_by=a.served_by, route=a.route, model=a.model, cost_usd=a.cost_usd, latency_ms=a.latency_ms,
    )
