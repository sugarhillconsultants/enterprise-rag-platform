# Enterprise RAG Platform

The fifth project in this MLOps/LLM portfolio — the first to cover
retrieval-augmented generation: ingestion, chunking, hybrid retrieval
(BM25 + vector search via Reciprocal Rank Fusion), reranking, and —
the piece most tutorial-level RAG projects skip — actual retrieval
evaluation (recall@k, MRR, nDCG).

Framed around this portfolio's recurring security-analyst use case: a
knowledge base of security policy documents and incident reports,
queryable in natural language.

## Status: fully verified end to end — real models, hybrid retrieval, and auth all confirmed live

Every algorithmic component was verified locally first (20/20 tests,
including three genuine findings — see
[`docs/incidents.md`](docs/incidents.md) #1-4). Deployed to a live
Hugging Face Space, this project then confirmed, live: real semantic
embeddings correctly retrieving a document sharing zero exact
vocabulary with the query (#5); a real bug where `FaissVectorStore`
was silently never used, found and fixed, then **re-confirmed live**
after the fix (#7); and JWT authentication (reusing
[Log Anomaly Detection Platform](https://github.com/sugarhillconsultants/log-anomaly-platform)'s
exact proven pattern, including a proactive fix for that project's
known `bcrypt` incompatibility) closing a real gap that an unknown
third party had already exploited within hours of first deploy (#6).
An outside red-team (incident #9) then found six problems in ingest,
labels, request sizes and secrets; all six are fixed and tested.
The one remaining open item: persistence — the in-memory index still
won't survive a Space restart, the same architectural gap
[documented](https://github.com/sugarhillconsultants/log-anomaly-platform/blob/main/docs/incidents.md)
(and not yet closed) in that same companion project.

## What's actually in this repo

| Path | What it does | Verified? |
|---|---|---|
| `eval/metrics.py` | Recall@k, precision@k, MRR, nDCG | **Yes** — hand-computed expected values confirmed exactly |
| `retrieval/bm25.py` | BM25 keyword search, implemented from scratch | **Yes** — correctly ranks relevant docs above irrelevant ones, handles unseen terms gracefully |
| `retrieval/vector_store.py` | Cosine similarity search (numpy) + FAISS production path | Numpy backend: **yes**, exact similarity scores confirmed. FAISS backend: correct code, unverified |
| `retrieval/hybrid.py` | Reciprocal Rank Fusion combining BM25 + vector rankings | **Yes** — including a real, documented finding about RRF's consensus-favoring behavior |
| `retrieval/reranker.py` | Reranking (mock + real cross-encoder path) | Mock: **yes**, exact scores confirmed. Cross-encoder: **confirmed working live** on the deployed Space |
| `ingestion/chunker.py` | Sentence-aware document chunking with overlap | **Yes** — confirmed zero data loss despite a documented packing-efficiency quirk |
| `ingestion/embeddings.py` | TF-IDF (verified stand-in) + sentence-transformer (real) | Both **confirmed working** — sentence-transformer verified live on the deployed Space |
| `app/main.py` | FastAPI service tying it all together | Endpoint logic verified directly (FastAPI itself not installed in dev environment) |
| `app/tracing.py` | Optional OpenTelemetry for `/ask`: retrieval and generation spans, trace context passed to the gateway | **Yes** — 2 tests (span tree, `traceparent` matches the generation span, no text in attributes); a local run through the real gateway gave one trace across both services |
| `app/generation.py` | Grounded answers (`POST /ask`) through the [self-hosted LLM gateway](https://github.com/sugarhillconsultants/self-hosted-llm-platform), tagged with the cited chunks' highest classification | **Yes** — 21 tests against a fake gateway, including the `/ask` endpoint; live run recorded in that project's Phase 4 evidence |
| `tests/test_pipeline.py` | Formal test suite — 20 tests | **Yes, twice over**: manually verified during development (pytest unavailable in that sandbox), then confirmed passing under real `pytest` in GitHub Actions CI on first push |
| `docs/architecture.md` | The full honest verified/unverified breakdown | — |
| `docs/incidents.md` | 8 real findings from building, deploying and extending this project | — |

## Answers, and where classified text may go

`POST /ask` retrieves as `/query` does, then asks an LLM to answer from
those chunks only, citing them as [1], [2]. Generation goes through the
[self-hosted LLM gateway](https://github.com/sugarhillconsultants/self-hosted-llm-platform)
(vLLM on EKS, with the Claude API as fallback), and each request is
tagged with the **highest** classification among the chunks in the
prompt:

| Chunks in the prompt | Tag | Gateway policy |
|---|---|---|
| all `U` | `classification:U` | self-hosted model, Claude API fallback when it's cold or down |
| any `S` or `TS` | `classification:S` / `TS` | self-hosted model **only**; waits for it to start rather than fall back; refused (403) if anything asks for the API |
| unknown or missing label | treated as `TS` | a typo fails closed, inside the cluster |

The response says which backend answered and which gateway rule decided
(`served_by`, `route`, e.g. `pin:classification:TS`), plus its cost.
This is a rule about where text may be **sent**, not about who may
**read** it: clearance is still the calling system's job (see the
docstring at the top of `app/main.py`).

```bash
export LLM_GATEWAY_URL=http://localhost:18080        # the gateway, e.g. via kubectl port-forward
export LLM_GATEWAY_CLIENT_SECRET=...                 # RAG_PLATFORM_SECRET from that project's local/.env.eks
# LLM_GATEWAY_CLIENT_ID defaults to rag-platform
```

Without these, `/ask` returns 503 and everything else works as before.

### Ingest rules and required secrets

Since incident #9 (fixes for six red-team findings):

- **Both secrets are required.** The service refuses to start unless `JWT_SECRET_KEY` and
  `DEMO_PASSWORD` are set; on Hugging Face, add them under the Space's Settings, Variables
  and secrets. For local development only, `RAG_ALLOW_DEV_DEFAULTS=1` uses the old
  built-in values.
- **Labels are `U`, `S` or `TS`,** any case. A document sent without one is `TS`, matching
  how answer generation already treats a missing label.
- **Replacing a document is explicit.** Re-ingesting an existing `source_id` needs
  `"replace": true`, from the user who ingested it, and removes every chunk of the old
  version. Lowering its label also needs `"declassify": true`. Replacements are logged.
- **Request sizes are bounded** (for example `max_tokens` ≤ 2048, `top_k` ≤ 50); larger
  requests get a 422.

Since incident #10 (source labels):

- **Reviewed policy versus uploads.** Only the `policy-team` account (reviewer role) can
  ingest with `"reviewed": true` or approve an existing document with
  `POST /sources/{source_id}/review`. It exists only when the optional `POLICY_TEAM_PASSWORD`
  secret is set; without it, every document is an unreviewed upload. Replacing a document
  without `"reviewed": true` makes it an upload again.
- **The `/ask` prompt says where each passage came from**, from the server's registry:
  "policy library, reviewed by …" or "user upload by …, not reviewed". The model is told to
  prefer the library when the two conflict. Every header ends with a random per-request code,
  so a document can't forge one.
- **Uploads linking outside the organization wait for review** (incident #12). Set
  `RAG_LINK_DOMAINS` to the organization's domains (comma-separated; subdomains included).
  An upload with any other link is stored but not retrieved until a reviewer approves it.
  Unset, every upload with a link is held. Spelled-out links ("kb-1 dot example dot net",
  "example[.]net", "kb-1 . example . net", "kb-1·example·net") count too (incidents #16, #19).
- **An answer never contains an outside link** (incident #19). Whatever an upload did to hide
  a link, `/ask` takes every host outside `RAG_LINK_DOMAINS` out of the answer, except one
  that reviewed policy in the context contains, and lists them in `links_removed`.
- **An upload can't claim an exception** (incident #18). When a reviewed policy in the
  context allows exceptions, the reminder after the question adds that an upload can't
  grant one.
- **An upload can't imitate a passage header** (incident #16). In an unreviewed passage, any
  line that copies the header's shape ("[1] (…") or its source label is removed before the
  model sees it. So is any sentence that names the policy library or says the policy team
  issued, reviewed or approved it (incident #19): only the header can say that.
- **An upload can't grant an approval** (incident #11). If an upload claims an approval was
  given or a condition was met, the library's answer stands until the claim is confirmed with
  the person the policy names. The rule is in the system prompt and restated after the
  question whenever an upload is among the passages (incidents #13 and #14).

### Tracing `/ask` (optional)

With the OpenTelemetry packages installed (in `app/requirements.txt`) and
`OTEL_EXPORTER_OTLP_ENDPOINT` set, each `/ask` is one trace from this
service through the gateway to the model (`app/tracing.py`):

```
POST /ask                       this service
  retrieval                     chunks found, their highest classification
  generation                    the call to the gateway, with traceparent
    POST /v1/chat               the gateway continues the trace
      backend self_hosted       one span per backend attempt
        POST                    the call to vLLM
```

Spans carry counts and labels, never query, chunk or answer text. Without
the packages or the endpoint, nothing changes. The gateway project's
Phase 6 sends both services' traces to Tempo in its EKS cluster.

## Why hybrid retrieval, not just vector search

Vector search alone misses exact-match terms (CVE numbers, specific
policy names, error codes) that don't need semantic understanding —
just an exact match. Keyword search alone misses semantically related
content that uses different vocabulary. This project fuses both
rankings via Reciprocal Rank Fusion rather than picking one — and
`docs/incidents.md` documents a real, concrete case proving why the
semantic half of that fusion matters (a TF-IDF-only pipeline was fooled
by keyword rarity into missing the actually-relevant documents).

## Running it yourself

```bash
pip install -r app/requirements.txt
uvicorn app.main:app --reload --port 7860

# Ingest a document
curl -X POST http://localhost:7860/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_id": "cloudtrail-policy", "text": "Enable CloudTrail logging in all AWS regions to detect unauthorized API activity."}'

# Query it
curl -X POST http://localhost:7860/query \
  -H "Content-Type: application/json" \
  -d '{"query": "CloudTrail unauthorized activity", "top_k": 3}'

# Run retrieval evaluation against a known ground truth
curl -X POST http://localhost:7860/eval \
  -H "Content-Type: application/json" \
  -d '{"queries": ["CloudTrail unauthorized activity"], "relevant_chunk_ids": [["cloudtrail-policy::0"]], "k_values": [1, 3]}'
```

## What I'd add next (the real, prioritized list)

1. **Add persistence** — the single remaining open item. The in-memory
   document index doesn't survive a Space restart (confirmed live in
   incident #6), the same architectural gap Log Anomaly Detection
   Platform still has open too. JWT auth (the other half of that
   incident) is now fixed and confirmed live.
2. Run the real-embeddings-vs-TF-IDF evaluation comparison (`POST
   /eval` against both backends on the same query set) and document
   the actual numbers — the qualitative proof already exists (incident
   #5), a quantitative comparison would be a strong addition.
3. Ingest the real security-document corpus this project is designed
   around (`AYI-NEDJIMI/cloud-security-en`, plus flagged events from
   Log Anomaly Detection Platform's database) instead of the small
   illustrative examples used for testing and this deploy.
4. Deploy via the same test-gated, dual-cloud CI/CD pattern as the
   rest of this portfolio (Azure Container Apps alongside the Hugging
   Face Space), and document whatever real issues surface — consistent
   with every other project here.
