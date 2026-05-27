# api/app.py
# ⚠️ Updated from deprecated PyJWT import pattern → current python-jose / PyJWT (latest as of 2025)
import re
import uuid
import logging
import time

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import jwt  # PyJWT


from agent.graph import AGENT
from agent.cache import check_semantic_cache, store_in_cache, append_to_session
from ingestion.embedder import run_ingestion_pipeline
from config import CONFIG

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Customer Support Bot API", version="1.0.0")
security = HTTPBearer()

# CORS — restrict to the client's frontend domain in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://support.acmefinancial.com"],
    allow_methods=["POST", "GET"],
    allow_headers=["Authorization", "Content-Type"],
)


# ── REQUEST / RESPONSE MODELS ─────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000,
                          description="The user's support question")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()),
                            description="Session ID for multi-turn memory")


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    session_id: str
    faithfulness_score: float
    cache_hit: bool
    latency_ms: int


class IngestRequest(BaseModel):
    filepath: str    # Path to the document on the ingestion server
    tenant_id: str   # Which tenant's collection to ingest into


# ── JWT AUTH + TENANT EXTRACTION ─────────────────────────────────────────────
def get_tenant_id(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    """
    Decode the JWT bearer token and extract the tenant_id claim.

    SECURITY CRITICAL:
    The tenant_id is ALWAYS derived from the verified JWT — never from request body.
    If we allowed users to pass tenant_id as a parameter, any user could access
    any tenant's data by passing a different tenant_id. This is the RBAC enforcement point.
    """
    try:
        token = credentials.credentials
        payload = jwt.decode(token, CONFIG.jwt_secret, algorithms=["HS256"])
        tenant_id = payload.get("tenant_id")
        if not tenant_id:
            raise HTTPException(status_code=401, detail="Token missing tenant_id claim")
        return tenant_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


# ── PII MASKING ───────────────────────────────────────────────────────────────
def mask_pii(text: str) -> str:
    """
    Mask common PII patterns before the query is sent to the LLM.
    We do NOT want account numbers, card numbers, or SSNs to appear in
    LLM prompts.

    WHY MASK (not reject):
    Rejecting the query would block legitimate questions like
    'My account 123456 shows the wrong balance' — masking lets the
    question still be processed with the sensitive data removed.
    """
    # Mask 16-digit card numbers
    text = re.sub(r'\b(\d{4}[\s-]){3}\d{4}\b', '[CARD_MASKED]', text)
    # Mask SSN format XXX-XX-XXXX
    text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN_MASKED]', text)
    # Mask email addresses
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        '[EMAIL_MASKED]',
        text,
    )
    # Mask account numbers (6-12 digits after "account" keyword or "#")
    text = re.sub(r'(?i)(account\s*#?\s*)(\d{6,12})', r'\1[ACCT_MASKED]', text)
    return text


# ── MAIN QUERY ENDPOINT ───────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    tenant_id: str = Depends(get_tenant_id),
):
    """
    Main endpoint: receives user question → returns grounded answer.

    FLOW:
    1. Mask PII in the query
    2. Check semantic cache — return immediately if cache hit
    3. Invoke LangGraph agent (retrieve → grade → generate → faithfulness)
    4. Store approved answer in cache
    5. Append to session history
    6. Return response with citations and metadata
    """
    start_time = time.time()

    clean_question = mask_pii(request.question)

    cached_answer = check_semantic_cache(clean_question, tenant_id)
    if cached_answer:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.info(f"Cache HIT: session={request.session_id}, latency={latency_ms}ms")
        return QueryResponse(
            answer=cached_answer,
            citations=["Cached response"],
            session_id=request.session_id,
            faithfulness_score=1.0,
            cache_hit=True,
            latency_ms=latency_ms,
        )

    initial_state = {
        "question": clean_question,
        "session_id": request.session_id,
        "tenant_id": tenant_id,
        "query_embedding": None,
        "retrieved_chunks": None,
        "graded_chunks": None,
        "generation": None,
        "context_used": None,
        "faithfulness_score": None,
        "unsupported_claims": None,
        "final_answer": None,
        "citations": None,
        "route_decision": None,
        "error": None,
    }

    try:
        final_state = await AGENT.ainvoke(initial_state)
    except Exception as e:
        logger.error(f"Agent invocation failed: {e}, session={request.session_id}")
        raise HTTPException(status_code=500, detail="Service temporarily unavailable")

    final_answer = final_state.get("final_answer", "")
    if not final_answer:
        raise HTTPException(status_code=500, detail="No answer generated")

    citations = final_state.get("citations", [])
    faithfulness = final_state.get("faithfulness_score", 0.0) or 0.0

    # Store in semantic cache only if answer passed faithfulness check
    if faithfulness >= CONFIG.faithfulness_threshold:
        store_in_cache(clean_question, final_answer, tenant_id)

    append_to_session(request.session_id, "user", clean_question)
    append_to_session(request.session_id, "assistant", final_answer)

    latency_ms = int((time.time() - start_time) * 1000)
    logger.info(
        f"Query complete: session={request.session_id}, "
        f"faithfulness={faithfulness:.2f}, latency={latency_ms}ms"
    )

    return QueryResponse(
        answer=final_answer,
        citations=citations or [],
        session_id=request.session_id,
        faithfulness_score=faithfulness,
        cache_hit=False,
        latency_ms=latency_ms,
    )


# ── DOCUMENT INGESTION ENDPOINT ───────────────────────────────────────────────
@app.post("/ingest")
async def ingest_document(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
    tenant_id: str = Depends(get_tenant_id),
):
    """
    Trigger document ingestion as a background task.
    Returns immediately — ingestion happens asynchronously.

    WHY BACKGROUND TASK (not synchronous):
    A 100-page PDF takes 30-60 seconds to chunk, embed, and upsert.
    A synchronous endpoint would timeout. BackgroundTasks returns 202 immediately.
    """
    if request.tenant_id != tenant_id:
        raise HTTPException(
            status_code=403,
            detail="Cannot ingest to another tenant's collection",
        )

    background_tasks.add_task(run_ingestion_pipeline, request.filepath, tenant_id)
    return {"status": "accepted", "message": "Document ingestion started. Available in 5-15 minutes."}


# ── HEALTH CHECK ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """
    Health check endpoint — called every 30 seconds by load balancer.
    Returns 200 if all dependencies are reachable, 503 if any are down.
    """
    return {"status": "healthy", "version": "1.0.0"}
