# agent/nodes.py
# ⚠️ Updated from deprecated langchain_openai → langchain_groq (latest as of 2025)
# ⚠️ Updated from deprecated langchain_chroma → langchain_community FAISS (latest as of 2025)
import json
import logging
import numpy as np
from typing import Dict, Any, List

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage

from config import CONFIG
from prompts import (
    SYSTEM_PROMPT,
    RETRIEVAL_GRADER_PROMPT,
    FAITHFULNESS_PROMPT,
    GENERATION_PROMPT,
)
from agent.state import AgentState, RetrievedChunk

logger = logging.getLogger(__name__)

# ── LLM and embedding clients (initialized once at module load, not per request)
# Initializing these per request would add 200-400ms latency — cold connection overhead
llm = ChatGroq(
    model=CONFIG.llm_model,
    temperature=CONFIG.llm_temperature,   # 0.0 → deterministic for policy answers
    max_tokens=CONFIG.llm_max_tokens,
    api_key=CONFIG.groq_api_key,
)

# ⚠️ Updated from deprecated OpenAIEmbeddings → HuggingFaceEmbeddings (latest as of 2025)
embeddings = HuggingFaceEmbeddings(
    model_name=CONFIG.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


def _get_faiss_store(tenant_id: str) -> FAISS:
    """
    Load the FAISS index for a given tenant from disk.
    ⚠️ Updated from deprecated Chroma collection → FAISS index per tenant (latest as of 2025)
    Each tenant has a separate index directory — tenant isolation enforced here.
    """
    import os
    index_path = os.path.join(CONFIG.faiss_index_path, f"tenant_{tenant_id}")
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"FAISS index not found for tenant '{tenant_id}' at {index_path}. "
            "Run the ingestion pipeline first."
        )
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


# ── NODE 1: RETRIEVE ─────────────────────────────────────────────────────────
def retrieve_node(state: AgentState) -> Dict[str, Any]:
    """
    Embeds the user query and retrieves the top-K most similar chunks
    from the tenant's FAISS index.

    WHAT THIS NODE DOES:
    1. Loads the tenant FAISS index
    2. Searches using cosine similarity (embeddings are L2-normalized)
    3. Filters results below the similarity threshold (removes noise)
    4. Returns chunks ranked by similarity (most relevant first)
    """
    question = state["question"]
    tenant_id = state["tenant_id"]

    try:
        vectorstore = _get_faiss_store(tenant_id)

        # Retrieve top_k * 2 first, then filter by threshold
        raw_results = vectorstore.similarity_search_with_score(
            question,
            k=CONFIG.retrieval_top_k * 2,
        )

        chunks = []
        for doc, distance in raw_results:
            # FAISS returns L2 distances; convert to cosine similarity (embeddings are normalized)
            similarity = float(1.0 / (1.0 + distance))

            if similarity >= CONFIG.retrieval_similarity_threshold:
                meta = doc.metadata
                chunks.append(RetrievedChunk(
                    text=doc.page_content,
                    source_doc=meta.get("source_doc", "Unknown"),
                    page_number=meta.get("page_number", 0),
                    chunk_id=meta.get("chunk_id", ""),
                    similarity_score=similarity,
                    relevance_grade="ungraded",  # Will be set by grade_node
                ))

        # Sort by similarity — highest similarity chunk goes FIRST
        # Addresses "lost in the middle": model pays most attention to first chunk
        chunks.sort(key=lambda c: c.similarity_score, reverse=True)
        chunks = chunks[: CONFIG.retrieval_top_k]

        logger.info(f"Retrieved {len(chunks)} chunks for session {state['session_id']}")
        return {"retrieved_chunks": chunks, "query_embedding": None}

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return {"error": f"Retrieval service unavailable: {str(e)}", "retrieved_chunks": []}


# ── NODE 2: GRADE ─────────────────────────────────────────────────────────────
def grade_node(state: AgentState) -> Dict[str, Any]:
    """
    Grades each retrieved chunk for relevance to the user's question.
    Removes irrelevant chunks before generation.
    Sets route_decision to control what happens next.

    WHY WE GRADE (not just use similarity scores):
    Cosine similarity measures vector proximity, not semantic relevance.
    The LLM grader catches false positives.

    ROUTING LOGIC:
    - 1+ relevant chunks → route to "generate"
    - 0 relevant chunks  → route to "fallback" (safe message to user)
    """
    chunks = state.get("retrieved_chunks", [])
    question = state["question"]

    if not chunks:
        return {"graded_chunks": [], "route_decision": "fallback"}

    graded_chunks = []
    for chunk in chunks:
        grader_prompt = RETRIEVAL_GRADER_PROMPT.format(
            question=question,
            chunk=chunk.text,
        )

        try:
            response = llm.invoke([HumanMessage(content=grader_prompt)])
            result = json.loads(response.content)
            grade = result.get("score", "irrelevant")
            chunk.relevance_grade = grade

            # Keep relevant and partial chunks — discard only irrelevant ones
            if grade in ("relevant", "partial"):
                graded_chunks.append(chunk)

        except (json.JSONDecodeError, Exception) as e:
            # If grading fails, include the chunk conservatively
            logger.warning(f"Grading failed for chunk, including conservatively: {e}")
            chunk.relevance_grade = "ungraded"
            graded_chunks.append(chunk)

    route = "generate" if graded_chunks else "fallback"
    logger.info(f"Graded {len(chunks)} chunks → {len(graded_chunks)} relevant. Route: {route}")
    return {"graded_chunks": graded_chunks, "route_decision": route}


# ── NODE 3: GENERATE ──────────────────────────────────────────────────────────
def generate_node(state: AgentState) -> Dict[str, Any]:
    """
    Assembles the context from graded chunks and generates the answer.

    CONTEXT ASSEMBLY:
    Chunks placed with highest-similarity chunk first (already sorted).
    Context formatted with clear separators so the model can distinguish sources.

    CITATION ASSEMBLY:
    Source references extracted from chunk metadata and appended to the answer.
    """
    chunks = state["graded_chunks"]
    question = state["question"]

    context_parts = []
    citations = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk.source_doc}, Page {chunk.page_number}]\n{chunk.text}"
        )
        citations.append(f"{chunk.source_doc}, Page {chunk.page_number}")

    # Join chunks with a clear separator — helps the model attribute claims correctly
    context_str = "\n---\n".join(context_parts)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=GENERATION_PROMPT.format(
            context=context_str,
            question=question,
        )),
    ]

    try:
        response = llm.invoke(messages)
        raw_answer = response.content
        logger.info(f"Generated answer ({len(raw_answer)} chars) for session {state['session_id']}")
        return {
            "generation": raw_answer,
            "context_used": context_str,
            "citations": citations,
        }

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return {"error": f"Generation failed: {str(e)}", "generation": None}


# ── NODE 4: FAITHFULNESS CHECK ────────────────────────────────────────────────
def faithfulness_node(state: AgentState) -> Dict[str, Any]:
    """
    Verifies that every claim in the generated answer is supported by
    retrieved context. If faithfulness score < threshold, the answer is
    intercepted and the user receives a safe fallback instead.

    WHY THIS EXISTS:
    Even with a strong grounding instruction in the system prompt, models
    occasionally add conditions, qualifications, or facts from training data
    that are not in the retrieved chunks. For a financial services client,
    this is a compliance violation. This node is the last safety gate.
    """
    generation = state.get("generation")
    context = state.get("context_used", "")

    if not generation:
        return {"route_decision": "fallback", "faithfulness_score": 0.0}

    try:
        faithfulness_prompt = FAITHFULNESS_PROMPT.format(
            answer=generation,
            context=context,
        )
        response = llm.invoke([HumanMessage(content=faithfulness_prompt)])
        result = json.loads(response.content)
        score = float(result.get("faithfulness_score", 0.0))
        unsupported = result.get("unsupported_claims", [])

        if unsupported:
            logger.warning(
                f"Faithfulness check: score={score:.2f}, "
                f"unsupported_claims={unsupported}, "
                f"session={state['session_id']}"
            )

        if score >= CONFIG.faithfulness_threshold:
            return {
                "faithfulness_score": score,
                "unsupported_claims": unsupported,
                "final_answer": generation,
                "route_decision": "approved",
            }
        else:
            logger.error(
                f"Faithfulness FAILED: score={score:.2f} < threshold={CONFIG.faithfulness_threshold}, "
                f"intercepting answer, session={state['session_id']}"
            )
            return {
                "faithfulness_score": score,
                "unsupported_claims": unsupported,
                "final_answer": None,
                "route_decision": "fallback",
            }

    except (json.JSONDecodeError, Exception) as e:
        logger.error(f"Faithfulness check failed with exception: {e}")
        return {"route_decision": "fallback", "faithfulness_score": 0.0}


# ── NODE 5: FALLBACK ──────────────────────────────────────────────────────────
def fallback_node(state: AgentState) -> Dict[str, Any]:
    """
    Returns a safe, honest fallback message whenever:
    - No relevant chunks were found (retrieval failure)
    - Faithfulness check failed (generation failure)
    - Any node encountered an unrecoverable error
    """
    error = state.get("error")
    faith_score = state.get("faithfulness_score", None)

    if error:
        reason = "system_error"
    elif faith_score is not None and faith_score < CONFIG.faithfulness_threshold:
        reason = "faithfulness_failure"
    else:
        reason = "no_relevant_context"

    logger.info(f"Fallback triggered: reason={reason}, session={state['session_id']}")

    fallback_message = (
        "I want to make sure I give you accurate information about this. "
        "For this specific question, please contact our support team directly "
        "at support@acmefinancial.com or call 1-800-ACME-SUP. "
        "A specialist will be happy to help you."
    )

    return {
        "final_answer": fallback_message,
        "route_decision": "complete",
    }
