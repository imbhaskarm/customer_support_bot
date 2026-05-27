# agent/state.py
from typing import TypedDict, Optional, List
from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    """Represents one retrieved document chunk with its metadata.
    Using a dataclass gives us type safety and clear field documentation."""
    text: str                  # The actual chunk text passed to the LLM
    source_doc: str            # Document name — used for citation and audit trail
    page_number: int           # Page number — used for citation
    chunk_id: str              # Unique ID — used to look up full context if needed
    similarity_score: float    # Cosine similarity to query — used for ranking
    relevance_grade: str       # "relevant" | "irrelevant" | "partial" — from grader node


class AgentState(TypedDict):
    """
    The shared state object that flows through every node in the LangGraph graph.

    Design principle: every field is written by exactly one node and read by
    downstream nodes. This makes the data flow explicit and traceable.

    Field ownership:
    - question:            written by the API layer before graph invocation
    - session_id:          written by the API layer (used for Redis session memory)
    - tenant_id:           written by the API layer (used for FAISS namespace filter)
    - query_embedding:     written by the RETRIEVE node
    - retrieved_chunks:    written by the RETRIEVE node
    - graded_chunks:       written by the GRADE node (filtered list of relevant chunks)
    - generation:          written by the GENERATE node
    - faithfulness_score:  written by the FAITHFULNESS node
    - unsupported_claims:  written by the FAITHFULNESS node (for logging)
    - final_answer:        written by the FAITHFULNESS node (approved) or FALLBACK node
    - route_decision:      written by the GRADE node (controls conditional edge routing)
    - error:               written by any node that encounters an unrecoverable error
    """

    # ── Input fields (set before graph execution) ───────────────────────────────
    question: str               # The user's raw query text
    session_id: str             # Session ID for multi-turn conversation memory
    tenant_id: str              # Client namespace — scopes FAISS retrieval

    # ── Retrieval fields ─────────────────────────────────────────────────────────
    query_embedding: Optional[List[float]]           # 384-dim embedding of the query
    retrieved_chunks: Optional[List[RetrievedChunk]] # Raw top-K chunks from FAISS
    graded_chunks: Optional[List[RetrievedChunk]]    # Filtered: only relevant chunks

    # ── Generation fields ────────────────────────────────────────────────────────
    generation: Optional[str]     # Raw LLM-generated answer (before faithfulness check)
    context_used: Optional[str]   # Formatted context string passed to generation prompt

    # ── Faithfulness fields ──────────────────────────────────────────────────────
    faithfulness_score: Optional[float]       # 0.0 to 1.0 — fraction of grounded claims
    unsupported_claims: Optional[List[str]]   # Claims not found in retrieved context (logged)

    # ── Output fields ────────────────────────────────────────────────────────────
    final_answer: Optional[str]        # The approved answer returned to the user
    citations: Optional[List[str]]     # Source references ["Policy Doc, Section 3.2"]

    # ── Routing and control ──────────────────────────────────────────────────────
    # Controls the conditional edge after the GRADE node:
    # "generate" → sufficient relevant chunks found, proceed to generation
    # "fallback"  → no relevant chunks found, return safe fallback message
    route_decision: Optional[str]

    # Error field — any node can write here to trigger graceful error handling
    # The graph's error edge routes to the FALLBACK node if this is set
    error: Optional[str]
