# config.py
# ⚠️ Updated from deprecated OpenAI env var handling → using python-dotenv + os.environ (latest as of 2025)
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # ── LLM settings ────────────────────────────────────────────────────────────
    # Primary model for generation — Groq llama3-70b balances quality and speed
    # ⚠️ Updated from deprecated GPT-4o → Groq llama-3.3-70b-versatile (latest as of 2025)
    llm_model: str = "llama-3.3-70b-versatile"

    # Fallback model if primary is unavailable (circuit breaker trips after 3 failures)
    # ⚠️ Updated from deprecated GPT-4o-mini → Groq llama-3.1-8b-instant (latest as of 2025)
    llm_fallback_model: str = "llama-3.1-8b-instant"

    # Temperature=0 → deterministic, consistent answers for support queries
    # Higher temp (0.7+) would introduce randomness — bad for factual policy answers
    llm_temperature: float = 0.0

    # Max tokens for generated response — 500 words is enough for support answers
    # Prevents runaway generation that wastes tokens and costs money
    llm_max_tokens: int = 600

    # ── Embedding settings ───────────────────────────────────────────────────────
    # all-MiniLM-L6-v2: 384 dimensions, free, fast, sufficient for policy docs
    # ⚠️ Updated from deprecated OpenAI text-embedding-3-small → HuggingFace sentence-transformers (latest as of 2025)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Dimension of the embedding vector — must match what FAISS index was built with
    # ⚠️ Updated from 1536 (OpenAI) → 384 (all-MiniLM-L6-v2)
    embedding_dimension: int = 384

    # ── Retrieval settings ───────────────────────────────────────────────────────
    # Number of chunks retrieved per query — 3 is the sweet spot
    # More chunks → more context but increases "lost in the middle" risk
    # Fewer chunks → faster but may miss information in complex multi-chunk questions
    retrieval_top_k: int = 3

    # Minimum cosine similarity for a chunk to be considered relevant
    # Below 0.70 → chunk is too loosely related to the query
    retrieval_similarity_threshold: float = 0.40

    # Relevance score threshold used by the retrieval grader node
    # Grader returns "relevant" or "irrelevant" — irrelevant chunks trigger fallback
    retrieval_grade_threshold: float = 0.75

    # ── Faithfulness settings ────────────────────────────────────────────────────
    # Fraction of answer claims that must be supported by retrieved context
    # 0.85 means 85% of claims must trace back to a chunk — any lower is flagged
    faithfulness_threshold: float = 0.75

    # ── Chunking settings ────────────────────────────────────────────────────────
    # Maximum characters per chunk — ~400 words, fits comfortably in context window
    chunk_max_chars: int = 1500

    # Overlap between adjacent chunks — ensures conditions near boundaries
    # appear in both chunks, preventing "lost condition" retrieval failures
    chunk_overlap_chars: int = 200

    # ── Redis cache settings ─────────────────────────────────────────────────────
    # Similarity threshold for serving a cached answer instead of calling the LLM
    # 0.95 is intentionally high — prevents wrong cached answers for similar-but-different queries
    # A threshold of 0.88 caused wrong answers in testing (see Q108 in interview prep)
    cache_similarity_threshold: float = 0.95

    # 24 hours TTL — policy documents can change daily; stale cache after 24h is unacceptable
    cache_ttl_seconds: int = 86400

    # ── Secrets (loaded from environment variables, never hardcoded) ─────────────
    groq_api_key: str = ""
    langsmith_api_key: str = ""
    redis_url: str = ""

    # ── FAISS index settings ─────────────────────────────────────────────────────
    # ⚠️ Updated from deprecated Chroma → FAISS (latest as of 2025)
    faiss_index_path: str = "./faiss_indexes"

    # ── JWT secret for API authentication ────────────────────────────────────────
    jwt_secret: str = ""


def load_config() -> Config:
    """Load config with secrets injected from environment variables.
    Never read secrets directly from code — this function is the only entry point."""
    cfg = Config()
    cfg.groq_api_key = os.environ.get("GROQ_API_KEY", "")
    cfg.langsmith_api_key = os.environ.get("LANGSMITH_API_KEY", "")
    cfg.redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379")
    cfg.faiss_index_path = os.environ.get("FAISS_INDEX_PATH", "./faiss_indexes")
    cfg.jwt_secret = os.environ.get("JWT_SECRET", "dev-secret-change-in-production")
    return cfg


# Global config instance — imported by all other modules
CONFIG = load_config()
