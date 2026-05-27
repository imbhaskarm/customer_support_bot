# agent/cache.py
import json
import hashlib
import numpy as np
import redis
from typing import Optional, List
from langchain_huggingface import HuggingFaceEmbeddings

from config import CONFIG

# Redis client — persistent connection pool, not one connection per request
# decode_responses=False because we store binary embeddings as bytes
try:
    redis_client = redis.from_url(
        CONFIG.redis_url,
        decode_responses=False,
        socket_connect_timeout=2,  # Fast timeout — if Redis is down, bypass cache gracefully
        socket_timeout=2,
    )
    redis_client.ping()
except Exception:
    redis_client = None  # Graceful degradation if Redis is unavailable

# ⚠️ Updated from deprecated OpenAIEmbeddings → HuggingFaceEmbeddings (latest as of 2025)
embeddings_client = HuggingFaceEmbeddings(
    model_name=CONFIG.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# Redis key prefixes — keep cache, session, and rate-limit keys separate
CACHE_PREFIX = "sem_cache:"    # Semantic cache entries
SESSION_PREFIX = "session:"    # Conversation history per session
EMBED_PREFIX = "embed_cache:"  # Cached query embeddings (avoid re-embedding same query)


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute cosine similarity between two embedding vectors.
    Returns 1.0 for identical vectors, 0.0 for orthogonal vectors.
    """
    a = np.array(vec_a)
    b = np.array(vec_b)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def get_query_embedding(query: str) -> List[float]:
    """
    Get the embedding for a query, using Redis as an embedding cache.
    The exact same query text always produces the same embedding,
    so we cache it to avoid re-embedding the same query twice.
    """
    if redis_client is None:
        return embeddings_client.embed_query(query)

    query_hash = hashlib.sha256(query.encode()).hexdigest()
    cache_key = f"{EMBED_PREFIX}{query_hash}"

    try:
        cached = redis_client.get(cache_key)
        if cached:
            return json.loads(cached)
    except redis.RedisError:
        pass

    embedding = embeddings_client.embed_query(query)

    try:
        redis_client.setex(cache_key, 3600, json.dumps(embedding))
    except redis.RedisError:
        pass

    return embedding


def check_semantic_cache(query: str, tenant_id: str) -> Optional[str]:
    """
    Check if a semantically similar query has been answered before.
    Returns the cached answer if similarity >= threshold, else None.

    WHY 0.95 THRESHOLD (not lower):
    We tested 0.88 in staging — it returned wrong answers for similar-but-different
    queries. 0.95 is strict enough that only near-identical phrasings hit the cache.

    WHY TENANT-SCOPED:
    Tenant A's cached answers must NEVER be returned to Tenant B.
    """
    if redis_client is None:
        return None

    try:
        query_embedding = get_query_embedding(query)
        pattern = f"{CACHE_PREFIX}{tenant_id}:*"
        cursor = 0
        best_match_answer = None
        best_similarity = 0.0

        # SCAN instead of KEYS — KEYS blocks Redis, SCAN is non-blocking
        while True:
            cursor, keys = redis_client.scan(cursor, match=pattern, count=100)
            for key in keys:
                cached_data = redis_client.get(key)
                if not cached_data:
                    continue
                entry = json.loads(cached_data)
                cached_embedding = entry["embedding"]
                similarity = _cosine_similarity(query_embedding, cached_embedding)

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_answer = (
                        entry["answer"]
                        if similarity >= CONFIG.cache_similarity_threshold
                        else None
                    )

            if cursor == 0:
                break

        return best_match_answer

    except redis.RedisError:
        return None


def store_in_cache(query: str, answer: str, tenant_id: str) -> None:
    """
    Store a new query-answer pair in the semantic cache.
    Called after a successful faithfulness-approved generation.
    Only APPROVED answers are cached — failed faithfulness checks are never cached.
    """
    if redis_client is None:
        return

    try:
        query_embedding = get_query_embedding(query)
        query_hash = hashlib.sha256(query.encode()).hexdigest()
        cache_key = f"{CACHE_PREFIX}{tenant_id}:{query_hash}"

        entry = {
            "embedding": query_embedding,
            "answer": answer,
            "query": query,
        }

        redis_client.setex(cache_key, CONFIG.cache_ttl_seconds, json.dumps(entry))

    except redis.RedisError:
        pass  # Non-fatal — the user still gets their answer


def get_session_history(session_id: str) -> List[dict]:
    """
    Retrieve the conversation history for a session (multi-turn memory).
    Returns a list of {role, content} dicts, most recent last.
    """
    if redis_client is None:
        return []

    try:
        key = f"{SESSION_PREFIX}{session_id}"
        data = redis_client.get(key)
        if data:
            return json.loads(data)
        return []
    except redis.RedisError:
        return []


def append_to_session(session_id: str, role: str, content: str) -> None:
    """
    Append a new message to the session history.
    Keeps only the last 10 turns to control context window usage.
    """
    if redis_client is None:
        return

    try:
        key = f"{SESSION_PREFIX}{session_id}"
        history = get_session_history(session_id)
        history.append({"role": role, "content": content})
        history = history[-10:]

        redis_client.setex(key, 7200, json.dumps(history))
    except redis.RedisError:
        pass
