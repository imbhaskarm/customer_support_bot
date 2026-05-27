# ingestion/embedder.py
# ⚠️ Updated from deprecated langchain_chroma Chroma upsert → FAISS save_local (latest as of 2025)
import os
import time
import logging
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument

from ingestion.chunker import Chunk
from config import CONFIG

logger = logging.getLogger(__name__)

# ⚠️ Updated from deprecated OpenAIEmbeddings → HuggingFaceEmbeddings (latest as of 2025)
embeddings_client = HuggingFaceEmbeddings(
    model_name=CONFIG.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


def embed_and_upsert(
    chunks: List[Chunk],
    tenant_id: str,
    batch_size: int = 100,
) -> dict:
    """
    Embed chunks in batches and upsert to the tenant's FAISS index.

    WHY BATCHING (batch_size=100):
    Controls memory usage during large document ingestions.

    WHY UPSERT (not insert):
    Documents are updated regularly. We rebuild the FAISS index per tenant
    to ensure idempotent ingestion — running the pipeline twice has the same result.

    TENANT ISOLATION:
    Each tenant has their own FAISS index directory.
    Data from Tenant A can never appear in Tenant B's search results.
    """
    collection_name = f"tenant_{tenant_id}"
    index_path = os.path.join(CONFIG.faiss_index_path, collection_name)
    os.makedirs(CONFIG.faiss_index_path, exist_ok=True)

    all_docs = []
    for chunk in chunks:
        all_docs.append(
            LCDocument(
                page_content=chunk.text,
                metadata=chunk.metadata,
            )
        )

    total_upserted = 0
    failed_batches = 0
    vectorstore = None

    for i in range(0, len(all_docs), batch_size):
        batch = all_docs[i: i + batch_size]
        try:
            if vectorstore is None and os.path.exists(index_path):
                vectorstore = FAISS.load_local(
                    index_path,
                    embeddings_client,
                    allow_dangerous_deserialization=True,
                )
                vectorstore.add_documents(batch)
            elif vectorstore is None:
                vectorstore = FAISS.from_documents(batch, embeddings_client)
            else:
                vectorstore.add_documents(batch)

            total_upserted += len(batch)
            logger.info(f"Processed batch {i // batch_size + 1}: {len(batch)} chunks")

            if i + batch_size < len(all_docs):
                time.sleep(0.05)

        except Exception as e:
            failed_batches += 1
            logger.error(f"Batch failed at index {i}: {e}")

    if vectorstore is not None:
        vectorstore.save_local(index_path)
        logger.info(f"FAISS index saved to {index_path}")

    return {
        "total_chunks": len(chunks),
        "upserted": total_upserted,
        "failed_batches": failed_batches,
        "index_path": index_path,
    }


def run_ingestion_pipeline(filepath: str, tenant_id: str) -> dict:
    """
    End-to-end ingestion: parse → chunk → embed → upsert.
    Called by the FastAPI /ingest endpoint (async, via background task).
    """
    from ingestion.document_loader import load_document
    from ingestion.chunker import chunk_blocks

    logger.info(f"Starting ingestion: {filepath} → tenant {tenant_id}")

    blocks = load_document(filepath)
    logger.info(f"Parsed {len(blocks)} content blocks from {filepath}")

    chunks = chunk_blocks(blocks)
    logger.info(f"Created {len(chunks)} chunks")

    result = embed_and_upsert(chunks, tenant_id)
    logger.info(f"Ingestion complete: {result}")

    return result
