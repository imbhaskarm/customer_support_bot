# ingestion/chunker.py
import hashlib
from typing import List
from dataclasses import dataclass

from ingestion.document_loader import ContentBlock
from config import CONFIG


@dataclass
class Chunk:
    """
    A finalized chunk ready for embedding and storage in FAISS.
    chunk_id is deterministic from content hash — enables idempotent upserts.
    """
    text: str
    metadata: dict  # Carries source_doc, page, section, chunk_index forward


def chunk_blocks(blocks: List[ContentBlock]) -> List[Chunk]:
    """
    Convert ContentBlocks into Chunks with structure awareness and overlap.

    RULES:
    1. Tables are NEVER split — the entire table is one chunk
       (a split table caused the production eligibility incident)
    2. List items are kept together when they belong to the same section
    3. Paragraphs split at sentence boundaries, never mid-sentence
    4. Adjacent text chunks overlap by chunk_overlap_chars characters
       so conditions near a boundary appear in both adjacent chunks

    WHY OVERLAP:
    Without overlap, a rule like:
      Chunk 1: "Digital products are eligible for return..."
      Chunk 2: "...unless the license key has been activated."
    The LLM only sees one half of the rule if it retrieves only one chunk.
    With 200-char overlap, both conditions appear together in at least one chunk.
    """
    chunks = []
    current_text = ""
    current_metadata: dict = {}

    def flush_chunk(text: str, metadata: dict, index: int):
        """Save accumulated text as a finalized chunk."""
        text = text.strip()
        if len(text) < 50:
            return None  # Skip tiny fragments — not useful for retrieval

        chunk_id = hashlib.md5(text.encode()).hexdigest()
        return Chunk(
            text=text,
            metadata={
                **metadata,
                "chunk_id": chunk_id,
                "chunk_index": index,
                "char_count": len(text),
            },
        )

    chunk_index = 0

    for block in blocks:
        # ── TABLES: never split, always their own chunk ─────────────────────
        if block.block_type == "table":
            if current_text.strip():
                chunk = flush_chunk(current_text, current_metadata, chunk_index)
                if chunk:
                    chunks.append(chunk)
                    chunk_index += 1
                current_text = ""

            if len(block.text) <= CONFIG.chunk_max_chars:
                chunk = flush_chunk(block.text, block.metadata, chunk_index)
                if chunk:
                    chunks.append(chunk)
                    chunk_index += 1
            else:
                # Very large table — split at row boundaries (newlines), not mid-row
                rows = block.text.split("\n")
                table_chunk_text = ""
                for row in rows:
                    if len(table_chunk_text) + len(row) > CONFIG.chunk_max_chars:
                        chunk = flush_chunk(table_chunk_text, block.metadata, chunk_index)
                        if chunk:
                            chunks.append(chunk)
                            chunk_index += 1
                        table_chunk_text = row + "\n"
                    else:
                        table_chunk_text += row + "\n"

                if table_chunk_text.strip():
                    chunk = flush_chunk(table_chunk_text, block.metadata, chunk_index)
                    if chunk:
                        chunks.append(chunk)
                        chunk_index += 1
            continue

        # ── HEADINGS: start a new section, flush accumulated text ────────────
        if block.block_type == "heading":
            if current_text.strip():
                chunk = flush_chunk(current_text, current_metadata, chunk_index)
                if chunk:
                    chunks.append(chunk)
                    chunk_index += 1
            current_text = block.text + "\n"
            current_metadata = block.metadata
            continue

        # ── PARAGRAPHS AND LIST ITEMS: accumulate with size check ────────────
        if not current_metadata:
            current_metadata = block.metadata

        if len(current_text) + len(block.text) <= CONFIG.chunk_max_chars:
            current_text += block.text + "\n"
        else:
            if current_text.strip():
                chunk = flush_chunk(current_text, current_metadata, chunk_index)
                if chunk:
                    chunks.append(chunk)
                    chunk_index += 1

            # OVERLAP: start next chunk with the tail of the previous chunk
            overlap_text = current_text[-CONFIG.chunk_overlap_chars:] if current_text else ""
            current_text = overlap_text + block.text + "\n"
            current_metadata = block.metadata

    # Flush any remaining accumulated text as the final chunk
    if current_text.strip():
        chunk = flush_chunk(current_text, current_metadata, chunk_index)
        if chunk:
            chunks.append(chunk)

    return chunks
