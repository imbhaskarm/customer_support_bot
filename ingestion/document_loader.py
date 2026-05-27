# ingestion/document_loader.py
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

import fitz  # PyMuPDF — best-in-class PDF parser, handles tables
from docx import Document  # python-docx — handles .docx Word files
from bs4 import BeautifulSoup  # BeautifulSoup4 — HTML parsing


@dataclass
class ContentBlock:
    """
    Normalized unit of content produced by every parser.
    All parsers output List[ContentBlock] — downstream code is format-agnostic.

    block_type: "heading" | "paragraph" | "table" | "list_item" | "caption"
    text: cleaned text content of this block
    metadata: source file, page, section heading — used for chunk metadata later
    """
    block_type: str
    text: str
    metadata: dict = field(default_factory=dict)


def load_pdf(filepath: str, source_doc: str) -> List[ContentBlock]:
    """
    Parse a PDF into ContentBlocks using PyMuPDF (fitz).

    WHY PyMuPDF (not pdfminer or pypdf):
    PyMuPDF preserves font size information, which lets us detect headings.
    It also handles multi-column layouts and tables better than text-only parsers.
    Font size detection is how we distinguish H1/H2 headings from body text.
    """
    blocks = []
    doc = fitz.open(filepath)

    for page_num, page in enumerate(doc, start=1):
        page_dict = page.get_text("dict")
        current_section = "Introduction"

        for block in page_dict["blocks"]:
            if block["type"] != 0:
                continue  # Skip image blocks

            block_text = ""
            max_font_size = 0.0

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    block_text += span["text"] + " "
                    max_font_size = max(max_font_size, span["size"])

            block_text = block_text.strip()
            if not block_text or len(block_text) < 10:
                continue

            # Classify block type by font size
            # H1 headings: 16pt+, H2: 13-15pt, body text: typically 10-12pt
            if max_font_size >= 16:
                block_type = "heading"
                current_section = block_text
            elif max_font_size >= 13:
                block_type = "heading"
            else:
                block_type = "paragraph"

            blocks.append(ContentBlock(
                block_type=block_type,
                text=block_text,
                metadata={
                    "source_doc": source_doc,
                    "page_number": page_num,
                    "section": current_section,
                    "file_type": "pdf",
                },
            ))

    doc.close()
    return blocks


def load_docx(filepath: str, source_doc: str) -> List[ContentBlock]:
    """
    Parse a DOCX file into ContentBlocks using python-docx.

    DOCX structure maps cleanly to ContentBlocks:
    - Heading 1/2/3 styles → block_type="heading"
    - Normal/Body Text styles → block_type="paragraph"
    - List Paragraph style  → block_type="list_item"
    - Tables → block_type="table" (cells joined with pipe separator)

    WHY WE PRESERVE TABLE STRUCTURE:
    Eligibility tables in policy documents have conditions in column 1 and
    outcomes in column 2. Flattening the table to plain text loses the row
    associations. Pipe-separated format preserves row boundaries.
    """
    blocks = []
    document = Document(filepath)
    current_section = "Introduction"

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        style_name = para.style.name.lower()

        if "heading 1" in style_name or "heading 2" in style_name:
            block_type = "heading"
            current_section = text
        elif "heading" in style_name:
            block_type = "heading"
        elif "list" in style_name:
            block_type = "list_item"
        else:
            block_type = "paragraph"

        blocks.append(ContentBlock(
            block_type=block_type,
            text=text,
            metadata={"source_doc": source_doc, "section": current_section, "file_type": "docx"},
        ))

    # Process tables separately — tables are not in document.paragraphs
    for table in document.tables:
        rows = []
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                rows.append(row_text)

        if rows:
            # Store the entire table as one block — never split a table mid-row
            # This is the fix for the production incident where split tables
            # caused wrong eligibility answers
            table_text = "\n".join(rows)
            blocks.append(ContentBlock(
                block_type="table",
                text=table_text,
                metadata={"source_doc": source_doc, "section": current_section, "file_type": "docx"},
            ))

    return blocks


def load_html(html_content: str, source_doc: str, source_url: str = "") -> List[ContentBlock]:
    """
    Parse HTML (scraped web pages) into ContentBlocks using BeautifulSoup.
    Used for web-scraped FAQ pages and online policy documentation.
    """
    blocks = []
    soup = BeautifulSoup(html_content, "html.parser")

    # Remove script, style, nav, footer — they contain no policy content
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    current_section = "Introduction"

    for element in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        text = element.get_text(separator=" ", strip=True)
        if not text or len(text) < 15:
            continue

        tag = element.name.lower()

        if tag in ("h1", "h2"):
            block_type = "heading"
            current_section = text
        elif tag in ("h3", "h4"):
            block_type = "heading"
        elif tag == "li":
            block_type = "list_item"
        elif tag == "table":
            rows = []
            for tr in element.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                row_text = " | ".join(c for c in cells if c)
                if row_text:
                    rows.append(row_text)
            text = "\n".join(rows)
            block_type = "table"
        else:
            block_type = "paragraph"

        blocks.append(ContentBlock(
            block_type=block_type,
            text=text,
            metadata={
                "source_doc": source_doc,
                "source_url": source_url,
                "section": current_section,
                "file_type": "html",
            },
        ))

    return blocks


def load_document(filepath: str) -> List[ContentBlock]:
    """
    Entry point for the ingestion pipeline.
    Detects file type and routes to the correct parser.
    Returns normalized List[ContentBlock] regardless of source format.
    """
    path = Path(filepath)
    source_doc = path.stem
    ext = path.suffix.lower()

    if ext == ".pdf":
        return load_pdf(filepath, source_doc)
    elif ext in (".docx", ".doc"):
        return load_docx(filepath, source_doc)
    elif ext in (".html", ".htm"):
        return load_html(path.read_text(encoding="utf-8"), source_doc, filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: pdf, docx, html")
