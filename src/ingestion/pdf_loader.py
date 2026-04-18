"""
pdf_loader.py - Extracts text and tables from SEC 10-K PDF filings.

Design decisions relevant to the research paper:
- pdfplumber is used as primary extractor (superior table detection vs pypdf)
- pypdf used as fallback for pages pdfplumber cannot parse
- Each page is tagged with section metadata using 10-K Item regex patterns
- Tables are serialized to pipe-delimited text and kept as separate chunks
  to prevent narrative text from polluting numerical retrieval
- All output is a list of LangChain Document objects ready for ChromaDB
"""

import re
import os
import json
from pathlib import Path
from typing import Optional, List

import pdfplumber
from pypdf import PdfReader
from langchain_core.documents import Document

# ── Section Patterns ─────────────────────────────────────────────────────────
# Matches global financial standard headers (India, EU, SEC 10-K, etc).
# Used to tag each page/chunk with the correct financial section context.
SECTION_PATTERNS = [
    # Global / Universal Patterns
    (r"balance\s+sheet|statement\s+of\s+financial\s+position", "Balance Sheet"),
    (r"income\s+statement|profit\s+and\s+loss|p&l|statement\s+of\s+comprehensive\s+income", "Income Statement"),
    (r"cash\s+flow|statement\s+of\s+cash\s+flows", "Cash Flows"),
    (r"notes\s+to\s+accounts|notes\s+to\s+financial\s+statements", "Notes to Accounts"),
    (r"director\'?s\s+report|board\'?s\s+report", "Director's Report"),
    (r"independent\s+auditor\'?s\s+report", "Auditor's Report"),
    (r"management\s+discussion|md&a", "Management Discussion"),
    
    # Legacy US SEC 10-K Specific (Maintained for backward compatibility)
    (r"item\s+1a[\.\s]", "Item 1A: Risk Factors"),
    (r"item\s+1b[\.\s]", "Item 1B: Unresolved Staff Comments"),
    (r"item\s+1[\.\s]",  "Item 1: Business"),
    (r"item\s+2[\.\s]",  "Item 2: Properties"),
    (r"item\s+3[\.\s]",  "Item 3: Legal Proceedings"),
    (r"item\s+5[\.\s]",  "Item 5: Market Information"),
    (r"item\s+6[\.\s]",  "Item 6: Selected Financial Data"),
    (r"item\s+7a[\.\s]", "Item 7A: Quantitative Market Risk"),
    (r"item\s+7[\.\s]",  "Item 7: MD&A"),
    (r"item\s+8[\.\s]",  "Item 8: Financial Statements"),
    (r"item\s+9a[\.\s]", "Item 9A: Controls and Procedures"),
    (r"item\s+9[\.\s]",  "Item 9: Disagreements with Accountants"),
]


def detect_section(text: str) -> str:
    """Return the most specific 10-K section name found in text, or 'Unknown'."""
    lowered = text.lower()
    for pattern, label in SECTION_PATTERNS:
        if re.search(pattern, lowered):
            return label
    return "Unknown"


# ── Table Serialisation ───────────────────────────────────────────────────────

def table_to_text(table: list[list]) -> str:
    """
    Convert a pdfplumber table (list of rows) to a Markdown table.
    
    Empty cells are replaced with '-' so the LLM can parse column alignment.
    Example output:
    | Revenue | 2023 | 2022 |
    |---|---|---|
    | Net Sales | $394,328 | $365,817 |
    """
    if not table or len(table) == 0:
        return ""
        
    rows = []
    for i, row in enumerate(table):
        # Replace newlines internally in a cell and pad with spaces
        cleaned = [str(cell).replace("\n", " ").strip() if cell else "-" for cell in row]
        # Build the markdown row
        rows.append("| " + " | ".join(cleaned) + " |")
        
        # After the first row, add the markdown header separator line
        if i == 0:
            separator = "|" + "|".join(["---"] * len(row)) + "|"
            rows.append(separator)
            
    return "\n".join(rows)


# ── Core Extractor ────────────────────────────────────────────────────────────

class PDFIngestionPipeline:
    """
    Extracts and structures content from SEC 10-K PDF filings into
    LangChain Document objects with financial metadata.

    Attributes
    ----------
    chunk_size   : max characters per text chunk
    chunk_overlap: character overlap between consecutive chunks (context window)
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, pdf_path: str) -> list[Document]:
        """
        Main entry point. Loads a 10-K PDF and returns a flat list of
        Document objects (text chunks + table chunks) with metadata.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        source_name = pdf_path.stem          # e.g. "apple_10k_2023"
        documents: list[Document] = []
        current_section = "Unknown"

        print(f"[Ingestion] Loading: {pdf_path.name}")

        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            print(f"[Ingestion] Total pages: {total_pages}")

            for page_num, page in enumerate(pdf.pages, start=1):

                # ── Extract tables first (before text, so text is cleaner) ──
                # Use intersection_tolerance to prevent vector-heavy pages from causing massive RAM spikes (OOM 137)
                try:
                    tables = page.extract_tables(table_settings={"intersection_tolerance": 15, "join_tolerance": 15})
                except Exception:
                    tables = []
                table_docs = self._process_tables(
                    tables, page_num, source_name, current_section
                )
                documents.extend(table_docs)

                # ── Extract plain text ────────────────────────────────────
                text = page.extract_text()

                # Fallback to pypdf if pdfplumber returns nothing
                if not text or len(text.strip()) < 20:
                    text = self._pypdf_fallback(pdf_path, page_num)

                if not text or len(text.strip()) < 20:
                    continue

                # ── Update running section tracker ─────────────────────────
                detected = detect_section(text)
                if detected != "Unknown":
                    current_section = detected

                # ── Chunk and wrap as Documents ────────────────────────────
                chunks = self._chunk_text(text)
                for chunk_idx, chunk in enumerate(chunks):
                    doc = Document(
                        page_content=chunk,
                        metadata={
                            "source":       source_name,
                            "page":         page_num,
                            "total_pages":  total_pages,
                            "section":      current_section,
                            "chunk_index":  chunk_idx,
                            "is_table":     False,
                            "char_count":   len(chunk),
                        }
                    )
                    documents.append(doc)

                # Clear complex table-parsing caches to prevent OOM on giant PDFs
                page.flush_cache()

        print(f"[Ingestion] Produced {len(documents)} chunks "
              f"({sum(1 for d in documents if d.metadata['is_table'])} table chunks)")
        return documents

    def load_directory(self, pdf_dir: str) -> list[Document]:
        """Load all PDFs in a directory and return combined Document list."""
        pdf_dir = Path(pdf_dir)
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        if not pdfs:
            print(f"[Ingestion] No PDFs found in {pdf_dir}")
            return []

        all_docs: list[Document] = []
        for pdf_path in pdfs:
            docs = self.load(str(pdf_path))
            all_docs.extend(docs)

        print(f"[Ingestion] Total chunks across all PDFs: {len(all_docs)}")
        return all_docs

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> list[str]:
        """
        Split text into overlapping chunks of self.chunk_size characters.
        Overlap preserves sentence context at chunk boundaries - critical
        for financial statements where a number's label may be on the
        previous line.
        """
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size

            # Prefer to break at a newline or space rather than mid-word
            if end < len(text):
                break_at = text.rfind("\n", start, end)
                if break_at == -1:
                    break_at = text.rfind(" ", start, end)
                if break_at != -1:
                    end = break_at

            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap  # slide back by overlap

        return [c for c in chunks if c]

    def _process_tables(
        self,
        tables: list,
        page_num: int,
        source_name: str,
        current_section: str,
    ) -> list[Document]:
        """Serialize extracted tables and wrap each as a Document."""
        docs = []
        for table_idx, table in enumerate(tables):
            if not table or len(table) < 2:
                continue

            serialized = table_to_text(table)
            if len(serialized.strip()) < 10:
                continue

            doc = Document(
                page_content=serialized,
                metadata={
                    "source":      source_name,
                    "page":        page_num,
                    "section":     current_section,
                    "chunk_index": table_idx,
                    "is_table":    True,
                    "char_count":  len(serialized),
                }
            )
            docs.append(doc)
        return docs

    def _pypdf_fallback(self, pdf_path: Path, page_num: int) -> Optional[str]:
        """Use pypdf to extract text from a single page (0-indexed internally)."""
        try:
            reader = PdfReader(str(pdf_path))
            page = reader.pages[page_num - 1]
            return page.extract_text() or ""
        except Exception:
            return ""
