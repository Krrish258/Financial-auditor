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
import gc
from pathlib import Path
from typing import Optional, List

import fitz          # PyMuPDF — C-based, memory-efficient page text extraction
import pdfplumber    # kept for geometric table detection only
from pypdf import PdfReader
from langchain_core.documents import Document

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


def detect_section(text: str) -> str:
    """
    Detect the 10-K item section of a chunk of text.
    """
    text_upper = text.upper()
    if "ITEM 7." in text_upper or "ITEM 7:" in text_upper:
        return "Item 7: MD&A"
    elif "ITEM 8." in text_upper or "ITEM 8:" in text_upper:
        return "Item 8: Financial Statements"
    elif "ITEM 1A." in text_upper or "ITEM 1A:" in text_upper:
        return "Item 1A: Risk Factors"
    return "Unknown"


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

    def __init__(self, chunk_size: int = 1500, chunk_overlap: int = 300):
        """Larger chunks and more overlap prevents financial table rows being split from their labels."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, pdf_path: str, store=None, batch_size: int = 10) -> list[Document]:
        """
        Main entry point. Loads a PDF and returns Document objects.

        Uses PyMuPDF (fitz) for memory-efficient text extraction, and pdfplumber
        for geometric table detection on pages that actually contain text tables.

        When `store` is provided, chunks are flushed to the vector store every
        `batch_size` pages rather than accumulated in RAM.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        source_name = pdf_path.stem
        documents: list[Document] = []

        print(f"[Ingestion] Loading: {pdf_path.name}")

        # Open with fitz for fast, low-memory page iteration
        fitz_doc = fitz.open(str(pdf_path))
        total_pages = len(fitz_doc)
        print(f"[Ingestion] Total pages: {total_pages}")

        batch: list[Document] = []
        total_table_chunks = 0
        total_chunks = 0
        current_section = "Unknown"

        for page_num in range(1, total_pages + 1):
            try:
                # ── Text extraction via PyMuPDF (fast, no RAM spike) ──────
                fitz_page = fitz_doc[page_num - 1]
                text = fitz_page.get_text("text")
                del fitz_page

                # Check if this page introduces a new section
                detected_section = detect_section(text)
                if detected_section != "Unknown":
                    current_section = detected_section

                # ── Table extraction via pdfplumber (only if page has text)
                tables = []
                if text and len(text.strip()) > 30:
                    try:
                        with pdfplumber.open(str(pdf_path)) as plumber_pdf:
                            plumber_page = plumber_pdf.pages[page_num - 1]
                            tables = plumber_page.extract_tables(
                                table_settings={"intersection_tolerance": 20, "join_tolerance": 20}
                            ) or []
                            plumber_page.flush_cache()
                    except Exception:
                        tables = []

                table_docs = self._process_tables(tables, page_num, source_name, current_section)
                batch.extend(table_docs)
                total_table_chunks += len(table_docs)

                # ── Text chunking ─────────────────────────────────────────
                if text and len(text.strip()) >= 20:
                    chunks = self._chunk_text(text)
                    for chunk_idx, chunk in enumerate(chunks):
                        batch.append(Document(
                            page_content=chunk,
                            metadata={
                                "source":      source_name,
                                "page":        page_num,
                                "total_pages": total_pages,
                                "chunk_index": chunk_idx,
                                "is_table":    False,
                                "section":     current_section,
                                "char_count":  len(chunk),
                            }
                        ))

            except Exception as e:
                print(f"[Ingestion] Skipping page {page_num}: {e}")

            # ── Streaming flush every batch_size pages ────────────────────
            if store is not None and page_num % batch_size == 0:
                total_chunks += len(batch)
                print(f"[Ingestion] Page {page_num}/{total_pages} — flushing {len(batch)} chunks...")
                if getattr(store, '_store', None) is None:
                    store.build(batch)
                else:
                    store.add_documents(batch)
                batch = []
                gc.collect()

        fitz_doc.close()

        # Flush remaining pages
        if batch:
            total_chunks += len(batch)
            if store is not None:
                print(f"[Ingestion] Final flush — {len(batch)} chunks...")
                if getattr(store, '_store', None) is None:
                    store.build(batch)
                else:
                    store.add_documents(batch)
            else:
                documents = batch

        if store is not None:
            print(f"[Ingestion] ✓ Complete. {total_chunks} total chunks "
                  f"({total_table_chunks} table chunks) written to store.")
            return []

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
            
            # Advance start by at least 1, avoiding infinite backwards loops
            next_start = end - self.chunk_overlap
            if next_start <= start:
                start += max(1, self.chunk_size - self.chunk_overlap)
            else:
                start = next_start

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
                    "chunk_index": table_idx,
                    "is_table":    True,
                    "section":     current_section,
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
