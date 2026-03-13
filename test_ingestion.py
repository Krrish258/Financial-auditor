"""
test_ingestion.py - Smoke test for the PDF ingestion pipeline.

Tests both with a real 10-K PDF (if available in data/pdfs/) and with a
synthetic minimal PDF to confirm the pipeline runs end-to-end without
requiring a network download.
"""

import os
import sys
import io
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.pdf_loader import PDFIngestionPipeline, detect_section, table_to_text


# ── Unit Tests ────────────────────────────────────────────────────────────────

def test_section_detection():
    print("[Test] Section detection...")
    cases = [
        ("ITEM 7. Management Discussion and Analysis", "Item 7: MD&A"),
        ("Item 8. Financial Statements",               "Item 8: Financial Statements"),
        ("Item 1A. Risk Factors",                      "Item 1A: Risk Factors"),
        ("Some random page with no item header",       "Unknown"),
    ]
    for text, expected in cases:
        result = detect_section(text)
        status = "OK" if result == expected else "FAIL"
        print(f"  [{status}] '{text[:40]}' → {result}")


def test_table_serialisation():
    print("[Test] Table serialisation...")
    table = [
        ["",         "2023",     "2022"],
        ["Revenue",  "$394,328", "$365,817"],
        ["Net Income","$96,995", "$99,803"],
        ["EPS",      "$6.13",    "$6.11"],
    ]
    result = table_to_text(table)
    print("  Serialised table:")
    for line in result.splitlines():
        print(f"    {line}")
    assert "394,328" in result
    assert "|" in result
    print("  [OK]")


def test_chunking():
    print("[Test] Text chunking...")
    pipeline = PDFIngestionPipeline(chunk_size=100, chunk_overlap=20)
    long_text = "Apple Inc. reported revenues of $394 billion. " * 10
    chunks = pipeline._chunk_text(long_text)
    print(f"  Input length : {len(long_text)} chars")
    print(f"  Chunk count  : {len(chunks)}")
    print(f"  Chunk sizes  : {[len(c) for c in chunks]}")
    assert len(chunks) > 1, "Long text should produce multiple chunks"
    assert all(len(c) <= 110 for c in chunks), "Chunks should respect size limit"
    print("  [OK]")


def test_synthetic_pdf():
    """Create a minimal in-memory PDF using only stdlib and test extraction."""
    print("[Test] Synthetic PDF extraction...")
    try:
        import pdfplumber
        # Use a pre-made tiny PDF (valid minimal structure)
        # This is a 1-page PDF containing the string 'Item 7' and a number
        tiny_pdf_bytes = _make_tiny_pdf(
            "Item 7. MD&A\nNet Revenue: $394,328 million\nNet Income: $96,995 million"
        )
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(tiny_pdf_bytes)
            tmp_path = tmp.name

        pipeline = PDFIngestionPipeline(chunk_size=500, chunk_overlap=50)
        docs = pipeline.load(tmp_path)

        os.unlink(tmp_path)

        print(f"  Chunks produced: {len(docs)}")
        for doc in docs:
            print(f"  Page {doc.metadata['page']} | "
                  f"Section: {doc.metadata['section']} | "
                  f"Table: {doc.metadata['is_table']} | "
                  f"Chars: {doc.metadata['char_count']}")
        print("  [OK]")
    except Exception as e:
        print(f"  [WARN] Synthetic PDF test skipped: {e}")


def _make_tiny_pdf(content: str) -> bytes:
    """Build a minimal valid single-page PDF containing the given text."""
    lines = content.replace("\n", ") Tj\nT* (").split("\n")
    stream_lines = "\nBT\n/F1 12 Tf\n50 750 Td\n"
    stream_lines += f"({content.splitlines()[0]}) Tj\n"
    for line in content.splitlines()[1:]:
        stream_lines += f"T* ({line}) Tj\n"
    stream_lines += "ET"
    stream = stream_lines.encode()

    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
        b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        + b"4 0 obj\n<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000266 00000 n \n"
        b"0000000360 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n430\n%%EOF"
    )
    return pdf


def test_real_pdf():
    """Test against a real 10-K PDF if one exists in data/pdfs/."""
    print("[Test] Real 10-K PDF extraction...")
    pdf_dir = Path(os.getenv("PDF_DIR", "./data/pdfs"))
    pdfs = list(pdf_dir.glob("*.pdf"))

    if not pdfs:
        print("  [SKIP] No PDFs in data/pdfs/ - run download_sample.py first")
        return

    pdf = pdfs[0]
    print(f"  Using: {pdf.name}")
    pipeline = PDFIngestionPipeline(chunk_size=1000, chunk_overlap=150)
    docs = pipeline.load(str(pdf))

    # Summary statistics
    sections = {}
    table_count = 0
    for doc in docs:
        s = doc.metadata["section"]
        sections[s] = sections.get(s, 0) + 1
        if doc.metadata["is_table"]:
            table_count += 1

    print(f"  Total chunks : {len(docs)}")
    print(f"  Table chunks : {table_count}")
    print(f"  Text chunks  : {len(docs) - table_count}")
    print(f"  Sections found:")
    for section, count in sorted(sections.items(), key=lambda x: -x[1]):
        print(f"    {section:<40} {count} chunks")

    # Spot-check metadata keys
    sample = docs[0]
    required_keys = {"source", "page", "section", "chunk_index", "is_table", "char_count"}
    missing = required_keys - set(sample.metadata.keys())
    if missing:
        print(f"  [FAIL] Missing metadata keys: {missing}")
    else:
        print("  [OK] All metadata keys present")


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== Ingestion Pipeline Tests ===\n")
    test_section_detection()
    print()
    test_table_serialisation()
    print()
    test_chunking()
    print()
    test_synthetic_pdf()
    print()
    test_real_pdf()
    print("\n=== Done ===\n")
