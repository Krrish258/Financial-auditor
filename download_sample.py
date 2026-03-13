"""
download_sample.py - Obtains a real SEC 10-K PDF for testing the pipeline.

WHY AUTO-DOWNLOAD FAILS:
  Major companies (Apple, Tesla, Microsoft) submit 10-Ks to SEC EDGAR as
  XBRL-tagged HTML, not PDF. Their investor-relations PDFs are hosted on
  separate CDNs with authentication or frequently-changing URLs.

RECOMMENDED MANUAL STEPS (takes ~30 seconds):
  1. Open: https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany
              &CIK=0000320193&type=10-K&dateb=&owner=include&count=5
  2. Click the most recent 10-K filing link
  3. On the filing index page, click the primary .htm document
  4. In your browser: File → Print → Save as PDF
  5. Save to:  financial_auditor/data/pdfs/apple_10k_2023.pdf

  OR use any 10-K PDF you already have - place it in data/pdfs/

AUTOMATED ALTERNATIVE (macOS - uses built-in webkit renderer):
  Run the function below to download and convert via wkhtmltopdf if installed.
"""

import os
import subprocess
import urllib.request
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

SEC_HEADERS = {
    "User-Agent": "FinancialAuditorResearch research@university.edu",
    "Accept-Encoding": "identity",
}

# Apple 10-K 2023 EDGAR HTML (confirmed working as of 2024)
APPLE_10K_HTML_URL = (
    "https://www.sec.gov/Archives/edgar/data/320193/"
    "000032019323000106/aapl-20230930.htm"
)
DEST_PDF = "data/pdfs/apple_10k_2023.pdf"


def download_html(url: str, dest_html: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers=SEC_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp, \
             open(dest_html, "wb") as f:
            data = resp.read()
            # Handle gzip encoding
            if resp.headers.get("Content-Encoding") == "gzip" or data[:2] == b'\x1f\x8b':
                import gzip
                data = gzip.decompress(data)
            f.write(data)
        print(f"  [OK] Downloaded HTML ({dest_html.stat().st_size:,} bytes)")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False


def html_to_pdf_wkhtmltopdf(html_path: Path, pdf_path: Path) -> bool:
    """Convert HTML to PDF using wkhtmltopdf (install: brew install wkhtmltopdf)."""
    try:
        result = subprocess.run(
            ["wkhtmltopdf", "--quiet", str(html_path), str(pdf_path)],
            capture_output=True, timeout=120
        )
        if result.returncode == 0 and pdf_path.exists():
            print(f"  [OK] PDF created ({pdf_path.stat().st_size:,} bytes)")
            return True
        print(f"  [FAIL] wkhtmltopdf error: {result.stderr.decode()[:200]}")
        return False
    except FileNotFoundError:
        print("  [SKIP] wkhtmltopdf not installed (brew install wkhtmltopdf)")
        return False
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False


def html_to_pdf_cupsfilter(html_path: Path, pdf_path: Path) -> bool:
    """macOS built-in: convert HTML to PDF via CUPS (no install needed)."""
    try:
        result = subprocess.run(
            ["cupsfilter", "-m", "application/pdf", str(html_path)],
            capture_output=True, timeout=60
        )
        if result.returncode == 0 and result.stdout:
            pdf_path.write_bytes(result.stdout)
            print(f"  [OK] PDF created via cupsfilter ({pdf_path.stat().st_size:,} bytes)")
            return True
        return False
    except Exception:
        return False


if __name__ == "__main__":
    pdf_dir = Path(os.getenv("PDF_DIR", "./data/pdfs"))
    pdf_dir.mkdir(parents=True, exist_ok=True)
    html_path = pdf_dir / "apple_10k_2023.html"
    pdf_path  = pdf_dir / "apple_10k_2023.pdf"

    print("\n=== SEC 10-K PDF Acquisition ===\n")

    if pdf_path.exists() and pdf_path.stat().st_size > 100_000:
        print(f"  [SKIP] {pdf_path.name} already exists ({pdf_path.stat().st_size:,} bytes)")
    else:
        print("[Step 1] Downloading Apple 10-K HTML from SEC EDGAR...")
        ok = download_html(APPLE_10K_HTML_URL, html_path)

        if ok:
            print("\n[Step 2] Converting HTML → PDF...")
            success = html_to_pdf_wkhtmltopdf(html_path, pdf_path)
            if not success:
                success = html_to_pdf_cupsfilter(html_path, pdf_path)
            if not success:
                print("\n  [INFO] Automated conversion unavailable.")
                print("  Manual option A (browser print-to-PDF):")
                print(f"    Open file://{html_path.resolve()} in Safari/Chrome → Print → Save as PDF")
                print(f"    Save to: {pdf_path.resolve()}")
                print("\n  Manual option B (install wkhtmltopdf):")
                print("    brew install wkhtmltopdf")
                print("    Then re-run this script.")

            # Clean up HTML if PDF was created
            if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
                html_path.unlink(missing_ok=True)

    print("\nCurrent files in data/pdfs/:")
    for f in sorted(pdf_dir.iterdir()):
        print(f"  {f.name:<40} {f.stat().st_size:>12,} bytes")
