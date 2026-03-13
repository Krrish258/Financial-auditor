"""
verify_setup.py - Run this after installing requirements to confirm
all dependencies and the Ollama connection are working correctly.
"""

import sys


def check_python_version():
    version = sys.version_info
    assert version.major == 3 and version.minor >= 10, \
        f"Python 3.10+ required, found {version.major}.{version.minor}"
    print(f"  [OK] Python {version.major}.{version.minor}.{version.micro}")


def check_imports():
    imports = [
        ("langchain", "langchain"),
        ("langchain_community", "langchain-community"),
        ("langchain_chroma", "langchain-chroma"),
        ("langchain_ollama", "langchain-ollama"),
        ("chromadb", "chromadb"),
        ("sentence_transformers", "sentence-transformers"),
        ("pdfplumber", "pdfplumber"),
        ("pypdf", "pypdf"),
        ("dotenv", "python-dotenv"),
        ("numexpr", "numexpr"),
    ]
    for module, package in imports:
        try:
            __import__(module)
            print(f"  [OK] {package}")
        except ImportError:
            print(f"  [FAIL] {package} - run: pip install {package}")


def check_ollama():
    import urllib.request
    import json
    try:
        from dotenv import load_dotenv
        import os
        load_dotenv()
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.1")

        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read())
            available = [m["name"] for m in data.get("models", [])]

        if any(model in m for m in available):
            print(f"  [OK] Ollama running | model '{model}' available")
        else:
            print(f"  [WARN] Ollama running but '{model}' not pulled yet.")
            print(f"         Run: ollama pull {model}")
            print(f"         Available models: {available or 'none'}")
    except Exception as e:
        print(f"  [FAIL] Ollama not reachable at {base_url}")
        print(f"         Install from https://ollama.com then run: ollama serve")
        print(f"         Error: {e}")


def check_dirs():
    import os
    from dotenv import load_dotenv
    load_dotenv()
    dirs = [
        os.getenv("PDF_DIR", "./data/pdfs"),
        os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"  [OK] Directory ready: {d}")


if __name__ == "__main__":
    print("\n=== Agentic Financial Auditor - Setup Verification ===\n")

    print("[1] Python version:")
    check_python_version()

    print("\n[2] Package imports:")
    check_imports()

    print("\n[3] Ollama connection:")
    check_ollama()

    print("\n[4] Project directories:")
    check_dirs()

    print("\n=== Done. Fix any [FAIL] items before proceeding. ===\n")
