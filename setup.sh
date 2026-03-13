#!/usr/bin/env bash
# setup.sh — One-shot setup for the Agentic Financial Auditor
set -e

echo "=== Agentic Financial Auditor — Setup ==="
echo ""

# 1. Python version check
python3 --version || { echo "[Error] python3 not found."; exit 1; }

# 2. Create virtual environment
echo "[1/4] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
echo "[2/4] Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# 4. Copy env template if .env does not already exist
if [ ! -f .env ]; then
    cp .env.example .env
    echo "[3/4] Created .env from template — add your API key before running."
else
    echo "[3/4] .env already exists — skipping."
fi

# 5. Generate synthetic 10-K PDFs and build vector store
echo "[4/4] Generating PDFs and building vector store..."
python generate_synthetic_10k.py
python build_vectorstore.py

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Edit .env and set your OPENAI_API_KEY (or configure Ollama)"
echo "  2. Activate the venv:  source venv/bin/activate"
echo "  3. Run interactive mode:  python main.py"
echo "  4. Run benchmark eval:    python main.py --eval"
echo ""
