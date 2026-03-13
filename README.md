# Agentic Financial Auditor

An AI agent that answers financial questions from SEC 10-K filings with **verified arithmetic** — it is architecturally impossible for the agent to hallucinate a number, because all math is delegated to a safe Python calculator and never performed by the LLM itself.

Built with **LangGraph · ChromaDB · OpenAI / Ollama · Python 3.11+**

---

## What problem does this solve?

Standard RAG (Retrieval-Augmented Generation) pipelines fail on financial documents in two predictable ways:

| Failure | What happens |
|---|---|
| **Math hallucination** | The LLM computes `169,148 / 383,285 × 100` in its head and returns `25.1%` instead of `44.13%` |
| **Multi-hop reasoning** | "Which of 5 companies had the highest revenue growth?" requires 5 retrievals + 5 calculations — naive RAG guesses from training data instead |

This system eliminates both by enforcing a strict tool-use loop:

1. The LLM is **only allowed to retrieve data and call calculator tools** — it cannot do arithmetic itself
2. Every number in the final answer is traced back to a specific document, page, and calculation step

---

## How it works

```
User Query
    │
    ▼
LangGraph ReAct Agent  ──  decides which tools to call
    │
    ├── retrieve_tables("gross profit", "apple_10k_2023")
    │       └── ChromaDB semantic search → returns the income statement table
    │
    ├── calculate_margin(169148, 383285)
    │       └── SafeExpressionEvaluator (AST-based) → "Result: 44.13%"
    │
    └── Final Answer: "Apple gross margin is 44.13% (FY2023, Item 8)"
```

The agent loops through **Thought → Action → Observation** cycles until it has all the data it needs, then produces a verified answer with a full audit trail.

---

## Dataset

5 companies · FY2023 · SEC 10-K filings (synthetic PDFs containing real reported figures)

| Company | Source ID | Fiscal Year End |
|---|---|---|
| Apple Inc. | `apple_10k_2023` | Sep 30, 2023 |
| Microsoft Corp. | `microsoft_10k_2023` | Jun 30, 2023 |
| Amazon.com Inc. | `amazon_10k_2023` | Dec 31, 2023 |
| Tesla Inc. | `tesla_10k_2023` | Dec 31, 2023 |
| Meta Platforms Inc. | `meta_10k_2023` | Dec 31, 2023 |

All monetary figures are in millions USD.

---

## Prerequisites

Make sure the following are installed before you begin:

- **Python 3.10 or higher** — check with `python3 --version`
- **Git** — check with `git --version`
- **One of the following LLM backends:**
  - [OpenAI API key](https://platform.openai.com/api-keys) *(recommended — better accuracy)*
  - [Ollama](https://ollama.com) *(free, runs locally — requires ~8 GB RAM for llama3.1)*

---

## Quick Start

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/financial-auditor.git
cd financial-auditor
```

### Step 2 — Run the setup script

```bash
bash setup.sh
```

This does everything in one shot:
- Creates a Python virtual environment (`venv/`)
- Installs all dependencies from `requirements.txt`
- Generates the synthetic 10-K PDFs into `data/pdfs/`
- Builds the ChromaDB vector store into `chroma_db/`

### Step 3 — Configure your LLM

```bash
# The setup script already created .env for you.
# Open it and fill in your chosen backend:
nano .env      # or open with any text editor
```

**Option A — OpenAI (recommended for best accuracy)**

```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...your_key_here...
OPENAI_MODEL=gpt-4o-mini
```

**Option B — Ollama (free, runs fully offline)**

```bash
# In a separate terminal — keep this running:
ollama serve
ollama pull llama3.1   # one-time download (~4.7 GB)
```

```
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1
```

### Step 4 — Activate the virtual environment

```bash
source venv/bin/activate
```

### Step 5 — Run the agent

```bash
python main.py
```

---

## Usage

### Interactive mode

```bash
python main.py
```

```
╔══════════════════════════════════════════════════════════╗
║         Agentic Financial Auditor  —  SEC 10-K           ║
║  Companies: AAPL · MSFT · AMZN · TSLA · META  (FY2023)  ║
╚══════════════════════════════════════════════════════════╝

  Query ›
```

### Single query (non-interactive)

```bash
python main.py --query "What is Microsoft's gross margin for FY2023?"
```

### Quiet mode (suppress reasoning trace)

```bash
python main.py --quiet
```

### Run the benchmark (15 ground-truth queries)

```bash
python main.py --eval              # all 15 queries
python main.py --eval --cat A     # Category A only
python main.py --eval --cat B     # Category B only
python main.py --eval --cat C     # Category C only
```

---

## Sample Queries and Expected Answers

These work reliably with both OpenAI and Ollama:

| Query | Expected Answer |
|---|---|
| What is Apple's gross margin for FY2023? | 44.13% |
| What is Microsoft's operating margin for FY2023? | 41.77% |
| What is Tesla's gross margin for FY2023? | 18.25% |
| What is Meta's net margin for FY2023? | 28.98% |
| What was Apple's revenue growth from 2022 to 2023? | −2.8% |
| What was Microsoft's revenue growth from 2022 to 2023? | +7.0% |
| What percentage of Apple's revenue came from Services in 2023? | 22.23% |

---

## Project Structure

```
financial_auditor/
│
├── main.py                        # CLI entry point
├── build_vectorstore.py           # Builds ChromaDB from PDFs (run once)
├── generate_synthetic_10k.py      # Generates the 5 synthetic 10-K PDFs
├── verify_setup.py                # Environment health check
├── setup.sh                       # One-shot setup script
│
├── test_calculator.py             # Unit tests — calculator tools
├── test_vectorstore.py            # Unit tests — vector store retrieval
├── test_agent.py                  # End-to-end agent tests (requires LLM)
│
├── src/
│   ├── agent/
│   │   └── auditor_agent.py       # ReAct agent, system prompt, tool wiring
│   ├── tools/
│   │   └── calculator.py          # AST-based safe arithmetic (no eval())
│   ├── vectorstore/
│   │   └── chroma_store.py        # ChromaDB wrapper with metadata filtering
│   ├── ingestion/
│   │   └── pdf_loader.py          # PDF extraction and chunking pipeline
│   └── evaluation/
│       └── benchmark.py           # 15-query benchmark with ground-truth scoring
│
├── data/pdfs/                     # Generated by setup.sh — not committed
├── chroma_db/                     # Generated by setup.sh — not committed
├── requirements.txt
├── .env.example                   # Safe template — copy to .env and fill in keys
└── .gitignore
```

---

## Available Tools

### Retrieval

| Tool | Use case |
|---|---|
| `retrieve_tables(query, company)` | Fetch numbers from income statements, balance sheets, segment tables |
| `retrieve_financial_data(query, company)` | Fetch narrative text from MD&A, business description, risk factors |

### Calculator

| Tool | Use case |
|---|---|
| `calculate(expression)` | Any arithmetic — `"(270046 / 36852)"` |
| `calculate_margin(profit, revenue)` | Margin percentage |
| `calculate_growth(current, previous)` | Year-over-year % change |
| `calculate_pct(part, whole)` | Part-of-whole percentage |

The `SafeExpressionEvaluator` is AST-based and whitelists only: digits, `+`, `-`, `*`, `/`, `(`, `)`. Function calls, attribute access, and imports all raise a `ValueError` — there is no `eval()` anywhere in this codebase.

---

## Benchmark

15 ground-truth queries scored across four metrics:

| Metric | Description |
|---|---|
| `numerical_accuracy` | Final answer within tolerance of ground truth value |
| `retrieval_compliance` | At least one `retrieve_*` tool was called |
| `calculator_compliance` | At least one `calculate_*` tool was called |
| `tool_order_correct` | Retrieval happened before calculation |

**Category A — Single-company calculations** (tests math hallucination prevention)
Apple, Microsoft, Tesla, Meta, Amazon margins

**Category B — Multi-metric within one filing** (multi-hop in a single document)
YoY revenue growth, segment revenue mix

**Category C — Cross-company comparisons** (multi-hop across documents)
Gross margin comparison, net income difference, combined revenue

---

## Running Tests

```bash
source venv/bin/activate

python test_calculator.py    # fast — no LLM required
python test_vectorstore.py   # fast — no LLM required
python test_agent.py         # slow — requires LLM backend running
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Agent framework | LangGraph `create_react_agent` |
| LLM — cloud | OpenAI `gpt-4o-mini` |
| LLM — local | Ollama `llama3.1` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (runs locally) |
| Vector database | ChromaDB (persisted to disk) |
| PDF extraction | pdfplumber + pypdf fallback |
| Safe arithmetic | Python `ast` module |
| PDF generation | ReportLab |

---

## Known Limitations

- **Local models (llama3.1 8B)** handle single-company queries well. Complex multi-step cross-company formulas may produce incorrect tool call arguments. For best accuracy on complex queries, use `LLM_PROVIDER=openai`.
- **Dataset is synthetic** — PDFs are generated from real reported figures but are not the original SEC filings. The pipeline is identical; swap any real 10-K PDF into `data/pdfs/` and re-run `build_vectorstore.py`.
- **Five companies only** — expanding to more filings requires adding entries to `generate_synthetic_10k.py` and rebuilding the vector store.

---

## Ollama Reference

```bash
ollama serve                  # start the inference server
ollama pull llama3.1          # download llama3.1 (~4.7 GB)
ollama pull qwen2.5:14b       # better tool-calling, ~8 GB
ollama list                   # list downloaded models
```

Models with strong native tool-calling support: `llama3.1`, `llama3.2`, `qwen2.5`, `mistral`.
