"""
main.py - Interactive CLI for the Agentic Financial Auditor.

Usage:
    source venv/bin/activate
    python main.py                  # interactive mode
    python main.py --eval           # run full benchmark evaluation
    python main.py --eval --cat A   # run only category A queries
    python main.py --query "What is Apple gross margin?"  # single query

"""

import sys
import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agent.auditor_agent import FinancialAuditorAgent
from src.evaluation.benchmark import BenchmarkEvaluator, BENCHMARK

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         Agentic Financial Auditor  —  Global Filings     ║
║  Type a question, 'help', 'companies', or 'quit'         ║
╚══════════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
Available commands:
  help          show this message
  companies     list available companies and fiscal year ends
  quit / exit   exit the program

Example questions:
  What is Apple's gross margin for 2023?
  How much did Microsoft's revenue grow in 2023?
  Which company had the highest net income in 2023?
  What is Tesla's operating margin compared to 2022?
  What percentage of Apple's revenue came from Services?
  What is the combined revenue of Apple and Microsoft?
"""

def get_companies_text(agent: FinancialAuditorAgent) -> str:
    sources = agent._store.get_all_sources()
    if not sources:
        return "No documents found in knowledge base."
    text = "Available documents in the knowledge base:\n"
    for s in sources:
        text += f"  - {s}\n"
    text += "\nAll monetary values are typically in millions USD."
    return text


def run_interactive(agent: FinancialAuditorAgent):
    """Interactive REPL loop."""
    print(BANNER)

    while True:
        try:
            question = input("  Query › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye.")
            break

        if not question:
            continue

        cmd = question.lower()
        if cmd in ("quit", "exit", "q"):
            print("  Goodbye.")
            break
        elif cmd == "help":
            print(HELP_TEXT)
            continue
        elif cmd == "companies":
            print(get_companies_text(agent))
            continue

        agent.query(question)


def run_evaluation(agent: FinancialAuditorAgent, category: str = None):
    """Run the benchmark evaluation suite."""
    evaluator = BenchmarkEvaluator(agent)

    queries = BENCHMARK
    if category:
        queries = [q for q in BENCHMARK if q.category == category.upper()]
        if not queries:
            print(f"[Error] No queries for category '{category}'. Use A, B, or C.")
            return

    results = evaluator.run(queries, verbose=True)
    report  = evaluator.report(results)
    print(report)
    evaluator.save(results)


def run_single_query(agent: FinancialAuditorAgent, question: str):
    """Run a single query passed via --query flag."""
    agent.query(question)


def run_ingestion(agent: FinancialAuditorAgent, pdf_path: str):
    """Dynamically ingest a PDF file into the vector store using streaming batch mode."""
    from src.ingestion.pdf_loader import PDFIngestionPipeline
    path = Path(pdf_path)
    if not path.exists():
        print(f"[Error] File not found: {pdf_path}")
        return
    print(f"Ingesting {path.name} (streaming mode — 10 pages per batch)...")
    pipeline = PDFIngestionPipeline(chunk_size=1000, chunk_overlap=150)
    # Pass the store directly: chunks are flushed every 10 pages, never all in RAM at once
    pipeline.load(str(path), store=agent._store, batch_size=10)
    print(f"✓ Successfully ingested {path.name}!")


def main():
    parser = argparse.ArgumentParser(description="Agentic Financial Auditor")
    parser.add_argument("--eval",    action="store_true", help="Run benchmark evaluation")
    parser.add_argument("--cat",     type=str, default=None, help="Eval category: A, B, or C")
    parser.add_argument("--query",   type=str, default=None, help="Single question to ask")
    parser.add_argument("--quiet",   action="store_true",    help="Suppress verbose trace")
    parser.add_argument("--ingest",  type=str, default=None, help="Path to PDF to ingest dynamically")
    args = parser.parse_args()

    verbose = not args.quiet
    
    if args.ingest:
        agent = FinancialAuditorAgent(verbose=verbose)
        try:
            agent.load()
        except Exception:
            pass # DB wiped, normal behavior. Will build below.
            
        if os.path.exists(args.ingest):
            run_ingestion(agent, args.ingest)
    elif args.eval:
        agent = FinancialAuditorAgent(verbose=verbose).load()
        run_evaluation(agent, category=args.cat)
    elif args.query:
        agent = FinancialAuditorAgent(verbose=verbose).load()
        run_single_query(agent, args.query)
    else:
        agent = FinancialAuditorAgent(verbose=verbose).load()
        run_interactive(agent)


if __name__ == "__main__":
    main()
