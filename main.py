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
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agent.auditor_agent import FinancialAuditorAgent
from src.evaluation.benchmark import BenchmarkEvaluator, BENCHMARK

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         Agentic Financial Auditor  —  SEC 10-K           ║
║  Companies: AAPL · MSFT · AMZN · TSLA · META  (FY2023)  ║
║  Type a question, 'help', or 'quit' to exit              ║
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

COMPANIES = """
Available companies in the knowledge base:
  apple_10k_2023      Apple Inc. (AAPL)        FY ended Sep 30 2023
  microsoft_10k_2023  Microsoft Corp (MSFT)    FY ended Jun 30 2023
  amazon_10k_2023     Amazon.com Inc. (AMZN)   FY ended Dec 31 2023
  tesla_10k_2023      Tesla Inc. (TSLA)         FY ended Dec 31 2023
  meta_10k_2023       Meta Platforms (META)     FY ended Dec 31 2023

All monetary values are in millions USD.
"""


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
            print(COMPANIES)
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


def main():
    parser = argparse.ArgumentParser(description="Agentic Financial Auditor")
    parser.add_argument("--eval",    action="store_true", help="Run benchmark evaluation")
    parser.add_argument("--cat",     type=str, default=None, help="Eval category: A, B, or C")
    parser.add_argument("--query",   type=str, default=None, help="Single question to ask")
    parser.add_argument("--quiet",   action="store_true",    help="Suppress verbose trace")
    args = parser.parse_args()

    verbose = not args.quiet
    agent = FinancialAuditorAgent(verbose=verbose).load()

    if args.eval:
        run_evaluation(agent, category=args.cat)
    elif args.query:
        run_single_query(agent, args.query)
    else:
        run_interactive(agent)


if __name__ == "__main__":
    main()
