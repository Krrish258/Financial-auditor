"""
test_agent.py - End-to-end agent tests covering both research paper guarantees.

TEST QUERIES DESIGNED TO EXERCISE:
  (a) Math hallucination prevention  — requires calculator tool use
  (b) Multi-hop reasoning            — requires data from multiple pages/companies

Run:
    source venv/bin/activate
    python test_agent.py
"""

import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.agent.auditor_agent import FinancialAuditorAgent


def run_query(agent: FinancialAuditorAgent, question: str, test_name: str):
    print(f"\n{'#'*65}")
    print(f"  TEST: {test_name}")
    print(f"{'#'*65}")
    result = agent.query(question)

    # Audit: did agent use tools?
    tools_used = [s["tool"] for s in result["steps"]]
    calc_used  = any("calc" in t for t in tools_used)
    ret_used   = any("retrieve" in t for t in tools_used)

    print(f"\n  Tools called : {tools_used}")
    print(f"  Retrieval    : {'YES' if ret_used  else 'NO ← WARNING'}")
    print(f"  Calculator   : {'YES' if calc_used else 'NO (may be OK for simple lookups)'}")
    return result


if __name__ == "__main__":
    print("\n=== Agentic Financial Auditor — End-to-End Tests ===\n")

    agent = FinancialAuditorAgent(verbose=True).load()

    # ── Test 1: Single-company margin (math hallucination test) ───────────────
    # Correct answer: 169148 / 383285 * 100 = 44.13%
    run_query(
        agent,
        "What is Apple's gross margin percentage for fiscal year 2023?",
        "Single-company margin calculation"
    )

    # ── Test 2: YoY growth (math hallucination test) ──────────────────────────
    # Correct answer: (211915 - 198270) / 198270 * 100 = +6.89%
    run_query(
        agent,
        "By what percentage did Microsoft's revenue grow in fiscal year 2023 compared to 2022?",
        "Year-over-year revenue growth"
    )

    # ── Test 3: Cross-company comparison (multi-hop reasoning test) ───────────
    # Must retrieve from 5 different filings and compare
    run_query(
        agent,
        "Which company had the highest net income in 2023 — Apple, Microsoft, Amazon, Tesla, or Meta?",
        "Multi-hop cross-company comparison"
    )

    # ── Test 4: Multi-metric single company (multi-hop within one doc) ────────
    # Must retrieve revenue AND operating income then calculate
    run_query(
        agent,
        "What is Tesla's operating margin for 2023, and how does it compare to its 2022 operating margin?",
        "Multi-hop within single company"
    )

    print("\n=== Tests Complete ===\n")
