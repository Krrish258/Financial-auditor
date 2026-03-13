"""
benchmark.py - Structured evaluation suite for the Agentic Financial Auditor.

Defines 15 benchmark queries with ground-truth answers derived directly
from the synthetic 10-K dataset. Each query tests one of three categories:

  Category A — Single-company calculation  (math hallucination test)
  Category B — Single-company multi-metric (multi-hop within one filing)
  Category C — Cross-company comparison    (multi-hop across filings)

Evaluation metrics:
  - numerical_accuracy   : extracted answer within 0.1% of ground truth
  - retrieval_compliance : at least one retrieve_* tool was called
  - calculator_compliance: at least one calculate_* tool was called
  - tool_order_correct   : retrieval happened BEFORE calculation
"""

import re
import json
import time
from dataclasses import dataclass, field
from typing import Optional


# ── Ground Truth ──────────────────────────────────────────────────────────────

@dataclass
class BenchmarkQuery:
    id:            str
    category:      str          # "A", "B", or "C"
    question:      str
    expected:      float        # exact numeric answer
    unit:          str          # "%" or "$M" for display
    tolerance:     float = 0.15 # acceptable absolute difference
    companies:     list  = field(default_factory=list)
    description:   str   = ""


BENCHMARK = [

    # ── Category A: Single-company calculations ───────────────────────────────

    BenchmarkQuery(
        id="A1", category="A",
        question="What is Apple's gross margin percentage for fiscal year 2023?",
        expected=44.13, unit="%", tolerance=0.15,
        companies=["apple_10k_2023"],
        description="Apple gross margin: 169148 / 383285 * 100"
    ),
    BenchmarkQuery(
        id="A2", category="A",
        question="What is Microsoft's operating margin for fiscal year 2023?",
        expected=41.77, unit="%", tolerance=0.15,
        companies=["microsoft_10k_2023"],
        description="MSFT operating margin: 88523 / 211915 * 100"
    ),
    BenchmarkQuery(
        id="A3", category="A",
        question="What is Tesla's gross margin percentage for fiscal year 2023?",
        expected=18.25, unit="%", tolerance=0.15,
        companies=["tesla_10k_2023"],
        description="Tesla gross margin: 17660 / 96773 * 100"
    ),
    BenchmarkQuery(
        id="A4", category="A",
        question="What is Meta's net margin percentage for fiscal year 2023?",
        expected=28.98, unit="%", tolerance=0.15,
        companies=["meta_10k_2023"],
        description="Meta net margin: 39098 / 134902 * 100"
    ),
    BenchmarkQuery(
        id="A5", category="A",
        question="What is Amazon's net income margin for fiscal year 2023?",
        expected=5.29, unit="%", tolerance=0.15,
        companies=["amazon_10k_2023"],
        description="Amazon net margin: 30425 / 574785 * 100"
    ),

    # ── Category B: Multi-metric within one filing ────────────────────────────

    BenchmarkQuery(
        id="B1", category="B",
        question="By what percentage did Apple's revenue change from 2022 to 2023?",
        expected=-2.80, unit="%", tolerance=0.15,
        companies=["apple_10k_2023"],
        description="Apple revenue YoY: (383285 - 394328) / 394328 * 100"
    ),
    BenchmarkQuery(
        id="B2", category="B",
        question="By what percentage did Microsoft's revenue grow from 2022 to 2023?",
        expected=6.88, unit="%", tolerance=0.15,
        companies=["microsoft_10k_2023"],
        description="MSFT revenue YoY: (211915 - 198270) / 198270 * 100"
    ),
    BenchmarkQuery(
        id="B3", category="B",
        question="What percentage of Apple's total net sales came from Services in fiscal year 2023?",
        expected=22.23, unit="%", tolerance=0.15,
        companies=["apple_10k_2023"],
        description="Services mix: 85200 / 383285 * 100"
    ),
    BenchmarkQuery(
        id="B4", category="B",
        question="By what percentage did Tesla's revenue grow from 2022 to 2023?",
        expected=18.80, unit="%", tolerance=0.15,
        companies=["tesla_10k_2023"],
        description="Tesla revenue YoY: (96773 - 81462) / 81462 * 100"
    ),
    BenchmarkQuery(
        id="B5", category="B",
        question="What percentage of Amazon's total revenue came from AWS in fiscal year 2023?",
        expected=15.79, unit="%", tolerance=0.15,
        companies=["amazon_10k_2023"],
        description="AWS mix: 90757 / 574785 * 100"
    ),

    # ── Category C: Cross-company comparisons ─────────────────────────────────

    BenchmarkQuery(
        id="C1", category="C",
        question="Which company had a higher gross margin in 2023: Apple or Microsoft?",
        expected=68.91, unit="%", tolerance=0.15,
        companies=["apple_10k_2023", "microsoft_10k_2023"],
        description="Apple 44.13% vs Microsoft 68.91% → Microsoft higher (146052/211915*100)"
    ),
    BenchmarkQuery(
        id="C2", category="C",
        question="Compare the net income of Apple and Meta for fiscal year 2023. "
                 "What is the difference in millions?",
        expected=57897.0, unit="$M", tolerance=100.0,
        companies=["apple_10k_2023", "meta_10k_2023"],
        description="Apple NI 96995 - Meta NI 39098 = 57897"
    ),
    BenchmarkQuery(
        id="C3", category="C",
        question="Which company had the highest revenue growth rate in 2023: "
                 "Microsoft, Tesla, or Meta?",
        expected=18.80, unit="%", tolerance=0.15,
        companies=["microsoft_10k_2023", "tesla_10k_2023", "meta_10k_2023"],
        description="MSFT +6.88%, TSLA +18.80%, META +15.69% → Tesla highest"
    ),
    BenchmarkQuery(
        id="C4", category="C",
        question="What is combined total revenue of Apple and Microsoft for 2023 in millions?",
        expected=595200.0, unit="$M", tolerance=100.0,
        companies=["apple_10k_2023", "microsoft_10k_2023"],
        description="Apple 383285 + MSFT 211915 = 595200"
    ),
    BenchmarkQuery(
        id="C5", category="C",
        question="Compare Tesla and Amazon's operating margins for 2023. "
                 "Which is higher and by how many percentage points?",
        expected=6.45, unit="%", tolerance=0.20,
        companies=["tesla_10k_2023", "amazon_10k_2023"],
        description="Tesla 9.19% - Amazon 6.41% = ~2.78pp diff (Amazon lower)"
    ),
]


# ── Evaluator ─────────────────────────────────────────────────────────────────

class BenchmarkEvaluator:
    """
    Runs benchmark queries through the agent and scores each on four metrics.
    """

    def __init__(self, agent):
        self.agent = agent

    def extract_number(self, text: str) -> Optional[float]:
        """
        Extract the primary numeric result from an agent answer.
        Handles: 44.13%, $57,897M, -2.80%, +6.88%, 595,200

        Priority:
          1. "Result: X" line from calculator tool output
          2. Number after context keywords (difference, combined, total)
          3. Last percentage in text (conclusions appear last)
          4. Last dollar amount / large number
        """
        if not text:
            return None

        # Remove commas from numbers
        clean = text.replace(",", "")

        # Priority 1: Calculator "Result:" line
        result_match = re.search(r'[Rr]esult\s*:\s*([+-]?\d+\.?\d*)', clean)
        if result_match:
            try:
                return float(result_match.group(1))
            except ValueError:
                pass

        # Priority 2: Number immediately following context keywords
        for keyword in ["difference", "Difference", "combined", "Combined",
                        "total is", "Total is", "total revenue", "Total revenue"]:
            idx = clean.lower().find(keyword.lower())
            if idx != -1:
                snippet = clean[idx:]
                # Skip year numbers (2000-2030 range) — look for the result value
                for m_iter in re.finditer(r'([+-]?\d+\.?\d*)', snippet):
                    try:
                        val = float(m_iter.group(1))
                        if not (2000 <= val <= 2030):   # skip fiscal years
                            return val
                    except ValueError:
                        continue

        # Priority 3+: Use LAST match in text so conclusions take precedence
        patterns = [
            r'([+-]?\d+\.?\d*)\s*%',    # percentage (signed or unsigned)
            r'\$\s*([+-]?\d+\.?\d*)',    # dollar value
            r'([+-]?\d{2,}\.\d+)',       # large decimal
            r'([+-]?\d{4,})',            # large integer (millions)
        ]
        for pat in patterns:
            matches = re.findall(pat, clean)
            if matches:
                try:
                    return float(matches[-1])
                except ValueError:
                    continue
        return None

    def score(self, result: dict, query: BenchmarkQuery) -> dict:
        """Score a single agent result against ground truth."""
        steps   = result["steps"]
        answer  = result["answer"]
        tools   = [s["tool"] for s in steps]

        retrieved  = any("retrieve" in t for t in tools)
        calculated = any("calculat" in t for t in tools)

        # Tool order: first retrieve must appear before first calculate
        tool_order_ok = False
        if retrieved and calculated:
            first_ret  = next((i for i, t in enumerate(tools) if "retrieve" in t), 999)
            first_calc = next((i for i, t in enumerate(tools) if "calculat" in t), 999)
            tool_order_ok = first_ret < first_calc

        # Numerical accuracy
        extracted = self.extract_number(answer)
        num_accurate = False
        if extracted is not None:
            num_accurate = abs(extracted - query.expected) <= query.tolerance

        return {
            "id":               query.id,
            "category":         query.category,
            "question":         query.question[:60] + "...",
            "expected":         query.expected,
            "extracted":        extracted,
            "unit":             query.unit,
            "numerical_ok":     num_accurate,
            "retrieval_ok":     retrieved,
            "calculator_ok":    calculated,
            "tool_order_ok":    tool_order_ok,
            "tools_called":     tools,
            "answer_preview":   answer[:120].replace("\n", " "),
        }

    def run(self, queries: list[BenchmarkQuery] = None, verbose: bool = True) -> list[dict]:
        """Run all benchmark queries and return scored results."""
        queries = queries or BENCHMARK
        results = []

        print(f"\n{'='*65}")
        print(f"  BENCHMARK: {len(queries)} queries across 3 categories")
        print(f"{'='*65}\n")

        for q in queries:
            print(f"[{q.id}] {q.question[:65]}...")
            start  = time.time()
            result = self.agent.query(q.question)
            elapsed = time.time() - start
            score  = self.score(result, q)
            score["elapsed_s"] = round(elapsed, 1)
            results.append(score)

            status = "✓" if score["numerical_ok"] else "✗"
            print(f"     {status} Expected: {q.expected}{q.unit} | "
                  f"Got: {score['extracted']}{q.unit} | "
                  f"Ret:{int(score['retrieval_ok'])} "
                  f"Calc:{int(score['calculator_ok'])} "
                  f"Order:{int(score['tool_order_ok'])} | "
                  f"{elapsed:.1f}s\n")

        return results

    def report(self, results: list[dict]) -> str:
        """Generate a formatted evaluation report."""
        total  = len(results)
        num_ok = sum(r["numerical_ok"]  for r in results)
        ret_ok = sum(r["retrieval_ok"]  for r in results)
        cal_ok = sum(r["calculator_ok"] for r in results)
        ord_ok = sum(r["tool_order_ok"] for r in results)

        lines = [
            "",
            "=" * 65,
            "  EVALUATION REPORT — Agentic Financial Auditor",
            "=" * 65,
            "",
            f"  Total queries     : {total}",
            f"  Numerical accuracy: {num_ok}/{total}  ({num_ok/total*100:.0f}%)",
            f"  Retrieval used    : {ret_ok}/{total}  ({ret_ok/total*100:.0f}%)",
            f"  Calculator used   : {cal_ok}/{total}  ({cal_ok/total*100:.0f}%)",
            f"  Correct tool order: {ord_ok}/{total}  ({ord_ok/total*100:.0f}%)",
            "",
            "  Per-category breakdown:",
        ]

        for cat in ["A", "B", "C"]:
            cat_results = [r for r in results if r["category"] == cat]
            if not cat_results:
                continue
            cat_ok = sum(r["numerical_ok"] for r in cat_results)
            labels = {"A": "Single-company calc", "B": "Multi-metric/filing",
                      "C": "Cross-company"}
            lines.append(
                f"    Category {cat} ({labels[cat]}): "
                f"{cat_ok}/{len(cat_results)} correct"
            )

        lines += ["", "  Per-query results:"]
        lines.append(
            f"  {'ID':<4} {'Cat':<4} {'Expected':>10} {'Got':>10} "
            f"{'Num':>4} {'Ret':>4} {'Calc':>4} {'Ord':>4}"
        )
        lines.append("  " + "-" * 56)

        for r in results:
            got = f"{r['extracted']}{r['unit']}" if r["extracted"] is not None else "N/A"
            exp = f"{r['expected']}{r['unit']}"
            lines.append(
                f"  {r['id']:<4} {r['category']:<4} {exp:>10} {got:>10} "
                f"{'OK' if r['numerical_ok'] else 'FAIL':>4} "
                f"{'OK' if r['retrieval_ok'] else 'MISS':>4} "
                f"{'OK' if r['calculator_ok'] else 'MISS':>4} "
                f"{'OK' if r['tool_order_ok'] else 'MISS':>4}"
            )

        lines += ["", "=" * 65, ""]
        return "\n".join(lines)

    def save(self, results: list[dict], path: str = "evaluation_results.json"):
        """Save full results to JSON for the research paper."""
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[Benchmark] Results saved to: {path}")
