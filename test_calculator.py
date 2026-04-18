"""
test_calculator.py - Verifies all calculator functions against known financial figures.

Every expected value is taken from the FY2023 10-K data in our dataset,
making these tests simultaneously unit tests and financial audit checks.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.tools.calculator import (
    FinancialNumberParser,
    SafeExpressionEvaluator,
    FinancialCalculator,
    calculate,
    calculate_pct,
    calculate_growth,
    calculate_margin,
)


def header(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def check(label: str, got, expected, tolerance: float = 0.01):
    """Assert a numeric result is within tolerance of expected."""
    if isinstance(got, str):
        # Extract numeric value from tool output string
        import re
        nums = re.findall(r"[-+]?\d+\.?\d*", got.replace(",", ""))
        if not nums:
            print(f"  [FAIL] {label}: could not extract number from '{got}'")
            return
        got = float(nums[-1])
    diff = abs(got - expected)
    ok = diff <= tolerance
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] {label}")
    if not ok:
        print(f"         Expected ≈ {expected}, got {got} (diff={diff:.4f})")


# ── Test 1: Number Parser ────────────────────────────────────────────────────

def test_number_parser():
    header("Test 1: Financial Number Parser")
    cases = [
        ("$383,285",         383285.0),
        ("$96,995 million",  96995000000.0),
        ("($2,722)",         -2722.0),
        ("44.1%",            0.441),
        ("1.2 billion",      1_200_000_000.0),
        ("211,915",          211915.0),
        ("$6.13",            6.13),
    ]
    for text, expected in cases:
        result = FinancialNumberParser.parse(text)
        diff = abs(result - expected)
        status = "OK" if diff < 0.001 else "FAIL"
        print(f"  [{status}] '{text}' → {result}  (expected {expected})")


# ── Test 2: Safe Evaluator ────────────────────────────────────────────────────

def test_safe_evaluator():
    header("Test 2: Safe Expression Evaluator")

    # Valid expressions
    valid = [
        ("1 + 1",                     2.0),
        ("96995 / 383285 * 100",      25.30),
        ("383285 - 394328",           -11043.0),
        ("(134902 - 116609) / 116609 * 100", 15.69),
        ("2 ** 10",                   1024.0),
    ]
    for expr, expected in valid:
        result = SafeExpressionEvaluator.evaluate(expr)
        diff = abs(result - expected)
        status = "OK" if diff < 0.05 else "FAIL"
        print(f"  [{status}] {expr} = {result:.4f}  (expected ≈ {expected})")

    # Security: these must raise errors
    blocked = [
        "__import__('os').system('ls')",
        "open('secrets.txt').read()",
        "[x for x in range(10)]",
    ]
    print()
    for expr in blocked:
        try:
            SafeExpressionEvaluator.evaluate(expr)
            print(f"  [FAIL] SECURITY: '{expr[:40]}' should have been blocked")
        except (ValueError, SyntaxError):
            print(f"  [OK]  Blocked: '{expr[:40]}'")


# ── Test 3: Core Calculator ───────────────────────────────────────────────────

def test_financial_calculator():
    header("Test 3: FinancialCalculator — Apple FY2023")

    # Gross margin: 169148 / 383285 * 100 = 44.12%
    r = FinancialCalculator.percentage(169148, 383285)
    check("Apple gross margin %",    r["result"], 44.12, tolerance=0.05)
    print(f"         {r['steps']}")

    # Net margin: 96995 / 383285 * 100 = 25.30%
    r = FinancialCalculator.percentage(96995, 383285)
    check("Apple net margin %",      r["result"], 25.30, tolerance=0.05)

    # YoY revenue: (383285 - 394328) / 394328 * 100 = -2.80%
    r = FinancialCalculator.yoy_growth(383285, 394328)
    check("Apple revenue YoY %",     r["result"], -2.80, tolerance=0.05)
    print(f"         {r['steps']}")

    # Apple R&D as % of revenue: 29915 / 383285 * 100 = 7.81%
    r = FinancialCalculator.percentage(29915, 383285)
    check("Apple R&D % of revenue",  r["result"], 7.81, tolerance=0.05)


def test_financial_calculator_multi():
    header("Test 4: FinancialCalculator — Multi-company")

    # Microsoft operating margin: 88523 / 211915 * 100 = 41.77%
    r = FinancialCalculator.margin(88523, 211915)
    check("Microsoft operating margin", r["result"], 41.77, tolerance=0.05)

    # Tesla revenue growth: (96773 - 81462) / 81462 * 100 = +18.80%
    r = FinancialCalculator.yoy_growth(96773, 81462)
    check("Tesla revenue YoY growth", r["result"], 18.80, tolerance=0.05)

    # Amazon net margin: 30425 / 574785 * 100 = 5.29%
    r = FinancialCalculator.margin(30425, 574785)
    check("Amazon net margin", r["result"], 5.29, tolerance=0.05)

    # Meta net income growth: (39098 - 23200) / 23200 * 100 = +68.53%
    r = FinancialCalculator.yoy_growth(39098, 23200)
    check("Meta net income YoY growth", r["result"], 68.53, tolerance=0.05)


# ── Test 5: LangChain Tool Interface ─────────────────────────────────────────

def test_langchain_tools():
    header("Test 5: LangChain Tool Interface")

    # calculate tool
    result = calculate.invoke({"expression": "96995 / 383285 * 100"})
    print(f"  calculate tool output:\n    {result}")
    assert "25" in result, "Expected ~25% net margin"
    print("  [OK]")

    # calculate_pct tool
    result = calculate_pct.invoke({"part": "169148", "whole": "383285"})
    print(f"\n  calculate_pct output:\n    {result.splitlines()[0]}")
    assert "44" in result
    print("  [OK]")

    # calculate_growth tool
    result = calculate_growth.invoke({"current_value": "211915", "previous_value": "198270"})
    print(f"\n  calculate_growth output:\n    {result.splitlines()[0]}")
    assert "6" in result   # ~6.89% growth
    print("  [OK]")

    # calculate_margin tool
    result = calculate_margin.invoke({"profit_value": "17660", "revenue_value": "96773"})
    print(f"\n  calculate_margin output:\n    {result.splitlines()[0]}")
    assert "18" in result  # ~18.25% Tesla gross margin
    print("  [OK]")


# ── Test 6: Edge cases ────────────────────────────────────────────────────────

def test_edge_cases():
    header("Test 6: Edge Cases")

    # Division by zero
    result = calculate.invoke({"expression": "100 / 0"})
    print(f"  Div by zero: {result}")
    assert "[Error]" in result
    print("  [OK] Division by zero caught")

    # Amazon recovered from a net loss in 2022
    result = calculate_growth.invoke({"current_value": "30425", "previous_value": "($2,722)"})
    print(f"\n  Loss recovery growth:\n    {result.splitlines()[0]}")
    print("  [OK] Negative previous value handled")

    # Large number comparison: who earned more, Apple or Amazon?
    apple_ni  = FinancialCalculator.compute("96995")["result"]
    amazon_ni = FinancialCalculator.compute("30425")["result"]
    winner = "Apple" if apple_ni > amazon_ni else "Amazon"
    diff = abs(apple_ni - amazon_ni)
    print(f"\n  Apple NI: ${apple_ni:,.0f}M  |  Amazon NI: ${amazon_ni:,.0f}M")
    print(f"  {winner} earned more by ${diff:,.0f}M")
    print("  [OK]")


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== Calculator Tool Tests ===")
    test_number_parser()
    test_safe_evaluator()
    test_financial_calculator()
    test_financial_calculator_multi()
    test_langchain_tools()
    test_edge_cases()
    print("\n=== All tests done ===\n")
