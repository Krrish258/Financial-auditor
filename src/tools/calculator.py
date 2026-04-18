"""
calculator.py - Verified arithmetic tool for the Financial Auditor agent.

RESEARCH PAPER MOTIVATION:
  Standard LLMs hallucinate arithmetic. When asked "what is 96995 / 383285 * 100"
  an LLM may return 25.1% instead of the correct 25.3%. For a financial auditor
  this is unacceptable. This tool forces ALL calculations through Python's math
  engine, guaranteeing exact results.

DESIGN:
  1. FinancialNumberParser  — strips $, commas, "million", "()" negatives, %
  2. SafeExpressionEvaluator — evaluates math using Python ast (no eval(), no
                               code injection possible)
  3. FinancialCalculator    — orchestrates parsing + evaluation, returns a
                              structured audit trail
  4. Four LangChain @tool functions the agent can call:
       - calculate          : evaluate any arithmetic expression
       - calculate_pct      : (part / whole) * 100
       - calculate_growth   : YoY % change
       - calculate_margin   : gross/operating/net margin %
"""

import ast
import re
import operator
from typing import Union
from langchain_core.tools import tool


# ── 1. Financial Number Parser ────────────────────────────────────────────────

class FinancialNumberParser:
    """
    Converts financial text representations into plain floats.

    Handles:
      "$394,328"          → 394328.0
      "$394,328 million"  → 394328.0   (unit preserved as-is, caller decides scale)
      "($2,722)"          → -2722.0    (accounting parentheses = negative)
      "44.1%"             → 0.441      (percentage → decimal, for use in multiply)
      "1.2 billion"       → 1200.0     (scaled to millions for consistency)
      "383,285"           → 383285.0
    """

    # Multipliers when a unit word appears in the string
    _UNIT_SCALE = {
        "trillion": 1_000_000_000_000.0,
        "billion":  1_000_000_000.0,
        "million":  1_000_000.0,
        "thousand": 1_000.0,
    }

    @classmethod
    def parse(cls, text: str) -> float:
        """Parse a single financial number string into a float."""
        original = text
        text = str(text).strip()

        # Accounting negative: ($3,000) → -3000
        is_negative = text.startswith("(") and text.endswith(")")
        if is_negative:
            text = text[1:-1]

        # Strip currency symbols
        text = text.replace("$", "").replace("€", "").replace("£", "").strip()

        # Detect and strip percentage sign — caller must handle via context
        is_percent = text.endswith("%")
        if is_percent:
            text = text[:-1].strip()

        # Detect unit words
        scale = 1.0
        for unit, multiplier in cls._UNIT_SCALE.items():
            if unit in text.lower():
                scale = multiplier
                text = re.sub(unit, "", text, flags=re.IGNORECASE).strip()
                break

        # Remove thousands separators
        text = text.replace(",", "").strip()

        try:
            value = float(text)
        except ValueError:
            raise ValueError(
                f"Cannot parse '{original}' as a financial number. "
                "Provide a clean numeric string like '$394,328' or '96,995 million'."
            )

        value *= scale

        if is_percent:
            value /= 100.0          # convert percentage to decimal ratio

        return -value if is_negative else value


# ── 2. Safe Expression Evaluator ─────────────────────────────────────────────

class SafeExpressionEvaluator:
    """
    Evaluates arithmetic expressions using Python's AST — never uses eval().

    Only the following node types are permitted:
      Numbers, BinaryOp (+, -, *, /, **, %), UnaryOp (-, +), parentheses.

    Any attempt to call functions, access attributes, or import modules
    raises a ValueError, making this safe to use with untrusted LLM output.
    """

    _ALLOWED_OPS = {
        ast.Add:  operator.add,
        ast.Sub:  operator.sub,
        ast.Mult: operator.mul,
        ast.Div:  operator.truediv,
        ast.Pow:  operator.pow,
        ast.Mod:  operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    _ALLOWED_UNARY = {
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    @classmethod
    def evaluate(cls, expression: str) -> float:
        """Safely evaluate a mathematical expression string."""
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError as e:
            raise ValueError(f"Invalid expression syntax: '{expression}' — {e}")
        return cls._eval_node(tree.body)

    @classmethod
    def _eval_node(cls, node):
        if isinstance(node, ast.Constant):          # numbers
            if not isinstance(node.value, (int, float)):
                raise ValueError(f"Non-numeric constant: {node.value!r}")
            return float(node.value)

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in cls._ALLOWED_OPS:
                raise ValueError(f"Operator not allowed: {op_type.__name__}")
            left  = cls._eval_node(node.left)
            right = cls._eval_node(node.right)
            if op_type is ast.Div and right == 0:
                raise ZeroDivisionError("Division by zero in expression.")
            return cls._ALLOWED_OPS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in cls._ALLOWED_UNARY:
                raise ValueError(f"Unary operator not allowed: {op_type.__name__}")
            return cls._ALLOWED_UNARY[op_type](cls._eval_node(node.operand))

        raise ValueError(
            f"Unsafe expression node type: {type(node).__name__}. "
            "Only arithmetic operations are permitted."
        )


# ── 3. Financial Calculator ───────────────────────────────────────────────────

class FinancialCalculator:
    """
    Orchestrates number parsing and safe evaluation.
    Returns a structured audit trail for each calculation.
    """

    @staticmethod
    def _fmt(value: float) -> str:
        """Format a number for display: commas, max 4 decimal places."""
        if value == int(value):
            return f"{int(value):,}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")

    @classmethod
    def compute(cls, expression: str) -> dict:
        """
        Evaluate an arithmetic expression and return a full audit trail.

        Accepts expressions with financial number formats mixed in:
          "96995 / 383285 * 100"
          "169148 / 383285 * 100"

        Returns a dict with keys:
          expression, result, formatted_result, steps
        """
        # Clean up common LLM formatting artefacts
        cleaned = expression.strip()
        cleaned = re.sub(r"\s+", " ", cleaned)

        # Tokenize around math operators and brackets to parse individual numbers
        # This allows replacing "$3,000 million" with "3000000000.0" safely inside the eval
        token_pattern = r'(\+|-|\*|/|\*\*|%|\(|\))'
        tokens = re.split(token_pattern, cleaned)
        
        parsed_tokens = []
        for token in tokens:
            token_strip = token.strip()
            if not token_strip:
                continue
            if token_strip in ('+', '-', '*', '/', '**', '%', '(', ')'):
                parsed_tokens.append(token_strip)
            else:
                try:
                    # Attempt to parse as a financial number
                    val = FinancialNumberParser.parse(token_strip)
                    parsed_tokens.append(str(val))
                except ValueError:
                    # If it can't parse, just leave it (eval might catch the error later)
                    parsed_tokens.append(token_strip)

        cleaned_parsed = " ".join(parsed_tokens)

        result = SafeExpressionEvaluator.evaluate(cleaned_parsed)

        return {
            "expression":        cleaned,
            "result":            result,
            "formatted_result":  cls._fmt(result),
            "steps":             f"{cleaned} = {cls._fmt(result)}",
        }

    @classmethod
    def percentage(cls, part: float, whole: float) -> dict:
        """Calculate what percentage `part` is of `whole`."""
        if whole == 0:
            raise ZeroDivisionError("Whole value cannot be zero.")
        result = (part / whole) * 100
        return {
            "expression":       f"({cls._fmt(part)} / {cls._fmt(whole)}) × 100",
            "result":           result,
            "formatted_result": f"{result:.2f}%",
            "steps": (
                f"Step 1: {cls._fmt(part)} ÷ {cls._fmt(whole)} "
                f"= {part/whole:.6f}\n"
                f"Step 2: {part/whole:.6f} × 100 = {result:.4f}%\n"
                f"Result: {result:.2f}%"
            ),
        }

    @classmethod
    def yoy_growth(cls, current: float, previous: float) -> dict:
        """Calculate year-over-year percentage change."""
        if previous == 0:
            raise ZeroDivisionError("Previous year value cannot be zero.")
        change = current - previous
        result = (change / abs(previous)) * 100
        direction = "increase" if result >= 0 else "decrease"
        return {
            "expression":       f"(({cls._fmt(current)} - {cls._fmt(previous)}) / |{cls._fmt(previous)}|) × 100",
            "result":           result,
            "formatted_result": f"{result:+.2f}%",
            "steps": (
                f"Step 1: {cls._fmt(current)} - {cls._fmt(previous)} "
                f"= {cls._fmt(change)} (absolute change)\n"
                f"Step 2: {cls._fmt(change)} ÷ {cls._fmt(abs(previous))} "
                f"= {change/abs(previous):.6f}\n"
                f"Step 3: {change/abs(previous):.6f} × 100 = {result:.4f}%\n"
                f"Result: {result:+.2f}% {direction}"
            ),
        }

    @classmethod
    def margin(cls, profit: float, revenue: float) -> dict:
        """Calculate a margin percentage (gross/operating/net)."""
        return cls.percentage(profit, revenue)


# ── 4. LangChain Tool Wrappers ────────────────────────────────────────────────
# These are the functions the LangChain agent directly calls.
# Input is always a plain string to match LangChain's tool interface.

@tool
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the exact result.

    Use this tool for ANY arithmetic — never compute numbers mentally.
    Handles standard math operators: +, -, *, /, ** (power), % (modulo).

    Input format: a clean arithmetic expression using plain numbers.
    Strip all currency symbols, commas, and unit words before calling.

    Examples:
      "96995 / 383285 * 100"     → 25.30%  (net margin)
      "383285 - 394328"          → -11043   (revenue change)
      "169148 / 383285 * 100"    → 44.12%  (gross margin)
      "(134902 - 116609) / 116609 * 100"  → 15.69%  (YoY growth)
    """
    try:
        output = FinancialCalculator.compute(expression)
        return (
            f"Expression : {output['expression']}\n"
            f"Result     : {output['formatted_result']}"
        )
    except ZeroDivisionError as e:
        return f"[Error] Division by zero: {e}"
    except Exception as e:
        return f"[Error] Could not evaluate '{expression}': {e}"


@tool
def calculate_pct(part: str, whole: str) -> str:
    """
    Calculate what percentage one financial value is of another.

    Use this for margin %, revenue mix %, segment share, etc.
    Provide raw numbers only — no $ signs or commas.

    Args:
        part  : the numerator value (e.g. "96995" for net income)
        whole : the denominator value (e.g. "383285" for total revenue)

    Examples:
        part="96995",  whole="383285"  → 25.30%  (net margin)
        part="169148", whole="383285"  → 44.12%  (gross margin)
        part="85200",  whole="383285"  → 22.23%  (services revenue mix)
    """
    try:
        p = FinancialNumberParser.parse(part)
        w = FinancialNumberParser.parse(whole)
        output = FinancialCalculator.percentage(p, w)
        return (
            f"Calculation : {output['expression']}\n"
            f"Steps       :\n{output['steps']}"
        )
    except ZeroDivisionError as e:
        return f"[Error] {e}"
    except Exception as e:
        return f"[Error] Could not calculate percentage: {e}"


@tool
def calculate_growth(current_value: str, previous_value: str) -> str:
    """
    Calculate the year-over-year percentage growth between two values.

    Use this to compute revenue growth, profit growth, or any YoY change.
    Provide raw numbers without $ or commas.

    Args:
        current_value  : value in the more recent period (e.g. "211915")
        previous_value : value in the earlier period    (e.g. "198270")

    Examples:
        current="211915", previous="198270"  → +6.89% (MSFT revenue growth)
        current="96773",  previous="81462"   → +18.80% (TSLA revenue growth)
        current="30425",  previous="-2722"   → recovering from loss
    """
    try:
        curr = FinancialNumberParser.parse(current_value)
        prev = FinancialNumberParser.parse(previous_value)
        output = FinancialCalculator.yoy_growth(curr, prev)
        return (
            f"Calculation : {output['expression']}\n"
            f"Steps       :\n{output['steps']}"
        )
    except ZeroDivisionError as e:
        return f"[Error] {e}"
    except Exception as e:
        return f"[Error] Could not calculate growth: {e}"


@tool
def calculate_margin(profit_value: str, revenue_value: str) -> str:
    """
    Calculate a profit margin percentage (gross, operating, or net).

    Use this when the question involves any type of margin.
    Provide raw numbers without $ or commas.

    Args:
        profit_value  : the profit figure (e.g. "169148" for gross profit)
        revenue_value : the revenue figure (e.g. "383285" for total revenue)

    Examples:
        profit="169148", revenue="383285"  → 44.12% gross margin  (Apple)
        profit="88523",  revenue="211915"  → 41.77% operating margin (MSFT)
        profit="17660",  revenue="96773"   → 18.25% gross margin   (Tesla)
    """
    try:
        p = FinancialNumberParser.parse(profit_value)
        r = FinancialNumberParser.parse(revenue_value)
        output = FinancialCalculator.margin(p, r)
        return (
            f"Margin Calculation : {output['expression']}\n"
            f"Steps              :\n{output['steps']}"
        )
    except ZeroDivisionError as e:
        return f"[Error] {e}"
    except Exception as e:
        return f"[Error] Could not calculate margin: {e}"


# ── Tool Registry ─────────────────────────────────────────────────────────────
# Imported by the agent in Step 5

CALCULATOR_TOOLS = [calculate, calculate_pct, calculate_growth, calculate_margin]
