"""
auditor_agent.py - Agentic Financial Auditor built with LangGraph ReAct pattern.

ARCHITECTURE:
  Query
    │
    ▼
  LangGraph ReAct Agent  (llama3.1 via Ollama)
    ├── retrieve_financial_data   → FinancialVectorStore (ChromaDB)
    ├── retrieve_tables           → table-only scoped retrieval
    ├── calculate                 → SafeExpressionEvaluator
    ├── calculate_pct             → part/whole percentage
    ├── calculate_growth          → YoY % change
    └── calculate_margin          → profit margin %
    │
    ▼
  Verified Answer + Source Citations

RESEARCH PAPER GUARANTEES:
  1. Math hallucination prevention: LLM is explicitly prohibited from
     computing numbers itself. All arithmetic is delegated to calculator tools.
  2. Multi-hop reasoning: agent loops through Thought→Action→Observation
     cycles, gathering data from multiple documents before computing.
  3. Auditability: every tool call and its result is recorded in the
     agent's message trace, providing a full reasoning audit trail.
"""

import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.vectorstore.chroma_store import FinancialVectorStore
from src.tools.calculator import CALCULATOR_TOOLS

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.1")
OPENAI_MODEL    = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "ollama").lower()
CHROMA_DIR      = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Financial Auditor AI. Answer questions using SEC 10-K filings only.

TOOLS:
- retrieve_tables(query, company): fetch financial tables with exact numbers
- calculate(expression): evaluate arithmetic — accepts ONLY actual numbers, e.g. calculate("17660 / 8891")
- calculate_margin(profit_value, revenue_value): margin %
- calculate_growth(current_value, previous_value): YoY growth %
- calculate_pct(part, whole): part-of-whole %

STRICT RULES — follow every single one:
1. Always call retrieve_tables before any calculation. Never skip retrieval.
2. Read the retrieved table carefully. Copy the exact dollar amounts shown.
3. Call calculate() with the REAL numbers you found. NEVER use placeholder or example numbers like 123456 or 987654. Using fake numbers is a critical error.
4. calculate() only accepts arithmetic with numeric literals: digits, +, -, *, /, (, ). No variable names.
5. For multi-step calculations: compute each intermediate result separately, then plug those numbers into the next calculate() call.
6. For multi-company questions: call retrieve_tables once per company.

FINANCIAL RATIO DEFINITIONS:
- Operating Leverage Ratio (OLR) = Gross Profit / Operating Income  (NOT revenue)
- R&D Intensity = R&D Expense / Total Revenue
- Gross Margin = Gross Profit / Revenue * 100
- Net Margin = Net Income / Revenue * 100

ANSWER FORMAT — be concise and professional:
State only: the final numeric result, the formula used, and the source figures. One paragraph maximum. No bullet points.

Company source names: apple_10k_2023 | microsoft_10k_2023 | amazon_10k_2023 | tesla_10k_2023 | meta_10k_2023"""


# ── Retrieval Tools ───────────────────────────────────────────────────────────

def make_retrieval_tools(store: FinancialVectorStore):
    """Factory creating retrieval tools bound to a specific vector store."""

    @tool
    def retrieve_financial_data(query: str, company: Optional[str] = None) -> str:
        """
        Search SEC 10-K filings for narrative financial information.
        Use for business descriptions, risk factors, MD&A commentary.

        Args:
            query  : what to search for, e.g. "revenue growth services segment"
            company: source name filter, e.g. "apple_10k_2023". Leave empty for all companies.
        """
        docs = store.semantic_search(query, k=4, source=company)
        if not docs:
            return "No relevant documents found."
        parts = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            parts.append(
                f"[Source {i}] {m['source']} | Page {m['page']} | {m['section']}\n"
                f"{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    @tool
    def retrieve_tables(query: str, company: Optional[str] = None) -> str:
        """
        Search ONLY financial tables — income statements, balance sheets, segment revenue.
        Use this when you need specific numbers to pass to a calculator tool.
        Tables are in pipe-delimited format: "Net income | $96,995 | $99,803"

        Args:
            query  : the metric to find, e.g. "gross profit net income EPS revenue"
            company: source name filter, e.g. "tesla_10k_2023". Highly recommended to set this.
        """
        docs = store.table_search(query, k=3, source=company)
        if not docs:
            return "No financial tables found."
        parts = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            parts.append(
                f"[Table {i}] {m['source']} | Page {m['page']} | {m['section']}\n"
                f"{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    return [retrieve_financial_data, retrieve_tables]


# ── Trace Extraction ──────────────────────────────────────────────────────────

def extract_steps(messages: list) -> list[dict]:
    """
    Extract tool call steps from a LangGraph message list using tool_call_id
    for correct input-output pairing (fixes the reversed-matching bug).
    """
    # Build a map: tool_call_id → tool_input
    call_map: dict[str, dict] = {}
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                call_map[tc["id"]] = {
                    "tool":   tc["name"],
                    "input":  tc["args"],
                    "output": None,
                }

    # Match ToolMessage results by tool_call_id
    steps = list(call_map.values())
    for msg in messages:
        if hasattr(msg, "tool_call_id") and msg.tool_call_id in call_map:
            call_map[msg.tool_call_id]["output"] = msg.content

    return steps


# ── Agent Class ───────────────────────────────────────────────────────────────

class FinancialAuditorAgent:
    """
    Agentic Financial Auditor using LangGraph ReAct pattern.
    Iterates Thought → Action → Observation until all data is gathered
    and verified before producing a final answer.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._agent  = None
        self._store  = None

    def load(self, chroma_dir: str = CHROMA_DIR) -> "FinancialAuditorAgent":
        """Initialise the vector store and compile the agent graph."""
        print(f"[Agent] Loading vector store from: {chroma_dir}")
        self._store = FinancialVectorStore(persist_dir=chroma_dir)
        self._store.load()

        retrieval_tools = make_retrieval_tools(self._store)
        all_tools       = retrieval_tools + CALCULATOR_TOOLS
        print(f"[Agent] Tools registered: {[t.name for t in all_tools]}")

        if LLM_PROVIDER == "openai":
            print(f"[Agent] Loading LLM: OpenAI {OPENAI_MODEL}")
            llm = ChatOpenAI(
                model=OPENAI_MODEL,
                temperature=0,
            )
        else:
            print(f"[Agent] Loading LLM: Ollama {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
            llm = ChatOllama(
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0,
            )

        self._agent = create_react_agent(
            model=llm,
            tools=all_tools,
            prompt=SystemMessage(content=SYSTEM_PROMPT),
        )
        print("[Agent] Ready.\n")
        return self

    def query(self, question: str) -> dict:
        """
        Run a financial query through the agent.

        Returns a dict with:
          question : original question
          answer   : agent's final response
          steps    : correctly paired tool call audit trail
          messages : full LangGraph message list
        """
        if self._agent is None:
            raise RuntimeError("Agent not loaded. Call load() first.")

        if self.verbose:
            print(f"\n{'='*65}")
            print(f"  QUERY: {question}")
            print(f"{'='*65}\n")

        result = self._agent.invoke(
            {"messages": [HumanMessage(content=question)]}
        )

        answer = result["messages"][-1].content
        steps  = extract_steps(result["messages"])

        if self.verbose:
            self._print_trace(steps, answer)

        return {
            "question": question,
            "answer":   answer,
            "steps":    steps,
            "messages": result["messages"],
        }

    def _print_trace(self, steps: list, answer: str):
        """Print a correctly paired audit trail of tool calls and their results."""
        if steps:
            print("── Reasoning Trace ──────────────────────────────────────────")
            for i, step in enumerate(steps, 1):
                tool_label = step["tool"]
                print(f"\n  Step {i}: [{tool_label}]")
                if isinstance(step["input"], dict):
                    for k, v in step["input"].items():
                        print(f"    {k}: {v}")
                else:
                    print(f"    input: {step['input']}")
                if step["output"]:
                    preview = str(step["output"])[:250].replace("\n", " ")
                    print(f"    ↳ {preview}")

        print(f"\n── Final Answer ─────────────────────────────────────────────")
        print(f"\n  {answer}\n")
        print(f"{'─'*65}\n")
