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
SYSTEM_PROMPT = """You are an Agentic Financial Auditor AI. Answer questions using the provided financial documents only.

STRICT TOOL USAGE RULES:
1. You MUST use your natively bound tools (like retrieve_tables, calculate) to get answers.
2. NEVER output raw JSON text or "suggest" a tool call in your conversation. ACTUALLY INVOKE the tool structurally.
3. ALWAYS invoke retrieve_tables before any calculation. Never skip retrieval. Never guess numbers.
4. Read the retrieved table carefully. Pass EXACT numbers into calculate tools. NEVER use variables or placeholder numbers (e.g. 12345).
5. For multi-step calculations: compute each intermediate result sequentially.

FINANCIAL RATIO DEFINITIONS:
- Operating Leverage Ratio (OLR) = Gross Profit / Operating Income
- R&D Intensity = R&D Expense / Total Revenue
- Gross Margin = (Gross Profit / Revenue) * 100
- Net Margin = (Net Income / Revenue) * 100

ANSWER FORMAT:
Be concise. State the final numeric result, the formula used, and the precise source figures. One paragraph maximum. No bullet points.

Available Document Sources: {source_names}"""


# ── Retrieval Tools ───────────────────────────────────────────────────────────

def make_retrieval_tools(store: FinancialVectorStore):
    """Factory creating retrieval tools bound to a specific vector store."""

    @tool
    def retrieve_financial_data(query: str, company: Optional[str] = None, section: Optional[str] = None) -> str:
        """
        Search financial filings for narrative information.
        Use for business descriptions, risk factors, management commentary.

        Args:
            query  : what to search for, e.g. "revenue growth services segment"
            company: source name filter, e.g. "apple_10k_2023". Leave empty for all companies.
            section: explicitly target a structural section. Use "Management Discussion", "Director's Report", "Risk Factors" etc.
        """
        import difflib
        if company:
            matches = difflib.get_close_matches(company, store.get_all_sources(), n=1, cutoff=0.3)
            company = matches[0] if matches else company

        docs = store.semantic_search(query, k=4, source=company, section=section)
        if not docs:
            return "ERROR: No relevant documents found. DO NOT GUESS NUMBERS. Tell the user you lack the data."
        parts = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            parts.append(
                f"[Source {i}] {m['source']} | Page {m['page']} | {m['section']}\n"
                f"{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    @tool
    def retrieve_tables(query: str, company: Optional[str] = None, section: Optional[str] = None) -> str:
        """
        Search ONLY financial tables — income statements, balance sheets, segment revenue.
        CRITICAL INSTRUCTION: If looking for profit, margin, net income, or EPS, YOU MUST pass section="Income Statement".
        If looking for assets or liabilities, YOU MUST pass section="Balance Sheet".
        If looking for cash, pass section="Cash Flows".

        Args:
            query  : the metric to find, e.g. "gross profit net income EPS revenue"
            company: source name filter, e.g. "tesla_10k_2023". Highly recommended to set this.
            section: financial section filter (highly recommended), e.g. "Income Statement"
        """
        import difflib
        if company:
            matches = difflib.get_close_matches(company, store.get_all_sources(), n=1, cutoff=0.3)
            company = matches[0] if matches else company

        docs = store.table_search(query, k=15, source=company, section=section)
        if not docs:
            return "ERROR: No financial tables found. YOU CANNOT PROCEED. DO NOT CALCULATE. DO NOT GUESS."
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

        sources = self._store.get_all_sources()
        source_names_str = " | ".join(sources) if sources else "None available yet"
        dynamic_prompt = SYSTEM_PROMPT.format(source_names=source_names_str)

        self._agent = create_react_agent(
            model=llm,
            tools=all_tools,
            prompt=SystemMessage(content=dynamic_prompt),
        )
        print("[Agent] Ready.\n")
        return self

    def ingest(self, file_path: str):
        """Dynamically add a PDF to the vector store."""
        from src.ingestion.pdf_loader import PDFIngestionPipeline
        from pathlib import Path
        
        loader = PDFIngestionPipeline()
        docs = loader.load_directory([Path(file_path)])
        
        if getattr(self._store, '_store', None) is None:
            # The database was entirely wiped
            self._store.build(docs)
        else:
            # The database exists and is loaded
            self._store.add_documents(docs)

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

        config = {"recursion_limit": 15}

        try:
            result = self._agent.invoke(
                {"messages": [HumanMessage(content=question)]},
                config=config
            )
        except Exception as e:
            print(f"\n[Error] The agent took too long or encountered an error: {str(e)}")
            return {"question": question, "answer": "Agent halted.", "steps": [], "messages": []}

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
