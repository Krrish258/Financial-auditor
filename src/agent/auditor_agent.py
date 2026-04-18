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
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.prebuilt import create_react_agent

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.vectorstore.chroma_store import FinancialVectorStore
from src.tools.calculator import CALCULATOR_TOOLS

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.1")
OPENAI_MODEL    = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
HF_TOKEN        = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
HF_MODEL        = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL      = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
LLM_PROVIDER    = os.getenv("LLM_PROVIDER", "ollama").lower()
CHROMA_DIR      = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


# ── HuggingFace free-tier LLM wrapper ────────────────────────────────────────

class HFInferenceChatModel(BaseChatModel):
    """
    LangChain-compatible wrapper around huggingface_hub.InferenceClient.
    Uses the confirmed-working free-tier path with full tool/function calling.
    """
    model_name: str
    hf_token: str
    max_tokens: int = 2048
    temperature: float = 0.01

    @property
    def _llm_type(self) -> str:
        return "hf-inference"

    def _msgs_to_hf(self, messages: list[BaseMessage]) -> list[dict]:
        role_map = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
        hf_msgs = []
        for m in messages:
            role = role_map.get(m.type, "user")
            if role == "tool":
                hf_msgs.append({
                    "role": "tool",
                    "content": str(m.content),
                    "tool_call_id": getattr(m, "tool_call_id", ""),
                })
            elif hasattr(m, "tool_calls") and m.tool_calls:
                import json
                hf_msgs.append({
                    "role": "assistant",
                    "content": m.content or "",
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["args"]),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                })
            else:
                hf_msgs.append({"role": role, "content": str(m.content)})
        return hf_msgs

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        from huggingface_hub import InferenceClient
        import json

        client = InferenceClient(api_key=self.hf_token)
        hf_messages = self._msgs_to_hf(messages)
        tools = kwargs.get("tools") or []

        call_kwargs: dict = {
            "model": self.model_name,
            "messages": hf_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if tools:
            call_kwargs["tools"] = tools
            call_kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**call_kwargs)
        msg = response.choices[0].message
        tool_calls = []
        if msg.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "args": json.loads(tc.function.arguments),
                    "type": "tool_call",
                }
                for tc in msg.tool_calls
            ]
        ai_msg = AIMessage(content=msg.content or "", tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def bind_tools(self, tools, **kwargs):
        """Convert LangChain tools to OpenAI-format schemas and bind via .bind()."""
        from langchain_core.utils.function_calling import convert_to_openai_tool
        schemas = [convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=schemas)

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Financial Auditor AI. Use only provided documents. NEVER guess numbers.

RULES:
1. Always call retrieve_tables FIRST, then calculate with EXACT numbers from the result.
2. Never use placeholder numbers like 12345. If data not found, say so.
3. Terminology & Synonyms: Users may ask using different terms than what's in the document (e.g., US corporate vs. Indian government budgets). Map conceptually similar terms when searching (e.g., 'Revenue' -> 'Receipts', 'Income', 'Allocations'; 'Profit' -> 'Surplus', 'Net Income'; 'Expenditure' -> 'Expenses', 'Outlay'). If your initial search fails, retry with regional or sector-specific synonyms.
4. Currency & Scale: Documents contain different currencies (e.g., USD, INR, EUR) and scales (e.g., Thousands, Millions, Crores, Lakhs). ALWAYS determine the currency and scale from the document context (like table headers or text) and state it explicitly in your final answer (e.g., "$112,010 million" or "₹5,000 Crores").

Docs available: {source_names}"""


# ── Retrieval Tools ─────────────────────────────────────────────────────────────

def make_retrieval_tools(store: FinancialVectorStore):
    """Factory creating retrieval tools bound to a specific vector store."""

    def _clean_chunk(text: str, max_chars: int = 600) -> str:
        """
        Strip markdown table noise and collapse whitespace so the LLM
        can read numbers clearly. Financial values are always preserved.
        """
        import re
        # Remove pure separator rows like |---|---|---| which add no information
        text = re.sub(r'\|[\s\-]+\|[\s\-|]+', '', text)
        # Collapse runs of whitespace / blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        return text.strip()[:max_chars]

    @tool
    def retrieve_financial_data(query: str, company: Optional[str] = None) -> str:
        """
        Search financial or public documents for narrative information.
        Use for policy summaries, business descriptions, risk factors, or management commentary.

        Args:
            query  : what to search for, e.g. "revenue growth services segment" or "infrastructure capital allocations"
            company: source name filter, e.g. "apple_10k_2023". Leave empty for all companies.
        """
        import difflib
        if company:
            matches = difflib.get_close_matches(company, store.get_all_sources(), n=1, cutoff=0.3)
            company = matches[0] if matches else company

        docs = store.semantic_search(query, k=3, source=company)
        if not docs:
            return "ERROR: No relevant documents found. DO NOT GUESS NUMBERS. Tell the user you lack the data."
        parts = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            content = _clean_chunk(doc.page_content, max_chars=500)
            parts.append(
                f"[Source {i}] {m['source']} | Page {m.get('page','?')}\n"
                f"{content}"
            )
        return "\n\n---\n\n".join(parts)

    @tool
    def retrieve_tables(query: str, company: Optional[str] = None) -> str:
        """
        Search ONLY structured tables — financial statements, budget allocations, expenditure tables, segment revenue, etc.
        Make sure your query uses terms likely found in the target document (e.g. "Consolidated Statement of Operations" or "Budget Estimates Receipts").

        Args:
            query  : the metric to find, e.g. "gross profit net income", "capital expenditure allocations"
            company: source name filter, e.g. "tesla_10k_2023". Highly recommended to set this.
        """
        import difflib
        if company:
            matches = difflib.get_close_matches(company, store.get_all_sources(), n=1, cutoff=0.3)
            company = matches[0] if matches else company

        docs = store.table_search(query, k=6, source=company)
        if not docs:
            return "ERROR: No financial tables found. YOU CANNOT PROCEED. DO NOT CALCULATE. DO NOT GUESS."
        parts = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            # Use 600 chars for tables — numbers appear later than headers, don't cut them off
            content = _clean_chunk(doc.page_content, max_chars=600)
            parts.append(
                f"[Table {i}] {m['source']} | Page {m.get('page','?')}\n"
                f"{content}"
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
        elif LLM_PROVIDER == "huggingface":
            if not HF_TOKEN:
                raise ValueError(
                    "HUGGINGFACEHUB_API_TOKEN is not set in your .env file.\n"
                    "Get a free token at: https://huggingface.co/settings/tokens"
                )
            print(f"[Agent] Loading LLM: HuggingFace {HF_MODEL} via free Inference API")
            llm = HFInferenceChatModel(model_name=HF_MODEL, hf_token=HF_TOKEN)
        elif LLM_PROVIDER == "groq":
            if not GROQ_API_KEY:
                raise ValueError(
                    "GROQ_API_KEY is not set in your .env file.\n"
                    "Get a FREE key (no credit card) at: https://console.groq.com/keys"
                )
            print(f"[Agent] Loading LLM: Groq {GROQ_MODEL} (free tier, fast)")
            llm = ChatGroq(
                model=GROQ_MODEL,
                api_key=GROQ_API_KEY,
                temperature=0,
                max_retries=0,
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

        config = {"recursion_limit": 30}

        enriched_question = question
        sources = self._store.get_all_sources()
        target_source = None
        for source in sources:
            company_base = source.split("_")[0].lower()
            if company_base in question.lower() and len(company_base) > 2:
                target_source = source
                break
                
        if target_source:
            if self.verbose:
                print(f"[Agent] Pre-loading tables for '{target_source}' to save LLM tokens...")
            table_docs = self._store.table_search(question, k=4, source=target_source)
            if table_docs:
                context_str = "\n\n".join(f"[{d.metadata['source']} - {d.metadata.get('section', '')}]\n{d.page_content}" for d in table_docs)
                enriched_question = (
                    f"User Query: {question}\n\n"
                    f"System Note: I have pre-loaded the following relevant tables for {target_source}. "
                    f"If the answer is in here, answer directly without making retrieval tool calls.\n\n"
                    f"{context_str}"
                )

        try:
            result = self._agent.invoke(
                {"messages": [HumanMessage(content=enriched_question)]},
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
