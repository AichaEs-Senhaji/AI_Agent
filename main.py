"""
Mini Project 3 - Multi-agent portfolio analysis with LangGraph.

Fichier .env attendu (une valeur par ligne, sans guillemets) :
  TAVILY_API_KEY=...
  GOOGLE_API_KEY=...
  MODEL=google_genai:gemini-3.5-flash-lite
"""
import json
import os
import re
from datetime import date
from typing import Literal

from dotenv import load_dotenv
load_dotenv(override=True)

from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

PORTFOLIO_PATH = "portfolio.json"

llm = init_chat_model(os.getenv("MODEL", "openai:gpt-4o-mini"), temperature=0)


def to_text(content):
    """Gemini renvoie parfois une liste de blocs ; on la convertit en texte."""
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "") if isinstance(b, dict) else str(b) for b in content
    )


# ----------------------------------------------------------------- tools
tavily_tool = TavilySearch(
    max_results=3,
    topic="finance",
    exclude_domains=[
        "instagram.com", "facebook.com", "tiktok.com", "x.com",
        "twitter.com", "reddit.com", "youtube.com", "bitget.com",
    ],
)


@tool
def read_portfolio(path: str) -> str:
    """Read a portfolio JSON file from `path` and return its positions plus
    aggregate stats (total invested, allocation by symbol and by sector)."""
    try:
        with open(path, encoding="utf-8") as f:
            positions = json.load(f)
    except Exception as e:
        return f"Could not read portfolio at '{path}': {e}"

    total = sum(p["total_invested"] for p in positions)
    by_sector, by_symbol = {}, {}
    for p in positions:
        by_sector[p["sector"]] = by_sector.get(p["sector"], 0) + p["total_invested"]
        by_symbol[p["symbol"]] = by_symbol.get(p["symbol"], 0) + p["total_invested"]
    pct = lambda d: {k: round(v / total * 100, 2) for k, v in d.items()}

    return json.dumps(
        {
            "positions": positions,
            "total_invested": round(total, 2),
            "allocation_by_sector_pct": pct(by_sector),
            "allocation_by_symbol_pct": pct(by_symbol),
        },
        indent=2,
    )


@tool
def save_report(content: str, filename: str = "portfolio_report.md") -> str:
    """Save the final report (markdown) to disk and return the file path."""
    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Report saved to {path}"


# ---------------------------------------------------------------- agents
search_agent = create_react_agent(
    llm,
    tools=[tavily_tool],
    prompt=(
        "You are a financial research agent. You MUST call the Tavily tool at "
        "least once for each sector in the portfolio (Technology, Financials, "
        "Energy, Healthcare) and base your answer ONLY on the results. "
        "Summarise key findings concisely. Do NOT write a full report."
    ),
)

read_portfolio_agent = create_react_agent(
    llm,
    tools=[read_portfolio],
    prompt=(
        "You ONLY read the portfolio file at the path given by the user. "
        "Call read_portfolio, then give a SHORT factual summary: holdings, total "
        "invested, allocation by sector and symbol. Do NOT do market research, "
        "do NOT give recommendations, do NOT write a report."
    ),
)

WRITER_PROMPT = f"""You are a financial report writer. Today is {date.today()}.
Using ONLY the portfolio data and the web research already gathered in the
conversation, write a detailed report in markdown with exactly this outline:

**Introduction on market landscape**
**Portfolio Overview**
**Investment Strategy**
**Performance Analysis**
**Recommendations**
**Conclusion**
**References**

Rules:
- Under **References**, list ONLY the URLs given in the SOURCES section of the
  search agent's message. Never invent URLs. If there are none, write
  "No web sources were retrieved."
- The portfolio file only has purchase prices: always say "invested" (never
  "valued at"), and write in Performance Analysis: "Real gains or losses cannot
  be computed because current prices are not available."
- Cover all four sectors in the market introduction.
You MUST then call the save_report tool with the full report text.
This is educational analysis, not financial advice."""

doc_writer_agent = create_react_agent(llm, tools=[save_report], prompt=WRITER_PROMPT)

WORKERS = ["search_agent", "read_portfolio_agent", "doc_writer_agent"]


# ------------------------------------------------------------ supervisor
class State(MessagesState):
    next: str


class Router(BaseModel):
    """Decide who acts next."""
    next: Literal["search_agent", "read_portfolio_agent", "doc_writer_agent", "FINISH"]


SUPERVISOR_PROMPT = """You are team_supervisor, orchestrating these workers:
- search_agent: retrieves web sources on markets, sectors, tickers.
- read_portfolio_agent: reads a portfolio JSON from a file path.
- doc_writer_agent: writes (and saves) the final structured report.

Route according to the user's request and what is already done:
- Just a question about markets: search_agent, then FINISH.
- Just reading/summarising a portfolio: read_portfolio_agent, then FINISH.
Answer with the next worker or FINISH."""


def supervisor_node(
    state: State,
) -> Command[Literal["search_agent", "read_portfolio_agent", "doc_writer_agent", "__end__"]]:
    done = {m.name for m in state["messages"] if getattr(m, "name", None) in WORKERS}
    request = to_text(state["messages"][0].content).lower()

    if "report" in request or "rapport" in request:
        # Rapport complet : pipeline fixe, sans répétition
        pipeline = ["read_portfolio_agent", "search_agent", "doc_writer_agent"]
        nxt = next((w for w in pipeline if w not in done), "FINISH")
    else:
        # Autres demandes : le LLM décide, avec garde-fou anti-répétition
        prompt = SUPERVISOR_PROMPT + (
            f"\n\nWorkers already done: {sorted(done) or 'none'}. Never pick them again."
        )
        msgs = [{"role": "system", "content": prompt}] + state["messages"]
        nxt = llm.with_structured_output(Router).invoke(msgs).next
        if nxt in done:
            nxt = "FINISH"

    return Command(goto=END if nxt == "FINISH" else nxt, update={"next": nxt})


def collect_urls(messages):
    """URLs trouvées par Tavily dans les messages d'outils."""
    urls = []
    for m in messages:
        if isinstance(m, ToolMessage):
            for u in re.findall(r"https?://[^\s\"'\\)\]]+", to_text(m.content)):
                if u not in urls:
                    urls.append(u)
    return urls


def supplement_search(urls):
    """Garantit au moins une recherche par secteur (le code appelle Tavily lui-même)."""
    notes = []
    try:
        with open(PORTFOLIO_PATH, encoding="utf-8") as f:
            sectors = sorted({p["sector"] for p in json.load(f)})
        for s in sectors:
            res = tavily_tool.invoke({"query": f"{s} sector outlook {date.today().year}"})
            for r in res.get("results", []):
                if r["url"] not in urls:
                    urls.append(r["url"])
                    notes.append(f"- [{s}] {r['title']}: {r['content'][:300]}")
    except Exception as e:
        notes.append(f"WARNING: Tavily search failed: {e}")
    return notes


def make_worker(name: str, agent):
    def node(state: State) -> Command[Literal["team_supervisor"]]:
        result = agent.invoke({"messages": state["messages"]})
        reply = to_text(result["messages"][-1].content)

        if name == "search_agent":
            urls = collect_urls(result["messages"])
            notes = supplement_search(urls)
            if notes:
                reply += "\n\nWEB RESEARCH BY SECTOR (Tavily):\n" + "\n".join(notes)
            if urls:
                reply += "\n\nSOURCES (real URLs from Tavily):\n" + "\n".join(
                    f"- {u}" for u in urls
                )
            else:
                reply += "\n\nWARNING: Tavily returned no sources."

        return Command(
            update={"messages": [HumanMessage(content=reply, name=name)]},
            goto="team_supervisor",  # hand control back
        )
    return node


builder = StateGraph(State)
builder.add_node("team_supervisor", supervisor_node)
builder.add_node("search_agent", make_worker("search_agent", search_agent))
builder.add_node("read_portfolio_agent", make_worker("read_portfolio_agent", read_portfolio_agent))
builder.add_node("doc_writer_agent", make_worker("doc_writer_agent", doc_writer_agent))
builder.add_edge(START, "team_supervisor")
graph = builder.compile()


if __name__ == "__main__":
    query = (
        "Analyze my portfolio at portfolio.json, research the current market "
        "landscape for my sectors, and write a full report with recommendations."
    )
    for step in graph.stream({"messages": [("user", query)]}, {"recursion_limit": 25}):
        for node, update in step.items():
            print(f"\n=== {node} ===")
            msgs = update.get("messages")
            if msgs:
                print(msgs[-1].content[:1500])
            else:
                print("next ->", update.get("next"))