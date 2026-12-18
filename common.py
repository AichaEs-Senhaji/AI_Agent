"""
Module commun aux deux applications (Smart City, Agriculture).
Il implémente le patron multi-agent réutilisable :
  superviseur (triage + planification) -> agents spécialisés -> retour au superviseur.
"""
import os

from dotenv import load_dotenv
load_dotenv(override=True)

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command


def get_llm():
    return init_chat_model(os.getenv("MODEL", "openai:gpt-4o-mini"), temperature=0)


def to_text(content):
    """Gemini renvoie parfois une liste de blocs ; on la convertit en texte."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


@tool
def save_report(content: str, filename: str = "report.md") -> str:
    """Save the final markdown report in the 'reports' folder."""
    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Report saved to {path}"


# ---------------------------------------------------------------- état partagé
class TeamState(MessagesState):
    plan: list   # ordre d'appel des agents décidé par le superviseur
    next: str


def build_team(workers: dict, triage, final_worker: str):
    """
    workers      : {nom: agent ReAct}
    triage       : fonction -> {nom_agent: (gravité 0..3, explication)}
    final_worker : agent de coordination qui s'exécute en dernier
    """

    # ---- STRATÉGIE DE DÉCISION : triage par règles, puis plan priorisé
    def supervisor(state: TeamState) -> Command:
        update = {}
        plan = state.get("plan")
        if not plan:
            scores = triage()
            ranked = sorted(
                (w for w, (s, _) in scores.items() if s > 0 and w != final_worker),
                key=lambda w: -scores[w][0],
            )
            plan = ranked + [final_worker]
            skipped = [w for w, (s, _) in scores.items() if s == 0 and w != final_worker]
            text = "TRIAGE (rule-based, by the supervisor):\n" + "\n".join(
                f"- {w}: severity {s}/3 - {why}" for w, (s, why) in scores.items()
            )
            text += "\nPLAN: " + " -> ".join(plan)
            if skipped:
                text += "\nSKIPPED (nothing abnormal): " + ", ".join(skipped)
            update["messages"] = [HumanMessage(content=text, name="team_supervisor")]
            update["plan"] = plan

        done = {m.name for m in state["messages"] if getattr(m, "name", None) in workers}
        nxt = next((w for w in plan if w not in done), "FINISH")
        update["next"] = nxt
        return Command(goto=END if nxt == "FINISH" else nxt, update=update)

    # ---- COMMUNICATION : chaque agent lit l'historique partagé et y écrit sa réponse
    def make_worker(name, agent):
        def node(state: TeamState) -> Command:
            result = agent.invoke({"messages": state["messages"]})
            reply = to_text(result["messages"][-1].content)
            return Command(
                update={"messages": [HumanMessage(content=reply, name=name)]},
                goto="team_supervisor",
            )
        return node

    builder = StateGraph(TeamState)
    builder.add_node("team_supervisor", supervisor)
    for name, agent in workers.items():
        builder.add_node(name, make_worker(name, agent))
    builder.add_edge(START, "team_supervisor")
    return builder.compile()


def run_team(graph, query: str):
    for step in graph.stream({"messages": [("user", query)]}, {"recursion_limit": 30}):
        for node, update in step.items():
            print(f"\n=== {node} ===")
            update = update or {}
            msgs = update.get("messages")
            if msgs:
                print(to_text(msgs[-1].content)[:1200])
            else:
                print("next ->", update.get("next"))