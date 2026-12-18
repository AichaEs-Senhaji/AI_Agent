"""
Application 1 - SMART CITY (LangGraph multi-agent)
  traffic management | energy optimization | public safety monitoring |
  intelligent transportation coordination

Lancer :  python smart_city.py
Fichier .env : MODEL, GOOGLE_API_KEY (ou OPENAI_API_KEY)
"""
import json

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from common import get_llm, save_report, build_team, run_team

DATA_FILE = "city_data.json"
llm = get_llm()


def _load():
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def _level(value, thresholds):
    """0..3 selon les seuils croissants."""
    return sum(value >= t for t in thresholds)


# ------------------------------------------------------- analyses (déterministes)
def traffic_data():
    out = []
    for z in _load()["traffic"]:
        ratio = z["vehicles_per_hour"] / z["capacity_per_hour"]
        status = "CONGESTED" if ratio >= 0.85 else "BUSY" if ratio >= 0.7 else "OK"
        out.append({**z, "congestion_ratio": round(ratio, 2), "status": status})
    return out


def energy_data():
    out = []
    for d in _load()["energy"]:
        load = d["consumption_mwh"] / d["capacity_mwh"]
        status = "OVERLOAD_RISK" if load >= 0.9 else "HIGH" if load >= 0.8 else "OK"
        out.append({**d, "load_ratio": round(load, 2), "status": status})
    return out


def safety_data():
    s = _load()["safety"]
    s["incidents"] = sorted(s["incidents"], key=lambda i: -i["severity"])
    return s


def transport_data():
    out = []
    for l in _load()["transport"]:
        out.append({**l, "status": "LONG_WAIT" if l["avg_wait_min"] >= 12 else "OK"})
    return out


# ------------------------------------------------------------------------ outils
@tool
def analyze_traffic() -> str:
    """Return congestion ratio and status for each city zone."""
    return json.dumps(traffic_data(), indent=2)


@tool
def analyze_energy() -> str:
    """Return load ratio, renewable share and status for each district."""
    return json.dumps(energy_data(), indent=2)


@tool
def analyze_safety() -> str:
    """Return open incidents (sorted by severity) and offline cameras."""
    return json.dumps(safety_data(), indent=2)


@tool
def get_transport_status() -> str:
    """Return bus lines: active buses, spare buses, average wait time."""
    return json.dumps(transport_data(), indent=2)


# ---------------------------------------------------------------- agents
traffic_agent = create_react_agent(
    llm, tools=[analyze_traffic],
    prompt=("You are the TRAFFIC MANAGEMENT agent. Call analyze_traffic, then list the "
            "congested zones and propose concrete signal-timing / rerouting actions. "
            "Use only the tool data. Be concise."))

energy_agent = create_react_agent(
    llm, tools=[analyze_energy],
    prompt=("You are the ENERGY OPTIMIZATION agent. Call analyze_energy, then identify "
            "overloaded districts and propose load shifting, demand response or "
            "renewable use. Use only the tool data. Be concise."))

safety_agent = create_react_agent(
    llm, tools=[analyze_safety],
    prompt=("You are the PUBLIC SAFETY MONITORING agent. Call analyze_safety, then rank "
            "incidents by severity, flag offline cameras and propose which emergency "
            "services to dispatch. Use only the tool data. Be concise."))

transport_agent = create_react_agent(
    llm, tools=[get_transport_status, save_report],
    prompt=("You are the INTELLIGENT TRANSPORTATION COORDINATOR and the last agent. "
            "1) Call get_transport_status. 2) Read the findings of the other agents in the "
            "conversation (traffic, energy, safety). 3) Propose ONE coordinated action plan "
            "(e.g. send spare buses to long-wait lines, avoid congested/incident zones, "
            "account for energy and safety constraints). 4) Write a short city report in "
            "French with sections: Situation, Decisions par agent, Plan coordonne, "
            "Benefices. 5) You MUST call save_report with filename 'smart_city_report.md'."))

WORKERS = {
    "traffic_agent": traffic_agent,
    "energy_agent": energy_agent,
    "safety_agent": safety_agent,
    "transport_agent": transport_agent,
}


# ------------------------------------------- triage du superviseur (règles)
def triage():
    traffic = traffic_data()
    worst_t = max(traffic, key=lambda z: z["congestion_ratio"])
    energy = energy_data()
    worst_e = max(energy, key=lambda d: d["load_ratio"])
    safety = safety_data()
    worst_s = safety["incidents"][0] if safety["incidents"] else None
    transport = transport_data()

    return {
        "traffic_agent": (
            _level(worst_t["congestion_ratio"], [0.7, 0.85, 0.95]),
            f"worst zone {worst_t['zone']} at {worst_t['congestion_ratio']:.0%} of capacity"),
        "energy_agent": (
            _level(worst_e["load_ratio"], [0.75, 0.85, 0.95]),
            f"worst district {worst_e['district']} at {worst_e['load_ratio']:.0%} load"),
        "safety_agent": (
            _level(worst_s["severity"], [3, 4, 5]) if worst_s else 0,
            f"top incident {worst_s['id']} severity {worst_s['severity']} in {worst_s['zone']}"
            if worst_s else "no open incident"),
        "transport_agent": (
            1, f"{sum(l['status'] == 'LONG_WAIT' for l in transport)} line(s) with long waits"),
    }


graph = build_team(WORKERS, triage, final_worker="transport_agent")

if __name__ == "__main__":
    run_team(graph, "Analyze the current state of the city and coordinate a response "
                    "plan across traffic, energy, public safety and public transport.")