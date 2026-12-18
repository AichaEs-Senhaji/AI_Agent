"""
Application 2 - AGRICULTURE (LangGraph multi-agent)
  crop monitoring | irrigation optimization | supply chain coordination

Lancer :  python agriculture.py
Fichier .env : MODEL, GOOGLE_API_KEY (ou OPENAI_API_KEY)
"""
import json
import math

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from common import get_llm, save_report, build_team, run_team

DATA_FILE = "farm_data.json"
llm = get_llm()


def _load():
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------- analyses (déterministes)
def crop_data():
    out = []
    for f in _load()["fields"]:
        flags = []
        if f["soil_moisture_pct"] < 30:
            flags.append("DRY_SOIL")
        if f["ndvi"] < 0.5:
            flags.append("LOW_VEGETATION_HEALTH")
        if f["temp_c"] >= 35:
            flags.append("HEAT_STRESS")
        out.append({**f, "flags": flags})
    return out


def irrigation_data():
    d = _load()
    rain = d["weather"]["rain_next_48h_mm"]
    plan = []
    for f in d["fields"]:
        m = f["soil_moisture_pct"]
        if m >= 35:
            action, mm = "NONE", 0
        else:
            mm = round((45 - m) * 1.5, 1)              # apport pour viser 45 % d'humidité
            if m < 20:
                action = "CRITICAL_IRRIGATE_NOW"
            elif rain >= 10:
                action, mm = "WAIT_FOR_RAIN", 0
            else:
                action = "IRRIGATE"
        plan.append({"field": f["field"], "soil_moisture_pct": m, "action": action,
                     "water_mm": mm, "volume_m3": round(mm * 10 * f["area_ha"], 1)})  # 1 mm = 10 m3/ha
    return {"rain_next_48h_mm": rain, "plan": plan}


def supply_data():
    d = _load()
    sc = d["supply_chain"]
    ready = [f for f in d["fields"] if f["days_to_harvest"] <= 7]
    tons = sum(f["expected_tons"] for f in ready)
    free = sc["storage_capacity_tons"] - sc["storage_used_tons"]
    trucks_needed = math.ceil(tons / sc["truck_capacity_tons"]) if tons else 0
    markets = sorted(
        ({**m, "net_price_per_ton": round(
            m["price_per_ton"] - sc["transport_cost_per_km_per_ton"] * m["distance_km"], 1)}
         for m in sc["markets"]),
        key=lambda m: -m["net_price_per_ton"])
    return {
        "harvests_within_7_days": [{"field": f["field"], "crop": f["crop"],
                                    "tons": f["expected_tons"], "in_days": f["days_to_harvest"]} for f in ready],
        "total_tons_to_move": tons,
        "storage_free_tons": free,
        "storage_shortfall_tons": max(0, tons - free),
        "trucks_needed": trucks_needed,
        "trucks_available": sc["trucks_available"],
        "truck_shortfall": max(0, trucks_needed - sc["trucks_available"]),
        "markets_by_net_price": markets,
    }


# ------------------------------------------------------------------------ outils
@tool
def analyze_crops() -> str:
    """Return per-field soil moisture, vegetation index (NDVI), temperature and risk flags."""
    return json.dumps(crop_data(), indent=2)


@tool
def plan_irrigation() -> str:
    """Return the irrigation plan per field, taking the 48h rain forecast into account."""
    return json.dumps(irrigation_data(), indent=2)


@tool
def get_supply_chain() -> str:
    """Return harvests due within 7 days, storage, trucks and markets ranked by net price."""
    return json.dumps(supply_data(), indent=2)


# ---------------------------------------------------------------- agents
crop_monitor_agent = create_react_agent(
    llm, tools=[analyze_crops],
    prompt=("You are the CROP MONITORING agent. Call analyze_crops, then report which fields "
            "are at risk (dry soil, low NDVI, heat stress) and why. Use only the tool data. "
            "Be concise."))

irrigation_agent = create_react_agent(
    llm, tools=[plan_irrigation],
    prompt=("You are the IRRIGATION OPTIMIZATION agent. Call plan_irrigation, then give a "
            "clear irrigation schedule per field (priority order, water volume in m3) and "
            "mention the rain forecast. Use only the tool data. Be concise."))

supply_chain_agent = create_react_agent(
    llm, tools=[get_supply_chain, save_report],
    prompt=("You are the SUPPLY CHAIN COORDINATOR and the last agent. "
            "1) Call get_supply_chain. 2) Read the findings of the crop monitoring and "
            "irrigation agents in the conversation (a stressed crop may lose yield or "
            "delay harvest). 3) Propose ONE coordinated plan: harvest order, trucks, "
            "storage, and which markets to serve (best net price, respecting demand). "
            "4) Write a short farm report in French with sections: Situation, Decisions par "
            "agent, Plan coordonne, Benefices. 5) You MUST call save_report with "
            "filename 'agriculture_report.md'."))

WORKERS = {
    "crop_monitor_agent": crop_monitor_agent,
    "irrigation_agent": irrigation_agent,
    "supply_chain_agent": supply_chain_agent,
}


# ------------------------------------------- triage du superviseur (règles)
def triage():
    crops = crop_data()
    flagged = [f for f in crops if f["flags"]]
    irr = irrigation_data()["plan"]
    order = {"NONE": 0, "WAIT_FOR_RAIN": 1, "IRRIGATE": 2, "CRITICAL_IRRIGATE_NOW": 3}
    worst_irr = max(irr, key=lambda p: order[p["action"]])
    s = supply_data()

    supply_level = 0
    if s["total_tons_to_move"]:
        supply_level = 1
    if s["truck_shortfall"] or s["storage_shortfall_tons"]:
        supply_level = 2

    return {
        "crop_monitor_agent": (
            min(3, len(flagged)),
            f"{len(flagged)} field(s) with risk flags: " + ", ".join(f['field'] for f in flagged)
            if flagged else "all fields healthy"),
        "irrigation_agent": (
            order[worst_irr["action"]],
            f"most urgent: {worst_irr['field']} -> {worst_irr['action']}"),
        "supply_chain_agent": (
            supply_level,
            f"{s['total_tons_to_move']} t to move, truck shortfall {s['truck_shortfall']}, "
            f"storage shortfall {s['storage_shortfall_tons']} t"),
    }


graph = build_team(WORKERS, triage, final_worker="supply_chain_agent")

if __name__ == "__main__":
    run_team(graph, "Check the state of the farm, optimize irrigation and coordinate "
                    "the harvest and delivery of the crops.")