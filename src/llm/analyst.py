"""
AI Maintenance Analyst.

Architecture (see docs/genai.md):
    USER QUESTION -> QUESTION ROUTING -> structured context (context_builder.py,
    reading only pre-computed analytics/model outputs) -> [LLM | deterministic
    template] -> response in FINDING / EVIDENCE / RISK / BUSINESS IMPACT /
    RECOMMENDED ACTION / LIMITATIONS format.

The model is never allowed to invent numbers: the LLM system prompt
instructs it to answer ONLY using the JSON context block, and the
deterministic fallback mode (LLM_PROVIDER unset) builds the same six-section
response directly from the same context dict with an f-string template — 
so the app works end-to-end, in the same format, with zero API cost and no
key required. This also means the fallback path is trivially auditable:
every number in its output traces to one line of Python.

Usage:
    python -m src.llm.analyst --question "Which machines are most likely to fail?"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import LLM  # noqa: E402
from src.llm.context_builder import route_and_build  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("llm.analyst")

SYSTEM_PROMPT = """You are the MaintainIQ AI Maintenance Analyst for Nova Manufacturing Group.

You will be given a JSON "context" block containing the ONLY facts you are allowed to use.
Rules:
- Never invent machine IDs, probabilities, costs, or failure events not present in the context.
- If the context has "available": false, or lacks what's needed, say so explicitly:
  "Insufficient evidence in the available data." Do not guess.
- Always answer using exactly these six sections, in this order, with these headers:
  FINDING
  EVIDENCE
  RISK
  BUSINESS IMPACT
  RECOMMENDED ACTION
  LIMITATIONS
- Keep each section to 1-3 concise sentences. Use numbers from the context verbatim.
- LIMITATIONS must always mention that this is a synthetic demo dataset and that
  probabilities/costs are model estimates and planning assumptions, not guarantees.
"""


def _call_anthropic(question: str, context: dict) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=LLM.api_key)
    msg = client.messages.create(
        model=LLM.model, max_tokens=700,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Question: {question}\n\nContext JSON:\n{json.dumps(context, default=str)}"}],
    )
    return "".join(b.text for b in msg.content if hasattr(b, "text"))


def _call_openai(question: str, context: dict) -> str:
    import openai
    client = openai.OpenAI(api_key=LLM.api_key)
    resp = client.chat.completions.create(
        model=LLM.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nContext JSON:\n{json.dumps(context, default=str)}"},
        ],
        max_tokens=700,
    )
    return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# Deterministic local fallback — no API key required.
# ---------------------------------------------------------------------------

def _fallback_response(route: str, context: dict, question: str) -> str:
    if not context.get("available", False):
        return (
            "FINDING\nInsufficient evidence in the available data to answer this question.\n\n"
            "EVIDENCE\nNo matching machine, plant, or analytics artifact was found for this query.\n\n"
            "RISK\nCannot be assessed without evidence.\n\n"
            "BUSINESS IMPACT\nCannot be assessed without evidence.\n\n"
            "RECOMMENDED ACTION\nRephrase the question with a specific machine ID (e.g. M-0204) "
            "or plant name, or run the pipeline stages that produce the relevant report.\n\n"
            "LIMITATIONS\nThis is a synthetic demo dataset; running in local fallback mode "
            "(no LLM API key configured) with a template-based response, not a generative model."
        )

    if route == "high_risk":
        machines = context["machines"]
        lines = [f"{m['machine_id']} ({m['machine_type_id']}, {m['plant_id']}) — "
                  f"{m['failure_probability']:.1%} risk, priority {m['priority']}, "
                  f"est. impact INR {m['expected_failure_impact_inr']:,.0f}" for m in machines]
        total_impact = sum(m['expected_failure_impact_inr'] for m in machines)
        return (
            f"FINDING\nThe {len(machines)} highest-risk machines fleet-wide are: "
            f"{', '.join(m['machine_id'] for m in machines)}.\n\n"
            f"EVIDENCE\n" + "\n".join(lines) + "\n\n"
            f"RISK\nThese machines rank highest on the composite urgency score "
            f"(failure probability x criticality x financial exposure).\n\n"
            f"BUSINESS IMPACT\nCombined expected failure impact across these machines: "
            f"INR {total_impact:,.0f}.\n\n"
            f"RECOMMENDED ACTION\nFollow the priority actions listed above; CRITICAL/HIGH priority "
            f"machines should be inspected within the stated urgency window.\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; probabilities are model estimates from a "
            f"calibrated classifier (holdout ROC-AUC ~0.66), not guarantees. Local fallback mode."
        )

    if route == "root_cause":
        ctx = context["context"]
        evidence = "\n".join(f"- {e}" for e in context["evidence"])
        return (
            f"FINDING\nMachine {ctx['machine_id']} ({ctx['machine_type']}, plant {ctx['plant']}) "
            f"has a {context['risk_score_pct']}% estimated probability of failure within 7 days.\n\n"
            f"EVIDENCE\n{evidence}\n\n"
            f"RISK\nCriticality: {ctx['criticality']}. Days since last maintenance: "
            f"{ctx['days_since_last_maintenance']:.0f}. Historical failure count: {ctx['n_failures_to_date']:.0f}.\n\n"
            f"BUSINESS IMPACT\nSee the business impact report for this machine's financial exposure estimate; "
            f"higher risk + higher criticality compounds expected cost.\n\n"
            f"RECOMMENDED ACTION\nFollow the maintenance decision engine's priority recommendation for "
            f"this machine (see maintenance_recommendations.csv).\n\n"
            f"LIMITATIONS\n{context['causal_disclaimer']} Synthetic demo dataset; local fallback mode."
        )

    if route == "plant_summary":
        return (
            f"FINDING\nFailures in the requested window: {context['recent_failures']} "
            f"(prior window: {context['prior_period_failures']}) — trend is {context['trend']}.\n\n"
            f"EVIDENCE\nDowntime in the recent {context['window_days']}-day window: "
            f"{context['recent_downtime_hours']} hours.\n\n"
            f"RISK\nA {context['trend']} failure trend "
            + ("warrants closer monitoring." if context['trend'] == "increasing" else "is not currently a concern.") + "\n\n"
            f"BUSINESS IMPACT\nSee downtime-by-plant in the business impact report for financial detail.\n\n"
            f"RECOMMENDED ACTION\n"
            + ("Review recent maintenance and inspection logs for this plant." if context['trend'] == "increasing"
               else "Continue standard monitoring cadence.") + "\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; window-over-window comparison on a small sample can be noisy. "
            f"Local fallback mode."
        )

    if route == "failure_trend":
        inc = context["most_increasing"]
        dec = context["most_decreasing"]
        return (
            f"FINDING\nMost-increasing failure types (last 3 months vs prior 3 months): "
            f"{', '.join(f'{k} (+{v})' for k, v in inc.items())}.\n\n"
            f"EVIDENCE\nMost-decreasing: {', '.join(f'{k} ({v})' for k, v in dec.items())}.\n\n"
            f"RISK\nRising failure-type counts may indicate a systemic issue (batch of parts, a process "
            f"change, or seasonal effects) rather than isolated machine wear.\n\n"
            f"BUSINESS IMPACT\nSee expensive-failure-modes report for the cost associated with these types.\n\n"
            f"RECOMMENDED ACTION\nInvestigate common cause across machines sharing the increasing failure type.\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; 3-month windows are short and subject to noise. Local fallback mode."
        )

    if route == "downtime_sources":
        by_plant = context["downtime_by_plant"]
        by_type = context["downtime_by_machine_type"]
        top_plant = next(iter(by_plant.items()))
        top_type = next(iter(by_type.items()))
        return (
            f"FINDING\nThe largest source of downtime by plant is {top_plant[0]} "
            f"({top_plant[1]} hours); by machine type it is {top_type[0]} ({top_type[1]} hours).\n\n"
            f"EVIDENCE\nDowntime by plant: {by_plant}\nDowntime by machine type: {by_type}\n\n"
            f"RISK\nConcentration of downtime in one plant/type suggests a targeted intervention "
            f"would have outsized impact.\n\n"
            f"BUSINESS IMPACT\nReducing downtime at the top contributor has the largest expected "
            f"availability improvement fleet-wide.\n\n"
            f"RECOMMENDED ACTION\nPrioritize root-cause review and preventive maintenance budget "
            f"toward the top plant/machine type identified above.\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; totals are cumulative across the full simulation window."
        )

    if route == "priorities":
        queue = context["priority_queue"]
        lines = [f"#{q['intervention_priority_rank']} {q['machine_id']} — {q['priority']}: {q['action']}" for q in queue]
        return (
            f"FINDING\nThe top {len(queue)} machines to service, in priority order, are listed below.\n\n"
            f"EVIDENCE\n" + "\n".join(lines) + "\n\n"
            f"RISK\nOrdering combines failure probability, asset criticality, and financial exposure.\n\n"
            f"BUSINESS IMPACT\nSee business_impact.csv for per-machine financial exposure.\n\n"
            f"RECOMMENDED ACTION\nDispatch technicians per this order, subject to daily capacity "
            f"(see the optimizer report for a capacity-constrained schedule).\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; assumes flat per-job duration in the simple queue "
            f"(the optimizer report accounts for capacity more precisely)."
        )

    if route == "production_risk":
        return (
            f"FINDING\nExpected production at risk fleet-wide: "
            f"{context['total_expected_production_loss_units']:,.0f} units.\n\n"
            f"EVIDENCE\nTotal expected financial impact of failure risk: "
            f"INR {context['total_expected_financial_impact_inr']:,.0f}.\n\n"
            f"RISK\nThis is an expected-value estimate (probability-weighted), not a certainty.\n\n"
            f"BUSINESS IMPACT\nSee above.\n\n"
            f"RECOMMENDED ACTION\nAddress CRITICAL/HIGH priority machines first to reduce this exposure "
            f"(see maintenance_recommendations.csv).\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; production loss uses a flat average-load assumption."
        )

    if route == "expensive_modes":
        modes = context["top_failure_modes_by_total_cost"]
        lines = [f"{k}: total INR {v['sum']:,.0f} across {int(v['count'])} events (avg INR {v['mean']:,.0f})"
                  for k, v in modes.items()]
        return (
            f"FINDING\nThe most expensive failure modes fleet-wide, by total repair cost, are: "
            f"{', '.join(modes.keys())}.\n\n"
            f"EVIDENCE\n" + "\n".join(lines) + "\n\n"
            f"RISK\nHigh-cost failure modes disproportionately affect the maintenance budget even if "
            f"they are not the most frequent.\n\n"
            f"BUSINESS IMPACT\nSee totals above; these are historical repair costs, not future projections.\n\n"
            f"RECOMMENDED ACTION\nInvestigate design or process changes that specifically target the "
            f"top failure mode's root cause.\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; costs are planning assumptions defined in config/settings.py."
        )

    if route == "daily_summary":
        counts = context["priority_counts"]
        return (
            f"FINDING\nOf {context['total_machines']} machines, current priority breakdown is: "
            f"{counts}.\n\n"
            f"EVIDENCE\nTotal expected financial impact across the fleet: "
            f"INR {context['total_expected_impact_inr']:,.0f}.\n\n"
            f"RISK\nCRITICAL and HIGH priority machines represent the near-term risk concentration.\n\n"
            f"BUSINESS IMPACT\nSee above.\n\n"
            f"RECOMMENDED ACTION\nReview the maintenance priority queue and dispatch technicians per "
            f"today's capacity-constrained schedule.\n\n"
            f"LIMITATIONS\nSynthetic demo dataset; snapshot as of the latest simulated day."
        )

    return (
        "FINDING\nInsufficient evidence in the available data.\n\nEVIDENCE\nNone.\n\nRISK\nN/A\n\n"
        "BUSINESS IMPACT\nN/A\n\nRECOMMENDED ACTION\nRephrase the question.\n\nLIMITATIONS\nLocal fallback mode."
    )



def _call_gemini(question: str, context: dict) -> str:
    """Call Gemini through its REST generateContent API."""
    import requests
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM.model}:generateContent"
    response = requests.post(
        url,
        params={"key": LLM.api_key},
        json={
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": (
                f"Question: {question}\\n\\nContext JSON:\\n{json.dumps(context, default=str)}"
            )}]}],
            "generationConfig": {"maxOutputTokens": 700, "temperature": 0.2},
        },
        timeout=45,
    )
    response.raise_for_status()
    payload = response.json()
    parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    answer = "".join(part.get("text", "") for part in parts)
    if not answer.strip():
        raise ValueError("Gemini returned an empty response.")
    return answer.strip()

def ask(question: str) -> dict:
    route, context = route_and_build(question)
    log.info("Routed question to '%s'", route)

    if LLM.fallback_mode:
        answer = _fallback_response(route, context, question)
        mode = "local_fallback"
    else:
        try:
            if LLM.provider == "anthropic":
                answer = _call_anthropic(question, context)
            elif LLM.provider == "openai":
                answer = _call_openai(question, context)
            elif LLM.provider == "gemini":
                answer = _call_gemini(question, context)
            else:
                raise ValueError(f"Unknown LLM_PROVIDER: {LLM.provider}")
            mode = f"api:{LLM.provider}"
        except Exception as e:  # noqa: BLE001
            log.warning("LLM API call failed (%s) — falling back to local template.", e)
            answer = _fallback_response(route, context, question)
            mode = "local_fallback_after_api_error"

    return {"question": question, "route": route, "mode": mode, "context": context, "answer": answer}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    result = ask(args.question)
    print(f"\n[mode: {result['mode']} | route: {result['route']}]\n")
    print(result["answer"])


if __name__ == "__main__":
    main()


def run_diagnostics() -> dict:
    """Exercise retrieval + answer generation and report whether a real LLM ran."""
    question = "Which machines are most likely to fail?"
    route, context = route_and_build(question)
    data_ok = bool(context.get("available")) and bool(context.get("machines"))
    result = ask(question) if data_ok else None
    answer = result["answer"] if result else ""
    mode = result["mode"] if result else "not_run"
    required = ["FINDING", "EVIDENCE", "RISK", "BUSINESS IMPACT",
                "RECOMMENDED ACTION", "LIMITATIONS"]
    sections_ok = all(header in answer for header in required)
    known_ids = {str(m.get("machine_id", "")).upper() for m in context.get("machines", [])}
    mentioned_ids = set(re.findall(r"M-?\d{3,4}", answer.upper()))
    mentioned_ids = {re.sub(r"^M(\d)", r"M-\1", mid) for mid in mentioned_ids}
    known_normalized = {re.sub(r"^M(\d)", r"M-\1", mid) for mid in known_ids}
    ids_ok = bool(known_normalized) and bool(mentioned_ids) and mentioned_ids.issubset(known_normalized)
    real_llm = mode.startswith("api:")
    api_failed = mode == "local_fallback_after_api_error"
    checks = [
        {"name": "Analytics data retrieval", "status": "pass" if data_ok else "fail",
         "detail": f"Route: {route}; retrieved {len(context.get('machines', []))} risk-ranked machines." if data_ok else "Risk analytics report is unavailable."},
        {"name": "LLM provider execution", "status": "pass" if real_llm else ("fail" if api_failed else "warning"),
         "detail": f"Live provider response received ({mode})." if real_llm else ("Provider call failed; local fallback was used." if api_failed else "No provider key configured; deterministic local fallback is active.")},
        {"name": "Answer structure", "status": "pass" if sections_ok else "fail",
         "detail": "All six required answer sections are present." if sections_ok else "One or more required answer sections are missing."},
        {"name": "Machine-ID grounding", "status": "pass" if ids_ok else "fail",
         "detail": f"Answer references known fleet IDs: {', '.join(sorted(mentioned_ids))}." if ids_ok else "Could not verify answer machine IDs against retrieved fleet context."},
    ]
    overall = "pass" if all(c["status"] == "pass" for c in checks) else (
        "fail" if any(c["status"] == "fail" for c in checks) else "warning")
    return {"status": overall, "provider": LLM.provider or "not_configured",
            "model": LLM.model if LLM.provider else None,
            "mode": mode, "route": route, "checks": checks,
            "answer_preview": answer[:1200]}
