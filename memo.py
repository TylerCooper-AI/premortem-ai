"""Executive memo generator for PreMortem AI Trust Collapse Simulator."""

from typing import List


def build_executive_memo(
    kpis: dict,
    safe_ceiling: float,
    scenario: str,
    viral_incident: bool,
    automation_pct: float,
    human_mandatory_case_types: List[str],
) -> str:
    """
    Build a 6-10 line executive memo with:
    - headline risk statement (trust fragility)
    - key drivers (premium tier, high emotional types)
    - recommendation (keep automation below safe ceiling; enforce human mandatory list)
    - what to monitor (premium escalations, SLA breaches, complaint signals)
    """
    trust = kpis.get("trust_stability_index", 0)
    escalation = kpis.get("projected_escalation_rate", 0) * 100
    sla = kpis.get("projected_sla_breach_rate", 0) * 100
    revenue_at_risk = kpis.get("revenue_at_risk", 0)
    premium_churn = kpis.get("churn_delta_by_tier", {}).get("Premium", 0) * 100

    above_ceiling = automation_pct > safe_ceiling
    risk_level = "HIGH" if trust < 60 else "ELEVATED" if trust < 75 else "MANAGEABLE"

    lines = []

    # Headline
    if viral_incident:
        lines.append(
            f"🚨 VIRAL INCIDENT ACTIVE — Trust fragility under {scenario}: "
            f"Trust Stability Index at {trust:.0f} ({risk_level} risk)."
        )
    else:
        lines.append(
            f"Trust Stability Index at {trust:.0f} ({risk_level} risk) under {scenario} scenario. "
            f"Current automation ({automation_pct:.0f}%) {'exceeds' if above_ceiling else 'within'} safe ceiling ({safe_ceiling:.0f}%)."
        )

    # Key drivers
    drivers = []
    if premium_churn > 1:
        drivers.append(f"Premium tier churn delta +{premium_churn:.1f}pp")
    if escalation > 15:
        drivers.append(f"escalation rate {escalation:.1f}%")
    if sla > 10:
        drivers.append(f"SLA breach {sla:.1f}%")
    if drivers:
        lines.append(f"Key drivers: {', '.join(drivers)}. High-emotion case types (Portfolio Volatility, Trade Dispute, Account Locked) amplify risk.")

    # Revenue
    lines.append(f"Revenue at risk: ${revenue_at_risk:,.0f}.")

    # Recommendation
    lines.append(
        f"Recommendation: Keep automation below {safe_ceiling:.0f}%. "
        f"Enforce human mandatory for: {', '.join(human_mandatory_case_types) or 'all high-compliance types'}."
    )

    # Monitor
    lines.append(
        "Monitor: Premium escalations, SLA breach trends, and complaint signals from AI-handled High-compliance cases."
    )

    return "\n\n".join(lines)
