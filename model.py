"""PreMortem AI model logic: scenario multipliers, case outcomes, and KPI computation."""

import pandas as pd
import numpy as np

# Scenario mapping: vol_mult, emotion_mult, inbound_mult
SCENARIO_CONFIG = {
    "Calm": {"vol_mult": 1.0, "emotion_mult": 1.0, "inbound_mult": 1.0},
    "Volatility Spike": {"vol_mult": 1.25, "emotion_mult": 1.2, "inbound_mult": 1.3},
    "Crash Week": {"vol_mult": 1.6, "emotion_mult": 1.45, "inbound_mult": 1.8},
}


def apply_scenario_multipliers(
    df: pd.DataFrame, scenario: str, headcount_delta_pct: float
) -> pd.DataFrame:
    """
    Apply scenario-based multipliers to case attributes.
    Lower headcount => reduced capacity => higher SLA breach proxy.

    Args:
        df: Case-level DataFrame
        scenario: "Calm", "Volatility Spike", or "Crash Week"
        headcount_delta_pct: -0.3 to 0.3 (negative = fewer staff)

    Returns:
        Copy of df with added columns: vol_mult, emotion_mult, inbound_mult,
        effective_escalation_base, effective_churn_base, effective_handle_time,
        capacity_factor (for SLA proxy)
    """
    config = SCENARIO_CONFIG.get(scenario, SCENARIO_CONFIG["Calm"])
    df2 = df.copy()

    df2["vol_mult"] = config["vol_mult"]
    df2["emotion_mult"] = config["emotion_mult"]
    df2["inbound_mult"] = config["inbound_mult"]

    # Effective emotion-adjusted escalation and churn bases
    df2["effective_escalation_base"] = (
        df2["base_escalation_prob"] * config["emotion_mult"]
    ).clip(0, 1)
    df2["effective_churn_base"] = (
        df2["base_churn_prob_90d"] * config["emotion_mult"]
    ).clip(0, 1)
    df2["effective_handle_time"] = df2["base_handle_time_min"] * config["vol_mult"]

    # Capacity factor: headcount delta affects ability to handle volume
    # Negative headcount => capacity < 1 => higher SLA breach risk
    capacity_factor = 1.0 + (headcount_delta_pct / 100.0)
    df2["capacity_factor"] = np.maximum(0.5, capacity_factor)

    return df2


def evaluate_case_outcome(
    row: pd.Series,
    use_ai: bool,
    ai_conf_threshold: float,
    human_mandatory: bool,
    scenario: str,
    rng: np.random.Generator,
) -> dict:
    """
    Evaluate a single case outcome (escalation, SLA breach proxy, churn).

    Logic:
    - If human_mandatory=True => always human outcome (no AI)
    - If use_ai: handle time reduced for low emotion + Low compliance;
      escalation increases with emotion, compliance, (1-ai_conf);
      churn increases if escalation, especially Premium, more under Crash Week
    - If human: baseline probabilities, slightly increased under surge

    Returns:
        dict with: escalated, sla_breach, churn_90d, handle_time_min,
        ai_handled, compliance_penalty (True if High compliance + AI without mandatory)
    """
    scenario_config = SCENARIO_CONFIG.get(scenario, SCENARIO_CONFIG["Calm"])
    emotion_mult = scenario_config["emotion_mult"]
    inbound_mult = scenario_config["inbound_mult"]

    # Human mandatory overrides use_ai
    if human_mandatory:
        use_ai = False

    escalated = False
    sla_breach = False
    churn_90d = 0.0
    handle_time = row["effective_handle_time"]
    compliance_penalty = False

    if use_ai:
        # AI handle time: reduced for low emotion and Low compliance
        if row["emotional_intensity"] < 0.5 and row["compliance_sensitivity"] == "Low":
            handle_time *= 0.6
        elif row["emotional_intensity"] < 0.7:
            handle_time *= 0.8
        else:
            handle_time *= 1.0  # no reduction for high emotion

        # Escalation probability: increases with emotion, compliance, (1-ai_conf)
        esc_base = row["effective_escalation_base"]
        compliance_factor = 1.5 if row["compliance_sensitivity"] == "High" else (
            1.2 if row["compliance_sensitivity"] == "Medium" else 1.0
        )
        ai_risk = 1.0 - ai_conf_threshold
        esc_prob = min(1.0, esc_base * compliance_factor * (1 + ai_risk * 2))

        if rng.random() < esc_prob:
            escalated = True

        # Compliance penalty: High compliance + AI handled (without mandatory human)
        if row["compliance_sensitivity"] == "High" and not human_mandatory:
            compliance_penalty = True

        # Churn: base + extra if escalated
        churn_base = row["effective_churn_base"]
        if escalated:
            churn_boost = 1.5  # escalation drives churn
            if row["client_tier"] == "Premium":
                churn_boost = 2.0
            if scenario == "Crash Week":
                churn_boost *= 1.3
            churn_90d = min(1.0, churn_base * churn_boost)
        else:
            churn_90d = churn_base * 0.9

        # SLA breach proxy: higher for AI on complex cases under surge
        if inbound_mult > 1.2 and row["emotional_intensity"] > 0.6:
            sla_breach = rng.random() < 0.15


    else:
        # Human handling
        esc_prob = row["effective_escalation_base"] * 1.0
        if inbound_mult > 1.3:
            esc_prob *= 1.15  # surge delays
        esc_prob = min(1.0, esc_prob)

        if rng.random() < esc_prob:
            escalated = True

        churn_base = row["effective_churn_base"]
        if escalated:
            churn_90d = min(1.0, churn_base * 1.3)
        else:
            churn_90d = churn_base

        # SLA breach: human capacity under surge
        if inbound_mult > 1.2 and row["capacity_factor"] < 1.0:
            sla_breach = rng.random() < 0.12

    # Final churn draw
    churn_realized = rng.random() < churn_90d

    return {
        "escalated": escalated,
        "sla_breach": sla_breach,
        "churn_90d": churn_90d,
        "churn_realized": churn_realized,
        "handle_time_min": handle_time,
        "ai_handled": use_ai,
        "compliance_penalty": compliance_penalty,
    }


def compute_kpis(sim_df: pd.DataFrame) -> dict:
    """
    Compute aggregate KPIs from simulation results.

    Returns:
        dict with: trust_stability_index, projected_escalation_rate,
        projected_sla_breach_rate, churn_overall_delta_90d, churn_delta_by_tier,
        revenue_at_risk, compliance_penalty_rate
    """
    n = len(sim_df)
    if n == 0:
        return {
            "trust_stability_index": 100,
            "projected_escalation_rate": 0,
            "projected_sla_breach_rate": 0,
            "churn_overall_delta_90d": 0,
            "churn_delta_by_tier": {},
            "revenue_at_risk": 0,
            "compliance_penalty_rate": 0,
        }

    # Baseline churn (simplified: use mean of base_churn_prob_90d as proxy for "before" state)
    baseline_churn = sim_df["base_churn_prob_90d"].mean()
    actual_churn_rate = sim_df["churn_realized"].mean() if "churn_realized" in sim_df else sim_df["churn_90d"].mean()
    churn_delta = actual_churn_rate - baseline_churn

    escalation_rate = sim_df["escalated"].mean()
    sla_breach_rate = sim_df["sla_breach"].mean()

    # Compliance penalty for High compliance handled by AI without mandatory human
    compliance_penalty_rate = 0.0
    ai_high_compliance = sim_df[(sim_df["ai_handled"]) & (sim_df["compliance_penalty"])]
    if len(ai_high_compliance) > 0:
        compliance_penalty_rate = len(ai_high_compliance) / n

    # Revenue at risk: churn_realized * revenue_weight, summed
    revenue_at_risk = 0.0
    if "churn_realized" in sim_df and "revenue_weight" in sim_df:
        revenue_at_risk = (sim_df["churn_realized"] * sim_df["revenue_weight"]).sum() * 1000  # scale to dollars

    # Churn delta by tier
    churn_delta_by_tier = {}
    for tier in sim_df["client_tier"].unique():
        tier_df = sim_df[sim_df["client_tier"] == tier]
        base_tier = tier_df["base_churn_prob_90d"].mean()
        actual_tier = tier_df["churn_realized"].mean() if "churn_realized" in tier_df else tier_df["churn_90d"].mean()
        churn_delta_by_tier[tier] = actual_tier - base_tier

    # Trust Stability Index (0-100)
    # Start at 100, subtract penalties:
    # - 35 * escalation_rate
    # - 25 * sla_breach_rate
    # - 30 * max(0, churn_delta * 10)
    # - 20 * compliance_penalty_rate
    # + 10 if Premium churn delta > 0.01
    trust_index = 100.0
    trust_index -= 35 * escalation_rate
    trust_index -= 25 * sla_breach_rate
    trust_index -= 30 * max(0, churn_delta * 10)
    trust_index -= 20 * compliance_penalty_rate

    premium_churn_delta = churn_delta_by_tier.get("Premium", 0)
    if premium_churn_delta > 0.01:
        trust_index -= 10

    trust_index = max(0, min(100, trust_index))

    return {
        "trust_stability_index": trust_index,
        "projected_escalation_rate": escalation_rate,
        "projected_sla_breach_rate": sla_breach_rate,
        "churn_overall_delta_90d": churn_delta,
        "churn_delta_by_tier": churn_delta_by_tier,
        "revenue_at_risk": revenue_at_risk,
        "compliance_penalty_rate": compliance_penalty_rate,
    }
