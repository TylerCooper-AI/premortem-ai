"""PreMortem AI simulation engine with viral amplification and safe automation ceiling."""

import pandas as pd
import numpy as np
from premortem.model import (
    apply_scenario_multipliers,
    evaluate_case_outcome,
    compute_kpis,
)


def run_simulation(
    df: pd.DataFrame,
    automation_pct: float,
    ai_conf_threshold: float,
    scenario: str,
    viral_incident: bool,
    headcount_delta_pct: float,
    human_mandatory_case_types: list,
    trust_target: float,
    seed: int = 42,
) -> dict:
    """
    Run full simulation: apply scenario, assign AI/human, evaluate outcomes, compute KPIs.
    If viral_incident=True, apply viral amplification to churn, revenue, SLA, escalation.
    """
    rng = np.random.default_rng(seed)

    # 1) Apply scenario multipliers
    df2 = apply_scenario_multipliers(df, scenario, headcount_delta_pct)

    # 2) Decide per case whether AI is used
    use_ai_roll = rng.random(len(df2))
    human_mandatory_mask = df2["case_type"].isin(human_mandatory_case_types)
    use_ai = (use_ai_roll < automation_pct / 100.0) & (~human_mandatory_mask)

    # 3) Compute per-case outcomes
    outcomes = []
    for idx, row in df2.iterrows():
        outcome = evaluate_case_outcome(
            row=row,
            use_ai=use_ai.loc[idx],
            ai_conf_threshold=ai_conf_threshold,
            human_mandatory=human_mandatory_mask.loc[idx],
            scenario=scenario,
            rng=rng,
        )
        outcomes.append(outcome)

    outcome_df = pd.DataFrame(outcomes)
    sim_df = pd.concat([df2.reset_index(drop=True), outcome_df], axis=1)

    # 4) Aggregate KPIs
    kpis = compute_kpis(sim_df)

    # 5) Viral amplification
    if viral_incident:
        viral_coeff = 1.25
        trust_index = kpis["trust_stability_index"]
        amplification = 1 + viral_coeff * max(0, trust_target - trust_index) / 100

        kpis["churn_overall_delta_90d"] *= amplification
        kpis["revenue_at_risk"] *= amplification
        kpis["projected_sla_breach_rate"] = min(
            1, kpis["projected_sla_breach_rate"] * (1 + 0.35 * (amplification - 1))
        )
        kpis["projected_escalation_rate"] = min(
            1, kpis["projected_escalation_rate"] * (1 + 0.25 * (amplification - 1))
        )

        # Recompute trust_index after amplification
        trust_index = 100.0
        trust_index -= 35 * kpis["projected_escalation_rate"]
        trust_index -= 25 * kpis["projected_sla_breach_rate"]
        trust_index -= 30 * max(0, kpis["churn_overall_delta_90d"] * 10)
        trust_index -= 20 * kpis["compliance_penalty_rate"]
        premium_churn = kpis["churn_delta_by_tier"].get("Premium", 0)
        if premium_churn > 0.01:
            trust_index -= 10
        kpis["trust_stability_index"] = max(0, min(100, trust_index))

    return {
        "kpis": kpis,
        "sim_case_level_df": sim_df,
    }


def compute_safe_automation_ceiling(
    df: pd.DataFrame,
    ai_conf_threshold: float,
    scenario: str,
    viral_incident: bool,
    headcount_delta_pct: float,
    human_mandatory_case_types: list,
    trust_target: float,
    sample_size: int = 8000,
    seed: int = 42,
) -> tuple[float, pd.DataFrame]:
    """
    Sweep automation_pct from 0 to 100 in steps of 2, find max where trust_index >= trust_target.
    Returns (safe_ceiling_pct, trust_curve_df with columns automation_pct, trust_index).
    """
    # Subsample for speed
    if len(df) > sample_size:
        rng = np.random.default_rng(seed)
        df_sample = df.sample(n=sample_size, random_state=rng).reset_index(drop=True)
    else:
        df_sample = df

    automation_steps = np.arange(0, 101, 5)  # Step 5 for speed (21 runs vs 51)
    trust_values = []

    for ap in automation_steps:
        result = run_simulation(
            df=df_sample,
            automation_pct=float(ap),
            ai_conf_threshold=ai_conf_threshold,
            scenario=scenario,
            viral_incident=viral_incident,
            headcount_delta_pct=headcount_delta_pct,
            human_mandatory_case_types=human_mandatory_case_types,
            trust_target=trust_target,
            seed=seed + int(ap),
        )
        trust_values.append(result["kpis"]["trust_stability_index"])

    trust_curve_df = pd.DataFrame({
        "automation_pct": automation_steps,
        "trust_index": trust_values,
    })

    # Find max automation where trust >= target
    safe_ceiling = 0.0
    for ap, ti in zip(automation_steps, trust_values):
        if ti >= trust_target:
            safe_ceiling = ap
        else:
            break

    return safe_ceiling, trust_curve_df
