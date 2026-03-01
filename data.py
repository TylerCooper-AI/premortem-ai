"""Synthetic case data generator for PreMortem AI Trust Collapse Simulator."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# Case type metadata: emotional intensity, compliance sensitivity, base handle time, base escalation, base churn
CASE_TYPE_CONFIG = {
    "Password Reset": {"emotional": 0.2, "compliance": "Low", "handle_min": 8, "escalation": 0.02, "churn": 0.01},
    "Transfer Status": {"emotional": 0.3, "compliance": "Low", "handle_min": 12, "escalation": 0.03, "churn": 0.02},
    "Tax Docs": {"emotional": 0.4, "compliance": "High", "handle_min": 25, "escalation": 0.08, "churn": 0.04},
    "Portfolio Volatility": {"emotional": 0.85, "compliance": "Medium", "handle_min": 35, "escalation": 0.15, "churn": 0.12},
    "Trade Dispute": {"emotional": 0.9, "compliance": "High", "handle_min": 45, "escalation": 0.22, "churn": 0.18},
    "Account Locked": {"emotional": 0.75, "compliance": "Medium", "handle_min": 20, "escalation": 0.12, "churn": 0.10},
    "Fees Question": {"emotional": 0.5, "compliance": "Low", "handle_min": 15, "escalation": 0.05, "churn": 0.03},
    "Crypto Issue": {"emotional": 0.65, "compliance": "Medium", "handle_min": 30, "escalation": 0.10, "churn": 0.08},
}

# Revenue weight by tier and AUM bucket
TIER_REVENUE_WEIGHTS = {
    "Retail": {"<25k": 0.3, "25-100k": 0.6, "100-250k": 1.0, "250k-1M": 1.5, ">1M": 2.0},
    "Plus": {"<25k": 0.5, "25-100k": 1.0, "100-250k": 1.8, "250k-1M": 2.5, ">1M": 3.5},
    "Premium": {"<25k": 1.0, "25-100k": 2.0, "100-250k": 3.0, "250k-1M": 4.5, ">1M": 6.0},
}


def generate_synthetic_cases(n_cases: int = 50000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic support case data for stress testing AI automation scenarios.

    Args:
        n_cases: Number of cases to generate
        seed: Random seed for reproducibility

    Returns:
        DataFrame with case_id, created_date, client_tier, aum_bucket, case_type,
        emotional_intensity, base_handle_time_min, base_escalation_prob, base_churn_prob_90d,
        revenue_weight, compliance_sensitivity
    """
    rng = np.random.default_rng(seed)

    case_types = list(CASE_TYPE_CONFIG.keys())
    client_tiers = ["Retail", "Plus", "Premium"]
    aum_buckets = ["<25k", "25-100k", "100-250k", "250k-1M", ">1M"]

    # Tier distribution: more Retail, fewer Premium
    tier_probs = [0.55, 0.30, 0.15]
    tier_choices = rng.choice(client_tiers, size=n_cases, p=tier_probs)

    # AUM bucket distribution (varies by tier)
    aum_choices = []
    for tier in tier_choices:
        if tier == "Retail":
            probs = [0.35, 0.35, 0.20, 0.08, 0.02]
        elif tier == "Plus":
            probs = [0.15, 0.25, 0.30, 0.22, 0.08]
        else:
            probs = [0.05, 0.10, 0.20, 0.35, 0.30]
        aum_choices.append(rng.choice(aum_buckets, p=probs))

    # Case type distribution (slightly higher for high-emotion types in stress)
    case_type_probs = [0.18, 0.15, 0.12, 0.12, 0.10, 0.12, 0.13, 0.08]
    case_type_choices = rng.choice(case_types, size=n_cases, p=case_type_probs)

    # Build rows
    rows = []
    base_date = datetime(2024, 1, 1)
    for i in range(n_cases):
        case_type = case_type_choices[i]
        tier = tier_choices[i]
        aum = aum_choices[i]

        config = CASE_TYPE_CONFIG[case_type]
        emotional = config["emotional"] + rng.uniform(-0.05, 0.1)
        emotional = np.clip(emotional, 0, 1)

        handle_min = config["handle_min"] * (0.85 + rng.uniform(0, 0.3))
        escalation = config["escalation"] * (0.8 + rng.uniform(0, 0.4))
        escalation = np.clip(escalation, 0, 1)

        # Churn higher for Premium and high emotional
        churn_base = config["churn"]
        if tier == "Premium":
            churn_base *= 1.4
        if emotional > 0.7:
            churn_base *= 1.3
        churn = churn_base * (0.9 + rng.uniform(0, 0.2))
        churn = np.clip(churn, 0, 1)

        revenue_weight = TIER_REVENUE_WEIGHTS[tier][aum] * (0.9 + rng.uniform(0, 0.2))

        # Random created date over ~6 months
        days_offset = int(rng.uniform(0, 180))
        created_date = base_date + timedelta(days=days_offset)

        rows.append({
            "case_id": f"CASE-{i+1:06d}",
            "created_date": created_date,
            "client_tier": tier,
            "aum_bucket": aum,
            "case_type": case_type,
            "emotional_intensity": emotional,
            "base_handle_time_min": handle_min,
            "base_escalation_prob": escalation,
            "base_churn_prob_90d": churn,
            "revenue_weight": revenue_weight,
            "compliance_sensitivity": config["compliance"],
        })

    return pd.DataFrame(rows)
