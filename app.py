"""PreMortem AI: Trust Collapse Simulator — Streamlit App."""

import streamlit as st
from premortem.data import generate_synthetic_cases
from premortem.sim import run_simulation, compute_safe_automation_ceiling
from premortem.viz import trust_curve_fig, heatmap_fig, cascade_sankey_fig, kpi_gauges_fig
from premortem.memo import build_executive_memo

# Page config
st.set_page_config(
    page_title="PreMortem AI: Trust Collapse Simulator",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Title + thesis
st.title("PreMortem AI: Trust Collapse Simulator")
st.markdown(
    "> **\"AI doesn't fail gradually in finance — it fails emotionally.\"**"
)

# Purpose intro
with st.expander("What is this?", expanded=True):
    st.markdown("""
    **Internal executive tool** to stress-test your AI automation strategy *before* it fails in production.

    - **What it does:** Simulates how support cases (password resets, trade disputes, portfolio volatility, etc.) flow through AI vs human handling — and how trust, escalations, and churn respond under different conditions.
    - **Why it matters:** When markets crash or a bad AI outcome goes viral, trust can collapse faster than automation saves costs. This tool shows where your safe automation ceiling is — and when it drops.
    - **How to use it:** Adjust the controls in the sidebar (automation %, scenario, viral incident). The dashboard updates automatically with Trust Index, Revenue at Risk, and recommendations.
    """)

st.markdown("---")

# Sidebar controls
with st.sidebar:
    st.header("Stress Lab Controls")
    st.caption("Simulate different automation levels and market conditions to see impact on trust and revenue.")
    automation_pct = st.slider(
        "Automation %",
        min_value=0,
        max_value=100,
        value=60,
        step=2,
        help="Percentage of eligible cases handled by AI",
    )
    ai_conf_threshold = st.slider(
        "AI Confidence Threshold",
        min_value=0.5,
        max_value=0.99,
        value=0.85,
        step=0.01,
        help="Higher = more conservative AI routing",
    )
    scenario = st.selectbox(
        "Scenario",
        options=["Calm", "Volatility Spike", "Crash Week"],
        index=0,
        help="Market/stress scenario",
    )
    viral_incident = st.toggle(
        "Viral Incident",
        value=False,
        help="Amplify trust collapse when trust drops below target",
    )
    headcount_delta_pct = st.slider(
        "Headcount Delta %",
        min_value=-30,
        max_value=30,
        value=0,
        step=5,
        help="Simulate staffing changes: negative = fewer agents (higher SLA breach risk under surge); positive = more agents (more capacity).",
    )
    trust_target = st.slider(
        "Trust Target",
        min_value=50,
        max_value=95,
        value=75,
        step=5,
        help="Minimum acceptable Trust Stability Index",
    )
    human_mandatory_case_types = st.multiselect(
        "Human Mandatory Case Types",
        options=[
            "Password Reset",
            "Transfer Status",
            "Tax Docs",
            "Portfolio Volatility",
            "Trade Dispute",
            "Account Locked",
            "Fees Question",
            "Crypto Issue",
        ],
        default=["Trade Dispute", "Portfolio Volatility", "Tax Docs"],
        help="Case types that must always go to human",
    )

# Cache synthetic data
@st.cache_data
def load_data():
    return generate_synthetic_cases(n_cases=50000, seed=42)

df = load_data()

# Cached simulation - recompute when params change (reactive updates)
@st.cache_data(ttl=300)
def run_cached_simulation(
    automation_pct,
    ai_conf_threshold,
    scenario,
    viral_incident,
    headcount_delta_pct,
    trust_target,
    human_mandatory_tuple,
):
    df_full = load_data()
    # Use 10k sample for responsive updates (full 50k takes ~30s)
    df_run = df_full.sample(n=min(10000, len(df_full)), random_state=42)
    return run_simulation(
        df=df_run,
        automation_pct=automation_pct,
        ai_conf_threshold=ai_conf_threshold,
        scenario=scenario,
        viral_incident=viral_incident,
        headcount_delta_pct=headcount_delta_pct,
        human_mandatory_case_types=list(human_mandatory_tuple),
        trust_target=trust_target,
        seed=42,
    )

@st.cache_data(ttl=300)
def run_cached_ceiling(
    ai_conf_threshold,
    scenario,
    viral_incident,
    headcount_delta_pct,
    trust_target,
    human_mandatory_tuple,
):
    df_full = load_data()
    return compute_safe_automation_ceiling(
        df=df_full,
        ai_conf_threshold=ai_conf_threshold,
        scenario=scenario,
        viral_incident=viral_incident,
        headcount_delta_pct=headcount_delta_pct,
        human_mandatory_case_types=list(human_mandatory_tuple),
        trust_target=trust_target,
        sample_size=4000,
        seed=42,
    )

human_mandatory_tuple = tuple(sorted(human_mandatory_case_types))

with st.spinner("Running simulation..."):
    result = run_cached_simulation(
        automation_pct, ai_conf_threshold, scenario, viral_incident,
        headcount_delta_pct, trust_target, human_mandatory_tuple,
    )

with st.spinner("Computing safe automation ceiling..."):
    safe_ceiling, trust_curve_df = run_cached_ceiling(
        ai_conf_threshold, scenario, viral_incident,
        headcount_delta_pct, trust_target, human_mandatory_tuple,
    )

kpis = result["kpis"]
sim_df = result["sim_case_level_df"]

# KPI row
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Trust Stability Index", f"{kpis['trust_stability_index']:.0f}", delta=None)
with col2:
    st.metric("Safe Automation Ceiling (%)", f"{safe_ceiling:.0f}%", delta=None)
with col3:
    st.metric("Revenue at Risk ($)", f"${kpis['revenue_at_risk']:,.0f}", delta=None)
with col4:
    st.metric("Escalation Rate (%)", f"{kpis['projected_escalation_rate']*100:.1f}%", delta=None)
with col5:
    st.metric("SLA Breach Rate (%)", f"{kpis['projected_sla_breach_rate']*100:.1f}%", delta=None)

st.markdown("---")

# KPI gauges
st.subheader("KPI Gauges")
fig_gauges = kpi_gauges_fig(
    trust_index=kpis["trust_stability_index"],
    escalation_rate=kpis["projected_escalation_rate"],
    sla_breach_rate=kpis["projected_sla_breach_rate"],
)
st.plotly_chart(fig_gauges, use_container_width=True)

# Trust curve
st.subheader("Trust Curve: Automation vs Stability")
fig_trust = trust_curve_fig(
    trust_curve_df=trust_curve_df,
    current_automation_pct=automation_pct,
    safe_ceiling=safe_ceiling,
    trust_target=trust_target,
)
st.plotly_chart(fig_trust, use_container_width=True)

# Heatmap + Sankey side by side
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Risk Heatmap (Tier × Case Type)")
    fig_heat = heatmap_fig(sim_df)
    st.plotly_chart(fig_heat, use_container_width=True)

with col_right:
    st.subheader("Escalation Cascade")
    fig_sankey = cascade_sankey_fig(sim_df)
    st.plotly_chart(fig_sankey, use_container_width=True)

# Memo
st.markdown("---")
st.subheader("Executive Memo")
memo = build_executive_memo(
    kpis=kpis,
    safe_ceiling=safe_ceiling,
    scenario=scenario,
    viral_incident=viral_incident,
    automation_pct=automation_pct,
    human_mandatory_case_types=human_mandatory_case_types,
)
st.container()
st.info(memo)
