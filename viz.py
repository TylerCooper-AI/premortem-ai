"""Plotly visualizations for PreMortem AI Trust Collapse Simulator."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def trust_curve_fig(
    trust_curve_df: pd.DataFrame,
    current_automation_pct: float,
    safe_ceiling: float,
    trust_target: float,
) -> go.Figure:
    """
    Line plot: trust_index vs automation_pct.
    - Horizontal dashed line at trust_target
    - Vertical red line at safe_ceiling
    - Marker for current automation_pct
    - Shade region where trust_index < trust_target (fragility zone)
    """
    fig = go.Figure()

    # Fragility zone (trust < target)
    below_target = trust_curve_df[trust_curve_df["trust_index"] < trust_target]
    if len(below_target) > 0:
        fig.add_trace(
            go.Scatter(
                x=below_target["automation_pct"],
                y=below_target["trust_index"],
                fill="tozeroy",
                fillcolor="rgba(255, 99, 71, 0.3)",
                line=dict(color="rgba(255, 99, 71, 0.5)", width=0),
                name="Fragility Zone",
                showlegend=True,
            )
        )

    # Main trust curve
    fig.add_trace(
        go.Scatter(
            x=trust_curve_df["automation_pct"],
            y=trust_curve_df["trust_index"],
            mode="lines",
            line=dict(color="#2E86AB", width=3),
            name="Trust Stability Index",
        )
    )

    # Horizontal dashed line at trust_target
    fig.add_hline(
        y=trust_target,
        line_dash="dash",
        line_color="#06A77D",
        annotation_text=f"Target: {trust_target}",
    )

    # Vertical line at safe_ceiling
    fig.add_vline(
        x=safe_ceiling,
        line_color="red",
        line_width=2,
        annotation_text=f"Safe ceiling: {safe_ceiling}%",
    )

    # Current automation marker - interpolate trust at current automation
    idx = (trust_curve_df["automation_pct"] - current_automation_pct).abs().argmin()
    approx_trust = trust_curve_df.iloc[idx]["trust_index"]
    fig.add_trace(
        go.Scatter(
            x=[current_automation_pct],
            y=[approx_trust],
            mode="markers",
            marker=dict(size=14, color="#E94F37", symbol="diamond", line=dict(width=2, color="white")),
            name=f"Current: {current_automation_pct}%",
        )
    )

    fig.update_layout(
        title="Trust Stability Index vs Automation %",
        xaxis_title="Automation %",
        yaxis_title="Trust Stability Index",
        yaxis=dict(range=[0, 105]),
        xaxis=dict(range=[-2, 102]),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def heatmap_fig(sim_case_level_df: pd.DataFrame) -> go.Figure:
    """
    Heatmap of risk_score (churn_delta proxy) by client_tier x case_type.
    Hover: tier, case_type, avg emotional_intensity, escalation rate, churn delta.
    """
    agg = sim_case_level_df.groupby(["client_tier", "case_type"]).agg(
        risk_score=("churn_90d", "mean"),
        emotional_intensity=("emotional_intensity", "mean"),
        escalation_rate=("escalated", "mean"),
        base_churn=("base_churn_prob_90d", "mean"),
    ).reset_index()
    agg["churn_delta"] = agg["risk_score"] - agg["base_churn"]

    # Pivot for heatmap
    tiers = ["Retail", "Plus", "Premium"]
    case_types = sorted(sim_case_level_df["case_type"].unique().tolist())

    z_data = []
    hover_texts = []
    for tier in tiers:
        row_z = []
        row_hover = []
        for ct in case_types:
            match = agg[(agg["client_tier"] == tier) & (agg["case_type"] == ct)]
            if len(match) > 0:
                r = match.iloc[0]
                row_z.append(r["risk_score"])
                churn_d = r.get("churn_delta", 0)
                row_hover.append(
                    f"Tier: {tier}<br>Case: {ct}<br>Emotional: {r['emotional_intensity']:.2f}<br>"
                    f"Escalation: {r['escalation_rate']:.1%}<br>Churn Δ: {churn_d:.2%}"
                )
            else:
                row_z.append(0)
                row_hover.append(f"Tier: {tier}<br>Case: {ct}<br>No data")
        z_data.append(row_z)
        hover_texts.append(row_hover)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            x=case_types,
            y=tiers,
            colorscale="Reds",
            text=hover_texts,
            hoverinfo="text",
            hovertemplate="%{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Risk Heatmap: Churn Risk by Tier × Case Type",
        xaxis_title="Case Type",
        yaxis_title="Client Tier",
        template="plotly_white",
        height=400,
        xaxis=dict(tickangle=-45),
    )
    return fig


def cascade_sankey_fig(sim_case_level_df: pd.DataFrame) -> go.Figure:
    """
    Sankey: AI-handled -> Escalated -> Complaint Risk -> Churn Risk
            Human-handled -> Escalated -> Complaint Risk -> Churn Risk
    """
    df = sim_case_level_df

    # Count flows
    ai_esc = int(df[df["ai_handled"]]["escalated"].sum())
    human_esc = int(df[~df["ai_handled"]]["escalated"].sum())
    ai_no_esc = int((df["ai_handled"] & ~df["escalated"]).sum())
    human_no_esc = int((~df["ai_handled"] & ~df["escalated"]).sum())

    # Churn: from escalated cases that churned
    ai_churn = int(df[(df["ai_handled"]) & (df["escalated"])]["churn_realized"].sum())
    human_churn = int(df[(~df["ai_handled"]) & (df["escalated"])]["churn_realized"].sum())
    total_churn = ai_churn + human_churn

    # Node labels: 0=AI-Handled, 1=Human-Handled, 2=Escalated, 3=Resolved, 4=Complaint Risk, 5=Churn Risk
    labels = [
        "AI-Handled",
        "Human-Handled",
        "Escalated",
        "Resolved",
        "Complaint Risk",
        "Churn Risk",
    ]

    sources = [0, 0, 1, 1, 2, 4]
    targets = [2, 3, 2, 3, 4, 5]
    values = [ai_esc, ai_no_esc, human_esc, human_no_esc, ai_esc + human_esc, total_churn]

    # Pad with small value if zero to avoid Sankey errors
    values = [max(v, 1) for v in values]

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=labels,
                    color=["#2E86AB", "#06A77D", "#E94F37", "#06A77D", "#F4A261", "#E94F37"],
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                    color="rgba(100,100,100,0.3)",
                ),
            )
        ]
    )

    fig.update_layout(
        title="Escalation Cascade: AI vs Human → Escalation → Complaint → Churn",
        height=400,
        template="plotly_white",
        font=dict(size=12),
    )
    return fig


def kpi_gauges_fig(
    trust_index: float,
    escalation_rate: float,
    sla_breach_rate: float,
) -> go.Figure:
    """
    Trust as main gauge; escalation and SLA as secondary indicators.
    """
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Trust Stability Index", "Escalation Rate", "SLA Breach Rate"),
        specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]],
    )

    # Trust gauge (0-100)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=trust_index,
            number=dict(suffix="", font=dict(size=24)),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1),
                bar=dict(color="#2E86AB"),
                bgcolor="white",
                borderwidth=2,
                steps=[
                    dict(range=[0, 50], color="rgba(233, 79, 55, 0.3)"),
                    dict(range=[50, 75], color="rgba(244, 162, 97, 0.3)"),
                    dict(range=[75, 100], color="rgba(6, 167, 125, 0.3)"),
                ],
                threshold=dict(
                    line=dict(color="red", width=4),
                    thickness=0.75,
                    value=75,
                ),
            ),
            title=dict(text="Trust"),
        ),
        row=1,
        col=1,
    )

    # Escalation rate
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=escalation_rate * 100,
            number=dict(suffix="%", font=dict(size=24)),
            title=dict(text="Escalation Rate"),
        ),
        row=1,
        col=2,
    )

    # SLA breach rate
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=sla_breach_rate * 100,
            number=dict(suffix="%", font=dict(size=24)),
            title=dict(text="SLA Breach"),
        ),
        row=1,
        col=3,
    )

    fig.update_layout(
        template="plotly_white",
        height=220,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig
