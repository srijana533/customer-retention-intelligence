"""
Interactive Plotly charts and visual components for Customer Retention Intelligence.
Styled with a cohesive dark modern theme.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Theme Constants
PLOTLY_TEMPLATE = "plotly_dark"
COLOR_PRIMARY = "#3B82F6"
COLOR_CYAN = "#06B6D4"
COLOR_SUCCESS = "#10B981"
COLOR_WARNING = "#F59E0B"
COLOR_DANGER = "#EF4444"
COLOR_INDIGO = "#6366F1"
BG_COLOR = "rgba(15, 23, 42, 0.0)"
PAPER_BG = "rgba(15, 23, 42, 0.0)"


def create_donut_chart(churn_rate_pct: float, title: str = "Overall Churn Distribution") -> go.Figure:
    """
    Create a glowing donut chart for macro churn rate.
    """
    non_churn = 100.0 - churn_rate_pct
    labels = ["Retained (Active)", "Churned"]
    values = [non_churn, churn_rate_pct]
    colors = [COLOR_SUCCESS, COLOR_DANGER]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.68,
        marker=dict(colors=colors, line=dict(color="#0B0F19", width=2)),
        textinfo="percent+label",
        hoverinfo="label+value+percent",
        textfont=dict(family="Inter", size=13),
        insidetextorientation="horizontal"
    )])

    fig.update_layout(
        title=dict(text=title, font=dict(family="Outfit", size=16, color="#F8FAFC")),
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        showlegend=False,
        margin=dict(l=20, r=20, t=40, b=20),
        annotations=[
            dict(
                text=f"<b>{churn_rate_pct:.1f}%</b><br><span style='font-size:12px;color:#94A3B8;'>Churn Rate</span>",
                x=0.5, y=0.5,
                font=dict(size=22, color="#F8FAFC", family="Outfit"),
                showarrow=False
            )
        ]
    )
    return fig


def create_churn_by_category_bar(
    df: pd.DataFrame,
    category_col: str,
    title: str,
    horizontal: bool = False
) -> go.Figure:
    """
    Generate churn rate percentage breakdown across category levels.
    """
    # Group and calculate churn rate
    stats = df.groupby(category_col).agg(
        total=("Churn", "count"),
        churned=("Churn", lambda x: (x == 1).sum() if x.dtype != object else (x == "Yes").sum())
    ).reset_index()
    stats["churn_rate"] = (stats["churned"] / stats["total"]) * 100

    stats = stats.sort_values("churn_rate", ascending=False)

    if horizontal:
        fig = go.Figure(go.Bar(
            y=stats[category_col].astype(str),
            x=stats["churn_rate"],
            orientation="h",
            marker=dict(
                color=stats["churn_rate"],
                colorscale=[[0, COLOR_SUCCESS], [0.35, COLOR_WARNING], [1.0, COLOR_DANGER]],
                cmin=10, cmax=50,
                line=dict(color="rgba(255,255,255,0.1)", width=1)
            ),
            text=stats["churn_rate"].apply(lambda v: f"{v:.1f}%"),
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>Churn Rate: %{x:.1f}%<br>Total Accounts: " + stats["total"].astype(str) + "<extra></extra>"
        ))
        fig.update_layout(xaxis_title="Churn Rate (%)", yaxis_title="")
    else:
        fig = go.Figure(go.Bar(
            x=stats[category_col].astype(str),
            y=stats["churn_rate"],
            marker=dict(
                color=stats["churn_rate"],
                colorscale=[[0, COLOR_SUCCESS], [0.35, COLOR_WARNING], [1.0, COLOR_DANGER]],
                cmin=10, cmax=50,
                line=dict(color="rgba(255,255,255,0.1)", width=1)
            ),
            text=stats["churn_rate"].apply(lambda v: f"{v:.1f}%"),
            textposition="auto",
            hovertemplate="<b>%{x}</b><br>Churn Rate: %{y:.1f}%<br>Total Accounts: " + stats["total"].astype(str) + "<extra></extra>"
        ))
        fig.update_layout(yaxis_title="Churn Rate (%)", xaxis_title="")

    fig.update_layout(
        title=dict(text=title, font=dict(family="Outfit", size=15, color="#F8FAFC")),
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=20, r=20, t=40, b=30),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)")
    )
    return fig


def create_segmentation_scatter(df_segmented: pd.DataFrame) -> go.Figure:
    """
    2x2 Customer Value vs. Risk interactive scatter chart.
    """
    color_map = {
        "VIP Retention Priority": COLOR_DANGER,
        "At-Risk Entry Tier": COLOR_WARNING,
        "Core Loyalists": COLOR_SUCCESS,
        "Stable Base": COLOR_PRIMARY
    }

    fig = px.scatter(
        df_segmented,
        x="tenure",
        y="MonthlyCharges",
        color="Segment_Name",
        color_discrete_map=color_map,
        hover_data=["Risk_Level", "Value_Tier", "Contract", "churn_probability"],
        title="2x2 Customer Segmentation: Value vs. Churn Hazard",
        labels={"tenure": "Tenure (Months)", "MonthlyCharges": "Monthly Spend ($)", "Segment_Name": "Segment"},
        opacity=0.75
    )

    # Reference lines for median charges
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,255,255,0.2)", annotation_text="High Value Boundary ($70/mo)")

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)")
    )
    return fig


def create_roc_curve_chart(metrics_dict: Dict[str, Any]) -> go.Figure:
    """
    Multi-model interactive ROC curves.
    """
    fig = go.Figure()

    colors = {
        "Logistic Regression": COLOR_PRIMARY,
        "Random Forest": COLOR_SUCCESS,
        "XGBoost": COLOR_WARNING
    }

    for model_name, m in metrics_dict.items():
        roc = m.get("roc_curve", {})
        auc_val = m.get("roc_auc", 0.0)
        fpr = roc.get("fpr", [])
        tpr = roc.get("tpr", [])
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"{model_name} (AUC = {auc_val:.3f})",
            line=dict(color=colors.get(model_name, "#A855F7"), width=2.5)
        ))

    # Diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color="rgba(255,255,255,0.3)", dash="dash", width=1.5)
    ))

    fig.update_layout(
        title=dict(text="ROC Curves Comparison (Validation Set)", font=dict(family="Outfit", size=16, color="#F8FAFC")),
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall / Sensitivity)",
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=20, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)")
    )
    return fig


def create_threshold_tradeoff_chart(threshold_data: List[Dict[str, Any]], model_name: str = "Random Forest") -> go.Figure:
    """
    Precision, Recall, and F1 trade-offs across classification thresholds.
    """
    df_t = pd.DataFrame(threshold_data)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_t["threshold"], y=df_t["precision"],
        mode="lines+markers", name="Precision",
        line=dict(color=COLOR_PRIMARY, width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=df_t["threshold"], y=df_t["recall"],
        mode="lines+markers", name="Recall (Churn Capture)",
        line=dict(color=COLOR_DANGER, width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=df_t["threshold"], y=df_t["f1"],
        mode="lines+markers", name="F1 Score",
        line=dict(color=COLOR_SUCCESS, width=2.5)
    ))

    fig.add_vline(x=0.5, line_dash="dash", line_color="rgba(255,255,255,0.3)", annotation_text="Default 0.5")

    fig.update_layout(
        title=dict(text=f"Threshold Optimization Trade-Offs ({model_name})", font=dict(family="Outfit", size=16, color="#F8FAFC")),
        xaxis_title="Classification Probability Threshold",
        yaxis_title="Metric Score",
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=20, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)")
    )
    return fig


def create_confusion_matrix_heatmap(cm: List[List[int]], model_name: str = "Random Forest") -> go.Figure:
    """
    Annotated interactive confusion matrix heatmap.
    """
    z = cm
    x = ["Predicted Retained", "Predicted Churned"]
    y = ["Actual Retained", "Actual Churned"]

    z_text = [[f"True Neg: {z[0][0]}", f"False Pos: {z[0][1]}"],
              [f"False Neg: {z[1][0]}", f"True Pos: {z[1][1]}"]]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x,
        y=y,
        text=z_text,
        texttemplate="%{text}",
        textfont={"size": 14, "family": "Inter"},
        colorscale="Blues",
        showscale=False
    ))

    fig.update_layout(
        title=dict(text=f"Confusion Matrix ({model_name})", font=dict(family="Outfit", size=15, color="#F8FAFC")),
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=30, r=30, t=40, b=30)
    )
    return fig


def create_feature_importance_bar(importance_records: List[Dict[str, Any]], top_n: int = 12) -> go.Figure:
    """
    Global SHAP feature importance horizontal bar chart.
    """
    df = pd.DataFrame(importance_records).head(top_n)
    df = df.sort_values("importance", ascending=True)

    fig = go.Figure(go.Bar(
        y=df["feature"],
        x=df["importance"],
        orientation="h",
        marker=dict(
            color=df["importance"],
            colorscale=[[0, COLOR_PRIMARY], [1.0, COLOR_CYAN]],
            line=dict(color="rgba(255,255,255,0.1)", width=1)
        ),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP Value|: %{x:.4f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text=f"Top {top_n} Global Drivers of Churn (Mean |SHAP|)", font=dict(family="Outfit", size=16, color="#F8FAFC")),
        xaxis_title="Average Impact on Model Output Magnitude",
        yaxis_title="",
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=20, r=20, t=40, b=30),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)")
    )
    return fig


def create_local_shap_waterfall_bar(waterfall_data: Dict[str, Any], top_n: int = 8) -> go.Figure:
    """
    Local SHAP feature attribution bar chart for an individual customer.
    Shows top positive contributors (increasing risk) and negative contributors (protecting against churn).
    """
    if not waterfall_data:
        return go.Figure()

    feature_names = waterfall_data.get("feature_names", [])
    shap_vals = waterfall_data.get("shap_values", [])

    df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_vals,
        "abs_val": [abs(v) for v in shap_vals]
    }).sort_values("abs_val", ascending=False).head(top_n)

    df = df.sort_values("shap_value", ascending=True)
    colors = [COLOR_DANGER if v > 0 else COLOR_SUCCESS for v in df["shap_value"]]

    fig = go.Figure(go.Bar(
        y=df["feature"],
        x=df["shap_value"],
        orientation="h",
        marker=dict(color=colors),
        text=[f"+{v:.2f}" if v > 0 else f"{v:.2f}" for v in df["shap_value"]],
        textposition="auto",
        hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:.3f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(text="Local SHAP Feature Contributions (This Customer)", font=dict(family="Outfit", size=15, color="#F8FAFC")),
        xaxis_title="SHAP Value (Red = Pushes toward Churn, Green = Reduces Risk)",
        yaxis_title="",
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=20, r=20, t=40, b=30),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.3)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)")
    )
    return fig
