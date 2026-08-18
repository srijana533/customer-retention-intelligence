"""
KPI Metrics and badge components for Customer Retention Intelligence.
"""

from typing import Optional
import streamlit as st


def render_kpi_card(
    title: str,
    value: str,
    subtitle: Optional[str] = None,
    card_type: str = "default",
    badge_text: Optional[str] = None,
    badge_class: str = "badge-low-risk"
):
    """
    Render a modern glassmorphic KPI card with accent borders.
    card_type can be: 'default', 'danger', 'warning', 'success'
    """
    card_class = f"kpi-card {card_type}" if card_type != "default" else "kpi-card"
    badge_html = f'<div class="badge {badge_class}">{badge_text}</div>' if badge_text else ''
    sub_html = f'<div class="kpi-subtitle">{subtitle}</div>' if subtitle else ''

    html = f"""
    <div class="{card_class}">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div class="kpi-title">{title}</div>
            {badge_html}
        </div>
        <div class="kpi-value">{value}</div>
        {sub_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def get_risk_badge_html(risk_level: str) -> str:
    """
    Return HTML for a styled risk badge.
    """
    if risk_level == "High Risk":
        return '<span class="badge badge-high-risk">High Risk</span>'
    elif risk_level == "Medium Risk":
        return '<span class="badge badge-medium-risk">Medium Risk</span>'
    else:
        return '<span class="badge badge-low-risk">Low Risk</span>'


def get_segment_badge_html(segment_name: str, priority: str) -> str:
    """
    Return HTML for a styled VIP/segment badge.
    """
    return f'<span class="badge badge-vip">{segment_name} ({priority})</span>'
