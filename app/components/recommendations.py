"""
Retention strategy recommendation card UI renderer for Customer Retention Intelligence.
"""

from typing import Dict, Any
import streamlit as st


def render_retention_strategy_card(strategy: Dict[str, Any]):
    """
    Render a polished, executive-ready retention strategy card
    displaying action steps, primary risk triggers, and explicit business rationale.
    """
    risk_level = strategy.get("risk_level", "Low Risk")
    risk_score = strategy.get("risk_score", 0.0)
    value_tier = strategy.get("value_tier", "Standard Value")
    action = strategy.get("recommended_action", "Standard Maintenance")
    details = strategy.get("action_details", "")
    reason = strategy.get("reason", "")
    priority = strategy.get("priority", "P4 - Baseline")
    impact = strategy.get("expected_impact", "")
    drivers = strategy.get("primary_drivers", [])

    # Format drivers as HTML pills
    driver_pills = "".join([f'<span class="driver-pill">⚠️ {d}</span>' for d in drivers])

    # Convert newline details to HTML list or formatted paragraphs
    formatted_details = details.replace("\n", "<br>")

    html = f"""
    <div class="strategy-card">
        <div class="strategy-header">
            <div>
                <span class="badge badge-vip">{priority}</span>
                <div class="strategy-title" style="margin-top: 0.5rem;">🎯 {action}</div>
            </div>
            <div style="text-align: right;">
                <span class="badge {'badge-high-risk' if risk_level == 'High Risk' else 'badge-medium-risk' if risk_level == 'Medium Risk' else 'badge-low-risk'}">
                    {risk_level} ({risk_score*100:.1f}%)
                </span>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 0.35rem;">{value_tier}</div>
            </div>
        </div>

        <div class="strategy-section-title">🔍 Identified Churn Drivers</div>
        <div style="margin-bottom: 1rem;">
            {driver_pills}
        </div>

        <div class="strategy-section-title">📋 Recommended Retention Playbook</div>
        <div class="strategy-box">
            {formatted_details}
        </div>

        <div class="strategy-section-title">💡 Strategic Business Rationale (Why this play?)</div>
        <div class="strategy-box reason">
            {reason}
        </div>

        <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 1rem; padding-top: 0.75rem; border-top: 1px solid rgba(255,255,255,0.08); font-size: 0.85rem; color: #94A3B8;">
            <div><strong>Expected Impact:</strong> {impact}</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
