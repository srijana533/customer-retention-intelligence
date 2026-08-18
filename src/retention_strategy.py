"""
Retention recommendation engine for Customer Retention Intelligence.
Implements a transparent, rule-based strategy framework that translates
customer risk levels, value tiers, and feature profiles into actionable,
justified business interventions.
"""

from typing import Dict, Any, List, Union
import pandas as pd
from src.config import LOW_RISK_THRESHOLD, HIGH_RISK_THRESHOLD, HIGH_VALUE_MONTHLY_THRESHOLD
from src.segmentation import get_risk_category, classify_customer_value


def generate_retention_strategy(
    customer_data: Union[pd.Series, dict],
    churn_probability: float,
    shap_top_drivers: List[str] = None
) -> Dict[str, Any]:
    """
    Generate tailored, actionable retention recommendations with business rationale:
    Returns:
    - risk_level: 'Low Risk', 'Medium Risk', or 'High Risk'
    - risk_score: float (0.0 to 1.0)
    - value_tier: 'High Value' or 'Standard Value'
    - primary_drivers: list of specific identified risk triggers
    - recommended_action: title of recommended retention play
    - action_details: concrete execution steps
    - reason: transparent business justification explaining WHY this was chosen
    - priority: urgency level for execution
    - expected_impact: estimated business benefit
    """
    risk_level = get_risk_category(churn_probability)
    value_tier = classify_customer_value(customer_data)
    
    # Extract customer attributes
    contract = customer_data.get("Contract", "Month-to-month")
    tenure = int(customer_data.get("tenure", 0))
    monthly_charges = float(customer_data.get("MonthlyCharges", 0))
    internet = customer_data.get("InternetService", "No")
    tech_support = customer_data.get("TechSupport", "No")
    online_security = customer_data.get("OnlineSecurity", "No")
    payment = customer_data.get("PaymentMethod", "Electronic check")
    senior = int(customer_data.get("SeniorCitizen", 0))
    partner = customer_data.get("Partner", "No")
    dependents = customer_data.get("Dependents", "No")

    # 1. Identify primary risk triggers
    drivers = []
    if contract == "Month-to-month":
        drivers.append("Month-to-month contract (no retention commitment)")
    if tenure <= 12:
        drivers.append(f"Early customer lifecycle ({tenure} months tenure)")
    if monthly_charges >= 75.0:
        drivers.append(f"High monthly billing (${monthly_charges:.2f}/month)")
    if tech_support == "No" and internet != "No":
        drivers.append("Lacks technical support coverage")
    if online_security == "No" and internet != "No":
        drivers.append("Lacks online security protection")
    if internet == "Fiber optic":
        drivers.append("Fiber optic subscription (high churn cohort)")
    if "Electronic check" in payment:
        drivers.append("Manual Electronic check payment method")

    # If external SHAP drivers were provided, merge if relevant
    if shap_top_drivers:
        for d in shap_top_drivers:
            if d not in drivers and len(drivers) < 5:
                drivers.append(d)

    # 2. Match rules to determine retention play
    if risk_level == "High Risk":
        if value_tier == "High Value":
            priority = "P1 - Critical (24-48 hr SLA)"
            action = "VIP Priority Account Retention & Dedicated Success Outreach"
            details = (
                "1. Assign dedicated Senior Account Specialist for personalized 1-on-1 retention check-in.\n"
                "2. Offer tailored 1-Year or 2-Year Contract commitment with a locked 15% rate discount.\n"
                "3. Bundle complimentary Premium Tech Support & Online Security for 12 months."
            )
            reason = (
                f"Customer represents high monthly revenue (${monthly_charges:.2f}/mo) but has critical churn risk "
                f"({churn_probability*100:.1f}%). Losing this account carries a severe ARR impact. High-touch intervention "
                f"combined with contract incentives addresses both price sensitivity and commitment stability."
            )
            impact = "Protects high-value ARR; expected 45-60% churn reduction on direct outreach."

        elif contract == "Month-to-month":
            priority = "P2 - High Priority"
            action = "Annual Commitment Incentive & Service Bundle Promotion"
            details = (
                "1. Trigger an automated in-app/email campaign offering a $15/month bill credit on a 1-year contract.\n"
                "2. Provide 6 months of free Tech Support & Online Security trial.\n"
                "3. Offer seamless one-click transition to automated credit card / bank transfer payment."
            )
            reason = (
                f"Month-to-month contract is the single largest structural churn driver in the portfolio. "
                f"Transitioning the subscriber to a 12-month agreement dramatically reduces immediate churn hazard."
            )
            impact = "Converts unstable month-to-month accounts into committed annual contracts."

        elif tenure <= 12:
            priority = "P2 - High Priority"
            action = "First-Year Onboarding Rescue & Satisfaction Review"
            details = (
                "1. Trigger proactive onboarding outreach to identify service friction or setup hurdles.\n"
                "2. Offer a complimentary network optimization check and 3 months of free security services.\n"
                "3. Send customer satisfaction pulse survey with a $10 courtesy credit."
            )
            reason = (
                f"Customer is in the critical first-year adoption window ({tenure} months tenure). "
                f"Data indicates that early churn is heavily driven by initial service hurdles and lack of product stickiness."
            )
            impact = "Improves early-lifecycle retention and increases lifetime customer value (LTV)."

        elif monthly_charges >= 80.0:
            priority = "P2 - High Priority"
            action = "Personalized Rate Optimization & Value Audit"
            details = (
                "1. Conduct automated plan audit to eliminate unused add-ons while preserving core internet/phone tier.\n"
                "2. Restructure plan to offer a bundled tier saving $10-$20/month with zero loss of key features.\n"
                "3. Highlight total annual savings with a transparent breakdown."
            )
            reason = (
                f"High monthly charges (${monthly_charges:.2f}/mo) combined with lack of bundled support "
                f"triggers bill-shock vulnerability when competing providers offer promotional pricing."
            )
            impact = "Addresses price sensitivity before the customer explores competitor alternatives."

        else:
            priority = "P2 - High Priority"
            action = "Proactive Retention Campaign & Support Add-on"
            details = (
                "1. Provide a 6-month complimentary add-on pack (Security + Cloud Backup).\n"
                "2. Offer a $10 loyalty discount upon auto-pay signup.\n"
                "3. Enable direct access to 24/7 priority customer care."
            )
            reason = (
                f"Customer exhibits elevated risk indicators across multiple service dimensions. "
                f"Adding value-add services creates ecosystem stickiness and reduces switching propensity."
            )
            impact = "Builds service adoption stickiness and reduces switching likelihood."

    elif risk_level == "Medium Risk":
        priority = "P3 - Moderate (Follow-up within 7-14 days)"
        if contract == "Month-to-month":
            action = "Early Contract Lock-In Incentive"
            details = (
                "1. Offer early-bird 1-year contract renewal with locked pricing guarantee.\n"
                "2. Add 3 months of free Streaming or Security add-on upon commitment."
            )
            reason = (
                "Customer is in the moderate risk zone primarily due to lack of a long-term agreement. "
                "Securing an annual agreement proactively prevents escalation to high churn risk."
            )
            impact = "Strengthens retention barrier before risk factors compound."
        else:
            action = "Customer Engagement & Feature Adoption Campaign"
            details = (
                "1. Send guided feature adoption emails for underutilized services (e.g. Device Protection, Backup).\n"
                "2. Offer a small billing incentive ($5/mo) for enrolling in paperless auto-pay."
            )
            reason = (
                "Account is stable but shows moderate churn indicators. Deepening feature usage and "
                "automating payments strengthens baseline retention."
            )
            impact = "Boosts service engagement and solidifies account loyalty."

    else:  # Low Risk
        priority = "P4 - Standard / Nurture"
        if value_tier == "High Value":
            action = "VIP Loyalty Rewards & Referral Engagement"
            details = (
                "1. Enroll customer in the VIP Loyalty Program with annual loyalty credits.\n"
                "2. Send exclusive early-access invitations for new speed upgrades or premium devices.\n"
                "3. Offer friend-referral bonus ($50 credit for both parties)."
            )
            reason = (
                "High-value, low-risk accounts are the cornerstone of the company's profitability. "
                "Focus should be on recognition, brand advocacy, and long-term relationship preservation."
            )
            impact = "Maximizes Net Promoter Score (NPS) and generates referral growth."
        else:
            action = "Cross-Sell Value-Added Services & Standard Maintenance"
            details = (
                "1. Introduce relevant add-ons (Cloud Backup, Device Protection) via contextual in-app prompts.\n"
                "2. Maintain regular satisfaction pulse checks and reliable service delivery."
            )
            reason = (
                "Customer has healthy retention fundamentals. Opportunity lies in gradual expansion of "
                "service count to increase average revenue per user (ARPU)."
            )
            impact = "Increases ARPU organically while keeping customer satisfaction high."

    if not drivers:
        drivers.append("Stable account profile; no urgent risk triggers detected.")

    return {
        "risk_level": risk_level,
        "risk_score": round(churn_probability, 4),
        "value_tier": value_tier,
        "primary_drivers": drivers,
        "recommended_action": action,
        "action_details": details,
        "reason": reason,
        "priority": priority,
        "expected_impact": impact
    }
