"""
app.py
------
Streamlit Interactive Dashboard for Mule Account Detection.
Designed for bank fraud investigation officers.

Features:
- Real-time single account risk lookup
- Batch CSV upload and scoring
- Individual account SHAP explainability
- Alert filters by risk band
- Executive summary statistics
"""

import io
import logging
import os
import pickle
import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple, Any, List

import numpy as np
import pandas as pd
import streamlit as st
import yaml

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

# Configure logging for debugging and monitoring
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Page Config (MUST be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏦 Mule Account Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS — Premium Dark Theme
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark background */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid #2d3748;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    backdrop-filter: blur(10px);
}

.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.metric-label {
    font-size: 0.8rem;
    color: #a0aec0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* Risk badge */
.risk-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.9rem;
    letter-spacing: 0.5px;
}

.risk-low      { background: rgba(46,204,113,0.15); color: #2ECC71; border: 1px solid #2ECC71; }
.risk-medium   { background: rgba(243,156,18,0.15);  color: #F39C12; border: 1px solid #F39C12; }
.risk-high     { background: rgba(231,76,60,0.15);   color: #E74C3C; border: 1px solid #E74C3C; }
.risk-critical { background: rgba(142,68,173,0.20);  color: #C39BD3; border: 1px solid #8E44AD; }

/* Section header */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #667eea;
    border-bottom: 2px solid #667eea;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Alert box */
.alert-critical {
    background: linear-gradient(135deg, rgba(142,68,173,0.2), rgba(231,76,60,0.1));
    border-left: 4px solid #8E44AD;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
}

.alert-high {
    background: rgba(231,76,60,0.1);
    border-left: 4px solid #E74C3C;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
}

/* Button override */
button[kind="primary"] {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    border: none !important;
    border-radius: 8px !important;
}

/* DataFrame styling */
[data-testid="stDataFrame"] {
    border-radius: 8px;
    overflow: hidden;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Configuration & Constants
# ──────────────────────────────────────────────────────────────────────────────

RISK_COLORS = {
    "Low Risk":             "#2ECC71",
    "Medium Risk":          "#F39C12",
    "High Risk":            "#E74C3C",
    "Critical Mule Alert": "#8E44AD",
}

RISK_CSS_CLASSES = {
    "Low Risk":             "risk-low",
    "Medium Risk":          "risk-medium",
    "High Risk":            "risk-high",
    "Critical Mule Alert": "risk-critical",
}

RISK_ACTIONS = {
    "Low Risk":             "No immediate action required. Monitor periodically.",
    "Medium Risk":          "Flagged for analyst review within 48 hours.",
    "High Risk":            "Escalate to fraud team within 24 hours. Restrict account.",
    "Critical Mule Alert": "IMMEDIATE FREEZE. Alert compliance team. File SAR.",
}

KEY_FEATURES = [
    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",
    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887",
    "F3889", "F3891", "F3894",
]

CONFIG_PATH = "config/config.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Cached loaders
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading configuration...")
def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    return {}


@st.cache_resource(show_spinner="Loading trained models...")
def load_models_and_fe() -> Tuple[Any, Any]:
    """
    Load pre-trained model artifacts from disk.
    
    Expects artifacts produced by train.py:
      - artifacts/models/final_model.pkl  (pickled model)
    
    Returns:
        Tuple[Any, Any]: (model, feature_engineer) or (None, None) if artifacts not found.
    """
    model_path = os.path.join("artifacts", "models", "final_model.pkl")
    try:
        if os.path.exists(model_path):
            logger.info(f"Loading model from {model_path}")
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            logger.info("Model loaded successfully")
            return model, None
        else:
            logger.warning(f"Model file not found at {model_path}")
    except pickle.PickleError as e:
        logger.error(f"Failed to unpickle model: {e}")
    except Exception as e:
        logger.error(f"Unexpected error loading model: {e}")
    
    return None, None


@st.cache_data(show_spinner="Loading risk scores...")
def load_risk_scores():
    cfg = load_config()
    path = os.path.join(
        cfg.get("paths", {}).get("reports_dir", "artifacts/reports/"),
        "risk_scores.csv",
    )
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def score_probability(prob: float) -> str:
    """
    Convert mule probability to risk band category.
    
    Args:
        prob: Mule probability score (0.0 to 1.0)
        
    Returns:
        Risk band string: "Low Risk", "Medium Risk", "High Risk", or "Critical Mule Alert"
    """
    if prob < 0.30:
        return "Low Risk"
    elif prob < 0.60:
        return "Medium Risk"
    elif prob < 0.85:
        return "High Risk"
    else:
        return "Critical Mule Alert"


# ──────────────────────────────────────────────────────────────────────────────
# UI Components
# ──────────────────────────────────────────────────────────────────────────────

def render_metric_card(label: str, value: str, html: bool = False) -> None:
    """
    Render a styled metric card in the Streamlit UI.
    
    Args:
        label: Label text for the metric
        value: Metric value to display
        html: Whether to render as HTML (default: False)
    """
    st.markdown(f"""
    <div class="metric-card">
        <p class="metric-value">{value}</p>
        <p class="metric-label">{label}</p>
    </div>
    """, unsafe_allow_html=True)


def render_risk_badge(risk_band: str) -> str:
    """
    Generate HTML for a styled risk badge.
    
    Args:
        risk_band: Risk band category
        
    Returns:
        HTML string for the risk badge
    """
    css = RISK_CSS_CLASSES.get(risk_band, "risk-low")
    return f'<span class="risk-badge {css}">{risk_band}</span>'


def render_header():
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("""
        <h1 style='font-size:2.4rem; font-weight:700; margin:0;
                   background:linear-gradient(135deg,#667eea,#764ba2);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            🏦 Mule Account Detection
        </h1>
        <p style='color:#a0aec0; margin-top:4px; font-size:0.95rem;'>
            AI-Powered Fraud Investigation Dashboard · PSB Cybersecurity Hackathon 2026
        </p>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style='text-align:right; padding-top:12px;'>
            <span style='background:rgba(102,126,234,0.15); padding:6px 14px;
                         border-radius:20px; font-size:0.8rem; color:#667eea;
                         border:1px solid rgba(102,126,234,0.4);'>
                🔒 PRODUCTION v1.0
            </span>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("<hr style='border:1px solid #2d3748; margin:16px 0;'/>", unsafe_allow_html=True)


def render_executive_summary(scored_df: pd.DataFrame):
    st.markdown('<div class="section-header">📊 Executive Summary</div>', unsafe_allow_html=True)

    total = len(scored_df)
    critical = (scored_df["risk_band"] == "Critical Mule Alert").sum()
    high = (scored_df["risk_band"] == "High Risk").sum()
    medium = (scored_df["risk_band"] == "Medium Risk").sum()
    low = (scored_df["risk_band"] == "Low Risk").sum()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_metric_card("Total Accounts", f"{total:,}")
    with col2:
        render_metric_card("Critical Alerts", f"{critical:,}")
    with col3:
        render_metric_card("High Risk", f"{high:,}")
    with col4:
        render_metric_card("Medium Risk", f"{medium:,}")
    with col5:
        avg_prob = scored_df["mule_probability"].mean()
        render_metric_card("Avg Mule Score", f"{avg_prob:.3f}")

    st.markdown("<br/>", unsafe_allow_html=True)

    # Distribution chart
    try:
        import plotly.graph_objects as go
        band_counts = {
            "Low Risk":             low,
            "Medium Risk":          medium,
            "High Risk":            high,
            "Critical Mule Alert": critical,
        }
        colors = [RISK_COLORS[b] for b in band_counts.keys()]
        fig = go.Figure(data=[
            go.Bar(
                x=list(band_counts.keys()),
                y=list(band_counts.values()),
                marker_color=colors,
                marker_line_color="rgba(255,255,255,0.1)",
                marker_line_width=1,
            )
        ])
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            title={"text": "Risk Band Distribution", "font": {"size": 14}},
            xaxis={"gridcolor": "rgba(255,255,255,0.05)"},
            yaxis={"gridcolor": "rgba(255,255,255,0.05)"},
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
        )
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.plotly_chart(fig, use_container_width=True)

        # Probability distribution histogram
        fig2 = go.Figure(data=[
            go.Histogram(
                x=scored_df["mule_probability"],
                nbinsx=50,
                marker_color="#667eea",
                marker_line_color="rgba(255,255,255,0.1)",
                marker_line_width=0.5,
                opacity=0.8,
            )
        ])
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            title={"text": "Mule Probability Distribution", "font": {"size": 14}},
            xaxis={"title": "P(Mule)", "gridcolor": "rgba(255,255,255,0.05)"},
            yaxis={"title": "Count", "gridcolor": "rgba(255,255,255,0.05)"},
            margin=dict(l=20, r=20, t=40, b=20),
            height=300,
        )
        with col_chart2:
            st.plotly_chart(fig2, use_container_width=True)
    except ImportError:
        st.info("Install plotly for interactive charts: pip install plotly")


def render_risk_table(scored_df: pd.DataFrame, selected_bands: list):
    st.markdown('<div class="section-header">📋 Account Risk Table</div>', unsafe_allow_html=True)

    filtered = scored_df[scored_df["risk_band"].isin(selected_bands)].copy()
    filtered = filtered.sort_values("mule_probability", ascending=False)

    st.markdown(f"Showing **{len(filtered):,}** accounts in selected risk bands")

    # Style the dataframe
    display_cols = [
        c for c in ["account_id", "mule_probability", "risk_band",
                    "recommended_action", "true_label"]
        if c in filtered.columns
    ]
    display_df = filtered[display_cols].head(500).reset_index(drop=True)
    display_df["mule_probability"] = display_df["mule_probability"].round(4)

    st.dataframe(
        display_df,
        use_container_width=True,
        height=400,
        column_config={
            "mule_probability": st.column_config.ProgressColumn(
                "Mule Score",
                min_value=0,
                max_value=1,
                format="%.4f",
            ),
            "risk_band": st.column_config.TextColumn("Risk Band"),
        },
    )

    # Download button
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Results",
        data=csv_bytes,
        file_name="mule_risk_scores.csv",
        mime="text/csv",
    )


def render_single_account_lookup(trainer, fe):
    st.markdown('<div class="section-header">🔍 Single Account Risk Lookup</div>', unsafe_allow_html=True)

    # Load risk scores to support ID lookup
    scored_df = load_risk_scores()

    col1, col2 = st.columns([2, 1])
    with col1:
        account_id = st.text_input(
            "Enter Account ID",
            placeholder="e.g. 1234",
            key="single_account_id",
        )
    with col2:
        lookup_btn = st.button("🔎 Analyze Account", type="primary", key="lookup_btn")

    if lookup_btn and account_id:
        if scored_df is not None:
            match = scored_df[scored_df["account_id"].astype(str) == str(account_id)]
            if not match.empty:
                row = match.iloc[0]
                prob = float(row["mule_probability"])
                band = str(row["risk_band"])
                action = RISK_ACTIONS.get(band, "")

                color = RISK_COLORS.get(band, "#667eea")
                css_class = RISK_CSS_CLASSES.get(band, "risk-low")

                # Display result
                st.markdown("<br/>", unsafe_allow_html=True)
                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:{color}40; text-align:left;">
                        <p style="color:#a0aec0; font-size:0.75rem; margin:0; text-transform:uppercase; letter-spacing:1px;">Account</p>
                        <p style="font-size:1.8rem; font-weight:700; margin:4px 0; color:#e2e8f0;">#{account_id}</p>
                        <p style="color:#a0aec0; margin:0;">Mule Probability</p>
                        <p style="font-size:2.5rem; font-weight:800; margin:4px 0; color:{color};">{prob:.4f}</p>
                        <p style="margin:8px 0 0 0;">{render_risk_badge(band)}</p>
                    </div>
                    """, unsafe_allow_html=True)

                with result_col2:
                    alert_class = "alert-critical" if band == "Critical Mule Alert" else "alert-high" if band == "High Risk" else ""
                    st.markdown(f"""
                    <div class="{'alert-critical' if 'Critical' in band else 'alert-high' if 'High' in band else 'metric-card'}">
                        <p style="font-weight:600; margin:0 0 8px 0; color:{color};">🚨 Recommended Action</p>
                        <p style="color:#e2e8f0; margin:0; line-height:1.6;">{action}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Probability gauge
                    try:
                        import plotly.graph_objects as go
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob,
                            domain={"x": [0, 1], "y": [0, 1]},
                            title={"text": "Mule Score", "font": {"color": "#e2e8f0", "size": 14}},
                            number={"font": {"color": color, "size": 28}},
                            gauge={
                                "axis": {"range": [0, 1], "tickcolor": "#a0aec0"},
                                "bar": {"color": color, "thickness": 0.25},
                                "bgcolor": "rgba(0,0,0,0)",
                                "borderwidth": 0,
                                "steps": [
                                    {"range": [0, 0.30],  "color": "rgba(46,204,113,0.1)"},
                                    {"range": [0.30, 0.60], "color": "rgba(243,156,18,0.1)"},
                                    {"range": [0.60, 0.85], "color": "rgba(231,76,60,0.1)"},
                                    {"range": [0.85, 1.0],  "color": "rgba(142,68,173,0.2)"},
                                ],
                            }
                        ))
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#e2e8f0",
                            height=220,
                            margin=dict(l=20, r=20, t=30, b=10),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except ImportError:
                        st.metric("Mule Score", f"{prob:.4f}")
            else:
                st.warning(f"Account ID '{account_id}' not found in risk scores. Run training first.")
        else:
            st.warning("Risk scores not found. Please run `python train.py` first.")


def render_batch_upload(trainer, fe):
    st.markdown('<div class="section-header">📤 Batch Account Scoring</div>', unsafe_allow_html=True)
    st.markdown(
        "Upload a CSV file with the same feature columns as the training data. "
        "The pipeline will score each account and return risk bands."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV for batch scoring",
        type=["csv"],
        key="batch_upload",
    )

    if uploaded_file is not None:
        with st.spinner("Processing uploaded file..."):
            try:
                df_upload = pd.read_csv(uploaded_file, low_memory=False, na_values=["NA", "na", ""])
                st.success(f"✅ Loaded {len(df_upload):,} rows × {df_upload.shape[1]} columns")

                if trainer is None or fe is None:
                    st.error("Models not loaded. Please run `python train.py` first.")
                    return

                # Extract index if present
                id_cols = [c for c in df_upload.columns if str(c).strip() in ("", "Unnamed: 0", "account_id")]
                account_ids = (
                    df_upload[id_cols[0]].tolist() if id_cols
                    else list(range(len(df_upload)))
                )

                # Drop ID cols and target if present
                drop_cols = id_cols + [c for c in ["F3924"] if c in df_upload.columns]
                X_up = df_upload.drop(columns=drop_cols, errors="ignore")
                X_up = X_up.fillna(0)

                # Feature engineering transform
                X_eng = fe.transform(X_up)

                # Predict
                proba = trainer.predict_proba(X_eng)
                risk_bands = [score_probability(p) for p in proba]
                actions = [RISK_ACTIONS[r] for r in risk_bands]

                result_df = pd.DataFrame({
                    "account_id":         account_ids,
                    "mule_probability":   proba.round(4),
                    "risk_band":          risk_bands,
                    "recommended_action": actions,
                })

                st.markdown("<br/>", unsafe_allow_html=True)
                render_executive_summary(result_df)
                st.dataframe(
                    result_df.sort_values("mule_probability", ascending=False),
                    use_container_width=True,
                    height=400,
                )

                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Scored Results",
                    data=csv_out,
                    file_name="batch_risk_scores.csv",
                    mime="text/csv",
                )

            except Exception as e:
                st.error(f"Error processing file: {e}")


def render_shap_explorer():
    st.markdown('<div class="section-header">🧠 SHAP Explainability Explorer</div>', unsafe_allow_html=True)

    cfg = load_config()
    shap_dir = cfg.get("paths", {}).get("shap_dir", "artifacts/shap/")

    # Global importance chart
    imp_path = os.path.join(shap_dir, "shap_importance.csv")
    if os.path.exists(imp_path):
        imp_df = pd.read_csv(imp_path).head(25)
        try:
            import plotly.graph_objects as go
            colors = [
                "#8E44AD" if row["is_key"] else "#667eea"
                for _, row in imp_df.iterrows()
            ]
            fig = go.Figure(go.Bar(
                x=imp_df["mean_shap"],
                y=imp_df["feature"],
                orientation="h",
                marker_color=colors,
                marker_line_color="rgba(255,255,255,0.05)",
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                title={
                    "text": "Global SHAP Feature Importance (🟣 = Key Bank Feature)",
                    "font": {"size": 13},
                },
                xaxis={"title": "Mean |SHAP|", "gridcolor": "rgba(255,255,255,0.05)"},
                yaxis={"autorange": "reversed"},
                height=600,
                margin=dict(l=10, r=20, t=50, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.dataframe(imp_df)
    else:
        st.info("SHAP importance not computed yet. Run `python train.py` first.")

    # SHAP summary image
    summary_path = os.path.join(shap_dir, "shap_summary.png")
    if os.path.exists(summary_path):
        st.image(summary_path, caption="SHAP Beeswarm Summary Plot", use_container_width=True)

    # Audit reports
    audit_dir = os.path.join(shap_dir, "audit_reports")
    if os.path.exists(audit_dir):
        report_files = [f for f in os.listdir(audit_dir) if f.endswith(".txt")]
        if report_files:
            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">📄 Audit Reports (Flagged Accounts)</div>', unsafe_allow_html=True)
            selected_report = st.selectbox(
                "Select audit report",
                report_files,
                key="audit_report_select",
            )
            if selected_report:
                with open(os.path.join(audit_dir, selected_report)) as f:
                    report_text = f.read()
                st.code(report_text, language="text")


def render_model_benchmark():
    st.markdown('<div class="section-header">📈 Model Benchmark Results</div>', unsafe_allow_html=True)

    cfg = load_config()
    cv_path = os.path.join(
        cfg.get("paths", {}).get("reports_dir", "artifacts/reports/"),
        "cv_report.csv",
    )

    if os.path.exists(cv_path):
        cv_df = pd.read_csv(cv_path)
        st.dataframe(
            cv_df.style.format(
                {c: "{:.4f}" for c in cv_df.select_dtypes(include=[float]).columns}
            ),
            use_container_width=True,
        )
    else:
        st.info(
            "ℹ️  No training results found. Run `python train.py` to train the model "
            "and generate benchmark results. Results will appear here automatically."
        )

    # Show OOF metrics if available
    oof_path = os.path.join(
        cfg.get("paths", {}).get("reports_dir", "artifacts/reports/"),
        "oof_metrics.json",
    )
    if os.path.exists(oof_path):
        import json
        with open(oof_path) as f:
            oof = json.load(f)
        st.markdown("**Out-of-Fold Metrics:**")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_metric_card("ROC-AUC", f"{oof.get('roc_auc', 0):.4f}")
        with col2:
            render_metric_card("PR-AUC", f"{oof.get('pr_auc', 0):.4f}")
        with col3:
            render_metric_card("F1-Score", f"{oof.get('f1', 0):.4f}")
        with col4:
            render_metric_card("Recall@95P", f"{oof.get('recall_at_95p', 0):.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding:20px 0 10px;'>
            <span style='font-size:2.5rem;'>🏦</span>
            <h2 style='color:#667eea; margin:8px 0 4px; font-size:1.1rem;'>Mule Detection</h2>
            <p style='color:#a0aec0; font-size:0.75rem; margin:0;'>Fraud Intelligence Platform</p>
        </div>
        <hr style='border:1px solid #2d3748;'/>
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            [
                "📊 Dashboard Overview",
                "🔍 Account Lookup",
                "📤 Batch Scoring",
                "🧠 SHAP Explainability",
                "📈 Model Benchmark",
            ],
            label_visibility="collapsed",
            key="nav_radio",
        )

        st.markdown("<hr style='border:1px solid #2d3748;'/>", unsafe_allow_html=True)

        # Risk band filter (for dashboard overview)
        st.markdown(
            "<p style='color:#a0aec0; font-size:0.8rem; margin:0 0 8px 0;'>RISK BAND FILTER</p>",
            unsafe_allow_html=True,
        )
        selected_bands = st.multiselect(
            "Select Risk Bands",
            ["Low Risk", "Medium Risk", "High Risk", "Critical Mule Alert"],
            default=["High Risk", "Critical Mule Alert"],
            label_visibility="collapsed",
            key="band_filter",
        )

        st.markdown("<hr style='border:1px solid #2d3748;'/>", unsafe_allow_html=True)
        st.markdown("""
        <div style='padding:10px 0;'>
            <p style='color:#a0aec0; font-size:0.75rem; margin:0 0 8px 0;'>RISK THRESHOLDS</p>
            <div style='display:flex; justify-content:space-between; font-size:0.75rem;'>
                <span style='color:#2ECC71;'>● Low</span><span style='color:#a0aec0;'>&lt; 0.30</span>
            </div>
            <div style='display:flex; justify-content:space-between; font-size:0.75rem;'>
                <span style='color:#F39C12;'>● Medium</span><span style='color:#a0aec0;'>0.30–0.60</span>
            </div>
            <div style='display:flex; justify-content:space-between; font-size:0.75rem;'>
                <span style='color:#E74C3C;'>● High</span><span style='color:#a0aec0;'>0.60–0.85</span>
            </div>
            <div style='display:flex; justify-content:space-between; font-size:0.75rem;'>
                <span style='color:#8E44AD;'>● Critical</span><span style='color:#a0aec0;'>&gt; 0.85</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        return page, selected_bands


# ──────────────────────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Main entry point for the Streamlit Mule Detection Dashboard.
    Renders the appropriate page based on sidebar navigation selection.
    """
    render_header()
    page, selected_bands = render_sidebar()

    trainer, fe = load_models_and_fe()
    scored_df = load_risk_scores()

    if page == "📊 Dashboard Overview":
        if scored_df is not None and not scored_df.empty:
            render_executive_summary(scored_df)
            st.markdown("<br/>", unsafe_allow_html=True)
            render_risk_table(scored_df, selected_bands or ["Low Risk", "Medium Risk", "High Risk", "Critical Mule Alert"])
        else:
            st.markdown("""
            <div class="metric-card" style="padding:40px; text-align:center;">
                <p style="font-size:3rem; margin:0;">🚀</p>
                <h2 style="color:#667eea;">No Risk Scores Found</h2>
                <p style="color:#a0aec0;">
                    Run the training pipeline to generate risk scores.<br/>
                    <code style='background:rgba(102,126,234,0.1); padding:4px 10px; border-radius:4px;
                                 color:#667eea;'>python train.py</code>
                </p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "🔍 Account Lookup":
        render_single_account_lookup(trainer, fe)

    elif page == "📤 Batch Scoring":
        render_batch_upload(trainer, fe)

    elif page == "🧠 SHAP Explainability":
        render_shap_explorer()

    elif page == "📈 Model Benchmark":
        render_model_benchmark()


if __name__ == "__main__":
    main()
