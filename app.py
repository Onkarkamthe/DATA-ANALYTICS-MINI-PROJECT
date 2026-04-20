"""
E-Commerce Customer Purchase Behavior Analytics Dashboard
Industry-Level Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import time
import random

# ── Path Setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from utils.preprocessing import preprocess_pipeline, load_data_from_bytes, clean_data, engineer_features
from utils.insights import compute_insights, generate_html_report
from models.ml_model import train_model, predict_profit

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hide default header */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main background */
.stApp {
    background: #0d1117;
}

/* Sidebar */
.css-1d391kg, [data-testid="stSidebar"] {
    background: #161b22 !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 20px;
}

[data-testid="metric-container"] > div {
    color: #e6edf3 !important;
}

[data-testid="stMetricValue"] {
    color: #58a6ff !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}

[data-testid="stMetricLabel"] {
    color: #8b949e !important;
}

/* Section headers */
.section-header {
    color: #e6edf3;
    font-size: 18px;
    font-weight: 600;
    padding: 12px 0 8px 0;
    border-bottom: 1px solid #21262d;
    margin-bottom: 16px;
}

/* Dashboard title */
.dash-title {
    background: linear-gradient(135deg, #1f6feb 0%, #388bfd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -1px;
}

.dash-subtitle {
    color: #8b949e;
    font-size: 14px;
    margin-top: 4px;
}

/* Insight card */
.insight-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 8px 0;
    color: #e6edf3;
    font-size: 14px;
}

.insight-card strong { color: #58a6ff; }

/* Green/Red badges */
.badge-green { color: #3fb950; font-weight: 600; }
.badge-red { color: #f85149; font-weight: 600; }

/* Prediction box */
.pred-result {
    background: linear-gradient(135deg, #1f6feb20 0%, #388bfd10 100%);
    border: 1px solid #1f6feb;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: #58a6ff;
    font-size: 32px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)


# ── Color Palette ────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#1f6feb",
    "accent": "#388bfd",
    "green": "#3fb950",
    "red": "#f85149",
    "orange": "#e3b341",
    "purple": "#a5d6ff",
    "bg": "#0d1117",
    "card": "#161b22",
    "border": "#21262d",
    "text": "#e6edf3",
    "muted": "#8b949e",
}

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "#161b22",
        "plot_bgcolor": "#161b22",
        "font": {"color": "#e6edf3", "family": "Inter"},
        "xaxis": {"gridcolor": "#21262d", "linecolor": "#21262d"},
        "yaxis": {"gridcolor": "#21262d", "linecolor": "#21262d"},
        "colorway": ["#1f6feb", "#3fb950", "#e3b341", "#f85149", "#a5d6ff", "#ffa657"],
    }
}

PALETTE = ["#1f6feb", "#3fb950", "#e3b341", "#f85149", "#a5d6ff", "#ffa657", "#d2a8ff"]


def apply_theme(fig):
    fig.update_layout(
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"], family="Inter"),
        xaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"]),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ── Session State ────────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state["df"] = None
if "model" not in st.session_state:
    st.session_state["model"] = None
if "scaler" not in st.session_state:
    st.session_state["scaler"] = None
if "metrics" not in st.session_state:
    st.session_state["metrics"] = None
if "feature_cols" not in st.session_state:
    st.session_state["feature_cols"] = None
if "insights" not in st.session_state:
    st.session_state["insights"] = None
if "sim_running" not in st.session_state:
    st.session_state["sim_running"] = False


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 10px 0;'>
        <span style='font-size:40px;'>📊</span>
        <div style='color:#e6edf3; font-size:18px; font-weight:700; margin-top:8px;'>Analytics Hub</div>
        <div style='color:#8b949e; font-size:11px;'>E-Commerce Intelligence</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Data source
    st.markdown("**📁 Data Source**")
    data_source = st.radio("", ["Use Sample Dataset", "Upload CSV"], label_visibility="collapsed")

    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload your CSV", type=["csv"])
        if uploaded:
            with st.spinner("Loading data..."):
                df_raw = load_data_from_bytes(uploaded.read(), uploaded.name)
                df_clean = clean_data(df_raw)
                df_final = engineer_features(df_clean)
                st.session_state["df"] = df_final
                st.success(f"✅ Loaded {len(df_final):,} rows")
    else:
        if st.button("🔄 Load Sample Data", use_container_width=True):
            with st.spinner("Generating dataset..."):
                df_final = preprocess_pipeline()
                st.session_state["df"] = df_final
                st.success(f"✅ {len(df_final):,} rows loaded")

    st.markdown("---")

    df = st.session_state.get("df")

    if df is not None:
        # Filters
        st.markdown("**🔍 Filters**")

        categories = ["All"] + sorted(df["Category"].dropna().unique().tolist())
        selected_cat = st.selectbox("Category", categories)

        segments = ["All"] + sorted(df["Segment"].dropna().unique().tolist())
        selected_seg = st.selectbox("Customer Segment", segments)

        years = sorted(df["Year"].dropna().unique().astype(int).tolist())
        if len(years) >= 2:
            year_range = st.slider("Year Range", min_value=min(years), max_value=max(years),
                                   value=(min(years), max(years)))
        else:
            year_range = (years[0], years[0]) if years else (2020, 2023)

        st.markdown("---")

        # Train ML Model
        st.markdown("**🤖 ML Model**")
        if st.button("🚀 Train Model", use_container_width=True):
            with st.spinner("Training..."):
                m, s, mets, fc, Xt, yt, yp = train_model(df)
                st.session_state.update({
                    "model": m, "scaler": s, "metrics": mets,
                    "feature_cols": fc
                })
            st.success("✅ Model trained!")

        st.markdown("---")

        # Export
        st.markdown("**📤 Export**")
        if st.button("📄 Export HTML Report", use_container_width=True):
            insights = compute_insights(df)
            path = generate_html_report(df, insights, st.session_state.get("metrics"))
            with open(path, "rb") as f:
                st.download_button(
                    "⬇️ Download Report",
                    data=f.read(),
                    file_name="ecommerce_analytics_report.html",
                    mime="text/html",
                    use_container_width=True
                )

        if st.button("⬇️ Export Filtered CSV", use_container_width=True):
            csv = df.to_csv(index=False).encode()
            st.download_button("Download CSV", csv, "filtered_data.csv", "text/csv", use_container_width=True)

    else:
        selected_cat = "All"
        selected_seg = "All"
        year_range = (2020, 2023)


# ── Main Content ─────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div style='padding: 24px 0 8px 0;'>
  <div class='dash-title'>Customer Purchase Analytics</div>
  <div class='dash-subtitle'>E-Commerce Intelligence Dashboard &nbsp;·&nbsp; Real-Time Business Insights</div>
</div>
""", unsafe_allow_html=True)

df = st.session_state.get("df")

if df is None:
    # Landing state
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='background:#161b22; border:1px solid #21262d; border-radius:16px;
                    padding:48px; text-align:center;'>
            <div style='font-size:64px; margin-bottom:20px;'>📊</div>
            <div style='color:#e6edf3; font-size:22px; font-weight:700; margin-bottom:12px;'>
                Welcome to the Analytics Dashboard
            </div>
            <div style='color:#8b949e; font-size:14px; line-height:1.6;'>
                Load a sample dataset or upload your own CSV to get started.<br>
                Use the sidebar on the left to select your data source.
            </div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# ── Apply Filters ────────────────────────────────────────────────────────────
dff = df.copy()
if selected_cat != "All":
    dff = dff[dff["Category"] == selected_cat]
if selected_seg != "All":
    dff = dff[dff["Segment"] == selected_seg]
dff = dff[(dff["Year"] >= year_range[0]) & (dff["Year"] <= year_range[1])]

if dff.empty:
    st.warning("⚠️ No data matches the selected filters. Please adjust your filters.")
    st.stop()

# Compute insights
insights = compute_insights(dff)
st.session_state["insights"] = insights

# ── Navigation Tabs ──────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Overview", "🔬 Deep Analysis", "🤖 ML Prediction", "💡 Insights", "🔄 Live Simulation"
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    # KPI Row
    st.markdown("<div class='section-header'>Key Performance Indicators</div>", unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("💰 Total Sales", f"${insights['total_sales']:,.0f}")
    c2.metric("📈 Total Profit", f"${insights['total_profit']:,.0f}")
    c3.metric("📊 Profit Margin", f"{insights['overall_profit_margin']}%")
    c4.metric("🛒 Total Orders", f"{insights['total_orders']:,}")
    c5.metric("🏷️ Avg Order Value", f"${insights['avg_order_value']:,.2f}")
    c6.metric("💸 Avg Discount", f"{insights['avg_discount']}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # Monthly Trends
    st.markdown("<div class='section-header'>Monthly Sales & Profit Trends</div>", unsafe_allow_html=True)
    monthly = dff.groupby("Year_Month").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum")).reset_index()
    monthly = monthly.sort_values("Year_Month")

    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    fig_trend.add_trace(go.Scatter(
        x=monthly["Year_Month"], y=monthly["Sales"],
        name="Sales", line=dict(color=COLORS["primary"], width=2.5),
        fill="tozeroy", fillcolor="rgba(31,111,235,0.1)"
    ), secondary_y=False)
    fig_trend.add_trace(go.Scatter(
        x=monthly["Year_Month"], y=monthly["Profit"],
        name="Profit", line=dict(color=COLORS["green"], width=2, dash="dash"),
    ), secondary_y=True)
    fig_trend.update_layout(
        title="Monthly Sales & Profit Trend",
        paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"]), legend=dict(bgcolor=COLORS["card"]),
        xaxis=dict(gridcolor=COLORS["border"], tickangle=-45),
        yaxis=dict(gridcolor=COLORS["border"]),
        margin=dict(l=40, r=40, t=50, b=60), height=360,
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    # Category Charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Sales by Category</div>", unsafe_allow_html=True)
        cat_sales = dff.groupby("Category")["Sales"].sum().reset_index()
        fig_donut = go.Figure(go.Pie(
            labels=cat_sales["Category"], values=cat_sales["Sales"],
            hole=0.6,
            marker=dict(colors=PALETTE[:len(cat_sales)], line=dict(color=COLORS["bg"], width=2)),
            textinfo="label+percent",
            textfont=dict(color=COLORS["text"])
        ))
        fig_donut.update_layout(
            paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
            font=dict(color=COLORS["text"]), showlegend=True,
            legend=dict(bgcolor=COLORS["card"]),
            margin=dict(l=20, r=20, t=40, b=20), height=320,
            title="Revenue Distribution"
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Profit by Category</div>", unsafe_allow_html=True)
        cat_profit = dff.groupby("Category")["Profit"].sum().reset_index().sort_values("Profit", ascending=True)
        fig_cat_profit = go.Figure(go.Bar(
            x=cat_profit["Profit"], y=cat_profit["Category"],
            orientation="h",
            marker=dict(
                color=cat_profit["Profit"],
                colorscale=[[0, COLORS["red"]], [0.5, COLORS["orange"]], [1, COLORS["green"]]],
                showscale=False
            ),
            text=cat_profit["Profit"].apply(lambda x: f"${x:,.0f}"),
            textposition="outside",
            textfont=dict(color=COLORS["text"])
        ))
        fig_cat_profit = apply_theme(fig_cat_profit)
        fig_cat_profit.update_layout(height=320, title="Profit by Category")
        st.plotly_chart(fig_cat_profit, use_container_width=True)

    # Sub-category charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Sales by Sub-Category</div>", unsafe_allow_html=True)
        sub_sales = dff.groupby("Sub-Category")["Sales"].sum().reset_index().sort_values("Sales", ascending=True)
        fig_sub_sales = go.Figure(go.Bar(
            x=sub_sales["Sales"], y=sub_sales["Sub-Category"],
            orientation="h",
            marker=dict(color=COLORS["primary"]),
            text=sub_sales["Sales"].apply(lambda x: f"${x:,.0f}"),
            textposition="outside",
            textfont=dict(color=COLORS["text"])
        ))
        fig_sub_sales = apply_theme(fig_sub_sales)
        fig_sub_sales.update_layout(height=400, title="Sales by Sub-Category")
        st.plotly_chart(fig_sub_sales, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Profit by Sub-Category</div>", unsafe_allow_html=True)
        sub_profit = dff.groupby("Sub-Category")["Profit"].sum().reset_index().sort_values("Profit", ascending=True)
        colors_sub = [COLORS["red"] if v < 0 else COLORS["green"] for v in sub_profit["Profit"]]
        fig_sub_profit = go.Figure(go.Bar(
            x=sub_profit["Profit"], y=sub_profit["Sub-Category"],
            orientation="h",
            marker=dict(color=colors_sub),
            text=sub_profit["Profit"].apply(lambda x: f"${x:,.0f}"),
            textposition="outside",
            textfont=dict(color=COLORS["text"])
        ))
        fig_sub_profit = apply_theme(fig_sub_profit)
        fig_sub_profit.update_layout(height=400, title="Profit by Sub-Category (Red = Loss)")
        st.plotly_chart(fig_sub_profit, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — DEEP ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        # Segment Analysis
        st.markdown("<div class='section-header'>Sales & Profit by Segment</div>", unsafe_allow_html=True)
        seg_data = dff.groupby("Segment").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum")).reset_index()
        fig_seg = go.Figure()
        fig_seg.add_trace(go.Bar(name="Sales", x=seg_data["Segment"], y=seg_data["Sales"],
                                  marker_color=COLORS["primary"]))
        fig_seg.add_trace(go.Bar(name="Profit", x=seg_data["Segment"], y=seg_data["Profit"],
                                  marker_color=COLORS["green"]))
        fig_seg.update_layout(barmode="group", paper_bgcolor=COLORS["card"],
                               plot_bgcolor=COLORS["card"], font=dict(color=COLORS["text"]),
                               legend=dict(bgcolor=COLORS["card"]),
                               xaxis=dict(gridcolor=COLORS["border"]),
                               yaxis=dict(gridcolor=COLORS["border"]),
                               margin=dict(l=40, r=20, t=50, b=40), height=340,
                               title="Sales & Profit by Customer Segment")
        st.plotly_chart(fig_seg, use_container_width=True)

    with col2:
        # Discount Impact
        st.markdown("<div class='section-header'>Discount Impact on Profit</div>", unsafe_allow_html=True)
        disc_bins = pd.cut(dff["Discount"], bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0],
                           labels=["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-70%", "70%+"])
        disc_profit = dff.groupby(disc_bins)["Profit"].mean().reset_index()
        disc_profit.columns = ["Discount Range", "Avg Profit"]
        colors_disc = [COLORS["green"] if v > 0 else COLORS["red"] for v in disc_profit["Avg Profit"]]
        fig_disc = go.Figure(go.Bar(
            x=disc_profit["Discount Range"].astype(str),
            y=disc_profit["Avg Profit"],
            marker=dict(color=colors_disc),
            text=disc_profit["Avg Profit"].apply(lambda x: f"${x:.1f}"),
            textposition="outside",
            textfont=dict(color=COLORS["text"])
        ))
        fig_disc = apply_theme(fig_disc)
        fig_disc.update_layout(height=340, title="Average Profit by Discount Range")
        st.plotly_chart(fig_disc, use_container_width=True)

    # Distribution Charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Sales Distribution</div>", unsafe_allow_html=True)
        fig_hist = go.Figure(go.Histogram(
            x=dff["Sales"], nbinsx=50,
            marker=dict(color=COLORS["primary"], opacity=0.8, line=dict(color=COLORS["bg"], width=0.5))
        ))
        fig_hist = apply_theme(fig_hist)
        fig_hist.update_layout(height=320, title="Sales Distribution (Histogram)")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Profit Distribution by Category</div>", unsafe_allow_html=True)
        fig_box = go.Figure()
        for i, cat in enumerate(dff["Category"].unique()):
            cat_data = dff[dff["Category"] == cat]["Profit"]
            fig_box.add_trace(go.Box(
                y=cat_data, name=cat,
                marker=dict(color=PALETTE[i]),
                line=dict(color=PALETTE[i])
            ))
        fig_box = apply_theme(fig_box)
        fig_box.update_layout(height=320, title="Profit Boxplot by Category")
        st.plotly_chart(fig_box, use_container_width=True)

    # Correlation Heatmap
    st.markdown("<div class='section-header'>Correlation Heatmap</div>", unsafe_allow_html=True)
    corr_cols = [c for c in ["Sales", "Profit", "Discount", "Quantity", "Profit Ratio"] if c in dff.columns]
    corr_matrix = dff[corr_cols].corr().round(3)
    fig_heat = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale="RdBu",
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate="%{text}",
        textfont=dict(color=COLORS["text"]),
        colorbar=dict(tickfont=dict(color=COLORS["text"]))
    ))
    fig_heat = apply_theme(fig_heat)
    fig_heat.update_layout(height=420, title="Feature Correlation Heatmap")
    st.plotly_chart(fig_heat, use_container_width=True)

    # Scatter: Sales vs Profit
    st.markdown("<div class='section-header'>Sales vs Profit Scatter</div>", unsafe_allow_html=True)
    fig_scatter = px.scatter(
        dff.sample(min(2000, len(dff))), x="Sales", y="Profit",
        color="Category", size="Quantity",
        color_discrete_sequence=PALETTE,
        template="plotly_dark",
        title="Sales vs Profit (bubble size = Quantity)"
    )
    fig_scatter = apply_theme(fig_scatter)
    fig_scatter.update_layout(height=420)
    st.plotly_chart(fig_scatter, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — ML PREDICTION
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>Machine Learning: Profit Prediction</div>", unsafe_allow_html=True)

    if st.session_state["model"] is None:
        st.info("💡 Train the model using the sidebar button first.")
    else:
        model = st.session_state["model"]
        scaler = st.session_state["scaler"]
        metrics = st.session_state["metrics"]
        feature_cols = st.session_state["feature_cols"]

        # Metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R² Score", metrics["R2 Score"])
        c2.metric("MAE", f"${metrics['MAE']:,.2f}")
        c3.metric("RMSE", f"${metrics['RMSE']:,.2f}")
        c4.metric("Test Samples", f"{metrics['Test Samples']:,}")

        # Prediction vs Actual
        st.markdown("<div class='section-header'>Predicted vs Actual Profit</div>", unsafe_allow_html=True)

        # Re-run prediction for visualization
        from sklearn.model_selection import train_test_split
        feature_cols_used = [c for c in feature_cols if c in dff.columns]
        if feature_cols_used:
            X = dff[feature_cols_used].values
            y = dff["Profit"].values
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            X_test_sc = scaler.transform(X_test)
            y_pred = model.predict(X_test_sc)

            sample_size = min(500, len(y_test))
            idx = np.random.choice(len(y_test), sample_size, replace=False)

            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(
                x=y_test[idx], y=y_pred[idx],
                mode="markers",
                marker=dict(color=COLORS["primary"], opacity=0.6, size=6),
                name="Predictions"
            ))
            min_val = min(y_test[idx].min(), y_pred[idx].min())
            max_val = max(y_test[idx].max(), y_pred[idx].max())
            fig_pred.add_trace(go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode="lines",
                line=dict(color=COLORS["green"], dash="dash", width=2),
                name="Perfect Fit"
            ))
            fig_pred = apply_theme(fig_pred)
            fig_pred.update_layout(height=420, title=f"Predicted vs Actual Profit (R² = {metrics['R2 Score']})",
                                   xaxis_title="Actual Profit", yaxis_title="Predicted Profit")
            st.plotly_chart(fig_pred, use_container_width=True)

    # ── User Prediction Input ────────────────────────────────────────────────
    st.markdown("<div class='section-header'>🔮 Predict Profit for New Order</div>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns([2, 2, 2, 2])
    with col1:
        p_sales = st.number_input("Sales Amount ($)", min_value=1.0, max_value=100000.0, value=500.0, step=10.0)
    with col2:
        p_discount = st.slider("Discount (%)", 0, 70, 10) / 100
    with col3:
        p_qty = st.number_input("Quantity", min_value=1, max_value=100, value=3)
    with col4:
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🚀 Predict Profit", use_container_width=True)

    if predict_btn:
        if st.session_state["model"] is None:
            st.warning("Train the model first!")
        else:
            predicted = predict_profit(
                p_sales, p_discount, p_qty,
                st.session_state["model"],
                st.session_state["scaler"],
                st.session_state["feature_cols"]
            )
            color = COLORS["green"] if predicted >= 0 else COLORS["red"]
            sign = "+" if predicted >= 0 else ""
            st.markdown(f"""
            <div style='background:#161b22; border:1px solid {color}; border-radius:12px;
                        padding:24px; text-align:center; margin-top:12px;'>
                <div style='color:#8b949e; font-size:13px; margin-bottom:8px;'>Predicted Profit</div>
                <div style='color:{color}; font-size:40px; font-weight:800;'>{sign}${predicted:,.2f}</div>
                <div style='color:#8b949e; font-size:12px; margin-top:8px;'>
                    For Sales=${p_sales:,.2f} | Discount={int(p_discount*100)}% | Qty={p_qty}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>📊 Business Intelligence Report</div>", unsafe_allow_html=True)

    # Summary
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🏆 Performance Highlights**")
        st.markdown(f"""
        <div class='insight-card'>🥇 Top Category: <strong>{insights['top_category']}</strong> — Profit: <strong>${insights['top_category_profit']:,.0f}</strong></div>
        <div class='insight-card'>⭐ Top Sub-Category: <strong>{insights['top_subcategory']}</strong> — Profit: <strong>${insights['top_subcategory_profit']:,.0f}</strong></div>
        <div class='insight-card'>📉 Discount–Profit Correlation: <strong style='color:{"#f85149" if insights["discount_profit_corr"]<0 else "#3fb950"}'>{insights['discount_profit_corr']}</strong></div>
        <div class='insight-card'>💰 High-Discount Avg Profit: <strong>${insights['avg_profit_high_discount']:,.2f}</strong></div>
        <div class='insight-card'>💹 Low-Discount Avg Profit: <strong>${insights['avg_profit_low_discount']:,.2f}</strong></div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("**⚠️ Loss-Making Sub-Categories**")
        loss = insights.get("loss_subcategory_profits", {})
        if loss:
            for sub, val in loss.items():
                st.markdown(f"""<div class='insight-card'>
                    <span style='color:#f85149;'>▼</span> <strong>{sub}</strong> — Loss: <span style='color:#f85149;'>${val:,.2f}</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("<div class='insight-card'>✅ No loss-making sub-categories detected!</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>💡 Business Recommendations</div>", unsafe_allow_html=True)
    for i, rec in enumerate(insights["recommendations"], 1):
        st.markdown(f"""<div class='insight-card'>
            <span style='color:#1f6feb; font-weight:700;'>{i}.</span> {rec}
        </div>""", unsafe_allow_html=True)

    # Yearly trend
    if "Year" in dff.columns:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>📆 Yearly Performance</div>", unsafe_allow_html=True)
        yearly = dff.groupby("Year").agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Orders=("Sales", "count")
        ).reset_index()
        fig_yr = go.Figure()
        fig_yr.add_trace(go.Bar(name="Sales", x=yearly["Year"].astype(str), y=yearly["Sales"],
                                 marker_color=COLORS["primary"]))
        fig_yr.add_trace(go.Bar(name="Profit", x=yearly["Year"].astype(str), y=yearly["Profit"],
                                 marker_color=COLORS["green"]))
        fig_yr = apply_theme(fig_yr)
        fig_yr.update_layout(barmode="group", height=340, title="Year-over-Year Performance",
                              legend=dict(bgcolor=COLORS["card"]))
        st.plotly_chart(fig_yr, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — LIVE SIMULATION
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-header'>🔄 Real-Time Data Simulation</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='color:#8b949e; font-size:14px; margin-bottom:20px;'>
    Simulate incoming orders in real-time and watch the dashboard metrics update live.
    </div>
    """, unsafe_allow_html=True)

    categories = df["Category"].unique().tolist()
    subcategories = df["Sub-Category"].unique().tolist()
    segments = df["Segment"].unique().tolist()

    n_sim = st.slider("Orders to Simulate", 5, 50, 15)
    delay = st.slider("Delay between orders (ms)", 100, 1000, 300)

    if st.button("▶️ Start Simulation", use_container_width=True):
        sim_placeholder = st.empty()
        metrics_ph = st.empty()
        chart_ph = st.empty()

        sim_rows = []
        for i in range(n_sim):
            cat = random.choice(categories)
            sub = random.choice(subcategories)
            seg = random.choice(segments)
            sales = round(random.uniform(20, 2000), 2)
            disc = round(random.choice([0, 0, 0.1, 0.2, 0.3, 0.4, 0.5]), 2)
            qty = random.randint(1, 10)
            profit = round(sales * (random.uniform(0.05, 0.4) - disc * 0.8), 2)

            sim_rows.append({
                "Order #": i + 1,
                "Category": cat,
                "Sub-Category": sub,
                "Segment": seg,
                "Sales": sales,
                "Profit": profit,
                "Discount": disc,
                "Quantity": qty
            })

            sim_df = pd.DataFrame(sim_rows)

            with sim_placeholder.container():
                st.dataframe(
                    sim_df.style.applymap(
                        lambda v: "color: #3fb950" if isinstance(v, (int, float)) and v > 0
                        else ("color: #f85149" if isinstance(v, (int, float)) and v < 0 else ""),
                        subset=["Profit"]
                    ),
                    use_container_width=True, height=300
                )

            with metrics_ph.container():
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Simulated Orders", len(sim_df))
                mc2.metric("Simulated Sales", f"${sim_df['Sales'].sum():,.2f}")
                mc3.metric("Simulated Profit", f"${sim_df['Profit'].sum():,.2f}")
                mc4.metric("Avg Margin", f"{(sim_df['Profit'].sum()/sim_df['Sales'].sum()*100):.1f}%")

            with chart_ph.container():
                fig_sim = go.Figure()
                fig_sim.add_trace(go.Scatter(
                    x=sim_df["Order #"], y=sim_df["Sales"].cumsum(),
                    mode="lines+markers", name="Cumulative Sales",
                    line=dict(color=COLORS["primary"], width=2),
                    marker=dict(size=5)
                ))
                fig_sim.add_trace(go.Scatter(
                    x=sim_df["Order #"], y=sim_df["Profit"].cumsum(),
                    mode="lines+markers", name="Cumulative Profit",
                    line=dict(color=COLORS["green"], width=2, dash="dash"),
                    marker=dict(size=5)
                ))
                fig_sim = apply_theme(fig_sim)
                fig_sim.update_layout(height=300, title="Live Order Stream",
                                      legend=dict(bgcolor=COLORS["card"]))
                st.plotly_chart(fig_sim, use_container_width=True)

            time.sleep(delay / 1000)

        st.success(f"✅ Simulation complete! Generated {n_sim} orders.")
