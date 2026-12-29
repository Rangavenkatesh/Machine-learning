import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NEXUS | AI KPI Intelligence",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# FUTURISTIC CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1c, #10182d, #111126);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #0b1224;
    border-right: 1px solid #243657;
}

h1, h2, h3 {
    color: #ffffff !important;
    font-weight: 700 !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #15223c, #1a1640);
    border: 1px solid #344c78;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 0 15px rgba(0, 190, 255, 0.08);
}

[data-testid="stMetricValue"] {
    color: #38d9ff !important;
}

[data-testid="stMetricLabel"] {
    color: #a9b9d0 !important;
}

.stButton button {
    background: linear-gradient(90deg, #087cf0, #8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    box-shadow: 0 0 15px #38bdf8;
    color: white;
    border: none;
}

div[data-testid="stPlotlyChart"] {
    background: #111b30;
    padding: 12px;
    border: 1px solid #263d61;
    border-radius: 14px;
}

hr {
    border-color: #263d61;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<h1 style="color:#38d9ff;">
🚀 NEXUS AI INTELLIGENCE
</h1>

<p style="font-size:17px;color:#94a3b8;">
Advanced Business Performance Monitoring & Machine Learning Analytics
</p>

""", unsafe_allow_html=True)

st.divider()


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data
def load_dataset():
    return pd.read_csv(
        "sample_kpi_data.csv",
        parse_dates=["date"]
    )


uploaded = st.sidebar.file_uploader(
    "📁 Upload CSV Dataset",
    type=["csv"]
)

try:
    if uploaded is not None:
        data = pd.read_csv(uploaded)
    else:
        data = load_dataset()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# ==========================================
# VALIDATE DATA
# ==========================================

required = [
    "revenue",
    "profit",
    "marketing_spend",
    "website_visits",
    "leads",
    "sales_team_size",
    "customer_satisfaction",
    "region"
]

missing = [c for c in required if c not in data.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

if "date" in data.columns:
    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

for col in required[:-1]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna(subset=["revenue", "profit", "region"])

if data.empty:
    st.error("Dataset has no usable records.")
    st.stop()


# ==========================================
# KPI FEATURE ENGINEERING
# ==========================================

data["profit_margin"] = np.where(
    data["revenue"] != 0,
    data["profit"] / data["revenue"] * 100,
    0
)

data["cost_per_lead"] = np.where(
    data["leads"] > 0,
    data["marketing_spend"] / data["leads"],
    np.nan
)

if "conversion_rate" in data.columns:
    data["conversion_rate_pct"] = (
        pd.to_numeric(data["conversion_rate"], errors="coerce") * 100
    )


# ==========================================
# SIDEBAR FILTER PANEL
# ==========================================

st.sidebar.title("⚙️ CONTROL CENTER")
st.sidebar.caption("Customize your analytics")

filtered = data.copy()

# Region filter
regions = sorted(
    data["region"].dropna().unique().tolist()
)

selected_regions = st.sidebar.multiselect(
    "🌍 Select Regions",
    regions,
    default=regions
)

filtered = filtered[
    filtered["region"].isin(selected_regions)
]

# Date filter
if "date" in filtered.columns and filtered["date"].notna().any():

    min_date = filtered["date"].min().date()
    max_date = filtered["date"].max().date()

    date_range = st.sidebar.date_input(
        "📅 Date Range",
        value=(min_date, max_date)
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = date_range

        filtered = filtered[
            filtered["date"].dt.date.between(start, end)
        ]

# Numeric filters
st.sidebar.subheader("📊 KPI Filters")

filter_columns = [
    "revenue",
    "profit",
    "marketing_spend",
    "website_visits",
    "leads",
    "sales_team_size",
    "customer_satisfaction"
]

for column in filter_columns:

    values = filtered[column].dropna()

    if values.empty:
        continue

    low = float(values.min())
    high = float(values.max())

    if low < high:

        selected_range = st.sidebar.slider(
            column.replace("_", " ").title(),
            min_value=low,
            max_value=high,
            value=(low, high)
        )

        filtered = filtered[
            filtered[column].between(
                selected_range[0],
                selected_range[1]
            )
        ]

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

st.sidebar.success(
    f"Showing {len(filtered)} records"
)


# ==========================================
# KPI DASHBOARD
# ==========================================

st.subheader("⚡ REAL-TIME KPI OVERVIEW")

revenue = filtered["revenue"].sum()
profit = filtered["profit"].sum()
leads = filtered["leads"].sum()
visits = filtered["website_visits"].sum()

margin = (
    profit / revenue * 100
    if revenue else 0
)

satisfaction = filtered[
    "customer_satisfaction"
].mean()

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("💰 Revenue", f"${revenue:,.0f}")
c2.metric("📈 Profit", f"${profit:,.0f}")
c3.metric("🎯 Profit Margin", f"{margin:.2f}%")
c4.metric("👥 Leads", f"{leads:,.0f}")
c5.metric("⭐ Satisfaction", f"{satisfaction:.2f}/5")

st.divider()


# ==========================================
# CHART DISPLAY SETTINGS
# ==========================================

chart_template = "plotly_dark"

# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 BUSINESS ANALYTICS",
    "🔥 ADVANCED VISUALS",
    "🤖 MACHINE LEARNING",
    "📁 DATA EXPLORER"
])


# ==========================================
# TAB 1: BUSINESS ANALYTICS
# ==========================================

with tab1:

    st.subheader("Revenue & Profit Trends")

    if "date" in filtered.columns:

        daily = (
            filtered.dropna(subset=["date"])
            .groupby("date", as_index=False)[
                ["revenue", "profit"]
            ].sum()
        )

        if not daily.empty:

            fig = px.area(
                daily,
                x="date",
                y=["revenue", "profit"],
                title="Revenue and Profit Over Time",
                template=chart_template
            )

            st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        region_data = filtered.groupby(
            "region", as_index=False
        )["revenue"].sum()

        fig = px.bar(
            region_data,
            x="region",
            y="revenue",
            color="revenue",
            color_continuous_scale="Blues",
            title="Region-wise Revenue",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.pie(
            filtered,
            names="region",
            values="revenue",
            hole=0.55,
            title="Revenue Distribution",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Marketing Performance")

    fig = px.scatter(
        filtered,
        x="marketing_spend",
        y="revenue",
        color="region",
        size="leads",
        hover_data=["profit"],
        title="Marketing Spend vs Revenue",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# TAB 2: ADVANCED VISUALIZATIONS
# ==========================================

with tab2:

    st.subheader("🔥 Advanced KPI Visualization Center")

    # Correlation heatmap

    st.markdown("### 1. KPI Correlation Heatmap")

    numeric = filtered.select_dtypes(
        include=["number"]
    )

    if numeric.shape[1] >= 2:

        corr = numeric.corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Business KPI Correlation Matrix",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)

    # Histogram

    st.markdown("### 2. Revenue Distribution")

    fig = px.histogram(
        filtered,
        x="revenue",
        nbins=30,
        color="region",
        title="Revenue Distribution Histogram",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Box plot

    st.markdown("### 3. Profit Distribution")

    fig = px.box(
        filtered,
        x="region",
        y="profit",
        color="region",
        title="Profit Distribution by Region",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Violin plot

    st.markdown("### 4. Customer Satisfaction")

    fig = px.violin(
        filtered,
        x="region",
        y="customer_satisfaction",
        color="region",
        box=True,
        title="Customer Satisfaction by Region",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Bubble chart

    st.markdown("### 5. Leads vs Revenue Bubble Chart")

    fig = px.scatter(
        filtered,
        x="leads",
        y="revenue",
        size="marketing_spend",
        color="region",
        hover_data=["profit"],
        title="Leads vs Revenue",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Treemap

    st.markdown("### 6. Revenue Treemap")

    fig = px.treemap(
        filtered,
        path=["region"],
        values="revenue",
        title="Revenue Contribution by Region",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Density heatmap

    st.markdown("### 7. Marketing and Revenue Density")

    fig = px.density_heatmap(
        filtered,
        x="marketing_spend",
        y="revenue",
        nbinsx=20,
        nbinsy=20,
        title="Marketing Spend vs Revenue Density",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Funnel chart

    st.markdown("### 8. Business Conversion Funnel")

    funnel_values = [
        visits,
        leads,
        max(0, int(leads * 0.30)),
        max(0, int(leads * 0.15))
    ]

    funnel_labels = [
        "Website Visits",
        "Leads",
        "Qualified Leads (illustrative)",
        "Estimated Customers (illustrative)"
    ]

    fig = go.Figure(go.Funnel(
        y=funnel_labels,
        x=funnel_values,
        textinfo="value+percent initial"
    ))

    fig.update_layout(
        title="Illustrative Business Funnel",
        template=chart_template
    )

    st.plotly_chart(fig, use_container_width=True)

    # Scatter matrix

    st.markdown("### 9. Multi-KPI Relationship Analysis")

    scatter_columns = [
        "revenue",
        "profit",
        "marketing_spend",
        "leads"
    ]

    if len(filtered) >= 2:

        fig = px.scatter_matrix(
            filtered[scatter_columns + ["region"]],
            dimensions=scatter_columns,
            color="region",
            title="Multi-variable KPI Relationships",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)

    # Conversion rate chart

    if "conversion_rate" in filtered.columns:

        st.markdown("### 10. Conversion Rate Analysis")

        fig = px.histogram(
            filtered,
            x="conversion_rate",
            color="region",
            title="Conversion Rate Distribution",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# TAB 3: MACHINE LEARNING
# ==========================================

with tab3:

    st.subheader("🤖 AI Revenue Prediction Engine")

    st.write(
        "Random Forest Regression predicts revenue using "
        "business and marketing performance features."
    )

    features = [
        "marketing_spend",
        "website_visits",
        "leads",
        "sales_team_size",
        "customer_satisfaction",
        "region"
    ]

    training_data = data[
        features + ["revenue"]
    ].copy()

    training_data = training_data.dropna()

    if len(training_data) < 20:

        st.warning("Not enough data to train the model.")

    else:

        X = training_data[features]
        y = training_data["revenue"]

        numeric_features = features[:-1]
        categorical_features = ["region"]

        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        category_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocess = ColumnTransformer([
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", category_pipe, categorical_features)
        ])

        model = Pipeline([
            ("preprocess", preprocess),
            ("regressor", RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                random_state=42
            ))
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

        mae = mean_absolute_error(y_test, prediction)

        rmse = np.sqrt(
            mean_squared_error(y_test, prediction)
        )

        r2 = r2_score(y_test, prediction)

        st.markdown("### Model Performance")

        m1, m2, m3 = st.columns(3)

        m1.metric("MAE", f"${mae:,.2f}")
        m2.metric("RMSE", f"${rmse:,.2f}")
        m3.metric("R² Score", f"{r2:.3f}")

        # Actual vs predicted

        comparison = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": prediction
        })

        fig = px.scatter(
            comparison,
            x="Actual",
            y="Predicted",
            title="Actual vs Predicted Revenue",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)

        # Feature importance

        st.markdown("### Feature Importance")

        forest = model.named_steps["regressor"]

        names = model.named_steps[
            "preprocess"
        ].get_feature_names_out()

        importance = pd.DataFrame({
            "Feature": names,
            "Importance": forest.feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        )

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="ML Feature Importance",
            template=chart_template
        )

        st.plotly_chart(fig, use_container_width=True)

        # Interactive prediction

        st.markdown("### 🔮 Try Your Own Prediction")

        c1, c2, c3 = st.columns(3)

        marketing = c1.number_input(
            "Marketing Spend",
            min_value=0.0,
            value=float(data["marketing_spend"].median())
        )

        visits_input = c2.number_input(
            "Website Visits",
            min_value=0.0,
            value=float(data["website_visits"].median())
        )

        leads_input = c3.number_input(
            "Leads",
            min_value=0.0,
            value=float(data["leads"].median())
        )

        c4, c5, c6 = st.columns(3)

        team = c4.number_input(
            "Sales Team Size",
            min_value=0.0,
            value=float(data["sales_team_size"].median())
        )

        satisfaction_input = c5.number_input(
            "Customer Satisfaction",
            min_value=0.0,
            max_value=5.0,
            value=float(data["customer_satisfaction"].median())
        )

        region_input = c6.selectbox(
            "Region",
            sorted(data["region"].dropna().unique())
        )

        if st.button("🚀 GENERATE REVENUE PREDICTION"):

            input_data = pd.DataFrame([{
                "marketing_spend": marketing,
                "website_visits": visits_input,
                "leads": leads_input,
                "sales_team_size": team,
                "customer_satisfaction": satisfaction_input,
                "region": region_input
            }])

            predicted = model.predict(input_data)[0]

            st.success(
                f"Predicted Revenue: ${predicted:,.2f}"
            )


# ==========================================
# TAB 4: DATA EXPLORER
# ==========================================

with tab4:

    st.subheader("📁 Dataset Explorer")

    st.write("Explore the currently filtered business records.")

    st.dataframe(
        filtered,
        use_container_width=True
    )

    st.download_button(
        "⬇ Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_kpi_data.csv",
        mime="text/csv"
    )

    st.markdown("### Dataset Summary")

    st.dataframe(
        filtered.describe(),
        use_container_width=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center;color:#64748b;padding:15px;">

🚀 NEXUS AI INTELLIGENCE DASHBOARD

<br>

Business Analytics | Machine Learning | KPI Monitoring

<br>

Developed using Python, Streamlit, Plotly and Scikit-learn

</div>
""", unsafe_allow_html=True)
