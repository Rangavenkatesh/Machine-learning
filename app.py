import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, classification_report

st.set_page_config(page_title="ML KPI Dashboard", page_icon="📊", layout="wide")
st.title("📊 Business KPI & Machine Learning Dashboard")
st.caption("Explore business performance, forecast revenue, and predict whether a KPI target will be met.")

@st.cache_data
def load_default():
    return pd.read_csv("sample_kpi_data.csv", parse_dates=["date"])

uploaded = st.sidebar.file_uploader("Upload your KPI CSV (optional)", type=["csv"])
try:
    data = pd.read_csv(uploaded, parse_dates=["date"]) if uploaded else load_default()
except Exception as e:
    st.error(f"Could not read the dataset: {e}")
    st.stop()

required = ["revenue", "profit", "marketing_spend", "website_visits", "leads", "sales_team_size", "customer_satisfaction", "region"]
missing = [c for c in required if c not in data.columns]
if missing:
    st.error("Dataset is missing required columns: " + ", ".join(missing))
    st.stop()

# Derive common KPIs
data["profit_margin_pct"] = np.where(data["revenue"] != 0, data["profit"] / data["revenue"] * 100, 0)
data["cost_per_lead"] = np.where(data["leads"] != 0, data["marketing_spend"] / data["leads"], np.nan)
data["conversion_rate_pct"] = data["conversion_rate"] * 100 if "conversion_rate" in data else np.nan

st.sidebar.header("Filters")
if "region" in data:
    regions = st.sidebar.multiselect("Region", sorted(data["region"].dropna().unique()), default=sorted(data["region"].dropna().unique()))
    view = data[data["region"].isin(regions)].copy()
else:
    view = data.copy()

if "date" in view:
    view["date"] = pd.to_datetime(view["date"], errors="coerce")
    valid_dates = view["date"].dropna()
    if not valid_dates.empty:
        start, end = st.sidebar.date_input("Date range", (valid_dates.min().date(), valid_dates.max().date()))
        view = view[view["date"].dt.date.between(start, end)]

if view.empty:
    st.warning("No records match the selected filters.")
    st.stop()

st.subheader("KPI overview")
cols = st.columns(5)
metrics = [
    ("Revenue", f"${view.revenue.sum():,.0f}"),
    ("Profit", f"${view.profit.sum():,.0f}"),
    ("Profit margin", f"{view.profit.sum()/view.revenue.sum()*100:.1f}%" if view.revenue.sum() else "—"),
    ("Leads", f"{view.leads.sum():,.0f}"),
    ("Avg. satisfaction", f"{view.customer_satisfaction.mean():.2f}/5"),
]
for col, (label, value) in zip(cols, metrics):
    col.metric(label, value)

left, right = st.columns(2)
with left:
    if "date" in view:
        daily = view.groupby("date", as_index=False)[["revenue", "profit"]].sum()
        st.plotly_chart(px.line(daily, x="date", y=["revenue", "profit"], title="Revenue and profit over time"), use_container_width=True)
with right:
    by_region = view.groupby("region", as_index=False)[["revenue", "profit", "leads"]].sum()
    st.plotly_chart(px.bar(by_region, x="region", y="revenue", color="region", title="Revenue by region"), use_container_width=True)

st.plotly_chart(px.scatter(view, x="marketing_spend", y="revenue", color="region",
                           size="leads", hover_data=["profit", "customer_satisfaction"],
                           title="Marketing spend vs revenue"), use_container_width=True)

st.divider()
st.subheader("Machine learning: revenue prediction")
st.write("A Random Forest model learns relationships between business inputs and revenue. The app evaluates it on a held-out test set.")
feature_candidates = ["marketing_spend", "website_visits", "leads", "sales_team_size", "customer_satisfaction", "region"]
features = [c for c in feature_candidates if c in data.columns]
target = "revenue"
model_data = data[features + [target]].dropna()
if len(model_data) < 20:
    st.warning("At least 20 complete rows are recommended to train the model.")
else:
    X, y = model_data[features], model_data[target]
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = [c for c in features if c not in categorical]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)])
    reg = Pipeline([("prep", prep), ("model", RandomForestRegressor(n_estimators=180, random_state=42, min_samples_leaf=2))])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    a, b, c = st.columns(3)
    a.metric("Test MAE", f"${mean_absolute_error(y_test, pred):,.0f}")
    b.metric("Test RMSE", f"${np.sqrt(mean_squared_error(y_test, pred)):,.0f}")
    c.metric("Test R²", f"{r2_score(y_test, pred):.3f}")
    compare = pd.DataFrame({"Actual revenue": y_test.values, "Predicted revenue": pred})
    st.plotly_chart(px.scatter(compare, x="Actual revenue", y="Predicted revenue",
                               title="Actual vs predicted revenue"), use_container_width=True)
    

    st.markdown("#### Try a prediction")
    inputs = st.columns(3)
    values = {}
    for i, f in enumerate(features):
        if f in categorical:
            values[f] = inputs[i % 3].selectbox(f.replace("_", " ").title(), sorted(data[f].dropna().unique()))
        else:
            lo, hi = float(data[f].min()), float(data[f].max())
            values[f] = inputs[i % 3].number_input(f.replace("_", " ").title(), min_value=lo, max_value=hi,
                                                   value=float(data[f].median()))
    if st.button("Predict revenue", type="primary"):
        estimate = reg.predict(pd.DataFrame([values]))[0]
        st.success(f"Estimated revenue: ${estimate:,.2f}")

st.divider()
st.subheader("Dataset preview")
st.dataframe(view.head(100), use_container_width=True)
st.download_button("Download filtered data", view.to_csv(index=False).encode("utf-8"),
                   file_name="filtered_kpi_data.csv", mime="text/csv")
