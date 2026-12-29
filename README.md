# Business KPI & Machine Learning Dashboard

A Streamlit sample project with synthetic business KPI data, interactive filters, charts, and a Random Forest revenue prediction model.

## KPIs
- Total revenue and profit
- Profit margin
- Leads
- Average customer satisfaction
- Cost per lead and conversion rate (derived when source columns exist)

## Run locally
1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the app:
   `streamlit run app.py`

The app opens in your browser, usually at `http://localhost:8501`.

## Dataset
`sample_kpi_data.csv` is synthetic demonstration data, not real company data. Columns include date, region, marketing spend, website visits, leads, sales team size, customer satisfaction, conversion rate, revenue, profit, and target_met.

## Model
The app trains a Random Forest Regressor to estimate revenue from marketing and operational features. It uses an 80/20 train/test split and reports MAE, RMSE, and R². The results are educational and should not be treated as a validated business forecast.

## Use your own data
Upload a CSV from the sidebar. Keep the required columns shown by the app's validation message; use consistent units and clean column names.
