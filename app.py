import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3
import matplotlib.pyplot as plt

st.set_page_config(page_title="Automotive Data Science Dashboard", layout="wide")

st.title("🚗 Automotive Data Science & Predictive Analytics")
st.markdown("End-to-end analytics combining **SQLite**, **Statistical Testing**, **Machine Learning**, **Global Production (2019–2026)**, and **Macro/Geopolitical Price Forecasting**.")

# Load cached assets
@st.cache_data
def load_data():
    df_cars = pd.read_csv('cleaned_used_cars.csv')
    df_macro = pd.read_csv('yearly_macro_trends.csv')
    df_seg = pd.read_csv('segmented_customers.csv')
    df_prod = pd.read_excel('Pro-Cars-2026 - Copy.xlsx')
    return df_cars, df_macro, df_seg, df_prod

@st.cache_resource
def load_model():
    model = joblib.load('car_price_model.joblib')
    features = joblib.load('model_features.joblib')
    return model, features

df_cars, df_macro, df_seg, df_prod = load_data()
rf_model, model_features = load_model()

# 4 Dashboard Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Market & Production EDA",
    "🤖 Used Car Price Predictor (ML)",
    "🌍 2026–2030 Future Price Forecaster (Macro/Hormuz)",
    "👥 Customer Segmentation (K-Means)"
])

# ==========================================================
# TAB 1: MARKET, SQL & GLOBAL PRODUCTION EDA
# ==========================================================
with tab1:
    st.subheader("Indian Used Car Market Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Vehicles", f"{len(df_cars):,}")
    c2.metric("Median Price", f"₹{df_cars['Price'].median():.2f} L")
    c3.metric("Mean Price", f"₹{df_cars['Price'].mean():.2f} L")
    c4.metric("Price Skewness", "3.73 (Right-Skewed)")

    col_a, col_b = st.columns(2)
    with col_a:
        st.image("charts/00_price_probability_distribution.png", caption="Probability Distribution (KDE vs. Normal Curve)")
    with col_b:
        st.image("charts/03_macro_ev_vs_oil.png", caption="Global EV Sales vs. Crude Oil Price (SQL Multi-Table Join)")

    st.markdown("---")
    st.subheader("Global & Regional Car Production (2019–2026)")
    regions = df_prod['Country_Region'].dropna().unique().tolist()
    selected_region = st.selectbox("Select Country / Region", regions, index=0)
    row = df_prod[df_prod['Country_Region'] == selected_region].iloc[0]

    prod_years = ['Production_2019', 'Production_2021', 'Production_2022', 'Production_2023', 'Production_2024', 'Production_2025', 'Production_2026']
    prod_vals = [row[y] / 1e6 for y in prod_years]
    year_labels = [y.split('_')[1] for y in prod_years]

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(year_labels, prod_vals, marker='o', linewidth=2.5, color='teal')
    ax.set_title(f"Vehicle Production Trend: {selected_region} (Millions)")
    ax.set_ylabel("Units (Millions)")
    ax.grid(True, linestyle='--', alpha=0.5)
    st.pyplot(fig)

# ==========================================================
# TAB 2: USED CAR PRICE PREDICTOR (RANDOM FOREST)
# ==========================================================
with tab2:
    st.subheader("Predict Used Car Resale Value (Random Forest Regressor)")
    col1, col2, col3 = st.columns(3)

    with col1:
        year = st.slider("Manufacturing Year", 2005, 2024, 2017)
        kms = st.number_input("Kilometers Driven", 1000, 300000, 45000, step=5000)
        seats = st.selectbox("Seats", [4, 5, 6, 7, 8], index=1)
    with col2:
        mileage = st.number_input("Mileage (kmpl)", 5.0, 35.0, 18.5)
        engine = st.number_input("Engine (CC)", 600, 5000, 1497, step=100)
        power = st.number_input("Power (BHP)", 40.0, 500.0, 115.0, step=5.0)
    with col3:
        fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
        trans = st.selectbox("Transmission", ['Manual', 'Automatic'])

    if st.button("Predict Resale Price", type="primary"):
        input_dict = {col: 0 for col in model_features}
        input_dict['Year'] = year
        input_dict['Kilometers_Driven'] = kms
        input_dict['Mileage_num'] = mileage
        input_dict['Engine_CC'] = engine
        input_dict['Power_bhp'] = power
        input_dict['Seats'] = seats

        if f"Fuel_Type_{fuel}" in input_dict:
            input_dict[f"Fuel_Type_{fuel}"] = 1
        if f"Transmission_{trans}" in input_dict:
            input_dict[f"Transmission_{trans}"] = 1

        input_df = pd.DataFrame([input_dict])
        pred_price = rf_model.predict(input_df)[0]
        st.success(f"Estimated Used Car Resale Price: **₹{pred_price:.2f} Lakhs**")

# ==========================================================
# TAB 3: FUTURE NEW CAR PRICE FORECASTER (2026–2030)
# ==========================================================
with tab3:
    st.subheader("2026–2030 Ex-Showroom & On-Road Price Forecaster")
    st.caption("Simulate macroeconomic & geopolitical shocks (Strait of Hormuz crude oil spike, raw materials, inflation, repo rate, stock market).")

    # Real Dec 2026 Indian Benchmark Ex-Showroom Prices (Lakhs)
    catalog = {
        "Maruti Suzuki Swift (Petrol Hatchback)": (5.84, "Petrol"),
        "Hyundai Creta SX (Mid-Size SUV)": (15.19, "Petrol"),
        "Tata Nexon EV (Electric SUV)": (12.49, "Electric"),
        "Toyota Fortuner Leader Edition (Diesel SUV)": (36.51, "Diesel"),
        "Custom Ex-Showroom Price": (15.00, "Petrol")
    }

    c_left, c_right = st.columns([1, 1.5])
    with c_left:
        car_choice = st.selectbox("Select 2026 Benchmark Car", list(catalog.keys()))
        default_price, default_fuel = catalog[car_choice]

        ex_price_2026 = st.number_input("2026 Ex-Showroom Price (₹ Lakhs)", 3.0, 200.0, float(default_price), step=0.5)
        fuel_fc = st.selectbox("Powertrain", ["Petrol", "Diesel", "Electric"], index=["Petrol", "Diesel", "Electric"].index(default_fuel))

        st.markdown("**Macroeconomic & Geopolitical Shocks**")
        inflation = st.slider("Baseline Inflation (%/yr)", 2.0, 10.0, 4.8, 0.2) / 100
        oil_shock = st.slider("Crude Oil / Hormuz Disruption (%)", -30, 60, 25, 5) / 100
        raw_mat = st.slider("Raw Materials (Steel/Al/Lithium %)", -20, 40, 10, 2) / 100
        repo_chg = st.slider("Repo / Interest Rate Shift (%)", -2.0, 3.0, 0.5, 0.25) / 100
        mkt_sent = st.slider("Stock Market / Nifty Auto Sentiment (%)", -25, 25, -5, 5) / 100

    def calc_on_road(ex_l, f_type):
        rto = 0.02 if f_type == "Electric" else 0.11
        ins = 0.045
        tcs = 0.01 if ex_l > 10.0 else 0.0
        return round(ex_l * (1 + rto + ins + tcs) + 0.15, 2)

    beta_oil = 0.05 if fuel_fc == "Electric" else 0.10
    annual_growth = inflation + (beta_oil * oil_shock) + (0.35 * raw_mat) + (0.05 * repo_chg) + (0.03 * mkt_sent)

    years = [2026 + i for i in range(5)]
    ex_proj = [round(ex_price_2026 * ((1 + annual_growth) ** i), 2) for i in range(5)]
    on_proj = [calc_on_road(p, fuel_fc) for p in ex_proj]
    df_fc = pd.DataFrame({"Year": years, "Ex-Showroom (₹L)": ex_proj, "On-Road (₹L)": on_proj})

    with c_right:
        m1, m2, m3 = st.columns(3)
        m1.metric("2026 On-Road", f"₹{on_proj[0]:.2f} L")
        m2.metric("2030 Projected On-Road", f"₹{on_proj[-1]:.2f} L", delta=f"+₹{on_proj[-1]-on_proj[0]:.2f} L")
        m3.metric("Effective Annual Growth", f"{annual_growth*100:.2f}% / yr")

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.plot(df_fc["Year"], df_fc["Ex-Showroom (₹L)"], marker='o', label="Ex-Showroom (₹L)")
        ax2.plot(df_fc["Year"], df_fc["On-Road (₹L)"], marker='s', linewidth=2.5, label="On-Road (₹L)")
        ax2.set_title("Projected Car Price Trajectory (2026–2030)")
        ax2.set_ylabel("Price (₹ Lakhs)")
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig2)
        st.dataframe(df_fc, use_container_width=True, hide_index=True)

# ==========================================================
# TAB 4: CUSTOMER SEGMENTATION (K-MEANS)
# ==========================================================
with tab4:
    st.subheader("K-Means Customer Persona Segmentation")
    col_s1, col_s2 = st.columns([1, 1.2])
    with col_s1:
        st.image("charts/04_kmeans_elbow.png", caption="Elbow Method (Optimal K=4)")
    with col_s2:
        profile = df_seg.groupby('Cluster')[['Age', 'Work_Experience', 'Family_Size', 'Spending_Num']].mean().round(2)
        profile['Customers'] = df_seg['Cluster'].value_counts().sort_index()
        st.dataframe(profile, use_container_width=True)