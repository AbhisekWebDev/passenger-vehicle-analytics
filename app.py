# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import sqlite3
# import matplotlib.pyplot as plt

# st.set_page_config(page_title="Automotive Data Science Dashboard", layout="wide")

# st.title("🚗 Automotive Data Science & Predictive Analytics")
# st.markdown("End-to-end analytics combining **SQLite**, **Statistical Testing**, **Machine Learning**, **Global Production (2019–2026)**, and **Macro/Geopolitical Price Forecasting**.")

# # Load cached assets
# @st.cache_data
# def load_data():
#     df_cars = pd.read_csv('cleaned_used_cars.csv')
#     df_macro = pd.read_csv('yearly_macro_trends.csv')
#     df_seg = pd.read_csv('segmented_customers.csv')
#     df_prod = pd.read_excel('Pro-Cars-2026 - Copy.xlsx')
#     return df_cars, df_macro, df_seg, df_prod

# @st.cache_resource
# def load_model():
#     model = joblib.load('car_price_model.joblib')
#     features = joblib.load('model_features.joblib')
#     return model, features

# df_cars, df_macro, df_seg, df_prod = load_data()
# rf_model, model_features = load_model()

# # 4 Dashboard Tabs
# tab1, tab2, tab3, tab4 = st.tabs([
#     "📊 Market & Production EDA",
#     "🤖 Used Car Price Predictor (ML)",
#     "🌍 2026–2030 Future Price Forecaster (Macro/Hormuz)",
#     "👥 Customer Segmentation (K-Means)"
# ])

# # ==========================================================
# # TAB 1: MARKET, SQL & GLOBAL PRODUCTION EDA
# # ==========================================================
# with tab1:
#     st.subheader("Indian Used Car Market Snapshot")
#     c1, c2, c3, c4 = st.columns(4)
#     c1.metric("Total Vehicles", f"{len(df_cars):,}")
#     c2.metric("Median Price", f"₹{df_cars['Price'].median():.2f} L")
#     c3.metric("Mean Price", f"₹{df_cars['Price'].mean():.2f} L")
#     c4.metric("Price Skewness", "3.73 (Right-Skewed)")

#     col_a, col_b = st.columns(2)
#     with col_a:
#         st.image("charts/00_price_probability_distribution.png", caption="Probability Distribution (KDE vs. Normal Curve)")
#     with col_b:
#         st.image("charts/03_macro_ev_vs_oil.png", caption="Global EV Sales vs. Crude Oil Price (SQL Multi-Table Join)")

#     st.markdown("---")
#     st.subheader("Global & Regional Car Production (2019–2026)")
#     regions = df_prod['Country_Region'].dropna().unique().tolist()
#     selected_region = st.selectbox("Select Country / Region", regions, index=0)
#     row = df_prod[df_prod['Country_Region'] == selected_region].iloc[0]

#     prod_years = ['Production_2019', 'Production_2021', 'Production_2022', 'Production_2023', 'Production_2024', 'Production_2025', 'Production_2026']
#     prod_vals = [row[y] / 1e6 for y in prod_years]
#     year_labels = [y.split('_')[1] for y in prod_years]

#     fig, ax = plt.subplots(figsize=(9, 3.5))
#     ax.plot(year_labels, prod_vals, marker='o', linewidth=2.5, color='teal')
#     ax.set_title(f"Vehicle Production Trend: {selected_region} (Millions)")
#     ax.set_ylabel("Units (Millions)")
#     ax.grid(True, linestyle='--', alpha=0.5)
#     st.pyplot(fig)

# # ==========================================================
# # TAB 2: USED CAR PRICE PREDICTOR (RANDOM FOREST)
# # ==========================================================
# with tab2:
#     st.subheader("Predict Used Car Resale Value (Random Forest Regressor)")
#     col1, col2, col3 = st.columns(3)

#     with col1:
#         year = st.slider("Manufacturing Year", 2005, 2024, 2017)
#         kms = st.number_input("Kilometers Driven", 1000, 300000, 45000, step=5000)
#         seats = st.selectbox("Seats", [4, 5, 6, 7, 8], index=1)
#     with col2:
#         mileage = st.number_input("Mileage (kmpl)", 5.0, 35.0, 18.5)
#         engine = st.number_input("Engine (CC)", 600, 5000, 1497, step=100)
#         power = st.number_input("Power (BHP)", 40.0, 500.0, 115.0, step=5.0)
#     with col3:
#         fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric'])
#         trans = st.selectbox("Transmission", ['Manual', 'Automatic'])

#     if st.button("Predict Resale Price", type="primary"):
#         input_dict = {col: 0 for col in model_features}
#         input_dict['Year'] = year
#         input_dict['Kilometers_Driven'] = kms
#         input_dict['Mileage_num'] = mileage
#         input_dict['Engine_CC'] = engine
#         input_dict['Power_bhp'] = power
#         input_dict['Seats'] = seats

#         if f"Fuel_Type_{fuel}" in input_dict:
#             input_dict[f"Fuel_Type_{fuel}"] = 1
#         if f"Transmission_{trans}" in input_dict:
#             input_dict[f"Transmission_{trans}"] = 1

#         input_df = pd.DataFrame([input_dict])
#         pred_price = rf_model.predict(input_df)[0]
#         st.success(f"Estimated Used Car Resale Price: **₹{pred_price:.2f} Lakhs**")

# # ==========================================================
# # TAB 3: FUTURE NEW CAR PRICE FORECASTER (2026–2030)
# # ==========================================================
# with tab3:
#     st.subheader("2026–2030 Ex-Showroom & On-Road Price Forecaster")
#     st.caption("Simulate macroeconomic & geopolitical shocks (Strait of Hormuz crude oil spike, raw materials, inflation, repo rate, stock market).")

#     # Real Dec 2026 Indian Benchmark Ex-Showroom Prices (Lakhs)
#     catalog = {
#         "Maruti Suzuki Swift (Petrol Hatchback)": (5.84, "Petrol"),
#         "Hyundai Creta SX (Mid-Size SUV)": (15.19, "Petrol"),
#         "Tata Nexon EV (Electric SUV)": (12.49, "Electric"),
#         "Toyota Fortuner Leader Edition (Diesel SUV)": (36.51, "Diesel"),
#         "Custom Ex-Showroom Price": (15.00, "Petrol")
#     }

#     c_left, c_right = st.columns([1, 1.5])
#     with c_left:
#         car_choice = st.selectbox("Select 2026 Benchmark Car", list(catalog.keys()))
#         default_price, default_fuel = catalog[car_choice]

#         ex_price_2026 = st.number_input("2026 Ex-Showroom Price (₹ Lakhs)", 3.0, 200.0, float(default_price), step=0.5)
#         fuel_fc = st.selectbox("Powertrain", ["Petrol", "Diesel", "Electric"], index=["Petrol", "Diesel", "Electric"].index(default_fuel))

#         st.markdown("**Macroeconomic & Geopolitical Shocks**")
#         inflation = st.slider("Baseline Inflation (%/yr)", 2.0, 10.0, 4.8, 0.2) / 100
#         oil_shock = st.slider("Crude Oil / Hormuz Disruption (%)", -30, 60, 25, 5) / 100
#         raw_mat = st.slider("Raw Materials (Steel/Al/Lithium %)", -20, 40, 10, 2) / 100
#         repo_chg = st.slider("Repo / Interest Rate Shift (%)", -2.0, 3.0, 0.5, 0.25) / 100
#         mkt_sent = st.slider("Stock Market / Nifty Auto Sentiment (%)", -25, 25, -5, 5) / 100

#     def calc_on_road(ex_l, f_type):
#         rto = 0.02 if f_type == "Electric" else 0.11
#         ins = 0.045
#         tcs = 0.01 if ex_l > 10.0 else 0.0
#         return round(ex_l * (1 + rto + ins + tcs) + 0.15, 2)

#     beta_oil = 0.05 if fuel_fc == "Electric" else 0.10
#     annual_growth = inflation + (beta_oil * oil_shock) + (0.35 * raw_mat) + (0.05 * repo_chg) + (0.03 * mkt_sent)

#     years = [2026 + i for i in range(5)]
#     ex_proj = [round(ex_price_2026 * ((1 + annual_growth) ** i), 2) for i in range(5)]
#     on_proj = [calc_on_road(p, fuel_fc) for p in ex_proj]
#     df_fc = pd.DataFrame({"Year": years, "Ex-Showroom (₹L)": ex_proj, "On-Road (₹L)": on_proj})

#     with c_right:
#         m1, m2, m3 = st.columns(3)
#         m1.metric("2026 On-Road", f"₹{on_proj[0]:.2f} L")
#         m2.metric("2030 Projected On-Road", f"₹{on_proj[-1]:.2f} L", delta=f"+₹{on_proj[-1]-on_proj[0]:.2f} L")
#         m3.metric("Effective Annual Growth", f"{annual_growth*100:.2f}% / yr")

#         fig2, ax2 = plt.subplots(figsize=(8, 4))
#         ax2.plot(df_fc["Year"], df_fc["Ex-Showroom (₹L)"], marker='o', label="Ex-Showroom (₹L)")
#         ax2.plot(df_fc["Year"], df_fc["On-Road (₹L)"], marker='s', linewidth=2.5, label="On-Road (₹L)")
#         ax2.set_title("Projected Car Price Trajectory (2026–2030)")
#         ax2.set_ylabel("Price (₹ Lakhs)")
#         ax2.legend()
#         ax2.grid(True, linestyle='--', alpha=0.5)
#         st.pyplot(fig2)
#         st.dataframe(df_fc, use_container_width=True, hide_index=True)

# # ==========================================================
# # TAB 4: CUSTOMER SEGMENTATION (K-MEANS)
# # ==========================================================
# with tab4:
#     st.subheader("K-Means Customer Persona Segmentation")
#     col_s1, col_s2 = st.columns([1, 1.2])
#     with col_s1:
#         st.image("charts/04_kmeans_elbow.png", caption="Elbow Method (Optimal K=4)")
#     with col_s2:
#         profile = df_seg.groupby('Cluster')[['Age', 'Work_Experience', 'Family_Size', 'Spending_Num']].mean().round(2)
#         profile['Customers'] = df_seg['Cluster'].value_counts().sort_index()
#         st.dataframe(profile, use_container_width=True)

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import yfinance as yf

st.set_page_config(page_title="Automotive Data Science Dashboard", layout="wide")

st.title("🚗 Automotive Data Science & Predictive Analytics")
st.markdown("End-to-end analytics combining **SQLite**, **Statistical Testing**, **Machine Learning**, **Live Market Data**, **EV TCO**, and **Geospatial Infrastructure**.")

# ==========================================================
# CACHED DATA, MODEL & LIVE MARKET LOADERS
# ==========================================================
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

@st.cache_data(ttl=3600)  # Refresh live market data every 1 hour
def fetch_live_market():
    tickers = {
        "Brent Crude (USD/bbl)": "BZ=F",
        "Nifty Auto Index": "^CNXAUTO",
        "USD / INR": "INR=X"
    }
    results = {}
    for label, sym in tickers.items():
        try:
            hist = yf.Ticker(sym).history(period="5d")['Close'].dropna()
            latest = float(hist.iloc[-1])
            prev = float(hist.iloc[-2]) if len(hist) > 1 else latest
            pct = ((latest - prev) / prev) * 100
            results[label] = (round(latest, 2), round(pct, 2))
        except Exception:
            results[label] = (None, None)
    return results

@st.cache_data
def load_ev_stations():
    if os.path.exists('ev_charging_india.csv'):
        df_ev = pd.read_csv('ev_charging_india.csv')
        # Standardize lat/lon column names for st.map
        rename_map = {}
        for c in df_ev.columns:
            if c.strip().lower() in ['latitude', 'lat']:
                rename_map[c] = 'lat'
            elif c.strip().lower() in ['longitude', 'lon', 'lng']:
                rename_map[c] = 'lon'
        df_ev = df_ev.rename(columns=rename_map)
        df_ev['lat'] = pd.to_numeric(df_ev['lat'], errors='coerce')
        df_ev['lon'] = pd.to_numeric(df_ev['lon'], errors='coerce')
        return df_ev.dropna(subset=['lat', 'lon']), True
    else:
        # Built-in fallback hubs if Kaggle CSV is not yet in folder
        fallback = pd.DataFrame([
            {"City": "Bengaluru", "State": "Karnataka", "lat": 12.9716, "lon": 77.5946, "Power_kW": 60},
            {"City": "Mumbai", "State": "Maharashtra", "lat": 19.0760, "lon": 72.8777, "Power_kW": 50},
            {"City": "New Delhi", "State": "Delhi", "lat": 28.6139, "lon": 77.2090, "Power_kW": 50},
            {"City": "Kolkata", "State": "West Bengal", "lat": 22.5726, "lon": 88.3639, "Power_kW": 30},
            {"City": "Hyderabad", "State": "Telangana", "lat": 17.3850, "lon": 78.4867, "Power_kW": 60},
            {"City": "Chennai", "State": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707, "Power_kW": 50},
            {"City": "Pune", "State": "Maharashtra", "lat": 18.5204, "lon": 73.8567, "Power_kW": 30},
            {"City": "Ahmedabad", "State": "Gujarat", "lat": 23.0225, "lon": 72.5714, "Power_kW": 50},
            {"City": "Kochi", "State": "Kerala", "lat": 9.9312, "lon": 76.2673, "Power_kW": 30},
            {"City": "Jaipur", "State": "Rajasthan", "lat": 26.9124, "lon": 75.7873, "Power_kW": 25},
        ])
        return fallback, False

df_cars, df_macro, df_seg, df_prod = load_data()
rf_model, model_features = load_model()

# 6 Dashboard Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Market & Production",
    "🤖 Used Car ML Predictor",
    "🌍 Macro & Live Ticker",
    "⚡ EV vs. Petrol TCO",
    "🗺️ India EV Map",
    "👥 Customer Clusters"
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

        pred_price = rf_model.predict(pd.DataFrame([input_dict]))[0]
        st.success(f"Estimated Used Car Resale Price: **₹{pred_price:.2f} Lakhs**")

# ==========================================================
# TAB 3: LIVE MARKET TICKER & 2026–2030 PRICE FORECASTER
# ==========================================================
with tab3:
    st.subheader("📡 Live Market & Commodity Ticker (Yahoo Finance)")
    live_data = fetch_live_market()
    t1, t2, t3 = st.columns(3)
    for col_ui, (label, (val, pct)) in zip([t1, t2, t3], live_data.items()):
        if val is not None:
            prefix = "$" if "Brent" in label else ("₹" if "INR" in label else "")
            col_ui.metric(label, f"{prefix}{val:,.2f}", delta=f"{pct:+.2f}%")
        else:
            col_ui.metric(label, "Offline", delta="Using baseline")

    st.markdown("---")
    st.subheader("2026–2030 Ex-Showroom & On-Road Price Forecaster")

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
# TAB 4: EV vs. PETROL 5-YEAR TCO & BREAK-EVEN CALCULATOR
# ==========================================================
with tab4:
    st.subheader("⚡ EV vs. Petrol 5-Year Total Cost of Ownership (TCO)")
    st.caption("Find the exact Break-Even Year where an EV becomes cheaper than a Petrol car under fuel/Hormuz price spikes.")

    tc1, tc2 = st.columns([1, 1.5])
    with tc1:
        petrol_price_l = st.number_input("Petrol Car On-Road Price (₹ Lakhs)", 5.0, 60.0, 12.0, 0.5)
        ev_price_l = st.number_input("EV On-Road Price (₹ Lakhs)", 5.0, 60.0, 15.0, 0.5)
        annual_km = st.slider("Annual Driving Distance (km)", 5000, 35000, 15000, 1000)
        petrol_rate = st.slider("Petrol Price (₹/Litre — adjust for Hormuz spike)", 90, 160, 105, 5)
        petrol_mileage = st.slider("Petrol Mileage (km/L)", 10.0, 25.0, 15.0, 0.5)
        elec_rate = st.slider("Electricity Tariff (₹/kWh)", 5.0, 18.0, 8.0, 0.5)

    # Annual running + maintenance costs (in ₹ Lakhs)
    petrol_annual_run = ((annual_km / petrol_mileage) * petrol_rate + 15000) / 1e5
    ev_annual_run = ((annual_km / 7.0) * elec_rate + 5000) / 1e5  # ~7 km per kWh, lower EV maintenance

    yrs_tco = np.arange(0, 6)
    petrol_cum = [round(petrol_price_l + y * petrol_annual_run, 2) for y in yrs_tco]
    ev_cum = [round(ev_price_l + y * ev_annual_run, 2) for y in yrs_tco]

    # Exact Break-Even Year
    annual_savings = petrol_annual_run - ev_annual_run
    upfront_diff = ev_price_l - petrol_price_l
    breakeven = round(upfront_diff / annual_savings, 1) if annual_savings > 0 else None

    with tc2:
        k1, k2, k3 = st.columns(3)
        k1.metric("5-Yr Petrol TCO", f"₹{petrol_cum[-1]:.2f} L")
        k2.metric("5-Yr EV TCO", f"₹{ev_cum[-1]:.2f} L", delta=f"{ev_cum[-1]-petrol_cum[-1]:+.2f} L", delta_color="inverse")
        if breakeven is not None and breakeven > 0:
            k3.metric("EV Break-Even Point", f"Year {breakeven}")
        elif upfront_diff <= 0:
            k3.metric("EV Break-Even Point", "Immediate (Day 1)")
        else:
            k3.metric("EV Break-Even Point", "N/A")

        fig3, ax3 = plt.subplots(figsize=(8, 4))
        ax3.plot(yrs_tco, petrol_cum, marker='o', color='tab:red', linewidth=2.5, label="Petrol Cumulative Cost (₹L)")
        ax3.plot(yrs_tco, ev_cum, marker='s', color='tab:green', linewidth=2.5, label="EV Cumulative Cost (₹L)")
        if breakeven is not None and 0 < breakeven <= 5:
            ax3.axvline(breakeven, color='blue', linestyle='--', label=f"Break-Even (~{breakeven} yrs)")
        ax3.set_title("5-Year Cumulative Cost: EV vs. Petrol")
        ax3.set_xlabel("Years of Ownership")
        ax3.set_ylabel("Total Cost (₹ Lakhs)")
        ax3.legend()
        ax3.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig3)

# ==========================================================
# TAB 5: INDIA EV CHARGING INFRASTRUCTURE MAP
# ==========================================================
with tab5:
    st.subheader("🗺️ India EV Charging Infrastructure (Geospatial Analysis)")
    df_ev_map, is_kaggle = load_ev_stations()

    if not is_kaggle:
        st.info("Showing 10 major Indian metro hubs (fallback). Drop Kaggle's `ev_charging_india.csv` into your project folder to plot all 500+ stations.")

    # Optional State Filter if 'State' column exists
    state_col = next((c for c in df_ev_map.columns if c.strip().lower() == 'state'), None)
    if state_col:
        states = ["All India"] + sorted(df_ev_map[state_col].dropna().unique().tolist())
        sel_state = st.selectbox("Filter by State", states)
        map_view = df_ev_map if sel_state == "All India" else df_ev_map[df_ev_map[state_col] == sel_state]
    else:
        map_view = df_ev_map

    st.metric("Charging Stations Plotted", f"{len(map_view):,}")
    st.map(map_view[['lat', 'lon']])

# ==========================================================
# TAB 6: CUSTOMER SEGMENTATION (K-MEANS)
# ==========================================================
with tab6:
    st.subheader("K-Means Customer Persona Segmentation")
    col_s1, col_s2 = st.columns([1, 1.2])
    with col_s1:
        st.image("charts/04_kmeans_elbow.png", caption="Elbow Method (Optimal K=4)")
    with col_s2:
        profile = df_seg.groupby('Cluster')[['Age', 'Work_Experience', 'Family_Size', 'Spending_Num']].mean().round(2)
        profile['Customers'] = df_seg['Cluster'].value_counts().sort_index()
        st.dataframe(profile, use_container_width=True)