import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import yfinance as yf
import plotly.express as px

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
    df_iea = pd.read_csv('IEA Global EV Data 2024.csv')
    return df_cars, df_macro, df_seg, df_prod, df_iea

# @st.cache_resource
# def load_model():
#     model = joblib.load('car_price_model.joblib')
#     features = joblib.load('model_features.joblib')
#     new_model = joblib.load('new_car_price_model.joblib')
#     new_features = joblib.load('new_car_features.joblib')
#     return model, features, new_model, new_features

@st.cache_resource
def load_model():
    from sklearn.ensemble import RandomForestRegressor

    df = pd.read_csv('cleaned_used_cars.csv')

    # 1. Train Used Car Price Model
    used_cols = ['Year', 'Kilometers_Driven', 'Mileage_num', 'Engine_CC', 'Power_bhp', 'Seats', 'Fuel_Type', 'Transmission']
    X_used = pd.get_dummies(df[used_cols], columns=['Fuel_Type', 'Transmission'], drop_first=True)
    y_used = df['Price']
    used_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    used_model.fit(X_used, y_used)

    # 2. Train Brand-New Car Ex-Showroom Model
    def parse_new_price(val):
        if pd.isna(val):
            return np.nan
        parts = str(val).strip().split(' ')
        try:
            num = float(parts[0])
            return num * 100.0 if (len(parts) > 1 and 'cr' in parts[1].lower()) else num
        except ValueError:
            return np.nan

    df['New_Price_Lakhs'] = df['New_Price'].apply(parse_new_price)
    df_new = df.dropna(subset=['New_Price_Lakhs'])
    new_cols = ['Mileage_num', 'Engine_CC', 'Power_bhp', 'Seats', 'Fuel_Type', 'Transmission']
    X_new = pd.get_dummies(df_new[new_cols], columns=['Fuel_Type', 'Transmission'], drop_first=True)
    y_new = df_new['New_Price_Lakhs']
    new_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    new_model.fit(X_new, y_new)

    return used_model, list(X_used.columns), new_model, list(X_new.columns)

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

df_cars, df_macro, df_seg, df_prod, df_iea = load_data()
rf_model, model_features, new_rf_model, new_model_features = load_model()

# 6 Dashboard Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Market & Production",
    "🧠 Car ML Predictor",
    "🌍 Macro & Live Ticker",
    "⚡ EV vs. Petrol TCO",
    "🗺️ Indian / Global EV Map",
    "👥 Customer Clusters",
    "🌏 Global Share (EV vs. ICE)"
])

# ==========================================================
# TAB 1: MARKET, SQL & GLOBAL PRODUCTION EDA
# ==========================================================
with tab1:
    st.subheader("Indian / Global Car Market Snapshot - 2019-2026")

    # Executive Production KPI Cards (China, India & Fastest-Growing Hubs)
    countries_only = df_prod[df_prod['Region_Type'].str.lower() == 'country'].copy()
    china_prod = countries_only[countries_only['Country_Region'].str.upper() == 'CHINA'].iloc[0]
    india_prod = countries_only[countries_only['Country_Region'].str.upper() == 'INDIA'].iloc[0]
    europe_prod = df_prod[df_prod['Country_Region'].str.upper() == 'EUROPE'].iloc[0]

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Dominant Producer (China)", f"{china_prod['Production_2026']/1e6:.1f}M Units", delta="#1 Global Hub (Q1 2026)")
    p2.metric("Fastest-Growing Hub (India)", f"+{india_prod['VARIATION_2026_vs_2022']*100:.0f}%", delta="Surge since Q1 2022")
    p3.metric("India Q1 2026 Output", f"{india_prod['Production_2026']/1e6:.2f}M Units", delta=f"{india_prod['VARIATION_2026_vs_2019']*100:+.1f}% vs 2019")
    p4.metric("Europe Production Shift", f"{europe_prod['VARIATION_2026_vs_2019']*100:.1f}%", delta="Decline vs 2019", delta_color="inverse")

    # Top 5 Global Producers Bar Chart (Q1 2026)
    top5_prod = countries_only.nlargest(5, 'Production_2026')
    fig_p, ax_p = plt.subplots(figsize=(9, 3.2))
    bar_colors = ['#e74c3c' if c.upper() == 'CHINA' else ('#27ae60' if c.upper() == 'INDIA' else '#3498db') for c in top5_prod['Country_Region']]
    ax_p.barh(top5_prod['Country_Region'][::-1], (top5_prod['Production_2026']/1e6)[::-1], color=bar_colors[::-1])
    ax_p.set_title("Top 5 Global Car Producing Nations (Q1 2026 — Millions of Units)")
    ax_p.set_xlabel("Production (Millions)")
    ax_p.grid(axis='x', linestyle='--', alpha=0.5)
    st.pyplot(fig_p)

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

    st.markdown("---")
    st.subheader("Bar Chart, Scatter Plot & Crucial Market Summary Table")
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.image("charts/07_bar_price_by_city.png", caption="Bar Chart: Average Resale Price by Indian City")
    with col_v2:
        st.image("charts/08_scatter_power_vs_price.png", caption="Scatter Plot: Engine Power (BHP) vs. Resale Price")

    st.markdown("**Crucial Data Table: Indian Used Car Market Summary by Fuel Type**")
    crucial_df = df_cars.groupby('Fuel_Type').agg(
        Total_Cars=('Price', 'count'),
        Mean_Price_L=('Price', 'mean'),
        Median_Price_L=('Price', 'median'),
        Min_Price_L=('Price', 'min'),
        Max_Price_L=('Price', 'max'),
        Avg_Mileage=('Mileage_num', 'mean'),
        Avg_Power_BHP=('Power_bhp', 'mean')
    ).round(2)
    crucial_df['Price_Range_L'] = (crucial_df['Max_Price_L'] - crucial_df['Min_Price_L']).round(2)
    st.dataframe(crucial_df.sort_values(by='Mean_Price_L', ascending=False), use_container_width=True)

    # ------------------
    st.markdown("---")
    with st.expander("📚 Syllabus Deep-Dive: Statistical Tests, Probability, Pairplot & Classifier Benchmark"):
        from scipy import stats
        price_s = df_cars['Price']

        # Central Tendency, Dispersion & 95% CI
        geo_m = stats.gmean(price_s[price_s > 0])
        harm_m = stats.hmean(price_s[price_s > 0])
        qd = (price_s.quantile(0.75) - price_s.quantile(0.25)) / 2
        cv = (price_s.std(ddof=1) / price_s.mean()) * 100
        ci_low, ci_high = stats.t.interval(0.95, df=len(price_s)-1, loc=price_s.mean(), scale=stats.sem(price_s))

        # Hypothesis Tests & Bayes
        _, p_one = stats.ttest_1samp(price_s, popmean=10.0)
        chi2, p_chi, _, _ = stats.chi2_contingency(pd.crosstab(df_cars['Fuel_Type'], df_cars['Transmission']))
        p_auto = (df_cars['Transmission'] == 'Automatic').mean()
        p_lux_given_auto = ((df_cars['Price'] > 15) & (df_cars['Transmission'] == 'Automatic')).mean() / p_auto

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Geometric / Harmonic Mean", f"₹{geo_m:.2f}L / ₹{harm_m:.2f}L")
        s2.metric("Quartile Dev / CV", f"₹{qd:.2f}L / {cv:.1f}%")
        s3.metric("95% CI (Mean Price)", f"₹{ci_low:.2f}L – ₹{ci_high:.2f}L")
        s4.metric("Bayes P(Luxury | Auto)", f"{p_lux_given_auto*100:.1f}%")

        st.markdown(
            f"* **One-Sample T-Test ($H_0: \\mu = ₹10$L):** $p = {p_one:.2e}$ (Significant)\n"
            f"* **Chi-Square Independence (Fuel vs. Transmission):** $\\chi^2 = {chi2:.1f}$, $p = {p_chi:.2e}$ (Dependent)\n"
            f"* **Binomial & Poisson:** $P(X=3\\text{{ Auto in 10}}) = {stats.binom.pmf(3, 10, p_auto)*100:.1f}\\%$ | $P(X=6\\text{{ sales}} \\mid \\lambda=4) = {stats.poisson.pmf(6, 4)*100:.1f}\\%$"
        )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.image("charts/12_seaborn_pairplot.png", caption="Seaborn Pairplot (Price, Power, Engine, Mileage)")
        with col_p2:
            st.image("charts/05_classification_confusion_matrices.png", caption="Classifier Evaluation (Logistic Regression, KNN & Decision Tree)")

# ==========================================================
# TAB 2: USED CAR PRICE PREDICTOR (RANDOM FOREST)
# ==========================================================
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

#         pred_price = rf_model.predict(pd.DataFrame([input_dict]))[0]
#         st.success(f"Estimated Used Car Resale Price: **₹{pred_price:.2f} Lakhs**")

# ==========================================================
# TAB 2: CAR PRICE PREDICTOR (USED RESALE + BRAND-NEW ML REGRESSION)
# ==========================================================
with tab2:
    mode = st.radio(
        "Select Prediction Mode:",
        ["🆕 Brand-New Car (Ex-Showroom, On-Road & 2026–2030 Regression)", "🚘 Used Car Resale Value"],
        horizontal=True
    )

    if mode.startswith("🚘"):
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

    else:
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import PolynomialFeatures

        st.subheader("🆕 Brand-New Car Price & 2026–2030 Future Regression Predictor")
        st.caption("ML Regression trained on showroom specs (`New_Price`), adjusted for 2026 baseline + state-wise Indian RTO/TCS taxes and multi-year regression forecasting.")

        nc1, nc2, nc3 = st.columns(3)
        with nc1:
            n_engine = st.number_input("Engine Displacement (CC)", 600, 5000, 1497, step=100, key="new_eng")
            n_power = st.number_input("Engine Power (BHP)", 40.0, 500.0, 115.0, step=5.0, key="new_pwr")
            n_mileage = st.number_input("ARAI Mileage (kmpl)", 8.0, 35.0, 18.5, step=0.5, key="new_mil")
        with nc2:
            n_seats = st.selectbox("Seating Capacity", [4, 5, 6, 7, 8], index=1, key="new_seats")
            n_fuel = st.selectbox("Fuel / Powertrain", ['Petrol', 'Diesel', 'CNG', 'Electric'], key="new_fuel")
            n_trans = st.selectbox("Transmission", ['Manual', 'Automatic'], key="new_trans")
        with nc3:
            reg_state = st.selectbox("Registration State (2026 RTO Slabs)", ["West Bengal", "Delhi", "Maharashtra", "Karnataka", "Gujarat"])
            annual_hike = st.slider("Expected Annual OEM Hike / Inflation (%)", 2.0, 10.0, 4.5, 0.5) / 100

        if st.button("Predict New Car Ex-Showroom, On-Road & 2030 Forecast", type="primary"):
            # 1. ML Prediction of Baseline Showroom Price (adjusted 1.25x for 2019 -> 2026 cumulative OEM inflation)
            new_in = {col: 0 for col in new_model_features}
            new_in['Mileage_num'] = n_mileage
            new_in['Engine_CC'] = n_engine
            new_in['Power_bhp'] = n_power
            new_in['Seats'] = n_seats
            if f"Fuel_Type_{n_fuel}" in new_in:
                new_in[f"Fuel_Type_{n_fuel}"] = 1
            if f"Transmission_{n_trans}" in new_in:
                new_in[f"Transmission_{n_trans}"] = 1

            base_ex_2026 = float(new_rf_model.predict(pd.DataFrame([new_in]))[0]) * 1.25

            # 2. State-Wise 2026 Indian On-Road Price Breakdown
            def get_rto_rate(state, ex_l, fuel_t):
                if fuel_t == "Electric":
                    return 0.02 if state == "West Bengal" else 0.0
                if state == "West Bengal":
                    return 0.10 if ex_l <= 10 else 0.12
                elif state == "Delhi":
                    return 0.04 if ex_l <= 6 else (0.07 if ex_l <= 10 else 0.10)
                elif state == "Maharashtra":
                    return 0.11 if ex_l <= 10 else (0.12 if ex_l <= 20 else 0.13)
                elif state == "Karnataka":
                    return 0.13 if ex_l <= 10 else (0.14 if ex_l <= 20 else 0.17)
                else:  # Gujarat
                    return 0.06

            def breakdown_on_road(ex_l):
                rto_amt = ex_l * get_rto_rate(reg_state, ex_l, n_fuel)
                ins_amt = ex_l * 0.042  # 1-Yr OD + 3-Yr Mandatory Third-Party
                tcs_amt = ex_l * 0.01 if ex_l > 10.0 else 0.0  # 1% TCS > ₹10L
                misc_amt = 0.04  # Registration + HSRP + FASTag (~₹4,000)
                total = ex_l + rto_amt + ins_amt + tcs_amt + misc_amt
                return round(rto_amt, 2), round(ins_amt, 2), round(tcs_amt, 2), misc_amt, round(total, 2)

            rto_26, ins_26, tcs_26, misc_26, onroad_26 = breakdown_on_road(base_ex_2026)

            # 3. Future Price Regression (Fit Linear & Degree-2 Polynomial Regression on 2021-2026 Trajectory -> Predict 2026-2030)
            hist_yrs = np.array([2021, 2022, 2023, 2024, 2025, 2026]).reshape(-1, 1)
            hist_prices = np.array([base_ex_2026 / ((1 + annual_hike) ** (2026 - y)) for y in hist_yrs.flatten()])

            future_yrs = np.array([2026, 2027, 2028, 2029, 2030]).reshape(-1, 1)

            # Linear Regression Forecast
            lin_ts = LinearRegression().fit(hist_yrs, hist_prices)
            ex_lin_fc = lin_ts.predict(future_yrs)

            # Polynomial Regression (Degree 2 - captures compounding inflation)
            poly = PolynomialFeatures(degree=2)
            poly_ts = LinearRegression().fit(poly.fit_transform(hist_yrs), hist_prices)
            ex_poly_fc = poly_ts.predict(poly.transform(future_yrs))
            onroad_poly_fc = [breakdown_on_road(p)[-1] for p in ex_poly_fc]

            # Top KPIs
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("2026 Ex-Showroom (ML)", f"₹{base_ex_2026:.2f} L")
            m2.metric(f"2026 On-Road ({reg_state})", f"₹{onroad_26:.2f} L", delta=f"+₹{onroad_26 - base_ex_2026:.2f}L Taxes/Ins")
            m3.metric("2030 Ex-Showroom (Poly Reg)", f"₹{ex_poly_fc[-1]:.2f} L")
            m4.metric("2030 On-Road (Projected)", f"₹{onroad_poly_fc[-1]:.2f} L", delta=f"+₹{onroad_poly_fc[-1] - onroad_26:.2f}L vs 2026")

            # Two Charts Side-by-Side
            ch1, ch2 = st.columns([1.3, 1])
            with ch1:
                fig_f, ax_f = plt.subplots(figsize=(7.5, 4.2))
                ax_f.plot(future_yrs.flatten(), ex_lin_fc, linestyle='--', marker='^', color='gray', label='Ex-Showroom (Linear Reg)')
                ax_f.plot(future_yrs.flatten(), ex_poly_fc, marker='o', linewidth=2.5, color='#2e86c1', label='Ex-Showroom (Polynomial Reg)')
                ax_f.plot(future_yrs.flatten(), onroad_poly_fc, marker='s', linewidth=2.5, color='#e74c3c', label=f'On-Road in {reg_state}')
                ax_f.fill_between(future_yrs.flatten(), ex_poly_fc, onroad_poly_fc, color='#e74c3c', alpha=0.1, label='Taxes & Insurance Gap')
                ax_f.set_title("Brand-New Car Future Price Regression Forecast (2026–2030)")
                ax_f.set_xlabel("Year")
                ax_f.set_ylabel("Price (₹ Lakhs)")
                ax_f.set_xticks([2026, 2027, 2028, 2029, 2030])
                ax_f.legend(fontsize=8.5)
                ax_f.grid(True, linestyle='--', alpha=0.5)
                st.pyplot(fig_f)

            with ch2:
                fig_b, ax_b = plt.subplots(figsize=(5.5, 4.2))
                comps = ['Ex-Showroom', 'RTO Tax', 'Insurance', 'TCS & Reg']
                vals = [round(base_ex_2026, 2), rto_26, ins_26, round(tcs_26 + misc_26, 2)]
                bars = ax_b.bar(comps, vals, color=['#2e86c1', '#e67e22', '#27ae60', '#8e44ad'])
                for b in bars:
                    ax_b.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3, f"₹{b.get_height():.2f}L", ha='center', fontsize=9, fontweight='bold')
                ax_b.set_title(f"2026 On-Road Cost Breakdown ({reg_state})")
                ax_b.set_ylabel("Amount (₹ Lakhs)")
                ax_b.grid(axis='y', linestyle='--', alpha=0.5)
                st.pyplot(fig_b)

            # Forecast Data Table
            df_new_fc = pd.DataFrame({
                "Year": [2026, 2027, 2028, 2029, 2030],
                "Ex-Showroom Linear Reg (₹L)": np.round(ex_lin_fc, 2),
                "Ex-Showroom Poly Reg (₹L)": np.round(ex_poly_fc, 2),
                f"On-Road {reg_state} (₹L)": onroad_poly_fc
            })
            st.dataframe(df_new_fc, use_container_width=True, hide_index=True)

        with st.expander("📈 View Brand-New Car Regression Model Accuracy (Actual vs. Predicted)"):
            st.image("charts/11_new_car_regression_eval.png", caption="Random Forest Regression Evaluation on Original Showroom Prices")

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
# with tab5:
#     st.subheader("🗺️ India EV Charging Infrastructure (Geospatial Analysis)")
#     df_ev_map, is_kaggle = load_ev_stations()

#     if not is_kaggle:
#         st.info("Showing 10 major Indian metro hubs (fallback). Drop Kaggle's `ev_charging_india.csv` into your project folder to plot all 500+ stations.")

#     # Optional State Filter if 'State' column exists
#     state_col = next((c for c in df_ev_map.columns if c.strip().lower() == 'state'), None)
#     if state_col:
#         states = ["All India"] + sorted(df_ev_map[state_col].dropna().unique().tolist())
#         sel_state = st.selectbox("Filter by State", states)
#         map_view = df_ev_map if sel_state == "All India" else df_ev_map[df_ev_map[state_col] == sel_state]
#     else:
#         map_view = df_ev_map

#     st.metric("Charging Stations Plotted", f"{len(map_view):,}")
#     st.map(map_view[['lat', 'lon']])

# ==========================================================
# TAB 5: GEOSPATIAL MAPS (GLOBAL WORLD MAP + INDIA EV MAP)
# ==========================================================
with tab5:
    st.subheader("🗺️ Geospatial EV Analytics (Global & India)")
    map_mode = st.radio(
        "Select Map View:",
        ["🌍 Global EV Sales World Map (Choropleth)", "🇮🇳 India EV Charging Stations (855 Hubs)"],
        horizontal=True
    )

    if map_mode.startswith("🌍"):
        ev_world = df_iea[
            (df_iea['category'] == 'Historical') &
            (df_iea['parameter'] == 'EV sales') &
            (df_iea['mode'] == 'Cars') &
            (~df_iea['region'].isin(['World', 'Rest of the world', 'EU27', 'Europe']))
        ].copy()

        # Standardize country names for Plotly's world map
        ev_world['region'] = ev_world['region'].replace({'USA': 'United States', 'Korea': 'South Korea'})
        avail_years = sorted(ev_world['year'].unique().tolist(), reverse=True)
        sel_yr = st.selectbox("Select Year", avail_years, index=0)

        yr_df = ev_world[ev_world['year'] == sel_yr].groupby('region', as_index=False)['value'].sum()
        yr_df.columns = ['Country', 'EV_Sales']

        fig_map = px.choropleth(
            yr_df,
            locations="Country",
            locationmode="country names",
            color="EV_Sales",
            hover_name="Country",
            color_continuous_scale="Viridis",
            title=f"Global Electric Car Sales by Country ({sel_yr})",
            template="plotly_dark"
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=520)
        st.plotly_chart(fig_map, use_container_width=True)

    else:
        df_ev_map, is_kaggle = load_ev_stations()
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

# ==========================================================
# TAB 7: GLOBAL MARKET SHARE (CHINA DOMINANCE, EV vs. ICE & PIE CHART)
# ==========================================================
with tab7:
    st.subheader("🌏 Global EV Market Share & Powertrain Shift (EV vs. Petrol/Diesel)")

    ev_sales = df_iea[
        (df_iea['category'] == 'Historical') &
        (df_iea['parameter'] == 'EV sales') &
        (df_iea['mode'] == 'Cars')
    ]
    latest_yr = int(ev_sales['year'].max())

    world_total = ev_sales[(ev_sales['region'] == 'World') & (ev_sales['year'] == latest_yr)]['value'].sum()
    country_sales = (
        ev_sales[(ev_sales['year'] == latest_yr) & (~ev_sales['region'].isin(['World', 'Rest of the world', 'EU27', 'Europe']))]
        .groupby('region')['value'].sum()
        .sort_values(ascending=False)
        .head(8)
    )
    country_share_pct = (country_sales / world_total * 100).round(2)
    china_share = country_share_pct.get('China', 0.0)

    k1, k2, k3 = st.columns(3)
    k1.metric(f"China's Global EV Share ({latest_yr})", f"{china_share:.1f}%", delta="#1 Global Leader")
    k2.metric(f"Global EV Car Sales ({latest_yr})", f"{world_total/1e6:.2f} Million")
    k3.metric("2025–2026 IEA Benchmark", "~60% China Share", delta=">55% of China's new cars are EV")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        fig_c, ax_c = plt.subplots(figsize=(7, 4.2))
        colors = ['crimson' if r == 'China' else 'steelblue' for r in country_share_pct.index]
        country_share_pct.sort_values().plot(kind='barh', color=colors[::-1], ax=ax_c)
        ax_c.set_title(f"Top Countries: Share of Global EV Sales ({latest_yr})")
        ax_c.set_xlabel("Global Market Share (%)")
        ax_c.grid(axis='x', linestyle='--', alpha=0.5)
        st.pyplot(fig_c)

    with col_m2:
        ev_share_df = df_iea[
            (df_iea['category'] == 'Historical') &
            (df_iea['parameter'] == 'EV sales share') &
            (df_iea['mode'] == 'Cars')
        ]
        avail_regions = sorted(ev_share_df['region'].unique().tolist())
        default_idx = avail_regions.index('China') if 'China' in avail_regions else 0
        sel_country = st.selectbox("Select Country/Region (EV vs. Petrol/Diesel)", avail_regions, index=default_idx)

        sub = ev_share_df[ev_share_df['region'] == sel_country].groupby('year')['value'].mean().reset_index()
        sub['ICE_Share'] = (100 - sub['value']).clip(lower=0)

        fig_s, ax_s = plt.subplots(figsize=(7, 3.6))
        ax_s.stackplot(
            sub['year'], sub['value'], sub['ICE_Share'],
            labels=['Electric (BEV + PHEV) %', 'Petrol / Diesel (ICE) %'],
            colors=['#2ecc71', '#95a5a6'], alpha=0.85
        )
        ax_s.set_title(f"{sel_country}: EV vs. Petrol/Diesel New Car Sales Share")
        ax_s.set_ylabel("Market Share (%)")
        ax_s.set_ylim(0, 100)
        ax_s.legend(loc='lower left')
        ax_s.grid(True, linestyle='--', alpha=0.4)
        st.pyplot(fig_s)

    st.markdown("---")
    st.subheader("Global EV Market Share Breakdown (Pie Chart)")
    st.image("charts/09_pie_global_ev_share.png", caption="Global EV Market Share by Country (China Highlighted)", width=550)

    st.markdown("---")
    st.subheader("🇮🇳 India's 26.5x Explosion in Pure BEV Sales (2020–2023)")
    col_bev1, col_bev2 = st.columns([1.4, 1])
    with col_bev1:
        st.image("charts/10_india_bev_explosion.png", caption="Pure Battery Electric Vehicle (BEV) Sales Surge in India (2020–2023)")
    with col_bev2:
        st.metric("Pure BEV Growth Multiple", "26.5x", delta="2020 to 2023 (IEA Data)")
        st.metric("2020 Baseline", "~3,100 Units")
        st.metric("2023 Peak", "~82,000 Units", delta="+2,550% Expansion")
        st.info(
            "**Insight:** Filtering strictly for `powertrain == 'BEV'` isolates pure battery-electric cars "
            "(excluding hybrids), proving that despite India's small historical used-EV base, new pure-EV adoption is compounding rapidly."
        )