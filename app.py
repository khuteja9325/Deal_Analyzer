"""
app.py
Smart Car Price & Deal Analyzer – Streamlit Web Application
Run with:  streamlit run app.py
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image

# ── local modules ──────────────────────────────────────────────────
from data_preprocessing  import load_data, preprocess, get_feature_target, split_data, encode_input
from model_training      import (train_random_forest, train_linear_regression,
                                  train_decision_tree, evaluate_model,
                                  train_isolation_forest, is_anomaly,
                                  classify_deal, get_feature_importance)
from recommendation      import CarRecommender
from utils               import (chart_price_vs_year, chart_fuel_vs_price,
                                  chart_actual_vs_predicted, chart_feature_importance,
                                  chart_km_distribution, chart_model_comparison,
                                  fmt_price, deal_badge_html, PALETTE)

# ══════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Smart Car Price & Deal Analyzer",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════════════════════════

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

  /* ── Sidebar ─────────────────────────────── */
  [data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0B1F3A 0%, #0F2D56 100%);
    border-right: 1px solid #1E3A5F;
  }
  [data-testid="stSidebar"] * { color: #E2E8F0 !important; }
  [data-testid="stSidebar"] .stRadio label {
    font-size: 0.95rem; padding: 6px 0;
  }

  /* ── Metric cards ────────────────────────── */
  [data-testid="stMetric"] {
    background: white;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 12px rgba(11,31,58,0.08);
    border-left: 4px solid #2563EB;
  }

  /* ── General cards ───────────────────────── */
  .card {
    background: white;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 4px 20px rgba(11,31,58,0.07);
    margin-bottom: 1rem;
  }
  .card-accent { border-top: 4px solid #2563EB; }

  /* ── Big price display ───────────────────── */
  .price-hero {
    font-size: 3rem;
    font-weight: 800;
    color: #0B1F3A;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -1px;
  }
  .price-sub { font-size: 0.85rem; color: #64748B; margin-top: -6px; }

  /* ── Section headers ─────────────────────── */
  .section-title {
    font-size: 1.25rem; font-weight: 700;
    color: #0B1F3A; margin-bottom: 0.5rem;
  }

  /* ── Deal pill ───────────────────────────── */
  .deal-pill {
    display: inline-block;
    padding: 8px 22px;
    border-radius: 30px;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.3px;
  }

  /* ── Rec card ────────────────────────────── */
  .rec-card {
    background: #F8FAFC;
    border-radius: 12px;
    padding: 1rem;
    border: 1px solid #E2E8F0;
    margin-bottom: 0.7rem;
  }
  .rec-name { font-weight: 700; font-size: 0.95rem; color: #0B1F3A; }
  .rec-detail { font-size: 0.82rem; color: #64748B; }

  /* ── Warning box ─────────────────────────── */
  .anomaly-warn {
    background: #FEF3C7; border: 1.5px solid #F59E0B;
    border-radius: 12px; padding: 1rem 1.2rem;
    color: #92400E; font-weight: 600;
  }
  .anomaly-ok {
    background: #DCFCE7; border: 1.5px solid #16A34A;
    border-radius: 12px; padding: 1rem 1.2rem;
    color: #14532D; font-weight: 600;
  }

  /* ── Streamlit overrides ─────────────────── */
  .stButton>button {
    background: linear-gradient(135deg, #2563EB, #1D4ED8);
    color: white; border: none; border-radius: 10px;
    padding: 0.55rem 2.2rem; font-weight: 700;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1rem; transition: opacity 0.2s;
    box-shadow: 0 4px 14px rgba(37,99,235,0.35);
  }
  .stButton>button:hover { opacity: 0.9; }

  div[data-baseweb="tab-list"] { gap: 4px; }
  div[data-baseweb="tab"] {
    border-radius: 8px; font-weight: 600;
    font-family: 'Plus Jakarta Sans', sans-serif;
  }

  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  CACHED DATA & MODEL LOADING
# ══════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="🔧 Training models – please wait…")
def load_and_train():
    """Load data, preprocess, train all models. Cached after first run."""
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, "dataset.csv")

    # Generate dataset if missing
    if not os.path.exists(csv_path):
        import generate_dataset  # noqa: F401

    df_raw = load_data(csv_path)
    df, encoders = preprocess(df_raw)
    X, y = get_feature_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Price prediction models
    rf   = train_random_forest(X_train, y_train)
    lr   = train_linear_regression(X_train, y_train)
    dt   = train_decision_tree(X_train, y_train)

    # Evaluate
    metrics_rf = evaluate_model(rf,  X_test, y_test, "Random Forest")
    metrics_lr = evaluate_model(lr,  X_test, y_test, "Linear Regression")
    metrics_dt = evaluate_model(dt,  X_test, y_test, "Decision Tree")

    # Outlier detector
    iso = train_isolation_forest(X)

    # KNN Recommender
    recommender = CarRecommender(n_neighbors=6)
    recommender.fit(df, df_raw)

    # Predictions for scatter plot
    y_pred_rf = rf.predict(X_test)

    return {
        "df_raw":     df_raw,
        "df":         df,
        "encoders":   encoders,
        "rf":         rf,
        "lr":         lr,
        "dt":         dt,
        "iso":        iso,
        "recommender": recommender,
        "X_test":     X_test,
        "y_test":     y_test,
        "y_pred_rf":  y_pred_rf,
        "metrics":    [metrics_rf, metrics_lr, metrics_dt],
        "feat_imp":   get_feature_importance(rf),
    }


data = load_and_train()
df_raw     = data["df_raw"]
df         = data["df"]
encoders   = data["encoders"]
rf         = data["rf"]
iso        = data["iso"]
recommender = data["recommender"]


# ══════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🚗 CarAnalyzer")
    st.markdown("<hr style='border-color:#1E3A5F;margin:0.5rem 0 1rem'>", unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠 Dashboard", "💰 Predict Price", "🔍 Deal Analyzer",
         "🎯 Recommendations", "📊 Insights"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:#1E3A5F;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("### 🔽 Quick Filters")
    filter_fuel = st.multiselect(
        "Fuel Type", options=df_raw["fuel"].unique().tolist(),
        default=df_raw["fuel"].unique().tolist()
    )
    filter_budget = st.slider("Max Budget (Lakhs ₹)", 1.0, 40.0, 40.0, 0.5)
    df_filtered = df_raw[
        (df_raw["fuel"].isin(filter_fuel)) &
        (df_raw["selling_price"] <= filter_budget)
    ]

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(f"🗂 Showing **{len(df_filtered)}** of **{len(df_raw)}** listings")

# ══════════════════════════════════════════════════════════════════
#  SHARED INPUT FORM (re-used across pages)
# ══════════════════════════════════════════════════════════════════

def render_input_form(key_prefix: str = "main"):
    """Render the car input form and return a dict of values."""
    cols = st.columns([1, 1, 1])
    with cols[0]:
        year         = st.selectbox("Year",         list(range(2010, 2024))[::-1], key=f"{key_prefix}_year")
        fuel         = st.selectbox("Fuel Type",    ["Petrol", "Diesel", "CNG"], key=f"{key_prefix}_fuel")
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"], key=f"{key_prefix}_trans")
    with cols[1]:
        seller_type  = st.selectbox("Seller Type",  ["Dealer", "Individual", "Trustmark Dealer"], key=f"{key_prefix}_seller")
        owner        = st.selectbox("Owner",        ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"], key=f"{key_prefix}_owner")
        km_driven    = st.number_input("KM Driven", min_value=500, max_value=300_000, value=45000, step=1000, key=f"{key_prefix}_km")
    with cols[2]:
        present_price = st.number_input("Present/Ex-Showroom Price (Lakhs)", 1.0, 50.0, 8.5, 0.1, key=f"{key_prefix}_pp")
        actual_price  = st.number_input("Your Listing/Actual Price (Lakhs)", 0.5, 40.0, 5.5, 0.1, key=f"{key_prefix}_ap")

    return {
        "year": year, "fuel": fuel, "transmission": transmission,
        "seller_type": seller_type, "owner": owner, "km_driven": km_driven,
        "present_price": present_price, "actual_price": actual_price,
    }


# ══════════════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════

if page == "🏠 Dashboard":
    st.markdown("# 🚗 Smart Car Price & Deal Analyzer")
    st.markdown("*AI-powered insights for used car buyers & sellers in India*")
    st.markdown("<br>", unsafe_allow_html=True)

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Listings", f"{len(df_raw):,}")
    col2.metric("Avg Selling Price", f"₹{df_raw['selling_price'].mean():.2f}L")
    col3.metric("Avg KM Driven", f"{int(df_raw['km_driven'].mean()):,} km")
    col4.metric("Model R² Score", f"{data['metrics'][0]['R2']:.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card card-accent">', unsafe_allow_html=True)
        st.image(chart_price_vs_year(df_filtered), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card card-accent">', unsafe_allow_html=True)
        st.image(chart_fuel_vs_price(df_filtered), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="card card-accent">', unsafe_allow_html=True)
        st.image(chart_km_distribution(df_filtered), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="card card-accent">', unsafe_allow_html=True)
        st.image(chart_model_comparison(data["metrics"]), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Recent listings preview
    st.markdown("---")
    st.markdown("### 🗂 Sample Listings (filtered)")
    st.dataframe(
        df_filtered[["name","year","selling_price","km_driven","fuel","transmission","owner"]]
        .rename(columns={
            "name":"Car Name","year":"Year","selling_price":"Price (L)",
            "km_driven":"KM Driven","fuel":"Fuel","transmission":"Gearbox","owner":"Owner"
        }).head(10),
        use_container_width=True, hide_index=True
    )


# ══════════════════════════════════════════════════════════════════
#  PAGE: PREDICT PRICE
# ══════════════════════════════════════════════════════════════════

elif page == "💰 Predict Price":
    st.markdown("# 💰 Price Predictor")
    st.markdown("Enter car details below and get an instant AI-powered fair price estimate.")
    st.markdown("---")

    user_inp = render_input_form("predict")

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Predict Fair Price", use_container_width=False)

    if predict_btn:
        X_inp = encode_input(user_inp, encoders)
        predicted = float(rf.predict(X_inp)[0])

        # Confidence via std of individual trees
        tree_preds = np.array([t.predict(X_inp)[0] for t in rf.estimators_])
        conf_std   = tree_preds.std()
        conf_score = max(0, round(100 - (conf_std / predicted * 100), 1))

        anomaly_flag, anomaly_score = is_anomaly(iso, X_inp)

        st.markdown("<br>", unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f'<div class="price-hero">{fmt_price(predicted)}</div>', unsafe_allow_html=True)
            st.markdown('<div class="price-sub">Predicted Fair Market Price</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with r2:
            st.metric("Model Confidence", f"{conf_score}%",
                      delta="High" if conf_score >= 80 else "Moderate")
        with r3:
            st.metric("Price Range",
                      f"₹{predicted - conf_std:.2f}L – ₹{predicted + conf_std:.2f}L",
                      delta="95% CI")

        # Anomaly
        st.markdown("<br>", unsafe_allow_html=True)
        if anomaly_flag:
            st.markdown(
                '<div class="anomaly-warn">⚠️ <b>Anomaly Detected</b> – This listing has unusual feature combinations. '
                'Treat the prediction with extra caution.</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="anomaly-ok">✅ <b>Listing looks normal</b> – No anomalies detected in the car features.</div>',
                unsafe_allow_html=True)

        # Feature importance reminder
        st.markdown("<br>")
        st.markdown("#### 🔍 Feature Importance")
        st.image(chart_feature_importance(data["feat_imp"]), use_container_width=False, width=700)


# ══════════════════════════════════════════════════════════════════
#  PAGE: DEAL ANALYZER
# ══════════════════════════════════════════════════════════════════

elif page == "🔍 Deal Analyzer":
    st.markdown("# 🔍 Deal Analyzer")
    st.markdown("Compare a listing's asking price against our AI-predicted fair value.")
    st.markdown("---")

    user_inp = render_input_form("deal")

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("⚡ Analyze Deal", use_container_width=False)

    if analyze_btn:
        X_inp = encode_input(user_inp, encoders)
        predicted = float(rf.predict(X_inp)[0])
        actual    = user_inp["actual_price"]
        deal      = classify_deal(actual, predicted)
        anomaly_flag, _ = is_anomaly(iso, X_inp)

        st.markdown("<br>", unsafe_allow_html=True)

        # Deal status hero
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Deal Classification</div>', unsafe_allow_html=True)
            st.markdown(
                f'<span class="deal-pill" style="background:{deal["color"]};color:white;">'
                f'{deal["label"]}</span>', unsafe_allow_html=True
            )
            st.markdown(f"""
            <br><br>
            <table style="width:100%;border-collapse:collapse;font-size:0.92rem;">
              <tr><td style="color:#64748B;padding:4px 0">Actual Price</td>
                  <td style="font-weight:700;text-align:right">₹{actual:.2f} Lakhs</td></tr>
              <tr><td style="color:#64748B;padding:4px 0">Predicted Price</td>
                  <td style="font-weight:700;text-align:right">₹{predicted:.2f} Lakhs</td></tr>
              <tr><td style="color:#64748B;padding:4px 0">Difference</td>
                  <td style="font-weight:700;text-align:right;color:{deal['color']}">
                    {"+" if deal['difference'] > 0 else ""}₹{deal['difference']:.2f}L
                    ({deal['pct_diff']:+.1f}%)
                  </td></tr>
            </table>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Price Breakdown</div>', unsafe_allow_html=True)
            # Mini bar chart using st.progress
            ratio = min(actual / max(predicted, 0.01), 2.0)
            st.markdown(f"**Asking:** ₹{actual:.2f}L")
            st.progress(min(ratio / 2.0, 1.0))
            st.markdown(f"**Fair Value:** ₹{predicted:.2f}L")
            st.progress(0.5)
            st.markdown(f"**Deal Score:** {100 - abs(deal['pct_diff']):.0f}/100")
            st.markdown('</div>', unsafe_allow_html=True)

        # Anomaly
        st.markdown("<br>", unsafe_allow_html=True)
        if anomaly_flag:
            st.markdown(
                '<div class="anomaly-warn">⚠️ This car has an unusual profile – verify listing details before purchasing.</div>',
                unsafe_allow_html=True)

        # Recommendation teaser
        st.markdown("<br>")
        st.info("💡 Navigate to **Recommendations** to see similar cars at better prices.")


# ══════════════════════════════════════════════════════════════════
#  PAGE: RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════

elif page == "🎯 Recommendations":
    st.markdown("# 🎯 Similar Car Recommendations")
    st.markdown("Find cars with similar specs from the dataset.")
    st.markdown("---")

    user_inp = render_input_form("rec")
    top_k    = st.slider("Number of recommendations", 3, 10, 5)

    st.markdown("<br>", unsafe_allow_html=True)
    rec_btn  = st.button("🔎 Find Similar Cars", use_container_width=False)

    if rec_btn:
        X_inp = encode_input(user_inp, encoders)
        recs  = recommender.recommend(X_inp, top_k=top_k)

        if recs.empty:
            st.warning("Not enough similar cars found. Try adjusting your inputs.")
        else:
            st.markdown(f"### Top {len(recs)} Similar Cars")
            cols = st.columns(min(len(recs), 3))
            for i, (_, row) in enumerate(recs.iterrows()):
                col = cols[i % 3]
                predicted_rec = float(rf.predict(
                    encode_input({
                        "year": int(row["year"]),
                        "fuel": row["fuel"],
                        "transmission": row["transmission"],
                        "seller_type": df_raw.loc[
                            df_raw["name"] == row["name"], "seller_type"
                        ].mode().iloc[0] if len(df_raw[df_raw["name"] == row["name"]]) > 0 else "Dealer",
                        "owner": df_raw.loc[
                            df_raw["name"] == row["name"], "owner"
                        ].mode().iloc[0] if len(df_raw[df_raw["name"] == row["name"]]) > 0 else "First Owner",
                        "km_driven": int(row["km_driven"]),
                        "present_price": float(df_raw.loc[
                            df_raw["name"] == row["name"], "present_price"
                        ].mean()) if len(df_raw[df_raw["name"] == row["name"]]) > 0 else 8.0,
                    }, encoders)
                )[0])

                deal = classify_deal(float(row["selling_price"]), predicted_rec)

                with col:
                    st.markdown(f"""
                    <div class="rec-card">
                      <div class="rec-name">🚗 {row['name']}</div>
                      <div class="rec-detail">📅 {int(row['year'])} &nbsp;|&nbsp; ⛽ {row['fuel']} &nbsp;|&nbsp; ⚙️ {row['transmission']}</div>
                      <div class="rec-detail">🛣️ {int(row['km_driven']):,} km</div>
                      <div style="margin-top:8px;font-weight:700;color:#0B1F3A;font-size:1.05rem">
                        ₹{row['selling_price']:.2f}L
                      </div>
                      <span style="background:{deal['color']};color:white;padding:2px 10px;
                                   border-radius:12px;font-size:0.75rem;font-weight:700;">
                        {deal['label']}
                      </span>
                      <div class="rec-detail" style="margin-top:4px">
                        Similarity: {row['similarity_score']:.0%}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Also show a table
        if not recs.empty:
            st.markdown("---")
            st.dataframe(
                recs.rename(columns={
                    "name":"Car","year":"Year","selling_price":"Price (L)",
                    "km_driven":"KM","fuel":"Fuel","transmission":"Gearbox",
                    "similarity_score":"Similarity"
                }),
                use_container_width=True, hide_index=True
            )


# ══════════════════════════════════════════════════════════════════
#  PAGE: INSIGHTS
# ══════════════════════════════════════════════════════════════════

elif page == "📊 Insights":
    st.markdown("# 📊 Model & Market Insights")
    st.markdown("Deep-dive visualizations and model performance.")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📈 Market Charts", "🤖 Model Performance", "⚙️ Feature Importance"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Price vs Year")
            st.image(chart_price_vs_year(df_filtered), use_container_width=True)
        with c2:
            st.markdown("#### Fuel Type vs Avg Price")
            st.image(chart_fuel_vs_price(df_filtered), use_container_width=True)
        st.markdown("#### KM Driven Distribution")
        st.image(chart_km_distribution(df_filtered), use_container_width=False, width=700)

    with tab2:
        st.markdown("#### Actual vs Predicted (Random Forest)")
        st.image(chart_actual_vs_predicted(data["y_test"], data["y_pred_rf"]),
                 use_container_width=False, width=550)
        st.markdown("#### Model Comparison")
        st.image(chart_model_comparison(data["metrics"]), use_container_width=False, width=650)

        st.markdown("#### Detailed Metrics")
        metrics_df = pd.DataFrame(data["metrics"]).set_index("name")
        st.dataframe(metrics_df.style.highlight_max(
            subset=["R2"], color="#DCFCE7"
        ).highlight_min(subset=["MAE","MSE","RMSE"], color="#DCFCE7"),
                     use_container_width=True)

    with tab3:
        st.markdown("#### Feature Importance (Random Forest)")
        st.image(chart_feature_importance(data["feat_imp"]), use_container_width=False, width=700)
        st.markdown("#### Feature Importance Table")
        st.dataframe(data["feat_imp"].style.bar(
            subset=["Importance"], color=PALETTE["accent"]
        ), use_container_width=True, hide_index=True)

    # ── Compare Two Cars ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🆚 Compare Two Cars")
    st.caption("Enter details for two cars to compare predicted prices side by side.")

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("#### Car A")
        inp_a = render_input_form("cmp_a")
    with cc2:
        st.markdown("#### Car B")
        inp_b = render_input_form("cmp_b")

    if st.button("⚖️ Compare Cars"):
        Xa = encode_input(inp_a, encoders)
        Xb = encode_input(inp_b, encoders)
        pa = float(rf.predict(Xa)[0])
        pb = float(rf.predict(Xb)[0])
        da = classify_deal(inp_a["actual_price"], pa)
        db = classify_deal(inp_b["actual_price"], pb)

        ca, cb = st.columns(2)
        with ca:
            st.markdown(f"""
            <div class="card" style="border-top:4px solid {da['color']}">
              <div class="section-title">Car A</div>
              <div class="price-hero">{fmt_price(pa)}</div>
              <div class="price-sub">Predicted Price</div><br>
              <span class="deal-pill" style="background:{da['color']};color:white">{da['label']}</span>
              <p style="margin-top:12px;font-size:0.9rem;color:#64748B">
                Actual: ₹{inp_a['actual_price']:.2f}L &nbsp;|&nbsp; Diff: {da['pct_diff']:+.1f}%
              </p>
            </div>
            """, unsafe_allow_html=True)
        with cb:
            st.markdown(f"""
            <div class="card" style="border-top:4px solid {db['color']}">
              <div class="section-title">Car B</div>
              <div class="price-hero">{fmt_price(pb)}</div>
              <div class="price-sub">Predicted Price</div><br>
              <span class="deal-pill" style="background:{db['color']};color:white">{db['label']}</span>
              <p style="margin-top:12px;font-size:0.9rem;color:#64748B">
                Actual: ₹{inp_b['actual_price']:.2f}L &nbsp;|&nbsp; Diff: {db['pct_diff']:+.1f}%
              </p>
            </div>
            """, unsafe_allow_html=True)

        if pa < pb:
            st.success(f"✅ **Car A** is the better predicted value (₹{pb-pa:.2f}L cheaper than Car B's fair price)")
        elif pb < pa:
            st.success(f"✅ **Car B** is the better predicted value (₹{pa-pb:.2f}L cheaper than Car A's fair price)")
        else:
            st.info("Both cars have similar predicted fair values.")
