# ==========================================================
# 🚀 PRODUCTION-GRADE STREAMLIT APP FOR ARIMA FORECASTING
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import logging
from datetime import datetime
import plotly.graph_objects as go

# Optional real-time data
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except:
    YFINANCE_AVAILABLE = False

# ==========================================================
# ⚙️ CONFIGURATION
# ==========================================================

MODEL_PATH = "arima_model.pkl"

st.set_page_config(
    page_title="📈 Stock Forecast Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================================================
# 🪵 LOGGING SETUP
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("STREAMLIT_APP")

# ==========================================================
# 📦 MODEL LOADING (CACHED)
# ==========================================================

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        logger.error("Model file not found")
        raise FileNotFoundError("Model file not found")
    
    with open(path, "rb") as f:
        model = pickle.load(f)
    
    logger.info("Model loaded successfully")
    return model

# ==========================================================
# 📈 FORECAST FUNCTION
# ==========================================================

def generate_forecast(model, steps):
    forecast = model.forecast(steps=steps)
    return [float(x) for x in forecast]

# ==========================================================
# 📊 VISUALIZATION FUNCTION (PLOTLY)
# ==========================================================

def plot_forecast(df):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["Step"],
        y=df["Forecast"],
        mode="lines+markers",
        name="Forecast"
    ))

    fig.update_layout(
        title="📈 Forecasted Stock Prices",
        xaxis_title="Steps",
        yaxis_title="Price",
        template="plotly_white"
    )

    return fig

# ==========================================================
# 📊 REAL-TIME DATA FUNCTION (OPTIONAL)
# ==========================================================

def get_live_data(ticker="GOOGL"):
    if not YFINANCE_AVAILABLE:
        return None
    
    data = yf.download(ticker, period="1mo")
    return data

# ==========================================================
# 🎨 UI HEADER
# ==========================================================

st.title("📈 Stock Market Forecasting Dashboard")
st.markdown("### 🚀 Production-grade ARIMA Forecasting App")

# ==========================================================
# ⚙️ SIDEBAR CONTROLS
# ==========================================================

st.sidebar.header("⚙️ Settings")

steps = st.sidebar.slider(
    "Forecast Steps",
    min_value=1,
    max_value=50,
    value=10
)

use_live_data = st.sidebar.checkbox("Use Live Stock Data (yfinance)", value=False)

ticker = "GOOGL"
if use_live_data:
    ticker = st.sidebar.text_input("Stock Ticker", value="GOOGL")

# ==========================================================
# 📦 LOAD MODEL
# ==========================================================

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"❌ {str(e)}")
    st.stop()

# ==========================================================
# 📈 PREDICTION BUTTON
# ==========================================================

if st.button("🔮 Predict Future Prices"):

    with st.spinner("⏳ Generating forecast..."):
        try:
            forecast = generate_forecast(model, steps)

            df_forecast = pd.DataFrame({
                "Step": list(range(1, steps + 1)),
                "Forecast": forecast
            })

            # ==================================================
            # 📊 METRICS
            # ==================================================
            mean_val = np.mean(forecast)
            max_val = np.max(forecast)
            min_val = np.min(forecast)

            col1, col2, col3 = st.columns(3)

            col1.metric("📊 Mean", f"{mean_val:.2f}")
            col2.metric("📈 Max", f"{max_val:.2f}")
            col3.metric("📉 Min", f"{min_val:.2f}")

            # ==================================================
            # 📊 TABLE + CHART
            # ==================================================

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📋 Forecast Data")
                st.dataframe(df_forecast)

                # Download CSV
                csv = df_forecast.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download CSV",
                    csv,
                    "forecast.csv",
                    "text/csv"
                )

            with col2:
                st.subheader("📈 Forecast Visualization")
                fig = plot_forecast(df_forecast)
                st.plotly_chart(fig, use_container_width=True)

            # ==================================================
            # 📡 LIVE DATA (OPTIONAL)
            # ==================================================

            if use_live_data and YFINANCE_AVAILABLE:
                st.subheader(f"📡 Live Data: {ticker}")

                live_data = get_live_data(ticker)

                if live_data is not None and not live_data.empty:
                    st.line_chart(live_data["Close"])
                else:
                    st.warning("⚠️ Could not fetch live data")

        except Exception as e:
            logger.error(str(e))
            st.error(f"❌ Prediction failed: {str(e)}")

# ==========================================================
# 🧠 FOOTER
# ==========================================================

st.markdown("---")
st.markdown(
    "👨‍💻 Built with Streamlit | ARIMA | Plotly | Production-Level ML Dashboard 🚀"
)