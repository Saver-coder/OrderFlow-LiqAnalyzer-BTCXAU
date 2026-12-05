"""
XAUUSD & BTCUSD Orderflow & Liquidity Analyzer
Analyzes Volume Profile, Delta Proxy, Liquidity Pools (Key Support/Resistance/Stop-Loss hunts), and Imbalance/FVG for Gold and Bitcoin.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# Page configuration
st.set_page_config(
    page_title="Orderflow & Liquidity Analyzer (XAUUSD & BTCUSD)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Auto-refresh every 30 seconds
st_autorefresh(interval=30000, key="orderflow_autorefresh")

# Custom Styling
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #d1d4dc; }
    .metric-card { background: #1e222d; border: 1px solid #2a2e39; border-radius: 8px; padding: 12px; text-align: center; }
    .metric-title { color: #787b86; font-size: 11px; font-weight: bold; }
    .metric-value { font-size: 20px; font-weight: bold; margin-top: 4px; }
    .badge-bullish { background: #26a69a; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }
    .badge-bearish { background: #ef5350; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

RISING_COLOR = "#26a69a"
FALLING_COLOR = "#ef5350"

ASSETS = {
    "XAUUSD": {"ticker": "GC=F", "name": "Gold (XAUUSD)", "digits": 2},
    "BTCUSD": {"ticker": "BTC-USD", "name": "Bitcoin (BTCUSD)", "digits": 2},
}

@st.cache_data(ttl=60, show_spinner=False)
def fetch_orderflow_data(ticker, interval="15m", period="5d"):
    try:
        df = yf.download(ticker, interval=interval, period=period, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        if df.empty or len(df) < 30:
            return None
        return df
    except Exception:
        return None

def compute_orderflow_metrics(df):
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']
    
    # Delta Proxy (buying vs selling pressure estimated from candle range position & volume)
    # If close is near high -> buying pressure (+delta), near low -> selling pressure (-delta)
    rng = (high - low).replace(0, np.nan)
    pos = (close - low) / rng
    estimated_buy_vol = volume * pos
    estimated_sell_vol = volume * (1.0 - pos)
    
    delta = estimated_buy_vol - estimated_sell_vol
    cum_delta = delta.cumsum()
    
    # Volume Profile (simple price bins)
    hist, bin_edges = np.histogram(close, bins=20, weights=volume)
    poc_idx = hist.argmax()
    poc_price = (bin_edges[poc_idx] + bin_edges[poc_idx+1]) / 2.0
    
    # Liquidity / Imbalance (Fair Value Gap approximation)
    fvg_bull = (df['Low'] > df['High'].shift(2)) & (df['Close'].shift(1) > df['Open'].shift(1))
    fvg_bear = (df['High'] < df['Low'].shift(2)) & (df['Close'].shift(1) < df['Open'].shift(1))
    
    return delta, cum_delta, poc_price, fvg_bull, fvg_bear

# Sidebar Asset Selection
st.sidebar.title("⚙️ Pengaturan Orderflow")
selected_key = st.sidebar.selectbox("Pilih Aset", list(ASSETS.keys()), index=0)
asset_info = ASSETS[selected_key]

timeframe = st.sidebar.selectbox("Timeframe Analisis", ["5m", "15m", "1h", "4h"], index=1)
period_map = {"5m": "2d", "15m": "5d", "1h": "1mo", "4h": "3mo"}
period = period_map[timeframe]

st.title(f"📊 Orderflow & Liquidity Analyzer — {asset_info['name']}")
st.markdown("Analisis likuiditas institusional, Volume Profile (POC), Delta Pressure (Buy/Sell Imbalance), dan Fair Value Gap (FVG).")

with st.spinner("Mengambil data orderflow & menghitung likuiditas..."):
    df = fetch_orderflow_data(asset_info["ticker"], interval=timeframe, period=period)

if df is None or df.empty:
    st.error("Gagal mengambil data market. Coba beberapa saat lagi.")
else:
    delta, cum_delta, poc_price, fvg_bull, fvg_bear = compute_orderflow_metrics(df)
    
    cur_price = float(df['Close'].iloc[-1])
    prev_price = float(df['Close'].iloc[-2])
    price_change = cur_price - prev_price
    price_pct = (price_change / prev_price) * 100.0
    
    latest_delta = float(delta.iloc[-1])
    recent_cum_delta = float(cum_delta.iloc[-1] - cum_delta.iloc[-5]) if len(cum_delta) >= 5 else float(cum_delta.iloc[-1])
    
    # Metrics Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>HARGA TERKINI</div><div class='metric-value'>{cur_price:,.{asset_info['digits']}f}</div><div class='metric-sub' style='color:{RISING_COLOR if price_change>=0 else FALLING_COLOR};'>{price_change:+,.{asset_info['digits']}f} ({price_pct:+.2f}%)</div></div>", unsafe_allow_html=True)
    with c2:
        d_color = RISING_COLOR if latest_delta >= 0 else FALLING_COLOR
        st.markdown(f"<div class='metric-card'><div class='metric-title'>DELTA PRESSURE (BAR)</div><div class='metric-value' style='color:{d_color};'>{latest_delta:,.0f}</div><div class='metric-sub'>Estimasi Volume Beli vs Jual</div></div>", unsafe_allow_html=True)
    with c3:
        cd_color = RISING_COLOR if recent_cum_delta >= 0 else FALLING_COLOR
        st.markdown(f"<div class='metric-card'><div class='metric-title'>CUMULATIVE DELTA (5 BAR)</div><div class='metric-value' style='color:{cd_color};'>{recent_cum_delta:+,.0f}</div><div class='metric-sub'>Akumulasi Order Flow</div></div>", unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>POINT OF CONTROL (POC)</div><div class='metric-value' style='color:#ffeb3b;'>{poc_price:,.{asset_info['digits']}f}</div><div class='metric-sub'>Volume Tertinggi (Fair Value)</div></div>", unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Orderflow Insights & Liquidity Zones
    st.subheader("💡 Analisis Likuiditas & Imbalance (Institutional Footprint)")
    
    recent_fvg_bull = fvg_bull.iloc[-5:].any()
    recent_fvg_bear = fvg_bear.iloc[-5:].any()
    
    col_inf1, col_inf2 = st.columns(2)
    with col_inf1:
        st.markdown("#### 🌊 Zona Likuiditas & Stop Hunt")
        high_liq = float(df['High'].tail(20).max())
        low_liq = float(df['Low'].tail(20).min())
        st.info(f"• **Buy-Side Liquidity (Stop Loss Short / Breakout):** Di atas `{high_liq:,.{asset_info['digits']}f}`\n\n• **Sell-Side Liquidity (Stop Loss Long / Breakdown):** Di bawah `{low_liq:,.{asset_info['digits']}f}`\n\n*Catatan: Harga sering kali melakukan sweep (sapuan) pada level ini sebelum terjadi pembalikan arah (reversal).*")
    with col_inf2:
        st.markdown("#### ⚖️ Imbalance & Fair Value Gap (FVG)")
        if recent_fvg_bull:
            st.success("🟢 **FVG Bullish Terdeteksi di timeframe ini!** Institusi meninggalkan ketidakseimbangan beli. Potensi harga melakukan retest ke area ini sebelum melanjutkan kenaikan.")
        elif recent_fvg_bear:
            st.error("🔴 **FVG Bearish Terdeteksi di timeframe ini!** Institusi meninggalkan ketidakseimbangan jual. Potensi harga melakukan retest ke area ini sebelum melanjutkan penurunan.")
        else:
            st.warning("⚪ Tidak ada FVG/Imbalance signifikan pada 5 bar terakhir. Pasar berada di area seimbang.")

    st.markdown("---")
    

# ==============================================================================
# INTEGRASI TREND IAKF + MACD & POWER (EMA + ADX)
# ==============================================================================
st.markdown("---")
st.subheader("🌐 Integrasi Trend IAKF + MACD & Power (EMA + ADX)")

# Fungsi helper trend (duplikasi logika dari dashboard sebelumnya)
def calc_mtf_trend_strength(df):
    if df is None or len(df) < 50:
        return 0, 0
    close = df['Close']
    ema_fast = close.ewm(span=9, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    
    # Simple ADX Logic
    high, low = df['High'], df['Low']
    tr = pd.concat([(high-low), (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=14).mean()
    plus_dm = np.where((high-high.shift()) > (low.shift()-low), (high-high.shift()).clip(lower=0), 0)
    minus_dm = np.where((low.shift()-low) > (high-high.shift()), (low.shift()-low).clip(lower=0), 0)
    plus_di = 100 * pd.Series(plus_dm, index=close.index).ewm(span=14).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(span=14).mean() / atr
    adx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = adx.ewm(span=14).mean().iloc[-1]
    
    trend = 1 if ema_fast.iloc[-1] > ema_slow.iloc[-1] else -1
    return trend, adx

mtf_tfs = ["1m", "5m", "15m", "1h", "4h"]
power_cards = []

for tf_code in mtf_tfs:
    tf_period = "2d" if tf_code == "1m" else ("5d" if tf_code in ["5m", "15m"] else "1mo")
    df_tf = fetch_orderflow_data(asset_info["ticker"], tf_code, tf_period)
    t_val, adx_val = calc_mtf_trend_strength(df_tf)
    
    if t_val == 1:
        dir_txt = "Bullish"
        pwr_color = RISING_COLOR
    elif t_val == -1:
        dir_txt = "Bearish"
        pwr_color = FALLING_COLOR
    else:
        dir_txt = "Mixed"
        pwr_color = "#888888"
        
    pwr_label = "Strong" if adx_val > 25 else ("Building" if adx_val > 20 else "Weak")
    combined_txt = f"{dir_txt} {pwr_label}"
    adx_disp = "—" if (adx_val is None or np.isnan(adx_val)) else f"ADX {adx_val:.1f}"
    
    power_cards.append((tf_code.upper(), combined_txt, adx_disp, pwr_color))

cols_power = st.columns(len(power_cards))
for idx, (tf_lbl, comb_txt, adx_disp, pwr_color) in enumerate(power_cards):
    with cols_power[idx]:
        st.markdown(f"""
        <div style="background:#1e222d; border:1px solid #2a2e39; border-radius:8px; padding:10px; text-align:center;">
            <div style="color:#787b86; font-size:11px; font-weight:bold;">TF {tf_lbl}</div>
            <div style="margin:8px 0; color:white; font-size:13px; font-weight:bold; border:1px solid {pwr_color}; border-radius:4px; padding:3px; background:{pwr_color};">{comb_txt}</div>
            <div style="color:#ffeb3b; font-size:12px; font-weight:bold;">{adx_disp}</div>
        </div>
        """, unsafe_allow_html=True)

