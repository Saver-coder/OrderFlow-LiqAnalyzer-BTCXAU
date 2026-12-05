"""
XAUUSD & BTCUSD Orderflow & Liquidity Analyzer v2

Sumber data:
  - MT5 Exness : hanya jika dijalankan di PC Windows dengan terminal MT5 (hanya membaca candle).
  - Binance    : khusus BTC, memakai volume taker beli yang asli.
  - Yahoo      : emas (GC=F, futures) dan cadangan untuk BTC.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

try:
    import MetaTrader5 as mt5  # opsional, hanya Windows
except ImportError:
    mt5 = None

st.set_page_config(page_title="Orderflow & Liquidity Analyzer", page_icon="📊", layout="wide")

GREEN, RED, YELLOW, GREY = "#26a69a", "#ef5350", "#ffeb3b", "#787b86"
BLUE, ORANGE, BG = "#42a5f5", "#ffa726", "#0e1117"
WIB = "Asia/Jakarta"
PRICE_COLS = ["Open", "High", "Low", "Close"]
COLS = PRICE_COLS + ["Volume", "BuyVol"]

ASSETS = {
    "XAUUSD": {"name": "Gold (XAUUSD)", "yahoo": "GC=F", "binance": None, "mt5": "XAUUSDm", "contract": 100.0},
    "BTCUSD": {"name": "Bitcoin (BTCUSD)", "yahoo": "BTC-USD", "binance": "BTCUSDT", "mt5": "BTCUSDm", "contract": 1.0},
}
TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}
YAHOO_QUERY = {"1m": ("1m", "5d"), "5m": ("5m", "5d"), "15m": ("15m", "1mo"),
               "1h": ("1h", "3mo"), "4h": ("1h", "6mo")}
AUTO, SRC_MT5, SRC_BINANCE, SRC_YAHOO = "Otomatis", "MT5 Exness", "Binance", "Yahoo Finance"


# ==============================================================================
# DATA
# ==============================================================================
def load_yahoo(ticker: str, tf: str) -> pd.DataFrame:
    interval, period = YAHOO_QUERY[tf]
    raw = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo tidak mengirim data (kemungkinan rate limit)")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    idx = pd.DatetimeIndex(raw.index)
    raw.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    raw["BuyVol"] = np.nan
    df = raw[COLS].dropna(subset=PRICE_COLS)
    if tf == "4h":
        df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min",
                                    "Close": "last", "Volume": "sum"}).dropna(subset=PRICE_COLS)
        df["BuyVol"] = np.nan
    return df


def load_binance(symbol: str, tf: str) -> pd.DataFrame:
    resp = requests.get("https://data-api.binance.vision/api/v3/klines",
                        params={"symbol": symbol, "interval": tf, "limit": 600}, timeout=10)
    resp.raise_for_status()
    rows = resp.json()
    fields = {"Open": 1, "High": 2, "Low": 3, "Close": 4, "Volume": 5, "BuyVol": 9}
    return pd.DataFrame({name: [float(r[i]) for r in rows] for name, i in fields.items()},
                        index=pd.to_datetime([r[0] for r in rows], unit="ms", utc=True))


def load_mt5(symbol: str, tf: str) -> pd.DataFrame:
    if mt5 is None:
        raise RuntimeError("paket MetaTrader5 tidak tersedia")
    if not mt5.initialize():
        raise RuntimeError(f"tidak bisa terhubung ke terminal: {mt5.last_error()}")
    mt5.symbol_select(symbol, True)
    frames = {"1m": mt5.TIMEFRAME_M1, "5m": mt5.TIMEFRAME_M5, "15m": mt5.TIMEFRAME_M15,
              "1h": mt5.TIMEFRAME_H1, "4h": mt5.TIMEFRAME_H4}
    rates = mt5.copy_rates_from_pos(symbol, frames[tf], 0, 600)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"tidak ada candle untuk {symbol}: {mt5.last_error()}")
    raw = pd.DataFrame(rates)
    # Waktu server Exness = UTC
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw["time"], unit="s", utc=True))
    raw = raw.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
    raw["Volume"] = raw["real_volume"] if raw["real_volume"].sum() > 0 else raw["tick_volume"]
    raw["BuyVol"] = np.nan
    return raw[COLS]


LOADERS = {SRC_MT5: load_mt5, SRC_BINANCE: load_binance, SRC_YAHOO: load_yahoo}


@st.cache_data(ttl=15, show_spinner=False)
def fetch(source: str, symbol: str, tf: str) -> pd.DataFrame:
    # Error sengaja dilempar agar kegagalan tidak ikut tersimpan di cache
    df = LOADERS[source](symbol, tf)[COLS].astype(float).dropna(subset=PRICE_COLS)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 60:
        raise RuntimeError(f"data hanya {len(df)} candle")
    return df


def symbol_for(source: str, asset: dict, mt5_symbol: str) -> str:
    return {SRC_MT5: mt5_symbol, SRC_BINANCE: asset["binance"], SRC_YAHOO: asset["yahoo"]}[source]


def load_primary(choice: str, asset: dict, mt5_symbol: str, tf: str):
    if choice == AUTO:
        order = ([SRC_MT5] if mt5 is not None else []) + ([SRC_BINANCE] if asset["binance"] else []) + [SRC_YAHOO]
    else:
        order = [choice]
    errors = []
    for source in order:
        symbol = symbol_for(source, asset, mt5_symbol)
        try:
            return fetch(source, symbol, tf), source, symbol, errors
        except Exception as exc:
            errors.append(f"{source}: {exc}")
    return None, None, None, errors


def shift_prices(df: pd.DataFrame, offset: float) -> pd.DataFrame:
    if not offset:
        return df
    out = df.copy()
    out[PRICE_COLS] = out[PRICE_COLS] + offset
    return out


def closed_count(df: pd.DataFrame, tf: str) -> int:
    forming = df.index[-1] + pd.Timedelta(minutes=TF_MINUTES[tf]) > pd.Timestamp.now(tz="UTC")
    return len(df) - int(forming)


# ==============================================================================
# ANALISIS
# ==============================================================================
def rma(series: pd.Series, n: int = 14) -> pd.Series:
    """Rata-rata Wilder (dipakai ATR, ADX, RSI)."""
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    high, low, close, vol = d["High"], d["Low"], d["Close"], d["Volume"]
    d["EMA9"] = close.ewm(span=9, adjust=False).mean()
    d["EMA21"] = close.ewm(span=21, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    d["MACD_HIST"] = macd - macd.ewm(span=9, adjust=False).mean()

    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    d["ATR"] = rma(tr)
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=d.index)
    plus_di = 100 * rma(plus_dm) / d["ATR"]
    minus_di = 100 * rma(minus_dm) / d["ATR"]
    d["ADX"] = rma(100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))

    change = close.diff()
    gain, loss = rma(change.clip(lower=0)), rma((-change).clip(lower=0))
    d["RSI"] = 100 * gain / (gain + loss).replace(0, np.nan)

    # Delta: asli bila ada volume taker beli, selain itu estimasi dari posisi close
    estimate = vol * (2 * (close - low) / (high - low).replace(0, np.nan) - 1)
    d["Delta"] = (2 * d["BuyVol"] - vol).where(d["BuyVol"].notna(), estimate).fillna(0.0)

    # VWAP harian, reset pukul 00:00 UTC (07:00 WIB)
    day = d.index.floor("D")
    typical = (high + low + close) / 3
    d["VWAP"] = (typical * vol).groupby(day).cumsum() / vol.groupby(day).cumsum().replace(0, np.nan)
    return d


def volume_profile(d: pd.DataFrame, bins: int = 40, area: float = 0.70):
    """Volume tiap candle disebar merata di rentang High-Low, lalu dicari POC, VAH, VAL."""
    lo, hi = d["Low"].min(), d["High"].max()
    if not hi > lo or d["Volume"].sum() <= 0:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    lows, highs = d["Low"].to_numpy(), d["High"].to_numpy()
    overlap = np.clip(np.minimum(highs[:, None], edges[1:]) - np.maximum(lows[:, None], edges[:-1]), 0, None)
    total = overlap.sum(axis=1, keepdims=True)
    weights = np.divide(overlap, total, out=np.zeros_like(overlap), where=total > 0)
    flat = np.flatnonzero(total.ravel() <= 0)
    weights[flat, np.clip(np.searchsorted(edges, lows[flat], side="right") - 1, 0, bins - 1)] = 1.0
    hist = (weights * d["Volume"].to_numpy()[:, None]).sum(axis=0)

    centers = (edges[:-1] + edges[1:]) / 2
    poc = int(hist.argmax())
    a, b, acc = poc, poc, hist[poc]
    while acc < area * hist.sum() and (a > 0 or b < bins - 1):
        below = hist[a - 1] if a > 0 else -1.0
        above = hist[b + 1] if b < bins - 1 else -1.0
        if above >= below:
            b, acc = b + 1, acc + above
        else:
            a, acc = a - 1, acc + below
    return {"centers": centers, "hist": hist, "poc": centers[poc], "val": edges[a], "vah": edges[b + 1]}


def find_fvg(d: pd.DataFrame, n_closed: int, atr: float) -> list[dict]:
    """FVG yang belum terisi penuh. Zona menyusut bila sudah terisi sebagian."""
    o, h, low, c = (d[k].to_numpy() for k in PRICE_COLS)
    zones = []
    for i in range(2, n_closed):
        if low[i] > h[i - 2] and c[i - 1] > o[i - 1]:
            kind, bottom, top = "bull", h[i - 2], low[i]
        elif h[i] < low[i - 2] and c[i - 1] < o[i - 1]:
            kind, bottom, top = "bear", h[i], low[i - 2]
        else:
            continue
        if top - bottom < 0.15 * atr:
            continue
        for j in range(i + 1, len(d)):
            if kind == "bull":
                top = min(top, low[j])
            else:
                bottom = max(bottom, h[j])
            if top <= bottom:
                break
        if top > bottom:
            zones.append({"kind": kind, "bottom": float(bottom), "top": float(top), "start": i - 2})
    return zones


def liquidity_map(d: pd.DataFrame, n_closed: int, wing: int = 3):
    """Swing high/low yang belum tersentuh, serta kejadian liquidity sweep."""
    h, low, c = d["High"].to_numpy(), d["Low"].to_numpy(), d["Close"].to_numpy()
    highs, lows, sweeps = [], [], {}
    for j in range(n_closed):
        for level in [x for x in highs if h[j] > x]:
            highs.remove(level)
            if c[j] < level:
                sweeps[(j, "bear")] = max(level, sweeps.get((j, "bear"), level))
        for level in [x for x in lows if low[j] < x]:
            lows.remove(level)
            if c[j] > level:
                sweeps[(j, "bull")] = min(level, sweeps.get((j, "bull"), level))
        p = j - wing
        if p >= wing:
            if h[p] > h[p - wing:p].max() and h[p] >= h[p + 1:j + 1].max():
                highs.append(float(h[p]))
            if low[p] < low[p - wing:p].min() and low[p] <= low[p + 1:j + 1].min():
                lows.append(float(low[p]))
    for j in range(n_closed, len(d)):
        highs = [x for x in highs if h[j] <= x]
        lows = [x for x in lows if low[j] >= x]
    events = [{"i": i, "kind": k, "level": float(v)} for (i, k), v in sorted(sweeps.items())]
    return sorted(highs), sorted(lows, reverse=True), events


def tf_snapshot(df: pd.DataFrame, tf: str):
    closed = df.iloc[:closed_count(df, tf)]
    if len(closed) < 50:
        return None
    last = add_indicators(closed).iloc[-1]
    ema_up, macd_up = last["EMA9"] > last["EMA21"], last["MACD_HIST"] > 0
    direction = 1 if (ema_up and macd_up) else (-1 if (not ema_up and not macd_up) else 0)
    adx = float(last["ADX"])
    power = "-" if math.isnan(adx) else ("Strong" if adx > 25 else ("Building" if adx > 20 else "Weak"))
    return {"dir": direction, "adx": adx, "rsi": float(last["RSI"]), "power": power,
            "ema": "Naik" if ema_up else "Turun", "macd": "Positif" if macd_up else "Negatif"}


def confluence(d: pd.DataFrame, price: float, profile, mtf: dict, sweeps: list):
    """Skor -100..+100 dari candle yang sudah tutup. Bukan probabilitas."""
    last, rows = d.iloc[-1], []

    def add(name, points, note):
        rows.append({"Komponen": name, "Poin": int(points), "Keterangan": note})

    up = last["EMA9"] > last["EMA21"]
    add("Trend EMA 9/21", 20 if up else -20, "EMA9 di atas EMA21" if up else "EMA9 di bawah EMA21")
    up = last["MACD_HIST"] > 0
    add("MACD histogram", 10 if up else -10, "Positif" if up else "Negatif")
    if pd.notna(last["VWAP"]):
        up = price > last["VWAP"]
        add("VWAP harian", 15 if up else -15, "Harga di atas VWAP" if up else "Harga di bawah VWAP")
    if profile:
        if price > profile["vah"]:
            add("Volume Profile", 15, "Di atas Value Area")
        elif price < profile["val"]:
            add("Volume Profile", -15, "Di bawah Value Area")
        else:
            up = price > profile["poc"]
            add("Volume Profile", 7 if up else -7, "Dalam Value Area, di atas POC" if up else "Dalam Value Area, di bawah POC")
    recent = d.tail(20)
    ratio = recent["Delta"].sum() / recent["Volume"].sum() if recent["Volume"].sum() > 0 else 0.0
    add("Delta 20 candle", 15 if ratio > 0.05 else (-15 if ratio < -0.05 else 0), f"{ratio:+.1%} dari volume")
    for tf in ("1h", "4h"):
        snap = mtf.get(tf)
        direction = snap["dir"] if snap else 0
        note = "Data tidak ada" if not snap else {1: "Bullish", -1: "Bearish", 0: "Mixed"}[direction]
        add(f"Trend {tf.upper()}", 10 * direction, note)
    fresh = [s for s in sweeps if s["i"] >= len(d) - 5]
    if fresh:
        bull = fresh[-1]["kind"] == "bull"
        add("Liquidity sweep", 5 if bull else -5, "Sweep low lalu kembali naik" if bull else "Sweep high lalu kembali turun")
    return max(-100, min(100, sum(r["Poin"] for r in rows))), rows


def build_scenario(side: int, price: float, atr: float, profile, vwap: float, fvgs: list, highs: list, lows: list):
    """side=1 buy, side=-1 sell. Entry menunggu pullback ke area terdekat."""
    areas = []
    for g in fvgs:
        if side == 1 and g["kind"] == "bull" and price > g["bottom"] and price - g["top"] <= 3 * atr:
            near = min(g["top"], price)
            areas.append((max(g["bottom"], near - atr), near, "FVG bullish"))
        if side == -1 and g["kind"] == "bear" and price < g["top"] and g["bottom"] - price <= 3 * atr:
            near = max(g["bottom"], price)
            areas.append((near, min(g["top"], near + atr), "FVG bearish"))
    levels = [("VWAP", vwap)]
    if profile:
        levels += [("POC", profile["poc"]), ("VAL" if side == 1 else "VAH", profile["val" if side == 1 else "vah"])]
    for name, level in levels:
        if pd.notna(level) and 0 < side * (price - level) <= 3 * atr:
            a, b = level - 0.25 * atr, level + 0.25 * atr
            areas.append((a, min(b, price), name) if side == 1 else (max(a, price), b, name))
    if areas:
        lo, hi, basis = min(areas, key=lambda z: abs(price - (z[1] if side == 1 else z[0])))
    else:
        lo, hi = sorted((price - side * 0.5 * atr, price - side * 0.2 * atr))
        basis = "Pullback ATR (tidak ada FVG/level dekat)"

    entry = (lo + hi) / 2
    edge = lo if side == 1 else hi
    stops = lows if side == 1 else highs
    near_swings = [x for x in stops if 0 <= side * (edge - x) <= 1.5 * atr]
    if near_swings:
        edge = max(near_swings) if side == 1 else min(near_swings)
    sl = edge - side * 0.5 * atr
    risk = abs(entry - sl)
    tp1 = entry + side * 1.5 * risk
    targets = highs if side == 1 else lows
    beyond = [x for x in targets if side * (x - tp1) > 0]
    tp2 = (min(beyond) if side == 1 else max(beyond)) if beyond else entry + side * 2.5 * risk
    blockers = [x for x in targets if side * (x - entry) > 0 and side * (tp1 - x) > 0]
    return {"lo": lo, "hi": hi, "basis": basis, "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2,
            "risk": risk, "rr2": abs(tp2 - entry) / risk, "blockers": blockers}


# ==============================================================================
# TAMPILAN
# ==============================================================================
def fmt(value: float) -> str:
    return f"{value:,.2f}"


def short(value: float) -> str:
    for limit, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"{value / limit:+,.2f}{unit}"
    return f"{value:+,.1f}"


def wib(ts) -> str:
    return ts.tz_convert(WIB).strftime("%d/%m %H:%M")


def make_chart(d: pd.DataFrame, profile, fvgs, highs, lows, sweeps, price: float) -> go.Figure:
    x = [wib(t) for t in d.index]
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, shared_yaxes=True,
                        column_widths=[0.85, 0.15], row_heights=[0.64, 0.18, 0.18],
                        specs=[[{}, {}], [{}, None], [{}, None]],
                        vertical_spacing=0.03, horizontal_spacing=0.01)
    fig.add_trace(go.Candlestick(x=x, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name="Harga", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for col, color, name in (("EMA9", BLUE, "EMA 9"), ("EMA21", ORANGE, "EMA 21"), ("VWAP", "#e040fb", "VWAP")):
        fig.add_trace(go.Scatter(x=x, y=d[col], name=name, line=dict(color=color, width=1.2)), row=1, col=1)

    for g in sorted(fvgs, key=lambda z: abs(price - (z["top"] + z["bottom"]) / 2))[:6]:
        color = "rgba(38,166,154,0.22)" if g["kind"] == "bull" else "rgba(239,83,80,0.22)"
        fig.add_shape(type="rect", x0=x[g["start"]], x1=x[-1], y0=g["bottom"], y1=g["top"],
                      fillcolor=color, line_width=0, layer="below", row=1, col=1)
    for level in [v for v in highs if v > price][:3]:
        fig.add_hline(y=level, line=dict(color=RED, width=1, dash="dot"), row=1, col=1)
    for level in [v for v in lows if v < price][:3]:
        fig.add_hline(y=level, line=dict(color=GREEN, width=1, dash="dot"), row=1, col=1)
    if profile:
        for key, color, dash in (("poc", YELLOW, "solid"), ("vah", GREY, "dash"), ("val", GREY, "dash")):
            fig.add_hline(y=profile[key], line=dict(color=color, width=1, dash=dash), row=1, col=1,
                          annotation_text=key.upper(), annotation_position="top left")
        inside = (profile["centers"] >= profile["val"]) & (profile["centers"] <= profile["vah"])
        colors = np.where(inside, "rgba(66,165,245,0.75)", "rgba(120,123,134,0.5)")
        fig.add_trace(go.Bar(x=profile["hist"], y=profile["centers"], orientation="h", marker_color=list(colors),
                             name="Volume Profile", showlegend=False), row=1, col=2)
    for kind, column, symbol, color, name in (("bull", "Low", "triangle-up", GREEN, "Sweep bullish"),
                                              ("bear", "High", "triangle-down", RED, "Sweep bearish")):
        picks = [s["i"] for s in sweeps if s["kind"] == kind]
        if picks:
            fig.add_trace(go.Scatter(x=[x[i] for i in picks], y=d[column].iloc[picks], mode="markers", name=name,
                                     marker=dict(symbol=symbol, size=10, color=color)), row=1, col=1)

    fig.add_trace(go.Bar(x=x, y=d["Delta"], marker_color=list(np.where(d["Delta"] >= 0, GREEN, RED)),
                         name="Delta", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["Delta"].cumsum(), name="CVD", showlegend=False,
                             line=dict(color=YELLOW, width=1.5)), row=3, col=1)

    for row in (1, 2, 3):
        fig.update_xaxes(type="category", nticks=8, row=row, col=1)
    fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=2)
    fig.update_yaxes(title_text="Delta", row=2, col=1)
    fig.update_yaxes(title_text="CVD", row=3, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=720,
                      margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04), bargap=0.1, uirevision="keep")
    return fig


def main() -> None:
    # Pertahankan offset tiap aset saat berpindah pilihan
    for key in list(st.session_state):
        if str(key).startswith("offset_"):
            st.session_state[key] = st.session_state[key]

    side_bar = st.sidebar
    side_bar.title("⚙️ Pengaturan")
    asset_key = side_bar.selectbox("Pilih Aset", list(ASSETS))
    asset = ASSETS[asset_key]
    tf = side_bar.selectbox("Timeframe Analisis", list(TF_MINUTES), index=1)
    window = side_bar.slider("Jumlah candle dianalisis", 60, 400, 150, 10)
    choices = [AUTO] + ([SRC_MT5] if mt5 is not None else []) + ([SRC_BINANCE] if asset["binance"] else []) + [SRC_YAHOO]
    choice = side_bar.selectbox("Sumber data", choices, key=f"source_{asset_key}")
    mt5_symbol = asset["mt5"]
    if mt5 is not None:
        mt5_symbol = side_bar.text_input("Simbol MT5", asset["mt5"], key=f"symbol_{asset_key}")
    if side_bar.toggle("Auto-refresh", True):
        seconds = side_bar.slider("Interval refresh (detik)", 15, 120, 30, 5)
        st_autorefresh(interval=seconds * 1000, key="orderflow_autorefresh")

    st.title(f"📊 Orderflow & Liquidity Analyzer: {asset['name']}")
    with st.spinner("Mengambil data market..."):
        raw, source, symbol, errors = load_primary(choice, asset, mt5_symbol, tf)
    if raw is None:
        st.error("Gagal mengambil data market.\n\n" + "\n\n".join(errors))
        st.stop()

    offset = 0.0
    if source != SRC_MT5:
        with side_bar.expander("🎯 Samakan harga dengan broker"):
            offset_key = f"offset_{asset_key}_{source}"
            st.session_state.setdefault(offset_key, 0.0)
            broker = st.number_input("Harga di MT5 sekarang", min_value=0.0, format="%.2f", key=f"broker_{asset_key}")
            if st.button("Hitung offset") and broker > 0:
                st.session_state[offset_key] = round(broker - float(raw["Close"].iloc[-1]), 2)
            offset = st.number_input("Offset (broker - aplikasi)", format="%.2f", key=offset_key)

    data = add_indicators(shift_prices(raw, offset))
    win = data.iloc[-window:]
    n_closed = closed_count(win, tf)
    closed = win.iloc[:n_closed]
    price = float(win["Close"].iloc[-1])
    atr = float(closed["ATR"].iloc[-1])
    profile = volume_profile(closed)
    fvgs = find_fvg(win, n_closed, atr)
    highs, lows, sweeps = liquidity_map(win, n_closed)

    mtf = {}
    for code in TF_MINUTES:
        try:
            mtf[code] = tf_snapshot(shift_prices(fetch(source, symbol, code), offset), code)
        except Exception:
            mtf[code] = None
    score, score_rows = confluence(closed, float(closed["Close"].iloc[-1]), profile, mtf, sweeps)

    delta_kind = "ASLI (taker Binance)" if source == SRC_BINANCE else "ESTIMASI dari bentuk candle"
    st.caption(f"Sumber: **{source}** ({symbol}) · Delta: **{delta_kind}** · "
               f"Candle terakhir: **{wib(win.index[-1])} WIB** · Offset: {offset:+.2f}")
    if errors:
        st.caption("Sumber yang gagal: " + " | ".join(errors))
    late = pd.Timestamp.now(tz="UTC") - (win.index[-1] + pd.Timedelta(minutes=TF_MINUTES[tf]))
    if late > pd.Timedelta(minutes=max(3 * TF_MINUTES[tf], 15)):
        st.warning(f"⏸️ Data tidak bergerak sejak {wib(win.index[-1])} WIB: pasar tutup atau data tertunda.")
    tail = win.iloc[-1]
    if tail["High"] - tail["Low"] > 4 * atr and tail["Volume"] < win["Volume"].median():
        st.warning("⚠️ Candle terakhir melonjak tidak wajar dengan volume kecil. Cocokkan dengan chart broker.")
    zero_share = float((closed["Volume"] <= 0).mean())
    if zero_share > 0.2:
        st.warning(f"⚠️ {zero_share:.0%} candle bervolume nol, jadi Delta dan POC tidak bisa diandalkan. Ganti sumber data.")
    if source == SRC_YAHOO and asset_key == "XAUUSD":
        st.caption("Catatan: GC=F adalah futures emas. Isi offset di sidebar agar level sesuai harga broker.")

    change = price - float(win["Close"].iloc[-2])
    recent = closed.tail(20)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Harga", fmt(price), f"{change:+,.2f}")
    c2.metric("Delta candle tutup", short(float(closed["Delta"].iloc[-1])))
    c3.metric("Delta 20 candle", short(float(recent["Delta"].sum())))
    c4.metric("POC", fmt(profile["poc"]) if profile else "-")
    c5.metric("ADX / RSI", f"{closed['ADX'].iloc[-1]:.0f} / {closed['RSI'].iloc[-1]:.0f}")

    bias = 1 if score >= 40 else (-1 if score <= -40 else 0)
    if bias == 1:
        st.success(f"🟢 **Bias BULLISH** · skor konfluensi {score:+d} dari 100")
    elif bias == -1:
        st.error(f"🔴 **Bias BEARISH** · skor konfluensi {score:+d} dari 100")
    else:
        st.warning(f"⚪ **NETRAL, tunggu** · skor konfluensi {score:+d} (butuh minimal ±40)")

    st.plotly_chart(make_chart(win, profile, fvgs, highs, lows, sweeps, price), theme=None)

    tab_plan, tab_mtf, tab_liq, tab_score = st.tabs(
        ["🎯 Skenario & Lot", "🌐 Multi-Timeframe", "🌊 Likuiditas & FVG", "🧮 Rincian Skor"])

    with tab_plan:
        pick = st.radio("Arah skenario", ["Ikuti bias", "Buy", "Sell"], horizontal=True)
        side = bias if pick == "Ikuti bias" else (1 if pick == "Buy" else -1)
        if side == 0:
            st.info("Belum ada bias yang cukup kuat. Pilih Buy atau Sell jika tetap ingin melihat levelnya.")
        else:
            plan = build_scenario(side, price, atr, profile, float(closed["VWAP"].iloc[-1]), fvgs, highs, lows)
            if bias != side:
                st.warning("Arah ini tidak didukung bias saat ini.")
            st.dataframe(pd.DataFrame({
                "Item": ["Arah", "Area entry", "Dasar area", "Entry acuan", "Stop Loss", "TP1 (RR 1.5)",
                         f"TP2 (RR {plan['rr2']:.1f})"],
                "Nilai": ["BUY" if side == 1 else "SELL", f"{fmt(plan['lo'])} - {fmt(plan['hi'])}", plan["basis"],
                          fmt(plan["entry"]), fmt(plan["sl"]), fmt(plan["tp1"]), fmt(plan["tp2"])],
            }), hide_index=True)
            if plan["blockers"]:
                st.caption("Likuiditas yang menghalangi sebelum TP1: " + ", ".join(fmt(v) for v in plan["blockers"][:4]))

            st.markdown("#### 🧮 Kalkulator lot")
            contract = asset["contract"]
            if source == SRC_MT5:
                info = mt5.symbol_info(symbol)
                if info:
                    contract = float(info.trade_contract_size)
            k1, k2, k3 = st.columns(3)
            balance = k1.number_input("Modal (USD)", min_value=1.0, value=100.0, step=50.0)
            risk_pct = k2.number_input("Risiko per trade (%)", min_value=0.1, max_value=100.0, value=1.0, step=0.5)
            contract = k3.number_input("Ukuran kontrak per 1 lot", min_value=0.0001, value=contract,
                                       key=f"contract_{asset_key}")
            risk_usd = balance * risk_pct / 100
            lot = math.floor(risk_usd / (plan["risk"] * contract) * 100 + 1e-9) / 100
            if lot < 0.01:
                st.error(f"Lot minimum 0.01 berisiko USD {0.01 * contract * plan['risk']:,.2f}, "
                         f"melebihi batas USD {risk_usd:,.2f}. Lewati setup ini.")
            else:
                st.success(f"Lot maksimum: **{lot:.2f}** · risiko sekitar USD {lot * contract * plan['risk']:,.2f} "
                           "(belum termasuk spread dan slippage)")

    with tab_mtf:
        table = []
        for code, snap in mtf.items():
            if snap:
                table.append({"TF": code.upper(), "Arah": {1: "🟢 Bullish", -1: "🔴 Bearish", 0: "⚪ Mixed"}[snap["dir"]],
                              "Kekuatan": snap["power"], "ADX": f"{snap['adx']:.1f}", "RSI": f"{snap['rsi']:.1f}",
                              "EMA 9/21": snap["ema"], "MACD": snap["macd"]})
            else:
                table.append({"TF": code.upper(), "Arah": "Data kurang", "Kekuatan": "-", "ADX": "-",
                              "RSI": "-", "EMA 9/21": "-", "MACD": "-"})
        st.dataframe(pd.DataFrame(table), hide_index=True)
        st.caption("Arah = EMA 9/21 dan MACD sepakat. ADX di atas 25 Strong, 20-25 Building.")

    with tab_liq:
        left, right = st.columns(2)
        levels = [{"Jenis": "Buy-side (di atas)", "Level": fmt(v), "Jarak (ATR)": f"{(v - price) / atr:.1f}"}
                  for v in [x for x in highs if x > price][:5]]
        levels += [{"Jenis": "Sell-side (di bawah)", "Level": fmt(v), "Jarak (ATR)": f"{(price - v) / atr:.1f}"}
                   for v in [x for x in lows if x < price][:5]]
        left.markdown("**Likuiditas belum tersapu**")
        if levels:
            left.dataframe(pd.DataFrame(levels), hide_index=True)
        else:
            left.info("Tidak ada swing yang tersisa di window ini.")
        right.markdown("**FVG belum terisi (terdekat)**")
        near = sorted(fvgs, key=lambda z: abs(price - (z["top"] + z["bottom"]) / 2))[:6]
        if near:
            right.dataframe(pd.DataFrame([{"Tipe": "Bullish" if g["kind"] == "bull" else "Bearish",
                                           "Zona": f"{fmt(g['bottom'])} - {fmt(g['top'])}",
                                           "Sejak (WIB)": wib(win.index[g["start"]])} for g in near]), hide_index=True)
        else:
            right.info("Tidak ada FVG terbuka.")
        st.markdown("**Liquidity sweep terakhir**")
        if sweeps:
            st.dataframe(pd.DataFrame([{"Waktu (WIB)": wib(win.index[s["i"]]),
                                        "Tipe": "🟢 Bullish" if s["kind"] == "bull" else "🔴 Bearish",
                                        "Level disapu": fmt(s["level"])} for s in sweeps[-6:][::-1]]), hide_index=True)
        else:
            st.info("Belum ada sweep di window ini.")

    with tab_score:
        st.dataframe(pd.DataFrame(score_rows), hide_index=True)
        st.caption("Sinyal dihitung dari candle yang sudah tutup. Skor adalah kesepakatan indikator, bukan peluang menang.")

    st.caption("Alat bantu analisis, bukan saran finansial. Selalu cocokkan dengan chart broker sebelum entry.")


main()
