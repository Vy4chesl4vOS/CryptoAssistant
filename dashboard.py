import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from pipeline import PipelinePredictions
import base64

def img_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

logo_b64 = img_to_base64("logo.png")

# ── Конфиг ────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "NNCryptoUp",
    page_icon  = "logo.png",
    layout     = "wide",
)

# ── Стили ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

* { box-sizing: border-box; }

html, body, .stApp {
    background-color: #16181d !important;
    color: #e8e8e8;
    font-family: 'DM Sans', sans-serif;
}

.block-container { padding: 2rem 2.5rem 2rem !important; max-width: 100% !important; }
header[data-testid="stHeader"] { background: transparent; }

.stSelectbox > div > div {
    background: #1e2128 !important;
    border: 1px solid #2e3340 !important;
    border-radius: 6px !important;
    color: #e8e8e8 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
}

label {
    color: #666 !important;
    font-size: 11px !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    font-family: 'DM Mono', monospace !important;
}

.stButton > button {
    background: #1e2128 !important;
    border: 1px solid #2e3340 !important;
    color: #aaa !important;
    border-radius: 6px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    height: 42px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    border-color: #555 !important;
    color: #e8e8e8 !important;
}

.metric-card {
    background: #1e2128;
    border: 1px solid #2e3340;
    border-radius: 8px;
    padding: 18px 22px;
    height: 90px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.metric-card .label {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 6px;
}
.metric-card .value {
    font-family: 'DM Mono', monospace;
    font-size: 22px;
    font-weight: 500;
    color: #e8e8e8;
    line-height: 1;
}
.metric-card .sub {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    margin-top: 3px;
}

.col-up    { color: #4ec9a0 !important; }
.col-down  { color: #e06c6c !important; }
.col-flat  { color: #666 !important; }
.col-green { color: #4ec9a0; }
.col-red   { color: #e06c6c; }
.col-gray  { color: #666; }

.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #4a4f5a;
    margin-bottom: 12px;
}

div[data-testid="stDataFrame"] > div {
    background: #1e2128 !important;
    border: 1px solid #2e3340 !important;
    border-radius: 8px !important;
}

.stSpinner > div { border-top-color: #555 !important; }
</style>
""", unsafe_allow_html=True)


# ── Логотип ───────────────────────────────────────────────────────
st.markdown(f"""
<div style="display:flex; align-items:center; gap:20px; margin-bottom:28px;">
    <img src="data:image/png;base64,{logo_b64}" width="72" style="border-radius:10px;">
    <div>
        <div style="font-family:'DM Sans',sans-serif; font-size:26px; font-weight:600; color:#e8e8e8; line-height:1.1;">NNCryptoUp</div>
        <div style="font-family:'DM Mono',monospace; font-size:11px; color:#555; letter-spacing:3px; margin-top:3px;">AI TRADING ASSISTANT</div>
    </div>
</div>
<hr style="border:none; border-top:1px solid #2a2d35; margin-bottom:22px;">
""", unsafe_allow_html=True)


# ── Контролы ──────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns([2, 2, 3, 1])
with c1:
    currency = st.selectbox("Валюта", ["BTC/USDT", "ETH/USDT", "SOL/USDT", "ADA/USDT", "XRP/USDT"])
with c2:
    time_frame = st.selectbox("Таймфрейм", ["4h", "1d"])
with c3:
    n_candles = st.slider("Свечей", 50, 300, 120)
with c4:
    st.markdown("<div style='height:21px'></div>", unsafe_allow_html=True)
    refresh = st.button("↻ Обновить", use_container_width=True)

# ── Ссылка TradingView ────────────────────────────────────────────
tv_symbol = currency.replace("/", "")
tv_url    = f"https://www.tradingview.com/chart/?symbol=BINANCE:{tv_symbol}"

st.markdown(f"""
<a href="{tv_url}" target="_blank" style="
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 1.5px;
    color: #555;
    text-decoration: none;
    border: 1px solid #2e3340;
    border-radius: 6px;
    padding: 6px 14px;
    margin-top: 12px;
    margin-bottom: 4px;
">↗ ОТКРЫТЬ В TRADINGVIEW · {currency}</a>
""", unsafe_allow_html=True)

st.markdown("<hr style='border:none; border-top:1px solid #2a2d35; margin:20px 0;'>", unsafe_allow_html=True)


# ── Данные ────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def get_predictions(currency, time_frame):
    pipeline = PipelinePredictions()
    results  = pipeline.get_results(currency, time_frame)
    df       = pipeline.data.df
    return results, df

if refresh:
    st.cache_data.clear()

with st.spinner(""):
    try:
        results, df = get_predictions(currency, time_frame)
        error = None
    except Exception as e:
        error = str(e)

if error:
    st.error(f"Ошибка: {error}")
    st.stop()


# ── Вычисления ────────────────────────────────────────────────────
tcn_p  = results["TCN"][0]
lstm_p = results["LSTM"][0]
lgbm_p = results["LGBM"][0]
avg_p  = (tcn_p + lstm_p + lgbm_p) / 3

signal_idx = int(np.argmax(avg_p))
signal_map = {0: "DOWN", 1: "FLAT", 2: "UP"}
signal     = signal_map[signal_idx]
confidence = float(avg_p[signal_idx])
tradeable  = confidence >= 0.60 and signal != "FLAT"

latest_close = float(df["Close"].iloc[-1])
prev_close   = float(df["Close"].iloc[-2])
change_pct   = (latest_close - prev_close) / prev_close * 100

last_date     = pd.to_datetime(df["Date"].iloc[-1])
last_date_msk = last_date + pd.Timedelta(hours=3)

signal_col = {"UP": "col-up", "DOWN": "col-down", "FLAT": "col-flat"}[signal]
change_col = "col-green" if change_pct >= 0 else "col-red"
trade_text = "ТОРГОВАТЬ" if tradeable else "ПРОПУСТИТЬ"
trade_col  = "col-green" if tradeable else "col-gray"


# ── Метрики ───────────────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Цена</div>
        <div class="value">${latest_close:,.2f}</div>
        <div class="sub {change_col}">{change_pct:+.2f}%</div>
    </div>""", unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Сигнал</div>
        <div class="value {signal_col}">{signal}</div>
    </div>""", unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Уверенность</div>
        <div class="value">{confidence:.0%}</div>
    </div>""", unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Действие</div>
        <div class="value {trade_col}" style="font-size:16px; letter-spacing:1px;">{trade_text}</div>
    </div>""", unsafe_allow_html=True)

with m5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Последняя свеча (МСК)</div>
        <div class="value" style="font-size:15px;">{last_date_msk.strftime('%d.%m.%Y')}</div>
        <div class="sub" style="color:#666;">{last_date_msk.strftime('%H:%M')}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)


# ── Свечной график ────────────────────────────────────────────────
df_plot = df.tail(n_candles).copy()

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x     = df_plot["Date"],
    open  = df_plot["Open"],
    high  = df_plot["High"],
    low   = df_plot["Low"],
    close = df_plot["Close"],
    increasing_line_color = "#4ec9a0",
    decreasing_line_color = "#e06c6c",
    increasing_fillcolor  = "#4ec9a0",
    decreasing_fillcolor  = "#e06c6c",
    name  = "OHLCV",
    line  = dict(width=1),
))

ema20 = df["Close"].ewm(span=20, adjust=False).mean().tail(n_candles)
fig.add_trace(go.Scatter(
    x    = df_plot["Date"],
    y    = ema20.values,
    line = dict(color="#5b9bd5", width=1.3),
    name = "EMA 20",
))

ema50 = df["Close"].ewm(span=50, adjust=False).mean().tail(n_candles)
fig.add_trace(go.Scatter(
    x    = df_plot["Date"],
    y    = ema50.values,
    line = dict(color="#a78bca", width=1.3),
    name = "EMA 50",
))

bb_mid   = df["Close"].rolling(20).mean().tail(n_candles)
bb_std   = df["Close"].rolling(20).std().tail(n_candles)
bb_upper = bb_mid + 2 * bb_std
bb_lower = bb_mid - 2 * bb_std

fig.add_trace(go.Scatter(
    x          = df_plot["Date"],
    y          = bb_upper.values,
    line       = dict(color="#3a3f4a", width=1, dash="dot"),
    name       = "BB Upper",
    showlegend = False,
))
fig.add_trace(go.Scatter(
    x          = df_plot["Date"],
    y          = bb_lower.values,
    line       = dict(color="#3a3f4a", width=1, dash="dot"),
    fill       = "tonexty",
    fillcolor  = "rgba(255,255,255,0.02)",
    name       = "BB Lower",
    showlegend = False,
))

fig.update_layout(
    paper_bgcolor = "#16181d",
    plot_bgcolor  = "#16181d",
    font          = dict(color="#666", size=11, family="DM Mono"),
    xaxis         = dict(
        gridcolor   = "#22252c",
        rangeslider = dict(visible=False),
        tickfont    = dict(size=10, color="#555"),
    ),
    yaxis = dict(
        gridcolor = "#22252c",
        side      = "right",
        tickfont  = dict(size=10, color="#555"),
    ),
    legend = dict(
        bgcolor     = "rgba(0,0,0,0)",
        bordercolor = "#2e3340",
        font        = dict(size=10, color="#666"),
        x=0.01, y=0.99,
    ),
    height    = 460,
    margin    = dict(l=0, r=0, t=10, b=0),
    hovermode = "x unified",
)

st.plotly_chart(fig, width='stretch')


# ── Вероятности моделей ───────────────────────────────────────────
st.markdown("<div class='section-label'>Вероятности моделей</div>", unsafe_allow_html=True)

col_tcn, col_lstm, col_lgbm, col_avg = st.columns(4)

def proba_chart(title, proba):
    fig = go.Figure(go.Bar(
        x                 = ["DOWN", "FLAT", "UP"],
        y                 = proba,
        marker_color      = ["#c45c5c", "#2e3340", "#4ec9a0"],
        marker_line_width = 0,
        text              = [f"{v:.0%}" for v in proba],
        textposition      = "outside",
        textfont          = dict(size=11, color="#777", family="DM Mono"),
    ))
    fig.update_layout(
        title         = dict(text=title, font=dict(size=11, color="#555", family="DM Mono"), x=0.5),
        paper_bgcolor = "#16181d",
        plot_bgcolor  = "#1e2128",
        font          = dict(color="#666", family="DM Mono"),
        yaxis         = dict(range=[0, 1.15], gridcolor="#22252c", tickformat=".0%", tickfont=dict(size=9, color="#444")),
        xaxis         = dict(tickfont=dict(size=11, color="#777", family="DM Mono"), showgrid=False),
        height        = 200,
        margin        = dict(l=0, r=0, t=30, b=0),
        showlegend    = False,
        bargap        = 0.3,
    )
    return fig

with col_tcn:
    st.plotly_chart(proba_chart("TCN", tcn_p), width='stretch')
with col_lstm:
    st.plotly_chart(proba_chart("LSTM", lstm_p), width='stretch')
with col_lgbm:
    st.plotly_chart(proba_chart("LGBM", lgbm_p), width='stretch')
with col_avg:
    st.plotly_chart(proba_chart("СРЕДНЕЕ", avg_p), width='stretch')


# ── Таблица свечей ────────────────────────────────────────────────
st.markdown("<hr style='border:none; border-top:1px solid #2a2d35; margin:20px 0;'>", unsafe_allow_html=True)
st.markdown("<div class='section-label'>Последние свечи</div>", unsafe_allow_html=True)

df_table = df.tail(15).copy()
df_table["Date"]     = (pd.to_datetime(df_table["Date"]) + pd.Timedelta(hours=3)).dt.strftime("%d.%m.%Y %H:%M")
df_table["Change %"] = ((df_table["Close"] - df_table["Open"]) / df_table["Open"] * 100).round(2).astype(str) + "%"
df_table["Open"]     = df_table["Open"].round(2)
df_table["High"]     = df_table["High"].round(2)
df_table["Low"]      = df_table["Low"].round(2)
df_table["Close"]    = df_table["Close"].round(2)
df_table["Volume"]   = df_table["Volume"].apply(lambda x: f"{x:,.0f}")
df_table             = df_table[["Date", "Open", "High", "Low", "Close", "Change %", "Volume"]].iloc[::-1]

st.dataframe(df_table, width='stretch', hide_index=True)

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)


# ── Детали моделей ────────────────────────────────────────────────
st.markdown("<div class='section-label'>Детали моделей</div>", unsafe_allow_html=True)

rows = []
for name, proba in [("TCN", tcn_p), ("LSTM", lstm_p), ("LGBM", lgbm_p), ("Среднее", avg_p)]:
    pred = signal_map[int(np.argmax(proba))]
    rows.append({
        "Модель":      name,
        "DOWN":        f"{proba[0]:.1%}",
        "FLAT":        f"{proba[1]:.1%}",
        "UP":          f"{proba[2]:.1%}",
        "Сигнал":      pred,
        "Уверенность": f"{max(proba):.1%}",
    })

st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)