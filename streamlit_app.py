import math

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Aurum - Gold Signal Bot", page_icon="💛", layout="centered")

SYMBOL = "GC=F"      # COMEX gold futures, not spot XAUUSD
BIN = 1.0            # volume profile bin size ($)
NEAR = 2.0           # how close counts as "at a level" ($)
OHLCV = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


# ---------- DATA ----------
def fetch(interval, range_):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{SYMBOL}"
    r = requests.get(url, params={"interval": interval, "range": range_},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k.lower()] for k in OHLCV},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    return df.dropna(subset=["Open", "High", "Low", "Close"]).fillna({"Volume": 0})


def closed(df, length):
    """Drop candles that have not finished yet."""
    return df[df.index + pd.Timedelta(length) <= pd.Timestamp.now(tz="UTC")]


@st.cache_data(ttl=60)
def get_data():
    d1 = fetch("1d", "1y")
    h1 = fetch("60m", "60d")
    m5 = fetch("5m", "10d")
    h4 = h1.resample("4h").agg(OHLCV).dropna()
    return d1.iloc[:-1], closed(h4, "4h"), closed(h1, "1h"), closed(m5, "5min")


# ---------- STRUCTURE ----------
def find_swings(df, left=2, right=2):
    highs, lows = df["High"].values, df["Low"].values
    swings = []
    for i in range(left, len(df) - right):
        wh, wl = highs[i-left:i+right+1], lows[i-left:i+right+1]
        if highs[i] == wh.max() and (wh == highs[i]).sum() == 1:
            swings.append({"position": i, "type": "HIGH", "price": float(highs[i])})
        if lows[i] == wl.min() and (wl == lows[i]).sum() == 1:
            swings.append({"position": i, "type": "LOW", "price": float(lows[i])})
    clean = []
    for s in swings:
        if clean and clean[-1]["type"] == s["type"]:
            d = 1 if s["type"] == "HIGH" else -1
            if d * (s["price"] - clean[-1]["price"]) > 0:
                clean[-1] = s      # keep the more extreme swing
        else:
            clean.append(s)
    return clean


def daily_bias(swings):
    h = [s["price"] for s in swings if s["type"] == "HIGH"]
    l = [s["price"] for s in swings if s["type"] == "LOW"]
    if len(h) < 2 or len(l) < 2:
        return "UNCLEAR"
    if h[-1] > h[-2] and l[-1] > l[-2]:
        return "BULLISH"
    if h[-1] < h[-2] and l[-1] < l[-2]:
        return "BEARISH"
    return "SIDEWAYS"


# ---------- ICC ----------
def indication(df, swings):
    """Latest 4H close that broke a confirmed swing."""
    close, found = df["Close"].values, None
    for i in range(1, len(df)):
        known = [s for s in swings if s["position"] + 2 < i]
        for kind, side, d in (("HIGH", "BUY", 1), ("LOW", "SELL", -1)):
            lv = [s["price"] for s in known if s["type"] == kind]
            op = [s["price"] for s in known if s["type"] != kind]
            if lv and op and d*(close[i] - lv[-1]) > 0 >= d*(close[i-1] - lv[-1]):
                found = {"side": side, "level": lv[-1], "invalid": op[-1],
                         "time": df.index[i] + pd.Timedelta("4h")}
    return found


def continuation(df, ind):
    """1H pullback, then a fresh close back through 1H structure."""
    if not ind:
        return None
    start = int(df.index.searchsorted(ind["time"]))
    df = df.iloc[start:]
    if len(df) < 6:
        return None
    buy = ind["side"] == "BUY"
    d = 1 if buy else -1
    ext = df["High"] if buy else df["Low"]
    pull = df["Low"] if buy else df["High"]
    if (d*(pull - ind["invalid"]) < 0).any():
        return None                      # setup failed
    kind = "HIGH" if buy else "LOW"
    pts = [s for s in find_swings(df) if s["type"] == kind]
    if not pts:
        return None
    p, level = pts[-1]["position"], pts[-1]["price"]
    before = ext.iloc[:p]
    if before.empty or d*((before.max() if buy else before.min()) - level) <= 0:
        return None                      # no correction yet
    peak = int(before.values.argmax() if buy else before.values.argmin())
    c = df["Close"]
    if not d*(c.iloc[-1] - level) > 0 >= d*(c.iloc[-2] - level):
        return None                      # no fresh break
    sl = float(pull.iloc[peak:].min() if buy else pull.iloc[peak:].max())
    return {"signal": ind["side"], "entry": float(c.iloc[-1]), "extreme": sl,
            "correction_start": start + peak}


def h4_stop(h4, h1, side, buffer=1.0):
    """SL beyond the recent 4H swing low (buy) or high (sell)."""
    buy = side == "BUY"
    col, kind = ("Low", "LOW") if buy else ("High", "HIGH")
    pts = [s for s in find_swings(h4) if s["type"] == kind]
    if not pts:
        return None
    start = h4.index[pts[-1]["position"]]
    # include anything since that swing, so the stop is never inside price
    prices = pd.concat([h4[col][h4.index >= start], h1[col][h1.index >= start]])
    return float(prices.min() - buffer if buy else prices.max() + buffer)


# ---------- ORDER FLOW PROXIES (estimates from candles) ----------
def volume_profile(m5):
    lo = math.floor(m5["Low"].min() / BIN)
    hi = math.floor(m5["High"].max() / BIN)
    vol = np.zeros(hi - lo + 1)
    for low, high, v in zip(m5["Low"], m5["High"], m5["Volume"]):
        a, b = math.floor(low / BIN) - lo, math.floor(high / BIN) - lo
        vol[a:b+1] += v / (b - a + 1)
    s = pd.Series(vol).rolling(5, center=True, min_periods=1).mean()
    peak = (s == s.rolling(7, center=True, min_periods=1).max()) & (s >= s.quantile(0.7))
    dip = (s == s.rolling(7, center=True, min_periods=1).min()) & (s <= s.quantile(0.3))
    price = lambda mask: [(lo + i + 0.5) * BIN for i in s.index[mask]]
    return price(peak), price(dip)


def session_vwap(m5):
    # the gold futures day starts at 18:00 New York time
    day = (m5.index.tz_convert("America/New_York") + pd.Timedelta("6h")).date
    s = m5[day == day[-1]]
    typical = (s["High"] + s["Low"] + s["Close"]) / 3
    total = s["Volume"].sum()
    return float((typical * s["Volume"]).sum() / total) if total else None


def confluences(h1, m5, sig):
    buy = sig["signal"] == "BUY"
    d = 1 if buy else -1
    avg = h1["Volume"].rolling(20).mean().shift(1)
    rng = (h1["High"] - h1["Low"]).replace(0, np.nan)

    last = h1.iloc[-1]
    clv = ((last.Close - last.Low) - (last.High - last.Close)) / rng.iloc[-1]
    vwap = session_vwap(m5)
    hvn, lvn = volume_profile(m5)
    at_node = any(abs(sig["extreme"] - x) <= NEAR for x in hvn + lvn)

    # absorption: heavy volume, small body, rejection wick at the correction extreme
    wick = (h1[["Open", "Close"]].min(axis=1) - h1["Low"] if buy
            else h1["High"] - h1[["Open", "Close"]].max(axis=1))
    extreme = h1["Low"] if buy else h1["High"]
    absorb = ((h1["Volume"] >= 1.5 * avg)
              & ((h1["Close"] - h1["Open"]).abs() <= 0.35 * rng)
              & (wick >= 0.4 * rng)
              & ((extreme - sig["extreme"]).abs() <= NEAR))

    return {
        "Volume spike on break": bool(last.Volume >= 1.5 * avg.iloc[-1]),
        "Estimated delta agrees": bool(d * clv > 0.2),
        "Right side of VWAP": vwap is not None and d * (last.Close - vwap) > 0,
        "Correction at HVN/LVN": at_node,
        "Absorption at correction": bool(absorb.iloc[sig["correction_start"]:].any()),
    }


def lot_size(balance, risk_pct, entry, sl):
    dist = abs(entry - sl)
    if dist == 0:
        return 0.0
    # 1 lot = 100 oz; round DOWN so risk is never exceeded
    return math.floor(balance * risk_pct / 100 / (dist * 100) * 100) / 100


# ---------- UI ----------
st.title("💛 Aurum")
st.caption("Gold ICC signal bot - signals only, places no trades")

balance = st.number_input("Account Balance ($)", min_value=0.0, value=1000.0, step=100.0)
risk = st.slider("Risk %", 0.25, 5.0, 1.0, 0.25)
st.button("Refresh")

try:
    d1, h4, h1, m5 = get_data()
    if min(len(d1), len(h4), len(h1), len(m5)) < 30:
        raise ValueError("not enough candles")
except Exception as e:
    st.error(f"Could not load price data: {e}")
    st.stop()

bias = daily_bias(find_swings(d1))
ind = indication(h4, find_swings(h4))
sig = continuation(h1, ind)
if sig:
    sig["sl"] = h4_stop(h4, h1, sig["signal"])
    if sig["sl"] is None:
        sig = None

col1, col2 = st.columns(2)
col1.metric("Daily Bias", bias)
col2.metric("Signal", sig["signal"] if sig else "WAIT")
st.caption(f"Last closed 1H candle opened {h1.index[-1]:%d %b %H:%M} UTC")

st.subheader("4H Indication")
if ind:
    st.write(f"{ind['side']}: broke {ind['level']:.2f}, invalid beyond {ind['invalid']:.2f}")
else:
    st.write("None")

if sig:
    dist = abs(sig["entry"] - sig["sl"])
    side = "BELOW" if sig["signal"] == "BUY" else "ABOVE"
    st.success(f"{sig['signal']} signal")
    # GC=F differs from spot, so shift the levels to the broker's price
    broker = st.number_input("Your broker's XAUUSD price now", min_value=0.0,
                             value=float(round(sig["entry"], 2)), step=0.1)
    offset = broker - sig["entry"]
    st.write(f"Entry: {broker:.2f}")
    st.write(f"Stop loss: {sig['sl'] + offset:.2f} ({side} entry, past the recent 4H swing)")
    st.write(f"Stop distance: ${dist:.2f}")
    lot = lot_size(balance, risk, sig["entry"], sig["sl"])
    if lot >= 0.01:
        st.write(f"Lot size: {lot:.2f} (risks about ${lot * dist * 100:.2f})")
    else:
        st.warning(f"No trade: 0.01 lot would risk ${dist:.2f}, more than your limit.")
    checks = confluences(h1, m5, sig)
    st.subheader(f"Confluence score: {sum(checks.values())}/5")
    for name, ok in checks.items():
        st.write(("✅ " if ok else "❌ ") + name)
else:
    st.info("No setup right now - waiting ⏳")

st.caption("Order flow checks are estimates from candle data. Live execution: OFF 🔒")
