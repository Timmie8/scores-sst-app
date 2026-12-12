import os, time, threading
from datetime import datetime, timedelta, timezone
from flask import Flask, jsonify, render_template, request
import yfinance as yf
import pandas as pd
import numpy as np

app = Flask(__name__)
CACHE_TTL = int(os.getenv("CACHE_TTL", "300"))
MAX_SCAN = int(os.getenv("MAX_SCAN", "120"))
_cache, _lock = {}, threading.Lock()

FALLBACK_UNIVERSE = """
AAPL MSFT NVDA AMZN GOOGL GOOG META AVGO TSLA BRK-B JPM WMT LLY V XOM ORCL MA COST NFLX
JNJ ABBV PG HD BAC KO CRM CVX AMD MRK UNH PEP TMO CSCO ACN MCD LIN ADBE DIS WFC ABT
QCOM GE CAT IBM INTU TXN NOW AMAT PM GS ISRG RTX MU BKNG SPGI LOW HON PFE PLTR PANW
UBER COP ANET ADI SYK C EG FDX UPS DE NEE SCHW BLK LRCX KLAC SNPS CDNS CRWD SHOP
ARM SMCI COIN HOOD SOFI RBLX NET DDOG MDB SNOW ROKU SQ PYPL AFRM DKNG CVNA APP
IONQ QBTS RGTI QUBT ASTS RKLB LUNR OKLO SMR CEG VST CCJ UUUU MP FCX NEM
TGT CVS BMY GILD REGN AMGN ISRG DHR MDT BSX SYK ZTS EW PODD DXCM
F SLB HAL OXY EOG MPC PSX VLO CTRA KMI WMB
CARR ETN PHROP ROP TT MMM EMR ITW FAST URI PWR JCI
ADP PAYX CHTR CMCSA T VZ TMUS TTD SPOT
""".split()

def cache_get(key):
    with _lock:
        item = _cache.get(key)
        if item and time.time() - item[0] < CACHE_TTL:
            return item[1]
    return None

def cache_set(key, value):
    with _lock:
        _cache[key] = (time.time(), value)

def clean_symbol(s):
    s = str(s or "").strip().upper().replace(".", "-")
    return "".join(ch for ch in s if ch.isalnum() or ch == "-")[:15]

def universe():
    cached = cache_get("universe")
    if cached:
        return cached
    symbols = set(FALLBACK_UNIVERSE)
    # S&P 500 constituents provide broad coverage; fallback keeps the app usable offline.
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        if tables and "Symbol" in tables[0].columns:
            symbols.update(clean_symbol(x) for x in tables[0]["Symbol"].tolist())
    except Exception:
        pass
    result = sorted(x for x in symbols if x)
    cache_set("universe", result)
    return result

def safe_float(v):
    try:
        if v is None or pd.isna(v): return None
        return float(v)
    except Exception:
        return None

def rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100/(1+rs)
    out = out.mask((loss == 0) & (gain > 0), 100)
    out = out.mask((gain == 0) & (loss > 0), 0)
    return out

def analyze_frame(symbol, hist, info=None):
    info = info or {}
    if hist is None or hist.empty or len(hist) < 60:
        raise ValueError("Insufficient price history")
    h = hist.copy()
    close = pd.to_numeric(h["Close"], errors="coerce").dropna()
    h = h.loc[close.index]
    close = h["Close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    rsi = rsi_series(close)
    prev = close.shift(1)
    tr = pd.concat([(h["High"]-h["Low"]), (h["High"]-prev).abs(), (h["Low"]-prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    volavg = h["Volume"].rolling(20).mean()
    last = float(close.iloc[-1])
    e20, e50, e200 = [safe_float(x.iloc[-1]) for x in (ema20, ema50, ema200)]
    rv = safe_float(h["Volume"].iloc[-1] / volavg.iloc[-1]) if safe_float(volavg.iloc[-1]) else None
    r = safe_float(rsi.iloc[-1])
    a = safe_float(atr.iloc[-1])
    ret5 = safe_float((close.iloc[-1]/close.iloc[-6]-1)*100) if len(close)>5 else None
    ret20 = safe_float((close.iloc[-1]/close.iloc[-21]-1)*100) if len(close)>20 else None
    ret60 = safe_float((close.iloc[-1]/close.iloc[-61]-1)*100) if len(close)>60 else None

    # Technical score 0-100: trend, momentum, RSI regime and relative volume.
    tech = 50
    tech += 12 if e20 and last > e20 else -8
    tech += 12 if e20 and e50 and e20 > e50 else -8
    tech += 10 if e50 and e200 and e50 > e200 else (-5 if e200 else 0)
    tech += 8 if r is not None and 50 <= r <= 68 else (2 if r is not None and 45 <= r < 50 else (-6 if r and r > 75 else -5 if r < 40 else 0))
    tech += 8 if ret5 is not None and ret5 > 0 else -5
    tech += 6 if ret20 is not None and ret20 > 0 else -4
    tech += 5 if rv is not None and rv >= 1.2 else 0
    tech = int(np.clip(round(tech), 0, 100))

    swing = 50
    swing += 15 if last > e20 else -10
    swing += 15 if e20 and e50 and e20 > e50 else -10
    swing += 12 if ret5 is not None and ret5 > 0 else -6
    swing += 10 if ret20 is not None and ret20 > 0 else -6
    swing += 8 if r is not None and 50 <= r <= 68 else (-5 if r and r > 75 else 0)
    swing += 5 if rv is not None and rv >= 1.0 else 0
    swing = int(np.clip(round(swing), 0, 100))

    # Fundamentals are optional: never fabricate a score if Yahoo does not provide fields.
    parts = []
    for key, fn in [
        ("revenueGrowth", lambda x: np.clip(50 + x*100, 0, 100)),
        ("earningsGrowth", lambda x: np.clip(50 + x*80, 0, 100)),
        ("grossMargins", lambda x: np.clip(x*100, 0, 100)),
        ("operatingMargins", lambda x: np.clip(50 + x*100, 0, 100)),
        ("returnOnEquity", lambda x: np.clip(50 + x*50, 0, 100)),
        ("currentRatio", lambda x: np.clip(x*25, 0, 100)),
    ]:
        v = safe_float(info.get(key))
        if v is not None: parts.append(float(fn(v)))
    fundamental = round(float(np.mean(parts))) if parts else None
    total = round(tech*.30 + swing*.70) if fundamental is None else round(tech*.30 + swing*.50 + fundamental*.20)
    if total >= 80 and swing >= 75 and last > e20 > e50: signal = "STRONG BUY"
    elif total >= 60 and swing >= 60: signal = "BULLISH"
    elif total >= 40: signal = "NEUTRAL"
    elif total >= 20: signal = "BEARISH"
    else: signal = "STRONG BEARISH"
    prev_close = safe_float(close.iloc[-2]) if len(close)>1 else None
    day_change = ((last/prev_close)-1)*100 if prev_close else None
    return {
        "ticker": symbol, "company": info.get("shortName") or info.get("longName") or symbol,
        "sector": info.get("sector") or "Unknown", "industry": info.get("industry") or "",
        "price": last, "change": day_change, "technical": tech, "swing": swing,
        "fundamental": fundamental, "score": total, "signal": signal, "rsi": r,
        "ema20": e20, "ema50": e50, "ema200": e200, "atr": a, "relvol": rv,
        "ret5": ret5, "ret20": ret20, "ret60": ret60,
        "volume": safe_float(h["Volume"].iloc[-1]),
        "updated": str(h.index[-1].date()),
        "target": last + 3*a if a else None, "stop": last - 1.5*a if a else None,
        "history": [{"time": int(pd.Timestamp(idx).timestamp()), "open": safe_float(row["Open"]),
                     "high": safe_float(row["High"]), "low": safe_float(row["Low"]),
                     "close": safe_float(row["Close"]), "volume": safe_float(row["Volume"])}
                    for idx, row in h.tail(260).iterrows()]
    }

def download_history(symbol, period="1y", interval="1d"):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True,
                     progress=False, threads=False, group_by="ticker")
    if df is None or df.empty: raise ValueError("Yahoo Finance returned no price history")
    if isinstance(df.columns, pd.MultiIndex):
        if symbol in df.columns.get_level_values(0):
            df = df[symbol]
        else:
            df.columns = df.columns.get_level_values(-1)
    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open","High","Low","Close","Volume"]
    if not all(c in df.columns for c in needed): raise ValueError("Unexpected Yahoo Finance data format")
    return df[needed].dropna(subset=["Close"])

def get_stock(symbol, period="1y"):
    symbol = clean_symbol(symbol)
    key = f"stock:{symbol}:{period}"
    cached = cache_get(key)
    if cached: return cached
    hist = download_history(symbol, period=period)
    info = {}
    try: info = yf.Ticker(symbol).get_info() or {}
    except Exception: pass
    result = analyze_frame(symbol, hist, info)
    cache_set(key, result)
    return result

@app.route("/")
def home():
    return render_template("index.html")

@app.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "SST StockScores", "data": "Yahoo Finance via yfinance", "timestamp": datetime.now(timezone.utc).isoformat()})

@app.get("/api/universe")
def api_universe():
    return jsonify({"count": len(universe()), "symbols": universe()})

@app.get("/api/stock/<symbol>")
def api_stock(symbol):
    try:
        period = request.args.get("period", "1y")
        if period not in ("3mo","6mo","1y","2y","5y"): period = "1y"
        return jsonify(get_stock(symbol, period))
    except Exception as e:
        return jsonify({"error": str(e)}), 502

@app.get("/api/scan")
def api_scan():
    raw = request.args.get("symbols", "")
    limit = min(max(int(request.args.get("limit", MAX_SCAN)), 1), MAX_SCAN)
    if raw.strip():
        symbols = list(dict.fromkeys(clean_symbol(x) for x in raw.replace("\n",",").split(",") if clean_symbol(x)))
    else:
        symbols = universe()
    symbols = symbols[:limit]
    results, errors = [], []
    for i, symbol in enumerate(symbols):
        try:
            # Scanner mode uses price history only; this avoids hundreds of slow fundamentals calls.
            key = f"scan:{symbol}"
            item = cache_get(key)
            if item is None:
                hist = download_history(symbol, "1y")
                item = analyze_frame(symbol, hist, {})
                cache_set(key, item)
            results.append({k:v for k,v in item.items() if k != "history"})
        except Exception as e:
            errors.append({"ticker": symbol, "error": str(e)[:160]})
    results.sort(key=lambda x: x["score"], reverse=True)
    return jsonify({"results": results, "errors": errors, "scanned": len(symbols),
                    "successful": len(results), "universe_count": len(universe()),
                    "updated": datetime.now(timezone.utc).isoformat(),
                    "note": "Yahoo Finance data can be delayed, rate-limited or unavailable. Scanner fundamentals are not included in bulk mode."})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
