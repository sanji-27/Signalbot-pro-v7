"""
agents/data_agent.py — Data Agent
Fetches OHLCV via direct HTTP requests to Yahoo Finance & Binance.
Zero pandas dependency — returns plain numpy arrays.
"""
import logging
import time
import requests
import numpy as np
from typing import Optional, Dict, Tuple
from datetime import datetime
import config

logger = logging.getLogger(__name__)

_cache: Dict[str, Tuple[float, dict]] = {}
CACHE_TTL = 60

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

YF_INTERVAL_MAP = {
    "1m":  ("1m",  "1d"),
    "5m":  ("5m",  "5d"),
    "15m": ("15m", "60d"),
    "30m": ("30m", "60d"),
    "1h":  ("60m", "730d"),
    "4h":  ("60m", "730d"),
}

BINANCE_INTERVAL_MAP = {
    "1m": "1m", "5m": "5m", "15m": "15m",
    "30m": "30m", "1h": "1h", "4h": "4h",
}


def _cache_key(ticker, interval):
    return f"{ticker}_{interval}"

def _from_cache(ticker, interval):
    key = _cache_key(ticker, interval)
    if key in _cache:
        ts, data = _cache[key]
        if time.time() - ts < CACHE_TTL:
            return data
    return None

def _to_cache(ticker, interval, data):
    _cache[_cache_key(ticker, interval)] = (time.time(), data)

def _make_ohlcv(o, h, l, c, v=None):
    o = np.array(o, dtype=float)
    h = np.array(h, dtype=float)
    l = np.array(l, dtype=float)
    c = np.array(c, dtype=float)
    v = np.array(v, dtype=float) if v else np.ones(len(c))
    mask = ~(np.isnan(o)|np.isnan(h)|np.isnan(l)|np.isnan(c))
    return {"open":o[mask],"high":h[mask],"low":l[mask],"close":c[mask],"volume":v[mask]}


def fetch_yahoo(ticker, interval, retries=3):
    cached = _from_cache(ticker, interval)
    if cached and len(cached["close"]) >= 50:
        return cached
    yf_interval, yf_range = YF_INTERVAL_MAP.get(interval, ("15m", "60d"))
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?interval={yf_interval}&range={yf_range}&includePrePost=false")
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            r.raise_for_status()
            js = r.json()
            result = js["chart"]["result"][0]
            q = result["indicators"]["quote"][0]
            o = [x if x else float("nan") for x in q.get("open",  [])]
            h = [x if x else float("nan") for x in q.get("high",  [])]
            l = [x if x else float("nan") for x in q.get("low",   [])]
            c = [x if x else float("nan") for x in q.get("close", [])]
            v = q.get("volume", [])
            data = _make_ohlcv(o, h, l, c, v)
            if len(data["close"]) < 30:
                raise ValueError(f"Only {len(data['close'])} bars")
            _to_cache(ticker, interval, data)
            logger.debug("Yahoo: %s %s -> %d bars", ticker, interval, len(data["close"]))
            return data
        except Exception as e:
            logger.warning("Yahoo attempt %d/%d %s: %s", attempt+1, retries, ticker, e)
            time.sleep(2**attempt)
    return None


def fetch_binance(symbol, interval, limit=200):
    b_int = BINANCE_INTERVAL_MAP.get(interval, "15m")
    cached = _from_cache(symbol, b_int)
    if cached and len(cached["close"]) >= 50:
        return cached
    try:
        r = requests.get("https://api.binance.com/api/v3/klines",
                         params={"symbol":symbol,"interval":b_int,"limit":limit}, timeout=10)
        r.raise_for_status()
        rows = r.json()
        data = _make_ohlcv(
            [float(x[1]) for x in rows], [float(x[2]) for x in rows],
            [float(x[3]) for x in rows], [float(x[4]) for x in rows],
            [float(x[5]) for x in rows]
        )
        _to_cache(symbol, b_int, data)
        return data
    except Exception as e:
        logger.warning("Binance %s %s: %s", symbol, interval, e)
        return None


def fetch_asset(ticker, interval, asset_type="forex"):
    if asset_type == "crypto":
        sym = ticker.replace("-USD","USDT").replace("/","")
        data = fetch_binance(sym, interval)
        if not data or len(data["close"]) < 30:
            data = fetch_yahoo(ticker, interval)
    else:
        data = fetch_yahoo(ticker, interval)
    return data


def fetch_composite(components, interval):
    parts = []
    for ticker, weight in components:
        atype = "crypto" if any(x in ticker for x in ["BTC","ETH","BNB"]) else "forex"
        d = fetch_asset(ticker, interval, atype)
        if d and len(d["close"]) >= 30:
            parts.append((d, weight))
    if not parts:
        return None
    min_len = min(len(p[0]["close"]) for p in parts)
    out = {k: np.zeros(min_len) for k in ["open","high","low","close"]}
    for d, w in parts:
        ref = d["close"][-min_len] or 1.0
        for k in ["open","high","low","close"]:
            out[k] += d[k][-min_len:] / ref * w
    out["volume"] = np.ones(min_len)
    for k in ["open","high","low","close"]:
        out[k] *= 100.0
    return out


class DataAgent:
    def __init__(self):
        self.name = "DataAgent"
        self.status = "idle"
        self.last_fetch = None
        self.error_count = 0

    def run(self, asset_config: Dict, expiry: int) -> Dict:
        self.status = "running"
        result = {"primary":None,"confirm":None,"source":"unknown","bars":0}
        tf_cfg = config.TIMEFRAME_MAP.get(expiry, ("15m","5d","1h"))
        primary_interval, _, confirm_interval = tf_cfg
        try:
            atype  = asset_config.get("type","forex")
            ticker = asset_config.get("ticker","")
            is_comp = atype == "composite"
            if is_comp:
                components = asset_config.get("components",[])
                primary = fetch_composite(components, primary_interval)
                confirm = fetch_composite(components, confirm_interval)
                source  = "composite"
            else:
                primary = fetch_asset(ticker, primary_interval, atype)
                confirm = fetch_asset(ticker, confirm_interval, atype)
                source  = "yahoo" if atype in ("forex","otc") else "binance"
            if primary is None or len(primary["close"]) < 50:
                logger.warning("DataAgent: insufficient data for %s", asset_config.get("symbol"))
                self.status = "error"; self.error_count += 1
                return result
            result.update({"primary":primary,"confirm":confirm,"source":source,"bars":len(primary["close"])})
            self.status = "done"
            self.last_fetch = datetime.utcnow().isoformat()
            self.error_count = 0
        except Exception as e:
            logger.error("DataAgent error %s: %s", asset_config.get("symbol"), e)
            self.status = "error"; self.error_count += 1
        return result
