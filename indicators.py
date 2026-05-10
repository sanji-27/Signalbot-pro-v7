"""
core/indicators.py — All technical indicators. Pure numpy, zero pandas.
"""
import numpy as np
from typing import Dict


def safe_div(a, b, default=0.0):
    return a / b if (b and not np.isnan(b) and b != 0) else default

def ema(series, period):
    k = 2.0 / (period + 1)
    result = np.zeros(len(series))
    result[0] = series[0]
    for i in range(1, len(series)):
        result[i] = series[i] * k + result[i-1] * (1 - k)
    return result

def sma(series, period):
    return float(np.mean(series[-min(period, len(series)):]))

def rsi(close, period=14):
    if len(close) < period + 1: return 50.0
    d = np.diff(close)
    g = np.where(d > 0, d, 0.0)
    l = np.where(d < 0, -d, 0.0)
    ag = np.mean(g[-period:]); al = np.mean(l[-period:])
    if al == 0: return 100.0
    return float(100 - 100 / (1 + ag / al))

def macd(close, fast=12, slow=26, signal=9):
    if len(close) < slow + signal:
        return {"line":0.0,"signal":0.0,"hist":0.0}
    ef = ema(close, fast); es = ema(close, slow)
    ml = ef - es; sl = ema(ml, signal)
    return {"line":float(ml[-1]),"signal":float(sl[-1]),"hist":float(ml[-1]-sl[-1])}

def bollinger_bands(close, period=20, std_dev=2.0):
    n = min(period, len(close)); w = close[-n:]
    mid = float(np.mean(w)); std = float(np.std(w)) or 1e-10
    up = mid + std_dev * std; dn = mid - std_dev * std
    p = close[-1]; bw = (up - dn) / (mid or 1e-10)
    pct = (p - dn) / (up - dn) * 100
    return {"upper":up,"lower":dn,"mid":mid,"pct_b":float(np.clip(pct,0,100)),"bw":float(bw),"squeeze":bw<0.015}

def stochastic(high, low, close, k_period=14, d_period=3):
    n = min(k_period, len(close))
    hh = np.max(high[-n:]); ll = np.min(low[-n:])
    k = safe_div(close[-1]-ll, hh-ll, 0.5)*100
    kv = []
    for i in range(d_period):
        idx = len(close)-d_period+i
        if idx >= n:
            h_ = np.max(high[max(0,idx-n+1):idx+1])
            l_ = np.min(low[max(0,idx-n+1):idx+1])
            kv.append(safe_div(close[idx]-l_, h_-l_, 0.5)*100)
    d = float(np.mean(kv)) if kv else k
    return {"k":float(np.clip(k,0,100)),"d":float(np.clip(d,0,100))}

def atr(high, low, close, period=14):
    if len(close) < 2: return float(np.mean(high-low))
    tr = np.maximum(high[1:]-low[1:],
         np.maximum(np.abs(high[1:]-close[:-1]), np.abs(low[1:]-close[:-1])))
    return float(np.mean(tr[-period:]))

def adx(high, low, close, period=14):
    if len(close) < period+1: return {"adx":0.0,"pdi":0.0,"ndi":0.0}
    tr_l=[]; pdm_l=[]; ndm_l=[]
    for i in range(1, len(close)):
        tr_l.append(max(high[i]-low[i],abs(high[i]-close[i-1]),abs(low[i]-close[i-1])))
        u=high[i]-high[i-1]; d=low[i-1]-low[i]
        pdm_l.append(u if u>d and u>0 else 0.0)
        ndm_l.append(d if d>u and d>0 else 0.0)
    atr_v = np.mean(tr_l[-period:]) or 1e-10
    pdi = float(np.mean(pdm_l[-period:])/atr_v*100)
    ndi = float(np.mean(ndm_l[-period:])/atr_v*100)
    dx  = abs(pdi-ndi)/(pdi+ndi or 1e-10)*100
    return {"adx":float(dx),"pdi":pdi,"ndi":ndi}

def ichimoku(high, low):
    def mid(h,l,n): n=min(n,len(h)); return (np.max(h[-n:])+np.min(l[-n:]))/2
    t=mid(high,low,9); k=mid(high,low,26)
    sa=(t+k)/2; sb=mid(high,low,52)
    return {"tenkan":float(t),"kijun":float(k),"senkou_a":float(sa),"senkou_b":float(sb),
            "cloud_top":float(max(sa,sb)),"cloud_bot":float(min(sa,sb))}

def williams_r(high, low, close, period=14):
    n=min(period,len(close)); hh=np.max(high[-n:]); ll=np.min(low[-n:])
    return float(-safe_div(hh-close[-1], hh-ll, 0.5)*100)

def cci(high, low, close, period=20):
    n=min(period,len(close)); tp=(high[-n:]+low[-n:]+close[-n:])/3
    m=np.mean(tp); md=np.mean(np.abs(tp-m)) or 1e-10
    return float((tp[-1]-m)/(0.015*md))

def vwap(high, low, close, volume, period=20):
    n=min(period,len(close)); tp=(high[-n:]+low[-n:]+close[-n:])/3; v=volume[-n:]
    tv=np.sum(v) or 1e-10; return float(np.sum(tp*v)/tv)

def ema_ribbon(close):
    return {f"e{p}": float(ema(close, min(p,len(close)))[-1]) for p in [8,13,21,55,200]}

def volatility_score(atr_val, price):
    return safe_div(atr_val, price, 0.0)*100

# ── Heikin-Ashi (pure numpy) ───────────────────────────────────────────────

def heikin_ashi(data: dict) -> dict:
    """Convert OHLCV dict to Heikin-Ashi dict. No pandas."""
    o = data["open"]; h = data["high"]; l = data["low"]; c = data["close"]
    v = data.get("volume", np.ones(len(c)))
    n = len(c)
    ha_c = (o + h + l + c) / 4
    ha_o = np.zeros(n)
    ha_o[0] = (o[0] + c[0]) / 2
    for i in range(1, n):
        ha_o[i] = (ha_o[i-1] + ha_c[i-1]) / 2
    ha_h = np.maximum(h, np.maximum(ha_o, ha_c))
    ha_l = np.minimum(l, np.minimum(ha_o, ha_c))
    rng  = np.where(ha_h - ha_l > 0, ha_h - ha_l, 1e-9)
    green     = ha_c >= ha_o
    no_upper  = (ha_h - np.maximum(ha_o, ha_c)) / rng < 0.05
    no_lower  = (np.minimum(ha_o, ha_c) - ha_l)  / rng < 0.05
    return {"open":ha_o,"high":ha_h,"low":ha_l,"close":ha_c,"volume":v,
            "green":green,"no_upper_wick":no_upper,"no_lower_wick":no_lower}

def ha_stats(ha: dict) -> dict:
    n = len(ha["close"])
    if n < 3:
        return {"bull":True,"count":1,"changed":False,"strong":False,
                "no_upper_wick":False,"no_lower_wick":False}
    green = ha["green"]
    last_green = bool(green[-1]); prev_green = bool(green[-2])
    changed = last_green != prev_green
    count = 1
    for i in range(n-2, -1, -1):
        if green[i] == last_green: count += 1
        else: break
    strong = changed and (
        (last_green and bool(ha["no_lower_wick"][-1])) or
        (not last_green and bool(ha["no_upper_wick"][-1]))
    )
    return {"bull":last_green,"count":count,"changed":changed,"strong":strong,
            "no_upper_wick":bool(ha["no_upper_wick"][-1]),
            "no_lower_wick":bool(ha["no_lower_wick"][-1])}

def support_resistance(high, low, close, period=20):
    n=min(period,len(close)); res=float(np.max(high[-n:])); sup=float(np.min(low[-n:]))
    p=float(close[-1]); rng=res-sup or 1
    return {"support":sup,"resistance":res,"mid":(res+sup)/2,
            "near_support":(p-sup)/rng<0.15,"near_resistance":(res-p)/rng<0.15}
