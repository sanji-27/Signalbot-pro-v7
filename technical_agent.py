"""
agents/technical_agent.py — Technical Analyst Agent
Works with plain numpy dicts (no pandas). 
"""
import logging
import numpy as np
from typing import Dict, Optional
from core import indicators as ind

logger = logging.getLogger(__name__)


class TechnicalAgent:
    def __init__(self):
        self.name = "TechnicalAgent"
        self.status = "idle"
        self.last_analysis = None

    def run(self, data: dict, data_confirm: Optional[dict] = None) -> Dict:
        self.status = "running"
        if data is None or len(data.get("close", [])) < 50:
            self.status = "error"
            return {"error": "insufficient_data"}
        try:
            close  = data["close"]
            high   = data["high"]
            low    = data["low"]
            volume = data.get("volume", np.ones(len(close)))

            ha     = ind.heikin_ashi(data)
            ha_st  = ind.ha_stats(ha)
            hc     = ha["close"]; hh = ha["high"]; hl = ha["low"]

            rsi_v   = ind.rsi(hc)
            macd_v  = ind.macd(hc)
            bb_v    = ind.bollinger_bands(hc)
            stoch_v = ind.stochastic(hh, hl, hc)
            atr_v   = ind.atr(hh, hl, hc)
            adx_v   = ind.adx(hh, hl, hc)
            ich_v   = ind.ichimoku(hh, hl)
            wr_v    = ind.williams_r(hh, hl, hc)
            cci_v   = ind.cci(hh, hl, hc)
            vwap_v  = ind.vwap(hh, hl, hc, volume)
            ribbon  = ind.ema_ribbon(hc)
            sr_v    = ind.support_resistance(hh, hl, hc)
            vol_s   = ind.volatility_score(atr_v, float(close[-1]))

            confirm_direction = 0
            if data_confirm and len(data_confirm.get("close", [])) >= 30:
                try:
                    ha2    = ind.heikin_ashi(data_confirm)
                    ha2_st = ind.ha_stats(ha2)
                    macd2  = ind.macd(ha2["close"])
                    rib2   = ind.ema_ribbon(ha2["close"])
                    votes  = sum([
                        1 if ha2_st["bull"] else -1,
                        1 if macd2["hist"] > 0 else -1,
                        1 if rib2["e8"] > rib2["e21"] else -1,
                    ])
                    confirm_direction = 1 if votes > 0 else (-1 if votes < 0 else 0)
                except Exception: pass

            result = {
                "price": float(close[-1]),
                "ha": ha_st, "rsi": rsi_v, "macd": macd_v,
                "bb": bb_v, "stoch": stoch_v, "atr": atr_v,
                "adx": adx_v, "ichimoku": ich_v, "williams_r": wr_v,
                "cci": cci_v, "vwap": vwap_v, "ribbon": ribbon,
                "sr": sr_v, "vol_score": vol_s,
                "confirm_direction": confirm_direction,
                "bars": len(close),
            }
            self.status = "done"
            self.last_analysis = result
            logger.debug("TechnicalAgent: RSI=%.1f MACD=%.5f ADX=%.1f",
                         rsi_v, macd_v["hist"], adx_v["adx"])
            return result
        except Exception as e:
            logger.error("TechnicalAgent error: %s", e, exc_info=True)
            self.status = "error"
            return {"error": str(e)}
