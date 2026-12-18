"""Hàm tiện ích sinh dữ liệu giả lập dùng chung cho các file test."""
from datetime import date

import numpy as np
import pandas as pd

START_DATE = date(2025, 1, 1)


def make_prices(n_days=260, start=100.0, drift=0.0005, vol=0.02, seed=0):
    """Chuỗi giá ngẫu nhiên nhưng cố định (cùng seed -> cùng kết quả)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, vol, n_days)
    prices = start * np.cumprod(1 + returns)
    return np.round(prices, 2).tolist()


def make_series(prices):
    idx = pd.date_range(START_DATE, periods=len(prices), freq="D")
    return pd.Series(prices, index=idx, dtype=float)


def sample_analytics(rsi=55.0, bullish=True, ret=0.1, sharpe=1.0, vol=0.2, dd=-0.1):
    """Một bản ghi analytics đúng định dạng output của StockAnalyticsService."""
    return {
        "performance": {"total_return_1y": ret, "cumulative_returns": {}},
        "trend_indicators": {
            "sma_20": 100.0,
            "sma_50": 98.0,
            "rsi_14": rsi,
            "rsi_status": "NEUTRAL",
            "macd": {"macd_line": 0.5, "signal_line": 0.3, "histogram": 0.2, "is_bullish": bullish},
        },
        "risk_metrics": {"annual_volatility": vol, "max_drawdown": dd, "sharpe_ratio": sharpe, "beta": 1.0},
    }
