from __future__ import annotations

import contextlib
import logging
import os
import warnings
from datetime import datetime, timedelta, timezone

import pandas as pd

from data.download import OHLCVProvider

logger = logging.getLogger(__name__)

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

try:
    import yfinance as yf
    _YFINANCE_AVAILABLE = True
except ImportError:
    _YFINANCE_AVAILABLE = False


INTERVAL_MAP = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "60m",
    "1d": "1d",
    "1wk": "1wk",
}


class YahooProvider(OHLCVProvider):
    def __init__(self) -> None:
        if not _YFINANCE_AVAILABLE:
            raise ImportError("yfinance is required. Install: pip install yfinance")

    def fetch(
        self,
        symbol: str,
        interval: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 5000,
    ) -> pd.DataFrame:
        yf_interval = INTERVAL_MAP.get(interval)
        if yf_interval is None:
            raise ValueError(f"Unsupported interval: {interval}. Use: {list(INTERVAL_MAP)}")

        if end is None:
            end = datetime.now(timezone.utc)
        if start is None:
            start = end - timedelta(days=limit * self._interval_to_days(interval))

        ticker = yf.Ticker(symbol)
        with open(os.devnull, "w") as devnull, contextlib.redirect_stderr(devnull):
            df = ticker.history(
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                interval=yf_interval,
            )

        if df.empty:
            # Today's intraday data may not be available yet — not an error
            if end and end.date() == datetime.now(timezone.utc).date() and interval != "1d":
                return df
            raise RuntimeError(f"No data returned from Yahoo for {symbol}/{interval}")

        df = df.reset_index()
        rename = {
            "Datetime": "timestamp",
            "Date": "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
        df = df.rename(columns={c: rename.get(c, c) for c in df.columns})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["symbol"] = symbol
        df = df[["timestamp", "symbol", "open", "high", "low", "close", "volume"]]
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    @staticmethod
    def _interval_to_days(interval: str) -> float:
        mapping = {
            "1m": 1 / 1440,
            "5m": 5 / 1440,
            "15m": 15 / 1440,
            "30m": 0.5 / 24,
            "1h": 1 / 24,
            "1d": 1,
            "1wk": 7,
        }
        return mapping.get(interval, 1 / 24)
