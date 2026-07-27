from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from data.download import OHLCVProvider

logger = logging.getLogger(__name__)

try:
    from alpaca.data import CryptoHistoricalDataClient, StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    _ALPACA_AVAILABLE = True
except ImportError:
    _ALPACA_AVAILABLE = False


INTERVAL_MAP: dict[str, TimeFrame] = {
    "1m": TimeFrame(1, TimeFrameUnit.Minute),
    "5m": TimeFrame(5, TimeFrameUnit.Minute),
    "15m": TimeFrame(15, TimeFrameUnit.Minute),
    "1h": TimeFrame(1, TimeFrameUnit.Hour),
    "1d": TimeFrame(1, TimeFrameUnit.Day),
}


class AlpacaProvider(OHLCVProvider):
    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        paper: bool = True,
    ) -> None:
        if not _ALPACA_AVAILABLE:
            raise ImportError("alpaca-py is required. Install: pip install alpaca-py")
        self._stock_client = StockHistoricalDataClient(api_key, secret_key)
        self._crypto_client = CryptoHistoricalDataClient(api_key, secret_key)

    def fetch(
        self,
        symbol: str,
        interval: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 5000,
    ) -> pd.DataFrame:
        tf = INTERVAL_MAP.get(interval)
        if tf is None:
            raise ValueError(f"Unsupported interval: {interval}. Use: {list(INTERVAL_MAP)}")

        if end is None:
            end = datetime.now(timezone.utc)
        if start is None:
            start = end - timedelta(days=limit * self._interval_to_days(interval))

        is_crypto = self._is_crypto(symbol)

        try:
            if is_crypto:
                request = CryptoBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=tf,
                    start=start,
                    end=end,
                    limit=min(limit, 10000),
                )
                bars = self._crypto_client.get_crypto_bars(request)
            else:
                request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=tf,
                    start=start,
                    end=end,
                    limit=min(limit, 10000),
                )
                bars = self._stock_client.get_stock_bars(request)

            df = bars.df
            if df is None or df.empty:
                raise RuntimeError(f"No data returned from Alpaca for {symbol}/{interval}")
        except Exception as e:
            raise RuntimeError(f"Alpaca fetch failed for {symbol}/{interval}: {e}") from e

        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index(level=0, drop=True)
        df = df.reset_index()

        rename_map = {}
        for col in df.columns:
            col_lower = col.lower().strip()
            if col_lower in ("open", "high", "low", "close", "volume", "timestamp"):
                rename_map[col] = col_lower
        df = df.rename(columns=rename_map)

        df["symbol"] = symbol
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df[["timestamp", "symbol", "open", "high", "low", "close", "volume"]]
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    @staticmethod
    def _is_crypto(symbol: str) -> bool:
        crypto_symbols = {"BTC", "ETH", "SOL", "ADA", "DOT", "LINK", "AVAX", "MATIC"}
        base = symbol.replace("USDT", "").replace("USD", "")
        return base in crypto_symbols

    @staticmethod
    def _interval_to_days(interval: str) -> float:
        mapping = {
            "1m": 1 / 1440,
            "5m": 5 / 1440,
            "15m": 15 / 1440,
            "1h": 1 / 24,
            "1d": 1,
        }
        return mapping.get(interval, 1 / 24)
