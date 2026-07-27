"""OHLCV data download with typed provider interface and Binance implementation."""
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------
CANONICAL_COLUMNS = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
OHLCV_DTYPES = {"open": np.float64, "high": np.float64, "low": np.float64,
                "close": np.float64, "volume": np.float64}


class OHLCVProvider(ABC):
    """Typed interface for OHLCV data providers."""

    @abstractmethod
    def fetch(
        self,
        symbol: str,
        interval: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 5000,
    ) -> pd.DataFrame:
        """Fetch OHLCV data and return a canonical DataFrame.

        Parameters
        ----------
        symbol:
            Trading pair symbol (e.g. ``"BTCUSDT"``).
        interval:
            Candle interval string (e.g. ``"1h"``).
        start:
            UTC-aware start timestamp (inclusive). ``None`` means provider default.
        end:
            UTC-aware end timestamp (inclusive). ``None`` means now.
        limit:
            Maximum number of rows to return.

        Returns
        -------
        pd.DataFrame
            Canonical schema with columns: timestamp, symbol, open, high, low, close, volume.
        """


class BinanceProvider(OHLCVProvider):
    """Binance public REST klines provider using urllib (no API key required)."""

    BASE_URL = "https://api.binance.com/api/v3/klines"
    MAX_PER_REQUEST = 1000  # Binance hard limit
    TIMEOUT_SECONDS = 30

    def fetch(
        self,
        symbol: str,
        interval: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 5000,
    ) -> pd.DataFrame:
        """Fetch klines from Binance with automatic pagination."""
        all_rows: list[list[Any]] = []
        remaining = limit

        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": interval,
            "limit": min(remaining, self.MAX_PER_REQUEST),
        }
        if start is not None:
            params["startTime"] = int(start.timestamp() * 1000)
        if end is not None:
            params["endTime"] = int(end.timestamp() * 1000)

        while remaining > 0:
            params["limit"] = min(remaining, self.MAX_PER_REQUEST)
            query = urllib.parse.urlencode(params)
            url = f"{self.BASE_URL}?{query}"

            logger.info("Requesting %s (remaining=%d)", url[:120], remaining)

            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=self.TIMEOUT_SECONDS) as resp:
                    if resp.status != 200:
                        raise RuntimeError(
                            f"Binance returned HTTP {resp.status}"
                        )
                    raw = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raise RuntimeError(
                    f"Binance HTTP error {exc.code}: {exc.reason}"
                ) from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"Network error fetching Binance data: {exc.reason}"
                ) from exc

            if not isinstance(raw, list) or len(raw) == 0:
                logger.warning("Empty response from Binance, stopping pagination.")
                break

            all_rows.extend(raw)
            remaining -= len(raw)

            if len(raw) < min(params["limit"], self.MAX_PER_REQUEST):  # type: ignore[arg-type]
                break  # No more data available

            # Next page starts after the last candle's open time
            last_open_time_ms = int(raw[-1][0])
            params["startTime"] = last_open_time_ms + 1

            # Small delay to be polite
            time.sleep(0.1)

        if not all_rows:
            raise RuntimeError(
                f"No data returned from Binance for {symbol}/{interval}"
            )

        return self._normalize(all_rows, symbol)

    @staticmethod
    def _normalize(raw_klines: list[list[Any]], symbol: str) -> pd.DataFrame:
        """Convert Binance kline arrays to canonical DataFrame."""
        records = []
        for k in raw_klines:
            if len(k) < 7:
                logger.warning("Skipping malformed kline: %s", k)
                continue
            records.append(
                {
                    "timestamp": pd.Timestamp(int(k[0]), unit="ms", tz=timezone.utc),
                    "symbol": symbol,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
            )

        df = pd.DataFrame(records, columns=CANONICAL_COLUMNS)
        for col, dtype in OHLCV_DTYPES.items():
            df[col] = df[col].astype(dtype)

        df = df.sort_values("timestamp").reset_index(drop=True)
        df = df.drop_duplicates(subset=["symbol", "timestamp"], keep="first")
        return df


def get_provider(
    source: str,
    api_key: str = "",
    secret_key: str = "",
) -> OHLCVProvider:
    if source.lower() == "binance":
        return BinanceProvider()
    if source.lower() == "alpaca":
        from data.providers.alpaca_provider import AlpacaProvider
        return AlpacaProvider(api_key=api_key, secret_key=secret_key, paper=True)
    if source.lower() in ("yahoo", "yfinance"):
        from data.providers.yahoo_provider import YahooProvider
        return YahooProvider()
    raise ValueError(
        f"Unknown OHLCV provider: {source!r}. Supported: 'binance', 'alpaca', 'yahoo'"
    )
