from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from data.download import OHLCVProvider
from data.storage import StorageManager

logger = logging.getLogger(__name__)

try:
    import pytz
    ET = pytz.timezone("US/Eastern")
    _TZ_AVAILABLE = True
except ImportError:
    ET = timezone.utc
    _TZ_AVAILABLE = False

US_HOLIDAYS_2025 = {
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-11-27", "2025-12-25",
}


class DataScheduler:
    def __init__(
        self,
        provider: OHLCVProvider,
        storage: StorageManager,
        symbol: str,
        interval: str = "1h",
        market_open_hour: int = 9,
        market_open_minute: int = 30,
        market_close_hour: int = 16,
        market_close_minute: int = 0,
    ) -> None:
        self.provider = provider
        self.storage = storage
        self.symbol = symbol
        self.interval = interval
        self._open = market_open_hour * 60 + market_open_minute
        self._close = market_close_hour * 60 + market_close_minute

    def is_market_open(self, now: datetime | None = None) -> bool:
        if self.interval == "1d":
            return True
        now = now or datetime.now(timezone.utc)
        if not _TZ_AVAILABLE:
            return True
        # Crypto (Binance) and Yahoo trade/fetch 24/7
        provider_name = type(self.provider).__name__
        if provider_name in ("BinanceProvider", "YahooProvider"):
            return True
        now_et = now.astimezone(ET)
        day_minutes = now_et.hour * 60 + now_et.minute
        if now_et.weekday() >= 5:
            return False
        date_str = now_et.strftime("%Y-%m-%d")
        if date_str in US_HOLIDAYS_2025:
            return False
        return self._open <= day_minutes < self._close

    def fetch_latest(self) -> pd.DataFrame:
        try:
            last_ts = self._get_last_timestamp()
            if last_ts is not None:
                start = last_ts + timedelta(seconds=1)
                logger.info("Fetching data since %s", start)
            else:
                start = datetime.now(timezone.utc) - timedelta(days=90)
                logger.info("No existing data — fetching last 90 days")
            df = self.provider.fetch(
                symbol=self.symbol,
                interval=self.interval,
                start=start,
                limit=5000,
            )
            if df.empty:
                logger.info("No new data for %s", self.symbol)
                return df

            # Yahoo truncates to dates — filter out rows before start
            if last_ts is not None:
                before = len(df)
                df = df[df["timestamp"] > last_ts]
                if df.empty:
                    logger.info("No new data for %s (all rows were duplicates)", self.symbol)
                    return df

            if not self.storage.table_exists(self.storage.TABLE_RAW):
                self.storage.conn.execute("""
                    CREATE TABLE IF NOT EXISTS ohlcv_raw (
                        timestamp TIMESTAMP WITH TIME ZONE,
                        symbol VARCHAR,
                        open DOUBLE,
                        high DOUBLE,
                        low DOUBLE,
                        close DOUBLE,
                        volume DOUBLE,
                        UNIQUE (symbol, timestamp)
                    )
                """)
                self.storage.conn.execute(
                    "INSERT INTO ohlcv_raw SELECT * FROM df"
                )
                self._save_parquet()
                logger.info("Added %d candles for %s (initial)", len(df), self.symbol)
            else:
                existing_count = self._get_existing_count()
                self.storage.conn.execute(
                    "INSERT OR REPLACE INTO ohlcv_raw "
                    "SELECT * FROM df"
                )
                new_count = self._get_existing_count()
                added = new_count - existing_count
                if added > 0:
                    self._save_parquet()
                    logger.info("Added %d new candles for %s", added, self.symbol)
                else:
                    logger.info("No new data for %s", self.symbol)
            return df
        except Exception as e:
            logger.error("Failed to fetch latest data: %s", e)
            return pd.DataFrame()

    def _save_parquet(self) -> None:
        try:
            df = self.storage.load_dataframe(self.storage.TABLE_RAW)
            parquet_path = Path("data/raw/ohlcv_raw.parquet")
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(parquet_path, index=False, engine="pyarrow")
        except Exception as e:
            logger.warning("Could not save parquet: %s", e)

    def run_loop(self, interval_seconds: int = 300) -> None:
        logger.info("Starting data scheduler (check every %ds)", interval_seconds)
        while True:
            try:
                if self.is_market_open():
                    self.fetch_latest()
                time.sleep(interval_seconds)
            except KeyboardInterrupt:
                logger.info("Data scheduler stopped")
                break
            except Exception as e:
                logger.error("Scheduler error: %s", e)
                time.sleep(60)

    def _get_last_timestamp(self) -> pd.Timestamp | None:
        try:
            if not self.storage.table_exists(self.storage.TABLE_RAW):
                return None
            result = self.storage.conn.execute(
                f"SELECT MAX(timestamp) FROM {self.storage.TABLE_RAW}"
            ).fetchone()
            if result and result[0]:
                ts = pd.Timestamp(result[0])
                return ts.tz_convert(timezone.utc) if ts.tz else ts.tz_localize(timezone.utc)
            return None
        except Exception as e:
            logger.debug("_get_last_timestamp failed: %s", e)
            return None

    def _get_existing_count(self) -> int:
        try:
            if not self.storage.table_exists(self.storage.TABLE_RAW):
                return 0
            return self.storage.conn.execute(
                f"SELECT COUNT(*) FROM {self.storage.TABLE_RAW}"
            ).fetchone()[0]
        except Exception:
            return 0
