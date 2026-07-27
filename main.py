"""Root entry point for the trading AI platform.

Usage:
    # Backtesting mode
    python main.py --config configs/default.toml
    python main.py --config configs/default.toml --source binance --symbol BTCUSDT --interval 1h

    # Paper trading mode (continuous)
    python main.py --paper --config configs/paper_trading.toml --symbol AAPL

    # Retrain model
    python main.py --retrain --config configs/paper_trading.toml

    # Prediction stats
    python main.py --stats
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from monitoring.logging_config import setup_logging
from pipelines.baseline_pipeline import load_config, print_summary, run_pipeline

logger = logging.getLogger(__name__)


def _load_dotenv(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and not os.environ.get(key):
                os.environ[key] = value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trading AI — Backtest, Paper Trade, or Retrain",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to TOML configuration file",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Data source override: 'synthetic', 'binance', 'alpaca', 'yahoo'",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Trading symbol override (e.g. BTCUSDT, AAPL)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=None,
        help="Candle interval override (e.g. 1h, 1d)",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Run in continuous paper trading mode",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retrain the model and exit",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show prediction statistics and exit",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=None,
        help="Paper trading initial capital override",
    )

    args = parser.parse_args()

    # --- Prediction stats mode ---
    if args.stats:
        from data.prediction_tracker import PredictionTracker
        from models.model_registry import ModelRegistry
        tracker = PredictionTracker()
        stats = tracker.get_prediction_stats()

        print("\n=== PREDICTION STATS ===")
        print(f"Total predictions: {stats['total_predictions']}")
        print(f"Resolved:          {stats['resolved']}")
        print(f"Accuracy:          {stats['accuracy']}%")
        print(f"Avg actual return: {stats['avg_actual_return']}%")
        print("========================\n")

        versions = ModelRegistry.list_versions()
        if versions:
            print("=== MODEL VERSIONS ===")
            for v in versions[:10]:
                marker = " <-- active" if v["is_current"] else ""
                print(f"  {v['version_id']}{marker}")
                print(f"    Trained: {v['created_at'][:19]}")
                if v["backtest_sharpe"] is not None:
                    print(f"    Backtest: {v['backtest_trades']} trades, "
                          f"Sharpe {v['backtest_sharpe']:.2f}, "
                          f"Win {v['backtest_win_rate']:.0%}, "
                          f"DD {v['backtest_max_dd']:.2%}")
                live = ModelRegistry.load_live_metrics(v["version_id"])
                if live.get("resolved", 0) > 0:
                    print(f"    Live:     {live['resolved']} resolved, "
                          f"Accuracy {live['accuracy']}%, "
                          f"Avg return {live['avg_actual_return']}%")
            print("=======================\n")

        tracker.close()
        return 0

    # --- Paper trading mode ---
    if args.paper:
        config_path = Path(args.config) if args.config else Path("configs/paper_trading.toml")
        if not config_path.exists():
            print(f"Config not found: {config_path}", file=sys.stderr)
            return 1

        import tomllib
        with open(config_path, "rb") as f:
            config = tomllib.load(f)

        if args.source:
            config.setdefault("data", {})["source"] = args.source
        if args.symbol:
            config.setdefault("data", {})["symbol"] = args.symbol
        if args.interval:
            config.setdefault("data", {})["interval"] = args.interval
        if args.initial_capital is not None:
            config.setdefault("paper_trading", {})["initial_capital"] = args.initial_capital

        setup_logging(run_dir=Path("logs"))

        from execution.paper_runner import PaperRunner
        runner = PaperRunner(config)
        runner.run()
        return 0

    # --- Retrain mode ---
    if args.retrain:
        config_path = Path(args.config) if args.config else Path("configs/paper_trading.toml")
        if not config_path.exists():
            print(f"Config not found: {config_path}", file=sys.stderr)
            return 1

        import tomllib
        with open(config_path, "rb") as f:
            config = tomllib.load(f)

        setup_logging(run_dir=Path("logs"))

        from data.download import get_provider
        from data.storage import StorageManager

        # Load .env file if present
        _load_dotenv()

        data_cfg = config.get("data", {})
        source = args.source or data_cfg.get("source", "yahoo")
        symbol = args.symbol or data_cfg.get("symbol", "AAPL")
        interval = args.interval or data_cfg.get("interval", "1h")

        api_key = os.environ.get("ALPACA_API_KEY", "")
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "")
        if source == "alpaca" and not api_key:
            print("ALPACA_API_KEY not set — falling back to Yahoo for data")
            source = "yahoo"

        provider = get_provider(
            source=source,
            api_key=api_key,
            secret_key=secret_key,
        )

        storage = StorageManager(
            Path(config.get("paths", {}).get("duckdb", "data/processed/trading.duckdb"))
        )

        # If Alpaca data fails (no subscription), fall back to Yahoo
        if source == "alpaca":
            try:
                test = provider.fetch(symbol=symbol, interval=interval, limit=2)
                if test.empty:
                    raise RuntimeError("empty")
            except Exception:
                print("Alpaca data access failed — falling back to Yahoo Finance")
                source = "yahoo"
                provider = get_provider(source="yahoo")

        print(f"Fetching ~7 months of {symbol} data from {source}...")
        df = provider.fetch(
            symbol=symbol,
            interval=interval,
            limit=5000,
        )
        storage.save_dataframe(
            df, storage.TABLE_RAW,
            storage.db_path.parent.parent / "data" / "raw" / "ohlcv_raw.parquet"
        )
        print(f"Fetched {len(df)} rows")
        storage.close()

        from pipelines.auto_trainer import AutoTrainer
        trainer = AutoTrainer(
            db_path=config.get("paths", {}).get("duckdb", "data/processed/trading.duckdb"),
            config=config,
        )
        result = trainer.retrain(force=True)
        print("\n=== RETRAIN RESULT ===")
        if result.get("success"):
            print(f"Deployed:   {result.get('deployed', False)}")
            print(f"Sharpe:     {result.get('sharpe', 0):.4f}")
            print(f"Win Rate:   {result.get('win_rate', 0):.2f}")
            print(f"Trades:     {result.get('trade_count', 0)}")
            print(f"Max DD:     {result.get('max_drawdown', 0):.2%}")
            print(f"Accuracy:   {result.get('accuracy', 0):.2%}")
        else:
            print(f"Failed: {result.get('reason', 'unknown')}")
        print("=======================\n")
        return 0

    # --- Backtesting mode (default) ---
    config_path = Path(args.config) if args.config else Path("configs/default.toml")
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    try:
        cfg = load_config(
            config_path,
            overrides={
                "source": args.source,
                "symbol": args.symbol,
                "interval": args.interval,
            },
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    run_dir = Path(cfg.experiments_path) / run_id
    setup_logging(run_dir=run_dir)

    logger.info("Starting backtest run: %s", run_id)

    try:
        results = run_pipeline(cfg, run_dir)
        print_summary(results)
        return 0
    except Exception:
        logger.exception("Pipeline failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
