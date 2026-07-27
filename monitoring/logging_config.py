"""Centralized logging configuration for the trading platform."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def setup_logging(
    run_dir: Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure root logger with console and optional file handlers.

    Parameters
    ----------
    run_dir:
        If provided, a ``run.log`` file handler is added under this directory.
    level:
        Minimum log level for all handlers.

    Returns
    -------
    logging.Logger
        The configured root logger.
    """
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    root.addHandler(console)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        root.addHandler(fh)

    # Always ensure logs directory exists for paper trading logs
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    pf = logging.FileHandler(logs_dir / "paper_trading.log", encoding="utf-8")
    pf.setLevel(logging.INFO)
    pf.setFormatter(formatter)
    root.addHandler(pf)

    return root
