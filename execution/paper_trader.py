from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from execution.risk_manager import RiskManager, RiskLimits

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    symbol: str
    entry_price: float
    quantity: int
    entry_time: datetime
    stop_loss: float
    take_profit: float
    prediction_probability: float
    entry_reason: str
    features_at_entry: dict[str, float] = field(default_factory=dict)


@dataclass
class PaperTrade:
    symbol: str
    entry_price: float
    exit_price: float
    quantity: int
    entry_time: datetime
    exit_time: datetime
    pnl: float
    pnl_pct: float
    exit_reason: str
    prediction_probability: float
    actual_return: float | None = None


class PaperTrader:
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        risk_limits: RiskLimits | None = None,
        log_dir: str = "logs",
    ) -> None:
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.risk = RiskManager(risk_limits or RiskLimits())
        self.risk.peak_equity = initial_capital
        self.risk.current_equity = initial_capital
        self._position: PaperPosition | None = None
        self._trades: list[PaperTrade] = []
        self._equity_curve: list[dict] = []
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_position(self) -> bool:
        return self._position is not None

    @property
    def position(self) -> PaperPosition | None:
        return self._position

    @property
    def equity(self) -> float:
        if self._position is not None:
            return self.cash + self._position.quantity * self._position.entry_price
        return self.cash

    def entry(
        self,
        symbol: str,
        price: float,
        probability: float,
        reason: str,
        atr: float | None = None,
        features: dict[str, float] | None = None,
        timestamp: datetime | None = None,
    ) -> PaperPosition | None:
        can_open, msg = self.risk.can_open_position()
        if not can_open:
            logger.warning("Entry blocked: %s", msg)
            return None

        stop_loss = self.risk.calculate_stop_loss(price, atr)
        take_profit = self.risk.calculate_take_profit(price, stop_loss)
        quantity = self.risk.calculate_position_size(self.cash, price, stop_loss)

        if quantity <= 0:
            logger.warning("Entry skipped: position size is 0 (price=%.2f, sl=%.2f)", price, stop_loss)
            return None

        cost = quantity * price
        if cost > self.cash:
            quantity = int(self.cash / price)
            if quantity <= 0:
                return None
            cost = quantity * price

        self.cash -= cost
        self._position = PaperPosition(
            symbol=symbol,
            entry_price=price,
            quantity=quantity,
            entry_time=timestamp or datetime.now(timezone.utc),
            stop_loss=stop_loss,
            take_profit=take_profit,
            prediction_probability=probability,
            entry_reason=reason,
            features_at_entry=features or {},
        )

        logger.info(
            "\n═══════════════════════════════════════════════════\n"
            "  ENTRY SIGNAL — %s — %s\n"
            "═══════════════════════════════════════════════════\n"
            "  Probability: %.1f%%\n"
            "  Entry Price: $%.2f\n"
            "  Quantity:    %d shares\n"
            "  Invested:    $%.2f\n"
            "  Stop Loss:   $%.2f (%.1f%%)\n"
            "  Take Profit: $%.2f (%.1f%%)\n"
            "  Risk/Reward: 1:%.1f\n"
            "  Reason:      %s\n"
            "═══════════════════════════════════════════════════",
            symbol,
            timestamp or datetime.now(timezone.utc),
            probability * 100,
            price,
            quantity,
            cost,
            stop_loss,
            (price - stop_loss) / price * 100,
            take_profit,
            (take_profit - price) / price * 100,
            (take_profit - price) / (price - stop_loss),
            reason,
        )

        self._equity_curve.append({
            "timestamp": str(timestamp or datetime.now(timezone.utc)),
            "type": "entry",
            "equity": self.equity,
            "cash": self.cash,
            "position_value": cost,
            "price": price,
        })

        return self._position

    def exit(
        self,
        price: float,
        reason: str = "signal",
        timestamp: datetime | None = None,
    ) -> PaperTrade | None:
        if self._position is None:
            return None

        pos = self._position
        gross_value = pos.quantity * price
        cost_basis = pos.quantity * pos.entry_price
        pnl = gross_value - cost_basis
        pnl_pct = (price / pos.entry_price - 1) * 100

        self.cash += gross_value
        self.risk.current_equity = self.equity
        self.risk.record_trade_outcome(pnl_pct)

        trade = PaperTrade(
            symbol=pos.symbol,
            entry_price=pos.entry_price,
            exit_price=price,
            quantity=pos.quantity,
            entry_time=pos.entry_time,
            exit_time=timestamp or datetime.now(timezone.utc),
            pnl=round(pnl, 2),
            pnl_pct=round(pnl_pct, 2),
            exit_reason=reason,
            prediction_probability=pos.prediction_probability,
        )
        self._trades.append(trade)

        logger.info(
            "\n═══════════════════════════════════════════════════\n"
            "  EXIT SIGNAL — %s — %s\n"
            "═══════════════════════════════════════════════════\n"
            "  Exit Price:  $%.2f\n"
            "  Entry Price: $%.2f\n"
            "  Quantity:    %d shares\n"
            "  PnL:         %+.2f (%+.2f%%)\n"
            "  Reason:      %s\n"
            "═══════════════════════════════════════════════════\n"
            "  Status:      %s\n"
            "  Cash:        $%.2f\n"
            "  Equity:      $%.2f\n"
            "═══════════════════════════════════════════════════",
            pos.symbol,
            timestamp or datetime.now(timezone.utc),
            price,
            pos.entry_price,
            pos.quantity,
            pnl,
            pnl_pct,
            reason,
            "PROFIT" if pnl >= 0 else "LOSS",
            self.cash,
            self.equity,
        )

        self._equity_curve.append({
            "timestamp": str(timestamp or datetime.now(timezone.utc)),
            "type": "exit",
            "equity": self.equity,
            "cash": self.cash,
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "exit_reason": reason,
        })

        self._position = None

        emergency_stop, reason = self.risk.check_emergency_stop(pnl_pct)
        if emergency_stop:
            logger.warning("EMERGENCY STOP: %s", reason)

        self._save_trade_history()
        return trade

    def check_exit_conditions(
        self,
        current_price: float,
        current_time: datetime | None = None,
    ) -> str | None:
        if self._position is None:
            return None

        if current_price <= self._position.stop_loss:
            return "stop_loss"
        if current_price >= self._position.take_profit:
            return "take_profit"

        emergency, reason = self.risk.check_emergency_stop(
            (current_price / self._position.entry_price - 1) * 100
        )
        if emergency:
            return "emergency_stop"

        return None

    def summary(self) -> dict[str, Any]:
        total_pnl = sum(t.pnl for t in self._trades)
        wins = [t for t in self._trades if t.pnl > 0]
        losses = [t for t in self._trades if t.pnl < 0]
        status = self.risk.get_status()

        return {
            "total_trades": len(self._trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(self._trades) * 100, 1) if self._trades else 0.0,
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl / self.initial_capital * 100, 2) if self.initial_capital else 0.0,
            "initial_capital": self.initial_capital,
            "current_cash": round(self.cash, 2),
            "current_equity": round(self.equity, 2),
            "open_position": self._position is not None,
            **status,
        }

    def _save_trade_history(self) -> None:
        path = self.log_dir / "trade_history.json"
        data = [{
            "symbol": t.symbol,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "quantity": t.quantity,
            "entry_time": str(t.entry_time),
            "exit_time": str(t.exit_time),
            "pnl": t.pnl,
            "pnl_pct": t.pnl_pct,
            "exit_reason": t.exit_reason,
            "prediction_probability": t.prediction_probability,
        } for t in self._trades]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def save_equity_curve(self, path: Path | None = None) -> None:
        path = path or self.log_dir / "equity_curve.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._equity_curve, f, indent=2)
