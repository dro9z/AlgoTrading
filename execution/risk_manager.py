from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RiskLimits:
    max_drawdown_pct: float = 10.0
    max_loss_per_trade_pct: float = 2.0
    stop_loss_pct: float = 3.0
    take_profit_pct: float = 6.0
    max_consecutive_losses: int = 5
    cooldown_minutes: int = 60
    emergency_stop_pct: float = 15.0


class RiskManager:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self.consecutive_losses = 0
        self.peak_equity: float = 0.0
        self.current_equity: float = 0.0
        self.trading_paused = False
        self.pause_reason: str = ""
        self._cooldown_until: float = 0.0

    def update_equity(self, equity: float) -> dict[str, float]:
        self.current_equity = equity
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 0.0
        return {
            "equity": equity,
            "peak_equity": self.peak_equity,
            "drawdown_pct": round(drawdown * 100, 2),
        }

    def can_open_position(self) -> tuple[bool, str]:
        import time
        now = time.time()

        if self.trading_paused:
            if now >= self._cooldown_until:
                logger.info("Cooldown expired — resuming trading")
                self.trading_paused = False
                self.pause_reason = ""
            else:
                remaining = int(self._cooldown_until - now)
                return False, f"Trading paused ({remaining}s remaining): {self.pause_reason}"

        drawdown = (self.peak_equity - self.current_equity) / self.peak_equity if self.peak_equity > 0 else 0
        if drawdown >= self.limits.max_drawdown_pct / 100:
            msg = f"Max drawdown reached: {drawdown:.1%} >= {self.limits.max_drawdown_pct}%"
            logger.warning(msg)
            return False, msg

        if self.consecutive_losses >= self.limits.max_consecutive_losses:
            self._start_cooldown()
            return False, f"Consecutive losses {self.consecutive_losses} >= {self.limits.max_consecutive_losses}"

        return True, "OK"

    def record_trade_outcome(self, pnl_pct: float) -> None:
        if pnl_pct < 0:
            self.consecutive_losses += 1
            logger.info("Consecutive losses: %d", self.consecutive_losses)
        else:
            self.consecutive_losses = 0

    def _start_cooldown(self) -> None:
        import time
        self.trading_paused = True
        self.pause_reason = f"Cooldown after {self.consecutive_losses} consecutive losses"
        self._cooldown_until = time.time() + self.limits.cooldown_minutes * 60
        self.consecutive_losses = 0
        logger.warning(
            "Trading paused for %d minutes: %s",
            self.limits.cooldown_minutes,
            self.pause_reason,
        )

    def check_emergency_stop(self, position_pnl_pct: float) -> tuple[bool, str]:
        drawdown = (self.peak_equity - self.current_equity) / self.peak_equity if self.peak_equity > 0 else 0
        if drawdown >= self.limits.emergency_stop_pct / 100:
            return True, f"Emergency: drawdown {drawdown:.1%} >= {self.limits.emergency_stop_pct}%"
        if position_pnl_pct < -self.limits.stop_loss_pct / 100:
            return True, f"Stop loss hit: {position_pnl_pct:.1%}"
        return False, "OK"

    def calculate_stop_loss(self, entry_price: float, atr: float | None = None) -> float:
        if atr is not None and atr > 0:
            return entry_price - (2 * atr)
        return entry_price * (1 - self.limits.stop_loss_pct / 100)

    def calculate_take_profit(self, entry_price: float, stop_loss: float) -> float:
        risk = entry_price - stop_loss
        return entry_price + (2 * risk)

    def calculate_position_size(self, equity: float, entry_price: float, stop_loss: float) -> int:
        risk_amount = equity * (self.limits.max_loss_per_trade_pct / 100)
        risk_per_share = abs(entry_price - stop_loss)
        if risk_per_share <= 0:
            return 0
        return max(0, int(risk_amount / risk_per_share))

    def get_status(self) -> dict:
        drawdown = (self.peak_equity - self.current_equity) / self.peak_equity if self.peak_equity > 0 else 0
        return {
            "peak_equity": self.peak_equity,
            "current_equity": self.current_equity,
            "drawdown_pct": round(drawdown * 100, 2),
            "consecutive_losses": self.consecutive_losses,
            "trading_paused": self.trading_paused,
            "pause_reason": self.pause_reason,
        }
