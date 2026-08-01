# Fixing Plan

Audit of known bugs in the trading platform, ranked from **most detrimental**
to least. Each entry lists the symptom, the root cause (with file:line), and the
planned fix. Items are worked top-down.

---

## 1. Percentage vs fraction unit bug in `check_emergency_stop` (CRITICAL)

**Symptom:** Any position that is down even slightly (−0.1%) is force-exited as
`emergency_stop`. The 3% stop-loss never actually governs exits.

**Root cause:** `execution/risk_manager.py:89` compares a **percent** value
against a **fraction**:

```python
if position_pnl_pct < -self.limits.stop_loss_pct / 100:   # -1.5 < -0.03 -> True always
```

Callers pass percent units (e.g. `-1.5` = −1.5%):
- `execution/paper_trader.py:228` — `pnl_pct` from `(price / entry - 1) * 100`
- `execution/paper_trader.py:249` — `(current_price / entry_price - 1) * 100`

So `-1.5 < -0.03` is always `True` for any loss, and the "emergency" path is
triggered on every drawdown. The log line also formats the percent value with
`:.1%`, producing nonsensical output (`-1.5` → `-150.0%`).

**Fix:** Treat `position_pnl_pct` consistently as percent throughout the method
and fix the log format.

---

## 2. Money-counting / equity accounting bugs (HIGH)

**Symptom:** Reported equity is wrong while a position is open, and the risk
manager's `current_equity` is inflated after every exit.

**Root causes:**
- `execution/paper_trader.py:70-73` — open position is valued at **entry price**
  instead of the current market price, so unrealized PnL never appears in equity.
- `execution/paper_trader.py:171-172` — on exit, `cash += gross_value` runs while
  `self._position` is still set, then `self.risk.current_equity = self.equity`
  double-counts the position cost basis (equity = cash + q*entry).
- `execution/risk_manager.py:30` — `update_equity()` is never called, so
  `peak_equity` stays frozen at initial capital. The 10% max-drawdown breaker
  never tracks a rising peak.

**Fix:** Value open positions at market price, set risk equity *after* clearing
the position, and call `risk.update_equity()` on every price update.

---

## 3. Training / serving mismatch (HIGH)

**Symptom:** The model is trained to predict "return > 0.5% in the next 24
candles", but live trading never measures that outcome.

**Root causes:**
- `feature_engineering/targets.py:21-112` — target is `C_{t+H}/C_t - 1 > X`.
- `backtesting/engine.py:153` — backtest holds exactly H=24 candles, so backtest
  metrics match the training objective...
- ...but live trading (`execution/paper_runner.py`, `execution/paper_trader.py`)
  exits only on stop-loss / take-profit / emergency / market close. There is no
  24-candle time exit.
- `execution/paper_runner.py:308` — `_resolve_prediction` scores each prediction
  against the **trade PnL** (`trade.pnl_pct`) instead of the actual 24-candle
  return, so the tracked accuracy measures the wrong thing.
- `pipelines/auto_trainer.py:148-173` — model selection compares Sharpe/win rate
  from a 24-candle-hold backtest that the live trader never executes.

**Fix:** Add a time-based (horizon) exit to live trading so outcomes match the
training label, or align the training target with the SL/TP strategy. Resolve
predictions against the true horizon return.

---

## 4. History is wiped by `--retrain` / backtest runs (MEDIUM)

**Symptom:** Accumulated market history is silently replaced by a fresh
5000-candle window.

**Root causes:**
- `data/storage.py:60` — `save_dataframe` does `DROP TABLE IF EXISTS` then
  recreates the table.
- `main.py:220-223` — the `--retrain` path calls `save_dataframe(TABLE_RAW, ...)`,
  replacing the whole accumulated history with the latest fetch.
- `pipelines/auto_trainer.py:54` — retrain loads the **entire** raw table, but
  the README claims "last 90 days", so the documented behavior does not match
  the code either way.

**Fix:** Append instead of replace for raw candles, and apply an explicit
`retrain_lookback_days` filter in `AutoTrainer.retrain()`.
