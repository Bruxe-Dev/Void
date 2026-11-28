"""
Bidirectional Cascade Live Runner.
Features:
  - Stage 1: Predicts Direction (Buy vs Sell) using XGBoost + LSTM on symmetric barriers.
  - Stage 2: Meta-Gate evaluates risk/reward expansion probability.
  - Executes BUY (at Ask, SL below, TP above) AND SELL (at Bid, SL above, TP below).
  - Handles spread widening, slippage deviation, filling modes, and account equity risk.

Prediction logic is unchanged from the original runner (now in predict_cascade(), which
the backtester also uses). Execution changes (defect fixes):
  - every order goes through execution.order_gate.OrderGate (account-size-aware sizing
    from live equity, hard risk limits, demo-only guard, duplicate protection);
  - a failing cycle is logged and the loop continues (previously any exception, e.g.
    account_info() returning None, killed the bot);
  - positions_get() returning None (terminal error) aborts the cycle instead of being
    treated as "no open positions" (which could duplicate orders);
  - non-finite features abort the cycle;
  - cycles are aligned to H1 bar close (config.CYCLE_ALIGN_TO_BAR_CLOSE).

Usage: scripts/live_cascade_expert.py [--dry-run] [--once]
"""

import argparse
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

from void_fx.mt5_compat import mt5
import numpy as np

from void_fx.config import (
    ACCOUNT_NUMBER,
    BARS_TO_FETCH,
    CASCADE_MODELS_DIR,
    CYCLE_ALIGN_DELAY_SECONDS,
    CYCLE_ALIGN_TO_BAR_CLOSE,
    CYCLE_INTERVAL_SECONDS,
    LOOKBACK_WINDOW,
    MAGIC_NUMBER,
    PT_MULT,
    SL_MULT,
    SYMBOL,
)
from void_fx.data.mt5_client import connect_to_mt5, rates_to_frame
from void_fx.execution.order_gate import OrderGate
from void_fx.execution.risk_manager import BUY, SELL, OrderIntent
from void_fx.features.cascade import build_cascade_features
from void_fx.models.cascade_infer import CascadeModel

# Execution hyperparameters
TIMEFRAME = mt5.TIMEFRAME_H1
MAX_SPREAD_PIPS = 2.5       # Spread shield: skip execution if broker spread widens past 2.5 pips
# Meta-Gate entry cutoff. v3 checkpoints carry their own validated threshold in
# cascade_config.json; this value is only used for pre-v3 checkpoints.
PROBABILITY_THRESHOLD = 0.50
# Safety: refuse to trade models whose held-out test was not profitable after costs.
# Set env VOID_ALLOW_UNAPPROVED=1 only for demo experiments.
REQUIRE_APPROVED_MODELS = os.environ.get("VOID_ALLOW_UNAPPROVED", "0") != "1"

# Model cache
model: CascadeModel | None = None


def load_cascade_models(model_dir: Path = CASCADE_MODELS_DIR):
    global model, PROBABILITY_THRESHOLD
    print(f"[*] Loading Bidirectional Cascade Models from {model_dir} ...")
    model = CascadeModel.load(model_dir)
    if model.config.get("version", 2) >= 3:
        PROBABILITY_THRESHOLD = model.threshold
    print(f"[+] Cascade models loaded (v{model.config.get('version')}, threshold={PROBABILITY_THRESHOLD:.2f}, "
          f"approved={model.approved}).")


def predict_cascade(df_closed):
    """
    Pure inference on CLOSED bars via the shared CascadeModel (same math as training
    and evaluation). Returns dict(atr, xgb, lstm, p_long, p_short, direction,
    p_expansion, bar_time, blend_w_xgb). Raises ValueError on insufficient,
    non-consecutive, or non-finite inputs or outputs.

    Fix 2: validates that the trailing LOOKBACK_WINDOW rows originate from
    *consecutive* bars in df_closed so that a dropna after feature-building cannot
    silently stitch together nonconsecutive hours into a single LSTM window.

    Fix 3: rejects nonfinite or out-of-range model outputs explicitly before they
    are compared to the threshold (NaN >= threshold would not trigger rejection).
    """
    if model is None:
        load_cascade_models()
    feats_df = build_cascade_features(df_closed)
    cols = model.feature_cols
    valid_feats = feats_df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    if len(valid_feats) < LOOKBACK_WINDOW:
        raise ValueError(f"Insufficient history: {len(valid_feats)} < {LOOKBACK_WINDOW}")
    if valid_feats.index[-1] != df_closed.index[-1]:
        raise ValueError(f"Latest closed bar {df_closed.index[-1]} has no valid features")

    # Fix 2 — ensure the actual trailing LOOKBACK_WINDOW bars have finite features
    # so that dropna cannot silently stitch nonconsecutive bars into an LSTM window.
    trailing_closed_idx = df_closed.index[-LOOKBACK_WINDOW:]
    if not valid_feats.index[-LOOKBACK_WINDOW:].equals(trailing_closed_idx):
        dropped = trailing_closed_idx.difference(valid_feats.index)
        raise ValueError(
            f"Trailing {LOOKBACK_WINDOW} bars contain invalid or non-finite features; "
            f"dropped bars in window: {list(dropped.strftime('%Y-%m-%d %H:%M'))[:3]}"
        )

    # Check for artificial nonconsecutive bar jumps (allowing standard FX weekend breaks)
    window_idx = valid_feats.index[-LOOKBACK_WINDOW:]
    diffs = window_idx[1:] - window_idx[:-1]
    import pandas as pd
    one_hour = pd.Timedelta("1h")
    # In Forex, standard market close is Friday afternoon/evening to Sunday evening (~40h-75h)
    is_normal_step = (diffs == one_hour) | (
        (diffs >= pd.Timedelta("40h")) & (diffs <= pd.Timedelta("75h")) & (window_idx[:-1].dayofweek == 4)
    )
    if not is_normal_step.all():
        gaps = [(str(window_idx[i]), str(window_idx[i + 1])) for i, ok in enumerate(is_normal_step) if not ok]
        raise ValueError(
            f"LSTM window contains nonconsecutive bars (gaps after dropna): {gaps[:3]}"
        )

    current_atr = valid_feats["volatility_atr"].iloc[-1]
    X_norm = model.scaler.transform(valid_feats[cols].values[-LOOKBACK_WINDOW:])
    if not (np.isfinite(X_norm).all() and np.isfinite(current_atr) and current_atr > 0):
        raise ValueError("Non-finite features or ATR in the inference window")

    out = model.predict_norm(X_norm)

    # Fix 3 — reject nonfinite or out-of-range model outputs before threshold comparison.
    px = float(out["p_long_xgb"][-1])
    pl = float(out["p_long_lstm"][-1])
    p_long = float(out["p_long"][-1])
    p_expansion = float(out["p_expansion"][-1])
    for name, val in [("p_long_xgb", px), ("p_long_lstm", pl), ("p_long", p_long), ("p_expansion", p_expansion)]:
        if not (np.isfinite(val) and 0.0 <= val <= 1.0):
            raise ValueError(f"Model output {name}={val!r} is nonfinite or out of [0, 1]")

    return dict(
        atr=float(current_atr),
        xgb=np.array([1 - px, px]),
        lstm=np.array([1 - pl, pl]),
        p_long=p_long,
        p_short=1.0 - p_long,
        direction=int(out["direction"][-1]),
        p_expansion=p_expansion,
        bar_time=df_closed.index[-1],
        blend_w_xgb=float(model.config.get("blend_w_xgb", 1.0)),
    )


def run_cascade_trading_cycle(gate: OrderGate):
    print(f"\n{'='*60}")
    print(f"[*] Bidirectional cycle triggered at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
          f"{' [DRY RUN]' if gate.dry_run else ''}...")

    if not connect_to_mt5(SYMBOL):
        print("[!] Execution cycle aborted due to MT5 connection failure.")
        return

    try:
        raw_rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, BARS_TO_FETCH)
        if raw_rates is None or len(raw_rates) == 0:
            print(f"[!] Failed to fetch market rates for {SYMBOL}: {mt5.last_error()}")
            return

        df_raw = rates_to_frame(raw_rates)
        # Exclude currently forming bar to prevent lookahead leak
        df_closed = df_raw.iloc[:-1].copy()

        try:
            pred = predict_cascade(df_closed)
        except Exception as e:
            print(f"[!] Feature preparation failed: {e}")
            return

        dir_label = "BUY (Long)" if pred["direction"] == 1 else "SELL (Short)"
        blend_w = pred.get("blend_w_xgb", model.config.get("blend_w_xgb", 1.0) if model else 1.0)
        gap = pred["p_expansion"] - PROBABILITY_THRESHOLD
        print("[*] Market Telemetry:")
        print(f"    - Signal bar (closed): {pred['bar_time']}")
        print(f"    - Current ATR(14): {pred['atr']:.5f}")
        print(f"    - Direction Probabilities (XGBoost) [Short, Long]: {np.round(pred['xgb'], 4).tolist()}")
        print(f"    - Direction Probabilities (LSTM)    [Short, Long]: {np.round(pred['lstm'], 4).tolist()}")
        print(f"    - Blend weights: XGB={blend_w:.3f}, LSTM={1.0-blend_w:.3f} (validation-selected; change requires retraining)")
        print(f"    - Blended Direction Consensus: {dir_label} (P_Long: {pred['p_long']:.4f}, P_Short: {pred['p_short']:.4f})")
        print(f"    - Meta-Gate Score (class-balanced): {pred['p_expansion']:.6f}  Threshold: {PROBABILITY_THRESHOLD:.4f}  Gap: {gap:+.6f}")

        # Risk Shield: Active position check (None = terminal error, NOT "no positions")
        open_positions = mt5.positions_get(symbol=SYMBOL)
        if open_positions is None:
            print(f"[!] positions_get failed ({mt5.last_error()}); aborting cycle to avoid duplicate orders.")
            return
        bot_positions = [p for p in open_positions if p.magic == MAGIC_NUMBER]
        if bot_positions:
            print(f"[!] Active trade already running (Ticket: {bot_positions[0].ticket}, Type: {'BUY' if bot_positions[0].type==0 else 'SELL'}). Skipping.")
            return

        if REQUIRE_APPROVED_MODELS and not model.approved:
            print("[-] Loaded models are NOT approved (held-out test not profitable after costs). "
                  "Signal logged only; no order sent. Retrain, or set VOID_ALLOW_UNAPPROVED=1 for demo tests.")
            return

        if pred["p_expansion"] < PROBABILITY_THRESHOLD:
            gap = pred["p_expansion"] - PROBABILITY_THRESHOLD
            print(
                f"[-] Meta-Gate THRESHOLD REJECTED (class-balanced score): "
                f"score={pred['p_expansion']:.6f} < cutoff={PROBABILITY_THRESHOLD:.4f} "
                f"(gap={gap:+.6f}). Standing down. "
                f"[Note: score is class-balanced, not a calibrated real-world TP probability.]"
            )
            return

        symbol_info = mt5.symbol_info(SYMBOL)
        tick = mt5.symbol_info_tick(SYMBOL)
        if symbol_info is None or tick is None:
            print(f"[!] Failed to fetch live tick for {SYMBOL}.")
            return

        point = symbol_info.point
        spread_pips = (tick.ask - tick.bid) / (10 * point) if point > 0 else float("inf")
        if spread_pips > MAX_SPREAD_PIPS:
            print(f"[!] SPREAD SHIELD TRIGGERED: Current spread {spread_pips:.1f} pips > {MAX_SPREAD_PIPS} pips. Execution aborted.")
            return

        digits = symbol_info.digits
        current_atr = pred["atr"]
        if pred["direction"] == 1:
            # BUY ORDER: Enter at Ask, SL below, TP above
            side, entry_price = BUY, round(tick.ask, digits)
            sl_price = round(entry_price - (current_atr * SL_MULT), digits)
            tp_price = round(entry_price + (current_atr * PT_MULT), digits)
        else:
            # SELL ORDER: Enter at Bid, SL above, TP below
            side, entry_price = SELL, round(tick.bid, digits)
            sl_price = round(entry_price + (current_atr * SL_MULT), digits)
            tp_price = round(entry_price - (current_atr * PT_MULT), digits)

        print(f"[+] TRADE SIGNAL VALIDATED! Submitting {dir_label} to the risk gate...")
        print(f"    - Entry: {entry_price} | SL: {sl_price} | TP: {tp_price}")
        intent = OrderIntent(SYMBOL, side, entry_price, sl_price, tp_price,
                             signal_bar_time=str(pred["bar_time"]), comment=f"Void Cascade {dir_label[:4]}")
        gate.submit(intent)
    finally:
        mt5.shutdown()
        print(f"[*] Cycle finished.")
        print(f"{'='*60}\n")


def seconds_until_next_cycle(now: float | None = None) -> float:
    """Return seconds to wait before the next H1 cycle.

    The scheduler fires CYCLE_ALIGN_DELAY_SECONDS after the top of each hour.
    If we are currently in the [0, CYCLE_ALIGN_DELAY_SECONDS] window we are
    still inside the execution window for the bar that just closed, so we
    return a small positive value that lets the caller run a cycle now rather
    than skipping all the way to the *following* hour.
    """
    now = time.time() if now is None else now
    if not CYCLE_ALIGN_TO_BAR_CLOSE:
        return CYCLE_INTERVAL_SECONDS
    seconds_into_hour = now % 3600
    if seconds_into_hour <= CYCLE_ALIGN_DELAY_SECONDS:
        # We are inside the current hour's execution window — run immediately.
        return max(0.5, CYCLE_ALIGN_DELAY_SECONDS - seconds_into_hour)
    # Otherwise wait until CYCLE_ALIGN_DELAY_SECONDS past the next hour.
    next_hour = (int(now) // 3600 + 1) * 3600
    return max(1.0, next_hour + CYCLE_ALIGN_DELAY_SECONDS - now)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Void FX bidirectional cascade bot (demo only by default)")
    parser.add_argument("--dry-run", action="store_true", help="validate orders with the risk gate but never send them")
    parser.add_argument("--once", action="store_true", help="run a single cycle and exit")
    parser.add_argument("--model-dir", type=Path, default=CASCADE_MODELS_DIR,
                        help="checkpoint directory to load without modifying the production directory")
    args = parser.parse_args(argv)

    print("=" * 60)
    print("VOID FX: BIDIRECTIONAL CASCADE EXPERT ADVISOR - INITIALIZATION")
    print("=" * 60)
    load_cascade_models(args.model_dir)
    print(f"[*] Target Symbol: {SYMBOL} | Timeframe: H1 | Account: {ACCOUNT_NUMBER}")
    print("[*] Press Ctrl+C to safely exit (open positions keep their broker-side SL/TP).\n")
    gate = OrderGate(magic=MAGIC_NUMBER, dry_run=args.dry_run)
    try:
        while True:
            try:
                run_cascade_trading_cycle(gate)
            except Exception:
                print("[!] Unhandled error in trading cycle (loop continues):")
                traceback.print_exc()
            if args.once:
                break
            wait = seconds_until_next_cycle()
            print(f"[*] Next execution in {wait / 60:.1f} minutes.")
            time.sleep(wait)
    except KeyboardInterrupt:
        print("\n[!] Gracefully shutting down...")
    finally:
        mt5.shutdown()
        print("[*] Bot successfully stopped.")


if __name__ == "__main__":
    main()
