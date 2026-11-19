"""
Offline Stand-Down Diagnostic
==============================
Reproduces what the live runner would see using ONLY the cached CSV data.
Never connects to MT5, never submits an order, never modifies any artifact.

Usage
-----
    .\.venv\Scripts\python.exe scripts/diagnose_stand_down.py
    .\.venv\Scripts\python.exe scripts/diagnose_stand_down.py --symbol GBPUSD
    .\.venv\Scripts\python.exe scripts/diagnose_stand_down.py --eval-bars 120

Output
------
For the requested symbol the script prints:
  - cascade_config.json summary (version, threshold, blend weights, approved flag)
  - Feature-build statistics for the last bar
  - How many bars in the cache pass the meta-gate threshold
  - The last 10 per-bar meta-gate scores with their threshold gap
  - A plain-language verdict: WOULD TRADE / STAND DOWN / DATA STALE

Nothing is written to disk; the script is safe to run at any time.
"""

import _bootstrap  # noqa: F401 — adds src/ to sys.path
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from void_fx.config import CASCADE_MODELS_DIR, LOOKBACK_WINDOW, RAW_DATA_DIR
from void_fx.features.cascade import build_cascade_features
from void_fx.models.cascade_infer import CascadeModel


def main():
    parser = argparse.ArgumentParser(description="Offline stand-down diagnostic (no MT5, no orders)")
    parser.add_argument("--symbol", default="EURUSD", help="Symbol to diagnose (default: EURUSD)")
    parser.add_argument(
        "--bars",
        type=int,
        default=450,
        help="Trailing bars from the cache to load for feature warm-up (default: 450).",
    )
    parser.add_argument(
        "--eval-bars",
        type=int,
        default=120,
        help="Number of trailing bars to evaluate with the Meta-Gate (default: 120).",
    )
    args = parser.parse_args()

    symbol = args.symbol.upper()
    print("=" * 70)
    print(f"VOID FX — Offline Stand-Down Diagnostic  |  symbol={symbol}")
    print("=" * 70)

    # ------------------------------------------------------------------ model
    print(f"\n[1] Loading checkpoint from {CASCADE_MODELS_DIR} ...")
    try:
        m = CascadeModel.load(CASCADE_MODELS_DIR)
    except Exception as exc:
        print(f"    [ERROR] Cannot load checkpoint: {exc}")
        sys.exit(1)

    threshold = m.threshold
    blend_w = float(m.config.get("blend_w_xgb", 1.0))
    print(f"    version      : {m.config.get('version', '?')}")
    print(f"    approved     : {m.approved}")
    print(f"    threshold    : {threshold:.4f}")
    print(f"    blend_w_xgb  : {blend_w:.3f}  (LSTM weight: {1.0 - blend_w:.3f})")
    print(f"    meta_features: {m.config.get('meta_features', 'legacy')}")
    if blend_w == 1.0:
        print(
            "    [NOTE] blend_w_xgb=1.0 — LSTM is loaded and evaluated but contributes "
            "zero to the directional decision. This was validation-selected; "
            "changing it requires candidate retraining."
        )

    # ------------------------------------------------------------------ data
    csv_candidates = list(RAW_DATA_DIR.glob(f"{symbol}_H1_*.csv"))
    if not csv_candidates:
        print(f"\n[ERROR] No cached CSV found for {symbol} in {RAW_DATA_DIR}")
        sys.exit(1)
    csv_path = sorted(csv_candidates)[-1]
    print(f"\n[2] Reading cache: {csv_path.name}")
    df_all = pd.read_csv(csv_path, index_col="time", parse_dates=True)
    print(f"    rows in file : {len(df_all):,}")
    print(f"    cache starts : {df_all.index[0]}")
    print(f"    cache ends   : {df_all.index[-1]}")

    df = df_all.iloc[-args.bars :].copy()
    # Treat every bar in the slice as "closed" (offline mode)
    df_closed = df

    # ------------------------------------------------------------------ features
    print(f"\n[3] Building cascade features on trailing {len(df_closed)} bars ...")
    try:
        feats_df = build_cascade_features(df_closed)
    except Exception as exc:
        print(f"    [ERROR] Feature build failed: {exc}")
        sys.exit(1)

    cols = m.feature_cols
    valid_feats = feats_df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    print(f"    valid rows   : {len(valid_feats)}  (dropped {len(df_closed) - len(valid_feats)} warm-up / NaN rows)")
    if len(valid_feats) < LOOKBACK_WINDOW:
        print(f"    [ERROR] Need at least {LOOKBACK_WINDOW} valid rows for LSTM window; have {len(valid_feats)}.")
        sys.exit(1)

    # Consecutive-bar check on the trailing inference window
    trailing_closed_idx = df_closed.index[-LOOKBACK_WINDOW:]
    if not valid_feats.index[-LOOKBACK_WINDOW:].equals(trailing_closed_idx):
        dropped = trailing_closed_idx.difference(valid_feats.index)
        print(f"    [WARNING] Trailing {LOOKBACK_WINDOW} bars contain invalid features; dropped: {list(dropped)[:3]}")
    else:
        print(f"    LSTM window  : all trailing {LOOKBACK_WINDOW} bars have valid finite features")

    window_idx = valid_feats.index[-LOOKBACK_WINDOW:]
    diffs = window_idx[1:] - window_idx[:-1]
    one_hour = pd.Timedelta("1h")
    is_normal_step = (diffs == one_hour) | (
        (diffs >= pd.Timedelta("40h")) & (diffs <= pd.Timedelta("75h")) & (window_idx[:-1].dayofweek == 4)
    )
    if not is_normal_step.all():
        gaps = [(str(window_idx[i]), str(window_idx[i + 1])) for i, ok in enumerate(is_normal_step) if not ok]
        print(f"    [WARNING] LSTM window contains nonconsecutive bars (would be rejected live): {gaps[:3]}")
    else:
        print(f"    Index steps  : normal consecutive hourly bars (market weekends preserved)")

    # ------------------------------------------------------------------ inference
    eval_n = min(len(valid_feats), args.eval_bars)
    print(f"\n[4] Running inference (evaluating last {eval_n} bars) ...")
    X_norm = m.scaler.transform(valid_feats[cols].values[-eval_n:])

    if not np.isfinite(X_norm).all():
        print("    [ERROR] Scaled features contain non-finite values — inference aborted.")
        sys.exit(1)

    out = m.predict_norm(X_norm)
    p_exp = out["p_expansion"]
    p_long = out["p_long"]

    # Validate outputs
    for name, arr in [("p_expansion", p_exp), ("p_long", p_long)]:
        if not (np.isfinite(arr).all() and (arr >= 0).all() and (arr <= 1).all()):
            print(f"    [ERROR] Model output '{name}' contains nonfinite or out-of-range values.")
            sys.exit(1)

    latest_score = float(p_exp[-1])
    latest_direction = int(out["direction"][-1])
    gap = latest_score - threshold
    above = int((p_exp >= threshold).sum())

    print(f"\n[5] Score summary over {eval_n} evaluation rows:")
    print(f"    score range  : {p_exp.min():.6f} – {p_exp.max():.6f}")
    print(f"    bars >= cutoff ({threshold:.4f}): {above} / {eval_n}")
    print(f"\n    Last 10 bars:")
    print(f"    {'Bar time':<25}  {'P(expand)':>10}  {'P(long)':>8}  {'Direction':>10}  {'Gap':>10}  {'Gate':>5}")
    print(f"    {'-'*25}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*5}")
    tail_start = max(0, eval_n - 10)
    for i in range(tail_start, eval_n):
        bar_time = str(valid_feats.index[-(eval_n - i)])
        pe = float(p_exp[i])
        pl_ = float(p_long[i])
        d = "LONG" if int(out["direction"][i]) == 1 else "SHORT"
        g = pe - threshold
        gate = "PASS" if pe >= threshold else "FAIL"
        print(f"    {bar_time:<25}  {pe:>10.6f}  {pl_:>8.4f}  {d:>10}  {g:>+10.6f}  {gate:>5}")

    # ------------------------------------------------------------------ verdict
    print(f"\n[6] Verdict for latest bar ({valid_feats.index[-1]}):")
    print(f"    Meta-Gate score (class-balanced) : {latest_score:.6f}")
    print(f"    Threshold (checkpoint)           : {threshold:.4f}")
    print(f"    Gap                              : {gap:+.6f}")
    print(f"    Direction                        : {'LONG' if latest_direction == 1 else 'SHORT'}")
    if not is_normal_step.all():
        print("    [STAND DOWN] — nonconsecutive bars in LSTM window (live rejection reason).")
    elif latest_score >= threshold:
        if not m.approved:
            print("    [STAND DOWN] — score passes gate but checkpoint is NOT approved for live trading.")
        else:
            print("    [WOULD TRADE] — score meets threshold and checkpoint is approved.")
            print("    [REMINDER] Algo Trading must be enabled in MT5 and MT5_ACCOUNT must match the live account.")
    else:
        print(f"    [STAND DOWN] — score {latest_score:.6f} is {abs(gap):.6f} below the {threshold:.4f} cutoff.")
        print(
            "    This is a valid below-threshold decision, not a software failure. "
            "Recent market conditions may not resemble the training distribution."
        )

    print(
        "\n[NOTE] Scores above are class-balanced meta-gate probabilities, NOT "
        "calibrated real-world TP probabilities. The cutoff and risk safeguards "
        "remain in force; valid stand-down decisions will continue."
    )
    print("\nDiagnostic complete — no MT5 connection made, no order submitted.")
    print("=" * 70)


if __name__ == "__main__":
    main()
