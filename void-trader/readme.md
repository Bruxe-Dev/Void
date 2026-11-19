# Void FX (Void Trader): Hierarchical Stacked-Ensemble Algorithmic Forex Trading

Automated H1 Forex prediction and trading system interfacing with MetaTrader 5 (MT5) targeting **EURUSD** and **GBPUSD**, with mandatory account-size-aware risk management and a pre-submission `OrderGate`.

---

## 1. Architecture Overview

1. **Data & Features Engine (`src/void_fx/features/`):**
   - Causal, look-ahead-free H1 feature engineering (`build_cascade_features` for v2 Cascade; `prepare_live_features` for v1 Legacy).
   - Antisymmetric (`ret_1`, `ret_4`, `ret_24`, `di_spread`, `range_pos_24`) and symmetric (`adx_n`, `hurst`, `log_atr_pct`, `atr_ratio`, `hour_sin`, `hour_cos`) decomposition enabling exact chart-inversion mirror augmentation.
   - Wilder's Average Directional Index (ADX) with Schmitt-trigger hysteresis and Rolling Hurst Exponent regime diagnostics (`src/void_fx/features/regime.py`).

2. **Bidirectional Cascade Alpha Engine (`models/cascade/` — v3, experimental):**
   - **Stage 1 (Direction Discovery):** XGBoost (`xgb_dir.pkl`) + 2-layer PyTorch LSTM (`lstm_dir.pth`) trained on symmetric $\pm 1.0 \times \text{ATR}(14)$ barriers over 24 H1 bars with mirror augmentation and Lopez de Prado average uniqueness sample weights.
   - **Stage 2 (Meta-Manager Risk Gate):** Logistic Regression (`meta_gate.pkl`) evaluating whether a 2:1 reward:risk bracket ($\text{TP}=+2.0\text{ATR}, \text{SL}=-1.0\text{ATR}$) in the proposed direction reaches expansion TP before SL/expiry.

3. **Centralized Risk Manager & Pre-Submission Order Gate (`src/void_fx/execution/`):**
   - `risk_manager.py`: Broker-agnostic, account-size-aware sizing and hard risk validation. Sizes every trade from `min(balance, equity)`, floors volume strictly **down** to `volume_step`, and **skips** trades when `volume_min` would exceed the per-trade risk budget or margin cap (never rounds up).
   - `mt5_gateway.py`: Read-only adapter pulling authoritative live account state, contract specs, tick values, margin requirements (`order_calc_margin`), stop-loss monetary risk (`order_calc_profit`), open positions/pending orders, and daily deal history.
   - `order_gate.py`: Single order-submission boundary enforcing demo-only protection (`ALLOW_LIVE_TRADING=False`), emergency stop file (`STOP_TRADING`), per-trade risk (1%), max open risk (2%), max daily loss (3% reset at 00:00 UTC), max drawdown halt (10% persistent in `state/risk_state.json`), max margin utilization (30%), max concurrent positions (2 total / 1 per symbol), max consecutive losses (4/day), and per-bar idempotency.

4. **Account-Aware Backtester (`src/void_fx/backtest/engine.py`):**
   - Simulates H1 execution across arbitrary starting balances (`$50`, `$100`, `$500`, `$100,000`) using the exact same `validate_order` and `size_position` rules as live execution, accounting for spread, commission, slippage, swap, unrealized P&L, and margin.

---

## 0. Ubuntu / Colab Quick Start

```bash
# Local (Ubuntu): training, backtests, tests. MetaTrader5 is skipped automatically on Linux.
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
pytest tests -q

# Train a cascade candidate on a Colab GPU (needs the `colab` CLI authenticated);
# this does not change the legacy v1 model used for the stable rollback.
./scripts/colab_train.sh T4

# Inspect the honest held-out report
cat models/cascade_candidate/cascade_config.json
python scripts/evaluate_h1_baseline.py --model-dir models/cascade_candidate

# Promote only if "approved": true
cp models/cascade_candidate/* models/cascade/
```

For the stable legacy v1 model stack, run `scripts/live_forex_expert.py` (long-only).
The v3 cascade remains available separately as `scripts/live_cascade_expert.py`; use it
only when you intend to run that newer strategy. Live trading needs the Windows-only
`MetaTrader5` package and an MT5 terminal. The cascade runner refuses models whose
`cascade_config.json` has `"approved": false` (override for demo tests:
`VOID_ALLOW_UNAPPROVED=1`). Optional env vars: `MT5_ACCOUNT`, `MT5_PATH`.

Model weight files (`.pth` and `.pkl`) are excluded from Git. Keep a backup of the
legacy files in `models/legacy/` and copy them to any machine where you run the legacy
entrypoint; they cannot be recovered by checking out a Git commit.

---

## 2. Environment Setup & Dependency Installation

All commands assume working directory `D:\Void\void-trader` and the Conda environment `C:\Users\HP\anaconda3\envs\void\python.exe`.

```powershell
# Verify Python environment and packages
C:\Users\HP\anaconda3\envs\void\python.exe -m pip install -r requirements.txt
C:\Users\HP\anaconda3\envs\void\python.exe -m pip install -e . --no-build-isolation --no-deps
```

---

## 3. Verified Operating Commands

### 1. Run Full Automated Test Suite (Unit, Risk Manager, Backtester & Model Smoke Tests)
```powershell
C:\Users\HP\anaconda3\envs\void\python.exe -m pytest tests -v -p no:cacheprovider
```

### 2. Run Reproducible H1 Baseline Evaluation, Account-Size Scenarios ($50/$100/$500/$100k) & Experiments
```powershell
C:\Users\HP\anaconda3\envs\void\python.exe scripts/evaluate_h1_baseline.py
```

### 3. Dry-Run One Legacy v1 Cycle (Stable long-only model; does not send orders)
```powershell
C:\Users\HP\anaconda3\envs\void\python.exe -u scripts/live_forex_expert.py --dry-run --once
```

### 4. Run the Legacy v1 Bot (Stable long-only model)
```powershell
C:\Users\HP\anaconda3\envs\void\python.exe -u scripts/live_forex_expert.py | Tee-Object -FilePath "trading_logs.txt" -Append
```

### 5. Run the Optional v3 Cascade Bot (Bidirectional; separate strategy)
```powershell
C:\Users\HP\anaconda3\envs\void\python.exe -u scripts/live_cascade_expert.py --dry-run --once
```

### 6. Train a Separate Candidate Model (Preserves `models/cascade/` Baseline Checkpoint)
```powershell
# Writes candidate artifacts to models/cascade_candidate/ (never overwrites models/cascade/ unless --overwrite-baseline is passed)
C:\Users\HP\anaconda3\envs\void\python.exe scripts/train_cascade.py --output-dir models/cascade_candidate
```

### 7. Calibrate Regime Filter Thresholds (Read-Only)
```powershell
C:\Users\HP\anaconda3\envs\void\python.exe scripts/calibrate_regime.py
```

---

## 4. Safe Shutdown & Emergency Controls

- **Normal Shutdown:** Press `Ctrl+C` in the terminal running `live_cascade_expert.py`. The runner catches `KeyboardInterrupt`, calls `mt5.shutdown()`, and exits cleanly. Existing broker-side SL/TP brackets remain active on the MT5 server.
- **Immediate Emergency Halt (No Process Restart Required):** Create the file `D:\Void\void-trader\STOP_TRADING`:
  ```powershell
  New-Item -ItemType File -Path D:\Void\void-trader\STOP_TRADING -Force
  ```
  `OrderGate` checks for `STOP_TRADING` before every submission and immediately rejects new orders while leaving existing positions intact.
- **Resetting a Max-Drawdown Halt:** If equity drops $\ge 10\%$ below high-water mark, `state/risk_state.json` records `"halted": true`. Inspect the account, then edit or remove `state/risk_state.json` to resume demo testing.