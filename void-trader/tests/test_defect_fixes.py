"""
Regression tests for the defect fixes documented in the Stand-Down Review:

  Fix 1 — Scheduler: retains pending execution during the first
           CYCLE_ALIGN_DELAY_SECONDS seconds of an hour.
  Fix 2 — Inference: rejects invalid / non-finite features in the trailing
           window (preventing silent stitching of nonconsecutive bars)
           while legitimately accepting standard FX weekend transitions.
  Fix 3 — Inference: rejects nonfinite or out-of-range model outputs
           before the threshold comparison.
  Fix 4 — Telemetry: predict_cascade returns blend weights and the
           threshold gap can be derived from the returned score.

None of these tests connect to MT5 or submit an order.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from void_fx.config import CYCLE_ALIGN_DELAY_SECONDS, LOOKBACK_WINDOW
from void_fx.features.cascade import CASCADE_FEATURE_COLS
from void_fx.live.cascade_runner import seconds_until_next_cycle


# ══════════════════════════════════════════════════════════════════════════════
# Fix 1 — Scheduler: execution window is preserved for the first
#          CYCLE_ALIGN_DELAY_SECONDS seconds of an hour.
# ══════════════════════════════════════════════════════════════════════════════

class TestSchedulerFix:
    """seconds_until_next_cycle must NOT skip to the following hour when called
    from within [0, CYCLE_ALIGN_DELAY_SECONDS] seconds past the hour."""

    @staticmethod
    def _epoch_at(seconds_into_hour: float) -> float:
        """Return a unix timestamp that is `seconds_into_hour` past a whole hour."""
        base = 1_700_000_000.0  # whole hour (1_700_000_000 % 3600 == 0)
        assert base % 3600 == 0, "base must be a whole hour"
        return base + seconds_into_hour

    def test_exactly_at_hour_boundary_runs_now(self):
        """t=0s into the hour -> within the window -> wait <= CYCLE_ALIGN_DELAY_SECONDS."""
        wait = seconds_until_next_cycle(self._epoch_at(0.0))
        assert 0 < wait <= CYCLE_ALIGN_DELAY_SECONDS, (
            f"Expected wait in (0, {CYCLE_ALIGN_DELAY_SECONDS}] at t=0s, got {wait:.2f}s. "
            "Previous bug: returned ~3600s, skipping to the following hour."
        )

    def test_mid_window_runs_now(self):
        """t=7s into the hour (inside the 15s window) -> runs in the current window."""
        t = 7.0
        wait = seconds_until_next_cycle(self._epoch_at(t))
        assert 0 < wait <= CYCLE_ALIGN_DELAY_SECONDS - t + 1, (
            f"At t={t}s, expected short wait, got {wait:.2f}s"
        )

    def test_at_cutoff_boundary_runs_now(self):
        """t=CYCLE_ALIGN_DELAY_SECONDS exactly -> still inside the window."""
        wait = seconds_until_next_cycle(self._epoch_at(CYCLE_ALIGN_DELAY_SECONDS))
        assert 0 < wait <= CYCLE_ALIGN_DELAY_SECONDS, (
            f"At the window boundary, expected short wait, got {wait:.2f}s"
        )

    def test_just_outside_window_waits_for_next_hour(self):
        """t=CYCLE_ALIGN_DELAY_SECONDS+1s -> outside the window -> ~3600s wait."""
        wait = seconds_until_next_cycle(self._epoch_at(CYCLE_ALIGN_DELAY_SECONDS + 1.0))
        assert wait > 3000, (
            f"Outside the window, expected ~3600s wait, got {wait:.2f}s"
        )

    def test_mid_hour_waits_for_next_hour(self):
        """t=1800s (30 min past the hour) -> ~1800s wait."""
        wait = seconds_until_next_cycle(self._epoch_at(1800.0))
        assert 1700 < wait < 1900, f"Expected ~1815s wait, got {wait:.2f}s"

    def test_return_always_positive(self):
        """Return value is always > 0 regardless of when we call it."""
        for offset in [0.0, 1.0, 7.0, 15.0, 16.0, 30.0, 59.9, 1800.0, 3599.0]:
            wait = seconds_until_next_cycle(self._epoch_at(offset))
            assert wait > 0, f"Wait must be positive; got {wait} at offset={offset}"


# ══════════════════════════════════════════════════════════════════════════════
# Fix 2 — Nonconsecutive / invalid bar rejection in live inference.
# ══════════════════════════════════════════════════════════════════════════════

class TestNonconsecutiveBarRejection:
    """predict_cascade must raise ValueError when trailing bars are dropped
    or nonconsecutive, while accepting normal continuous FX trading hours."""

    @staticmethod
    def _make_ohlc(n: int = 400, freq: str = "1h", start: str = "2026-01-05") -> pd.DataFrame:
        idx = pd.date_range(start, periods=n, freq=freq)
        close = 1.1000 + np.cumsum(np.random.default_rng(42).normal(0, 5e-4, n))
        return pd.DataFrame(
            {"open": close - 1e-4, "high": close + 3e-4, "low": close - 3e-4, "close": close},
            index=idx,
        )

    def test_gap_in_window_raises(self):
        """Introduce an artificial gap inside the trailing LSTM window; expect ValueError."""
        from void_fx.live.cascade_runner import load_cascade_models, predict_cascade

        load_cascade_models()
        df = self._make_ohlc(400)
        gap_pos = len(df) - LOOKBACK_WINDOW // 2
        df_with_gap = pd.concat([df.iloc[:gap_pos], df.iloc[gap_pos + 1:]]).copy()

        with pytest.raises(ValueError, match="nonconsecutive|invalid or non-finite"):
            predict_cascade(df_with_gap)

    def test_dropped_bar_in_trailing_window_raises(self):
        """If a bar in the trailing 24 bars produces NaN features, dropna drops it
        and predict_cascade must reject rather than silently stitching older bars."""
        from void_fx.live.cascade_runner import load_cascade_models, predict_cascade

        load_cascade_models()
        df = self._make_ohlc(400)
        # Corrupt one bar inside the trailing 24 bars with NaN
        corrupt_idx = len(df) - 5
        df.iloc[corrupt_idx, df.columns.get_loc("close")] = np.nan

        with pytest.raises(ValueError, match="invalid or non-finite|nonconsecutive|Insufficient history"):
            predict_cascade(df)

    def test_consecutive_bars_pass(self):
        """A clean hourly series with no gaps must pass."""
        from void_fx.live.cascade_runner import load_cascade_models, predict_cascade

        load_cascade_models()
        df = self._make_ohlc(450)
        pred = predict_cascade(df)
        assert pred["direction"] in (-1, 1)
        assert 0.0 <= pred["p_expansion"] <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# Fix 3 — Nonfinite / out-of-range model output rejection.
# ══════════════════════════════════════════════════════════════════════════════

class TestNonfiniteOutputRejection:
    """predict_cascade must raise ValueError when any model output is NaN, inf,
    or outside [0, 1], rather than silently comparing NaN against the threshold."""

    @staticmethod
    def _make_ohlc(n: int = 450) -> pd.DataFrame:
        idx = pd.date_range("2026-01-05", periods=n, freq="1h")
        close = 1.1000 + np.cumsum(np.random.default_rng(7).normal(0, 5e-4, n))
        return pd.DataFrame(
            {"open": close - 1e-4, "high": close + 3e-4, "low": close - 3e-4, "close": close},
            index=idx,
        )

    def _inject_bad_output(self, bad_value: float, field: str = "p_expansion"):
        n = LOOKBACK_WINDOW
        good = np.full(n, 0.55, dtype=np.float32)
        out = {
            "p_long_xgb": good.copy(),
            "p_long_lstm": good.copy(),
            "p_long": good.copy(),
            "p_expansion": good.copy(),
            "direction": np.ones(n, dtype=int),
            "warmup_mask": np.ones(n, dtype=bool),
        }
        out[field] = good.copy()
        out[field][-1] = bad_value
        return out

    def test_nan_p_expansion_raises(self):
        from void_fx.live import cascade_runner as cr

        df = self._make_ohlc()
        bad_out = self._inject_bad_output(float("nan"), "p_expansion")
        orig = cr.model
        mock_m = MagicMock()
        mock_m.feature_cols = list(CASCADE_FEATURE_COLS)
        mock_m.scaler.transform = lambda x: x.astype(np.float32)
        mock_m.predict_norm = MagicMock(return_value=bad_out)
        mock_m.config = {"blend_w_xgb": 1.0}
        cr.model = mock_m
        try:
            with pytest.raises(ValueError, match="nonfinite or out of"):
                cr.predict_cascade(df)
        finally:
            cr.model = orig

    def test_inf_p_expansion_raises(self):
        from void_fx.live import cascade_runner as cr

        df = self._make_ohlc()
        bad_out = self._inject_bad_output(float("inf"), "p_expansion")
        orig = cr.model
        mock_m = MagicMock()
        mock_m.feature_cols = list(CASCADE_FEATURE_COLS)
        mock_m.scaler.transform = lambda x: x.astype(np.float32)
        mock_m.predict_norm = MagicMock(return_value=bad_out)
        mock_m.config = {"blend_w_xgb": 1.0}
        cr.model = mock_m
        try:
            with pytest.raises(ValueError, match="nonfinite or out of"):
                cr.predict_cascade(df)
        finally:
            cr.model = orig

    def test_out_of_range_output_raises(self):
        from void_fx.live import cascade_runner as cr

        df = self._make_ohlc()
        bad_out = self._inject_bad_output(1.5, "p_expansion")
        orig = cr.model
        mock_m = MagicMock()
        mock_m.feature_cols = list(CASCADE_FEATURE_COLS)
        mock_m.scaler.transform = lambda x: x.astype(np.float32)
        mock_m.predict_norm = MagicMock(return_value=bad_out)
        mock_m.config = {"blend_w_xgb": 1.0}
        cr.model = mock_m
        try:
            with pytest.raises(ValueError, match="nonfinite or out of"):
                cr.predict_cascade(df)
        finally:
            cr.model = orig


# ══════════════════════════════════════════════════════════════════════════════
# Fix 4 — Telemetry: predict_cascade returns blend weights.
# ══════════════════════════════════════════════════════════════════════════════

class TestTelemetryEnrichment:
    """predict_cascade must include blend_w_xgb so callers can log it and
    compute the threshold gap without re-reading cascade_config.json."""

    @staticmethod
    def _make_ohlc(n: int = 450) -> pd.DataFrame:
        idx = pd.date_range("2026-01-05", periods=n, freq="1h")
        close = 1.1000 + np.cumsum(np.random.default_rng(99).normal(0, 5e-4, n))
        return pd.DataFrame(
            {"open": close - 1e-4, "high": close + 3e-4, "low": close - 3e-4, "close": close},
            index=idx,
        )

    def test_blend_weight_in_result(self):
        from void_fx.live.cascade_runner import load_cascade_models, predict_cascade
        load_cascade_models()
        pred = predict_cascade(self._make_ohlc())
        assert "blend_w_xgb" in pred, "predict_cascade must return 'blend_w_xgb'"
        bw = pred["blend_w_xgb"]
        assert 0.0 <= bw <= 1.0, f"blend_w_xgb={bw} is outside [0, 1]"

    def test_threshold_gap_computable(self):
        from void_fx.live.cascade_runner import PROBABILITY_THRESHOLD, load_cascade_models, predict_cascade
        load_cascade_models()
        pred = predict_cascade(self._make_ohlc())
        gap = pred["p_expansion"] - PROBABILITY_THRESHOLD
        assert np.isfinite(gap), "threshold gap must be finite"
        if gap >= 0:
            assert pred["p_expansion"] >= PROBABILITY_THRESHOLD
        else:
            assert pred["p_expansion"] < PROBABILITY_THRESHOLD
