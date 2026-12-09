"""Regression: a cycle holding two discharge sweeps separated by a long idle
gap (seen in Oxford cell1 cycles 3200 and 4500) must not have the gap counted
as charge."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_pipeline as rp  # noqa: E402

s3 = rp._s3()
NOM = 0.74


def _sweep(t0, n=750, i=-0.04, dt=75.0):
    t = t0 + np.arange(n) * dt
    v = np.linspace(4.19, 2.72, n) - 0.05 * np.sin(np.linspace(0, 3 * np.pi, n))
    v = np.minimum.accumulate(v)
    cap = np.abs(i) * (t - t0) / 3600.0
    return pd.DataFrame({"time": t, "voltage": v, "current": i, "capacity": -cap})


def _extract(half):
    return s3.QVExtractor(s3.FeatureConfig(), NOM).extract(half)


def test_two_sweeps_with_gap_match_single_sweep():
    single = _sweep(0.0)
    double = pd.concat([single, _sweep(single.time.iloc[-1] + 546_000.0)],
                       ignore_index=True)
    q1, _, info1 = _extract(single)
    q2, _, info2 = _extract(double)
    assert info1["ok"] and info2["ok"]
    assert info2["n_segments"] == 2
    assert np.nanmax(q2) < 1.5 * NOM
    np.testing.assert_allclose(np.nanmax(q2), np.nanmax(q1), rtol=1e-6)


def test_implausible_charge_is_rejected():
    half = _sweep(0.0, dt=750.0)        # uniform but 10x-stretched clock -> ~6 Ah
    q, _, info = _extract(half)
    assert q is None
    assert info["fail_reason"].startswith("implausible_charge")
