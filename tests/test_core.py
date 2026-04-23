import numpy as np
import pytest
from scipy import stats

from moderation import Moderator, build_moderator, moderate


# ------------------------------------------------------------------
# (mean, std) target
# ------------------------------------------------------------------


def _raw_cohort(n=500, seed=0, lo=5.0, hi=95.0):
    rng = np.random.default_rng(seed)
    # Beta-shaped marks scaled into (lo, hi), strictly interior
    x = rng.beta(2.5, 2.5, size=n)
    return lo + x * (hi - lo)


class TestMeanStdTarget:
    def test_rank_preserved(self):
        raw = _raw_cohort(seed=1)
        y = moderate(raw, target=(55.0, 12.0))
        r = stats.spearmanr(raw, y).statistic
        assert r == pytest.approx(1.0)

    def test_mean_within_tolerance(self):
        raw = _raw_cohort(seed=2)
        target_mean = 55.0
        y = moderate(raw, target=(target_mean, 12.0))
        assert abs(y.mean() - target_mean) <= 0.1

    def test_std_roughly_matches_target(self):
        raw = _raw_cohort(seed=3)
        y = moderate(raw, target=(55.0, 12.0))
        # Linear rescale → std matches up to endpoint-clipping effects, which should be tiny for interior cohorts
        assert y.std(ddof=0) == pytest.approx(12.0, abs=0.2)

    def test_endpoints_fixed_when_configured(self):
        raw = np.concatenate([[0.0], _raw_cohort(n=50, seed=4), [100.0]])
        y = moderate(raw, target=(55.0, 12.0), fix_endpoints=True)
        assert y[0] == 0.0
        assert y[-1] == 100.0

    def test_endpoints_not_forced_when_disabled(self):
        raw = np.concatenate([[0.0], _raw_cohort(n=50, seed=5), [100.0]])
        y = moderate(raw, target=(55.0, 12.0), fix_endpoints=False)
        # Linear rescale of 0 and 100 is in general not 0 and 100
        assert y[0] != 0.0 or y[-1] != 100.0

    def test_monotone_across_full_range(self):
        raw = _raw_cohort(seed=6)
        m = build_moderator(raw, target=(55.0, 12.0), fix_endpoints=True)
        grid = np.linspace(0.0, 100.0, 1001)
        yg = m(grid)
        assert np.all(np.diff(yg) >= -1e-12)

    def test_ties_preserved(self):
        raw = np.array([50.0, 50.0, 60.0, 60.0, 70.0, 80.0])
        y = moderate(raw, target=(55.0, 10.0), fix_endpoints=True)
        assert y[0] == pytest.approx(y[1])
        assert y[2] == pytest.approx(y[3])

    def test_zero_variance_raw(self):
        raw = np.full(20, 42.0)
        y = moderate(raw, target=(55.0, 12.0), fix_endpoints=True)
        assert np.allclose(y, 55.0)


# ------------------------------------------------------------------
# empirical-CDF target (reference sample array)
# ------------------------------------------------------------------


class TestCdfTarget:
    def test_rank_preserved(self):
        raw = _raw_cohort(n=500, seed=10)
        rng = np.random.default_rng(11)
        target = 5.0 + 90.0 * rng.beta(3.0, 2.0, size=500)
        y = moderate(raw, target=target)
        r = stats.spearmanr(raw, y).statistic
        assert r == pytest.approx(1.0)

    def test_mean_within_tolerance(self):
        # Identical distribution for raw and target so moderated mean tracks target mean.
        rng = np.random.default_rng(12)
        raw = 5.0 + 90.0 * rng.beta(3.0, 2.0, size=1000)
        target = 5.0 + 90.0 * rng.beta(3.0, 2.0, size=1000)
        y = moderate(raw, target=target, fix_endpoints=False)
        assert abs(y.mean() - target.mean()) <= 0.5  # sampling noise

    def test_endpoints_fixed_when_configured(self):
        raw = np.concatenate([[0.0], _raw_cohort(n=50, seed=13), [100.0]])
        rng = np.random.default_rng(14)
        target = 5.0 + 90.0 * rng.beta(3.0, 2.0, size=500)
        y = moderate(raw, target=target, fix_endpoints=True)
        assert y[0] == 0.0
        assert y[-1] == 100.0

    def test_monotone_across_full_range(self):
        raw = _raw_cohort(seed=15)
        rng = np.random.default_rng(16)
        target = 5.0 + 90.0 * rng.beta(3.0, 2.0, size=400)
        m = build_moderator(raw, target=target, fix_endpoints=True)
        grid = np.linspace(0.0, 100.0, 1001)
        yg = m(grid)
        assert np.all(np.diff(yg) >= -1e-12)

    def test_ties_preserved(self):
        raw = np.array([50.0, 50.0, 60.0, 70.0, 80.0, 80.0])
        rng = np.random.default_rng(17)
        target = 5.0 + 90.0 * rng.beta(3.0, 2.0, size=500)
        y = moderate(raw, target=target, fix_endpoints=True)
        assert y[0] == pytest.approx(y[1])
        assert y[-1] == pytest.approx(y[-2])


class TestModeratorObject:
    def test_is_callable_and_exposes_knots(self):
        raw = _raw_cohort(seed=20)
        m = build_moderator(raw, target=(55.0, 12.0))
        assert isinstance(m, Moderator)
        assert m.xs.ndim == 1 and m.ys.ndim == 1
        assert m.xs.size == m.ys.size
        # knots are sorted on the raw axis and monotone on the moderated axis
        assert np.all(np.diff(m.xs) >= 0)
        assert np.all(np.diff(m.ys) >= -1e-12)

    def test_call_equals_moderate(self):
        raw = _raw_cohort(seed=21)
        m = build_moderator(raw, target=(55.0, 12.0))
        y_direct = moderate(raw, target=(55.0, 12.0))
        np.testing.assert_allclose(m(raw), y_direct)
