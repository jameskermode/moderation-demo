import numpy as np

from moderation.plots import histogram_overlay, qq_plot


def _fake_pair(seed=0):
    rng = np.random.default_rng(seed)
    raw = 5.0 + 90.0 * rng.beta(2.5, 2.5, size=200)
    moderated = raw * 0.9 + 5.0  # monotone, different distribution
    return raw, moderated


def test_qq_plot_writes_png(tmp_path):
    raw, moderated = _fake_pair()
    out = tmp_path / "qq.png"
    qq_plot(raw, moderated, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_histogram_overlay_writes_png(tmp_path):
    raw, moderated = _fake_pair(seed=1)
    out = tmp_path / "hist.png"
    histogram_overlay(raw, moderated, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_qq_plot_handles_nan(tmp_path):
    raw, moderated = _fake_pair(seed=2)
    raw[0] = np.nan
    moderated[0] = np.nan
    out = tmp_path / "qq_nan.png"
    qq_plot(raw, moderated, out)  # should not raise
    assert out.exists()


def test_histogram_overlay_handles_nan(tmp_path):
    raw, moderated = _fake_pair(seed=3)
    raw[:5] = np.nan
    moderated[:5] = np.nan
    out = tmp_path / "hist_nan.png"
    histogram_overlay(raw, moderated, out)
    assert out.exists()
