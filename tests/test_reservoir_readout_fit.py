"""Tests for iterator hyperparameters and input shape validation in flybrain.reservoir.Readout.fit."""
import numpy as np
import pytest

from flybrain.reservoir import Readout


def test_readout_fit_accepts_single_pass_generator_components_and_lambdas():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 8)).astype(np.float32)
    y = (X[:, 0] * 2.0 - X[:, 1]).astype(np.float32)

    expected = Readout.fit(X, y, kind="ridge", components=(2, 5), lambdas=(0.01, 1.0))
    got = Readout.fit(
        X,
        y,
        kind="ridge",
        components=(k for k in (2, 5)),
        lambdas=(lam for lam in (0.01, 1.0)),
    )
    assert got.components == expected.components
    assert got.lam == expected.lam
    assert np.isclose(got.cv_score, expected.cv_score)
    assert np.allclose(got.predict(X), expected.predict(X))


def test_readout_fit_validates_x_ndim_y_length_and_nonempty_grid():
    X = np.ones((10, 4), dtype=np.float32)
    y = np.arange(10, dtype=np.float32)

    with pytest.raises(ValueError, match="2D"):
        Readout.fit(np.ones(10, dtype=np.float32), y)

    with pytest.raises(ValueError, match="target row per sample"):
        Readout.fit(X, np.arange(12, dtype=np.float32))

    with pytest.raises(ValueError, match="target row per sample"):
        Readout.fit(X, np.arange(8, dtype=np.float32))

    with pytest.raises(ValueError, match="non-empty"):
        Readout.fit(X, y, components=(), lambdas=(1.0,))

    with pytest.raises(ValueError, match="non-empty"):
        Readout.fit(X, y, components=(2,), lambdas=())
