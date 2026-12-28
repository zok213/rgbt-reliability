"""Regression tests for non-finite tracker inputs and degenerate registration inputs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rgbt_core.registration import CoarseRGBTRegistrar, compute_modality_invariant_edges
from rgbt_core.tracker import UNC_CAP, UncertaintyAwareRGBTTracker


def test_nan_inf_uncertainty_tracker():
    t = UncertaintyAwareRGBTTracker()
    boxes = np.array([[0, 0, 10, 10], [50, 50, 70, 70]], dtype=float)
    scores = np.array([0.9, 0.8])
    unc = np.array([np.nan, np.inf])
    out = t.update(boxes, scores, uncertainties=unc)
    assert len(out) == 2
    assert out[0]["uncertainty"] == 0.0
    assert out[1]["uncertainty"] == UNC_CAP
    assert all(math.isfinite(r["uncertainty"]) and np.all(np.isfinite(r["box_xyxy"])) for r in out)


def test_nonfinite_boxes_scores_filtered():
    t = UncertaintyAwareRGBTTracker()
    boxes = np.array([[0, 0, 10, 10], [np.nan, 0, 10, 10], [5, 5, 15, 15]], dtype=float)
    scores = np.array([0.9, 0.8, np.inf])
    out = t.update(boxes, scores)
    assert len(out) == 1
    assert out[0]["score"] == pytest.approx(0.9)


def test_zero_norm_nan_embedding_association_stays_finite():
    t = UncertaintyAwareRGBTTracker()
    boxes = np.array([[0, 0, 20, 20]], dtype=float)
    scores = np.array([0.95])
    out1 = t.update(boxes, scores, embeddings=np.array([[1.0, 0.0]]))
    assert len(out1) == 1
    tid = out1[0]["track_id"]

    # Frame 2: valid box with NaN embedding matches existing track without poisoning prototype
    out2 = t.update(
        np.array([[1, 1, 21, 21], [100, 100, 120, 120]], dtype=float),
        np.array([0.9, 0.85]),
        embeddings=np.array([[np.nan, 1.0], [0.0, 0.0]]),
    )
    assert len(out2) == 2
    assert any(r["track_id"] == tid for r in out2)
    assert t.tracks[0].embedding is not None
    assert np.all(np.isfinite(t.tracks[0].embedding))


def test_registration_empty_input():
    r = CoarseRGBTRegistrar()
    rgb = np.zeros((0, 0), dtype=np.uint8)
    ir = np.ones((4, 4), dtype=np.uint8)
    _, nb, na, acc, reason = r.estimate(rgb, ir)
    assert acc is False
    assert nb == 0.0 and na == 0.0
    assert reason == "empty_input"
    res = r.register(rgb, ir)
    assert res.accepted is False
    assert res.reason == "empty_input"


def test_registration_nan_pixels():
    rgb = np.full((8, 8), np.nan, dtype=np.float32)
    edges = compute_modality_invariant_edges(rgb)
    assert edges.shape == (8, 8)
    assert np.all(np.isfinite(edges))


def test_registration_invalid_params():
    with pytest.raises(ValueError, match="scales"):
        CoarseRGBTRegistrar(scales=())
    with pytest.raises(ValueError, match="max_disp_frac"):
        CoarseRGBTRegistrar(max_disp_frac=0.0)
    with pytest.raises(ValueError, match="max_disp_frac"):
        CoarseRGBTRegistrar(max_disp_frac=float("nan"))
