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
    boxes = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [np.nan, 0.0, 10.0, 10.0],
            [5.0, 5.0, 15.0, 15.0],
            [-1e308, 0.0, 1e308, 10.0],  # finite coords whose width overflows to +inf
            [1e308, 0.0, 1e308, 10.0],   # finite coords whose sum overflows to +inf
        ],
        dtype=float,
    )
    scores = np.array([0.9, 0.8, np.inf, 0.95, 0.95])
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

    # Frame 2: valid box with NaN embedding matches existing track without poisoning prototype;
    # zero-norm detection spawns track 2 without storing a zero prototype.
    out2 = t.update(
        np.array([[1, 1, 21, 21], [100, 100, 120, 120]], dtype=float),
        np.array([0.9, 0.85]),
        embeddings=np.array([[np.nan, 1.0], [0.0, 0.0]]),
    )
    assert len(out2) == 2
    assert any(r["track_id"] == tid for r in out2)
    assert t.tracks[0].embedding is not None
    assert np.all(np.isfinite(t.tracks[0].embedding))
    assert np.allclose(t.tracks[0].embedding, [1.0, 0.0])
    assert t.tracks[1].embedding is None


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
    assert res.warped_ir.shape == (1, 1)

    rgb2 = np.zeros((6, 8), dtype=np.uint8)
    ir_1d = np.ones((4,), dtype=np.uint8)
    res2 = r.register(rgb2, ir_1d)
    assert res2.accepted is False
    assert res2.warped_ir.shape == (6, 8)


def test_registration_nan_pixels():
    # Include both strong finite edges and NaN pixels so unsanitized percentile yields NaN.
    rgb = np.zeros((16, 16), dtype=np.float32)
    rgb[:, 8:] = 1.0
    rgb[0, 0] = np.nan
    edges = compute_modality_invariant_edges(rgb)
    assert edges.shape == (16, 16)
    assert np.all(np.isfinite(edges))
    assert float(edges.max()) > 0.0


def test_registration_invalid_params():
    with pytest.raises(ValueError, match="scales"):
        CoarseRGBTRegistrar(scales=())
    with pytest.raises(ValueError, match="max_disp_frac"):
        CoarseRGBTRegistrar(max_disp_frac=0.0)
    with pytest.raises(ValueError, match="max_disp_frac"):
        CoarseRGBTRegistrar(max_disp_frac=float("nan"))


def test_registration_nan_pixels_in_255_scale_float_preserves_edges():
    rgb = np.zeros((16, 16), dtype=np.float32)
    rgb[:, 8:] = 200.0
    rgb[0, 0] = np.nan
    rgb[1, 1] = np.inf
    edges = compute_modality_invariant_edges(rgb)
    assert edges.shape == (16, 16)
    assert np.all(np.isfinite(edges))
    assert float(edges[:, 7:9].max()) > 0.5


def test_registration_extra_invalid_params():
    with pytest.raises(ValueError, match="max_iter"):
        CoarseRGBTRegistrar(max_iter=0)
    with pytest.raises(ValueError, match="eps"):
        CoarseRGBTRegistrar(eps=0.0)
    with pytest.raises(ValueError, match="blur_sigma"):
        CoarseRGBTRegistrar(blur_sigma=-1.0)
    with pytest.raises(ValueError, match="min_edge_std"):
        CoarseRGBTRegistrar(min_edge_std=float("nan"))


def test_tracker_joseph_covariance_stays_symmetric_psd():
    t = UncertaintyAwareRGBTTracker()
    for i in range(50):
        unc = 0.0 if i % 2 == 0 else UNC_CAP
        boxes = np.array([[i * 1.0, i * 0.5, i * 1.0 + 20.0, i * 0.5 + 30.0]], dtype=float)
        t.update(boxes, np.array([0.9]), uncertainties=np.array([unc]))
    assert len(t.tracks) == 1
    P = t.tracks[0].P
    assert np.all(np.isfinite(P))
    assert np.allclose(P, P.T, atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(P))) > 0.0


def test_tracker_rejects_length_mismatch_and_inverted_boxes():
    t = UncertaintyAwareRGBTTracker()
    with pytest.raises(ValueError, match="scores length"):
        t.update(np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([0.9, 0.8]))

    boxes = np.array([[0.0, 0.0, 20.0, 20.0], [50.0, 50.0, 10.0, 10.0], [5.0, 5.0, 5.0, 15.0]], dtype=float)
    out = t.update(boxes, np.array([0.9, 0.9, 0.9]))
    assert len(out) == 1
    assert out[0]["track_id"] == 1
