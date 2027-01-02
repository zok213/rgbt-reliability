"""Upstream coarse cross-modal RGB-T geometric registration.

Provides a lightweight, deterministic OpenCV/NumPy calibration stage
(``CoarseRGBTRegistrar``) designed to run *before* ``GatedSpatialFusion_V5``'s
bounded feature-level residual flow (``±max_shift_px``). It aligns large
cross-sensor translation, scale/FoV, rotation, and projective homography
mismatches using polarity-invariant Scharr gradient magnitude maps, optional
phase-correlation translation seeding, multi-scale ``cv2.findTransformECC``,
and geometric + NCC acceptance safety gates.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np


_MOTION_MAP = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
    "homography": cv2.MOTION_HOMOGRAPHY,
}


@dataclass
class RegistrationResult:
    """Output container for ``CoarseRGBTRegistrar.register``."""

    warped_ir: np.ndarray
    warp_matrix: np.ndarray
    motion_model: str
    ncc_before: float
    ncc_after: float
    accepted: bool
    reason: str
    elapsed_ms: float


def compute_modality_invariant_edges(img: np.ndarray, blur_sigma: float = 1.2) -> np.ndarray:
    """Convert an RGB or single-channel IR image to a normalized Scharr edge map.

    Using gradient *magnitude* removes thermal-vs-visible polarity inversions
    while preserving structural object boundaries shared across modalities.
    """
    arr = np.asarray(img)
    if arr.dtype == np.uint16:
        gray = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        gray = arr.astype(np.float32) / 255.0
    else:
        gray = arr.astype(np.float32)
        finite_vals = gray[np.isfinite(gray)]
        gmax = float(np.max(finite_vals)) if finite_vals.size else 1.0
        gray = np.nan_to_num(gray, nan=0.0, posinf=gmax, neginf=0.0)
        if gmax > 1.5:
            gray = gray / (65535.0 if gmax > 255.5 else 255.0)
        gray = np.clip(gray, 0.0, 1.0)

    if gray.ndim == 3:
        if gray.shape[2] >= 3:
            # Assumes RGB channel order (standard in rgbt-reliability pipelines).
            gray = 0.299 * gray[:, :, 0] + 0.587 * gray[:, :, 1] + 0.114 * gray[:, :, 2]
        else:
            gray = gray[:, :, 0]

    if blur_sigma > 0.0:
        gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma))

    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)

    mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
    p99 = float(np.percentile(mag, 99.0)) if mag.size else 0.0
    if p99 > 1e-6:
        mag = np.clip(mag / p99, 0.0, 1.0)
    else:
        mag = np.zeros_like(mag, dtype=np.float32)
    return mag.astype(np.float32, copy=False)


def masked_edge_ncc(e1: np.ndarray, e2: np.ndarray, mask: np.ndarray | None = None, min_overlap: float = 0.25) -> float:
    """Compute zero-mean normalized cross-correlation over a valid overlap mask."""
    if mask is None:
        a = e1.reshape(-1)
        b = e2.reshape(-1)
    else:
        valid = mask > 0.5
        if float(valid.mean()) < min_overlap:
            return 0.0
        a = e1[valid]
        b = e2[valid]

    if a.size < 16:
        return 0.0
    a = a - float(a.mean())
    b = b - float(b.mean())
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denom < 1e-8:
        return 0.0
    return float(np.sum(a * b) / denom)


def _identity_matrix(motion_model: str) -> np.ndarray:
    if motion_model == "homography":
        return np.eye(3, dtype=np.float32)
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def _warp_with_matrix(img: np.ndarray, warp: np.ndarray, motion_model: str, dsize: tuple[int, int]) -> np.ndarray:
    """Warp ``input`` image into ``template`` coordinates using ECC's inverse-map convention.

    ``cv2.findTransformECC(template=e_rgb, input=e_ir, ...)`` returns ``W``
    mapping ``template -> input``, so resampling ``ir`` into ``rgb`` space
    requires ``cv2.WARP_INVERSE_MAP``.
    """
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    if motion_model == "homography":
        return cv2.warpPerspective(img, warp, dsize, flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(img, warp, dsize, flags=flags, borderMode=cv2.BORDER_REPLICATE)


def _warp_mask(h: int, w: int, warp: np.ndarray, motion_model: str) -> np.ndarray:
    ones = np.ones((h, w), dtype=np.float32)
    flags = cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP
    if motion_model == "homography":
        return cv2.warpPerspective(ones, warp, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return cv2.warpAffine(ones, warp, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def _scale_warp(warp: np.ndarray, motion_model: str, ratio: float) -> np.ndarray:
    if motion_model == "homography":
        s = np.array([[ratio, 0.0, 0.0], [0.0, ratio, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        s_inv = np.array([[1.0 / ratio, 0.0, 0.0], [0.0, 1.0 / ratio, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return (s @ warp.astype(np.float32) @ s_inv).astype(np.float32)
    out = warp.astype(np.float32).copy()
    out[:2, 2] *= float(ratio)
    return out


def _is_geometrically_plausible(
    warp: np.ndarray,
    motion_model: str,
    h: int,
    w: int,
    max_disp_frac: float,
    det_range: tuple[float, float] = (0.45, 2.2),
) -> bool:
    if not np.all(np.isfinite(warp)):
        return False

    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
    if motion_model == "homography":
        try:
            inv_w = np.linalg.inv(warp.astype(np.float64))
        except np.linalg.LinAlgError:
            return False
        det = float(np.linalg.det(warp[:2, :2]))
        c_h = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1)
        mapped_h = (inv_w @ c_h.T).T
        if np.any(np.abs(mapped_h[:, 2]) < 1e-4):
            return False
        mapped = mapped_h[:, :2] / mapped_h[:, 2:3]
    else:
        det = float(np.linalg.det(warp[:2, :2]))
        m3 = np.vstack([warp.astype(np.float64), [0.0, 0.0, 1.0]])
        try:
            inv_m = np.linalg.inv(m3)
        except np.linalg.LinAlgError:
            return False
        c_h = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1)
        mapped = (inv_m[:2, :] @ c_h.T).T

    if not (det_range[0] <= abs(det) <= det_range[1]):
        return False

    max_disp = float(np.max(np.linalg.norm(mapped - corners, axis=1)))
    if max_disp > max_disp_frac * float(max(h, w)):
        return False
    return True


class CoarseRGBTRegistrar:
    """Multi-scale cross-modal Scharr-ECC coarse registrar with safety gates."""

    def __init__(
        self,
        motion_model: str = "affine",
        scales: tuple[float, ...] = (0.25, 0.5, 1.0),
        max_iter: int = 80,
        eps: float = 1e-4,
        min_ncc_gain: float = 0.01,
        min_ncc_after: float = 0.08,
        min_edge_std: float = 1e-3,
        max_disp_frac: float = 0.35,
        use_phase_init: bool = True,
        blur_sigma: float = 1.2,
    ) -> None:
        if motion_model not in _MOTION_MAP:
            raise ValueError(f"Unsupported motion_model={motion_model!r}; choose from {sorted(_MOTION_MAP)}")
        self.motion_model = motion_model
        self.cv_motion = _MOTION_MAP[motion_model]
        self.scales = tuple(sorted(float(s) for s in scales if 0.0 < s <= 1.0))
        if not self.scales:
            raise ValueError('scales must contain at least one value in (0, 1]')
        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.eps = float(eps)
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError("eps must be finite and > 0")
        self.min_ncc_gain = float(min_ncc_gain)
        self.min_ncc_after = float(min_ncc_after)
        self.min_edge_std = float(min_edge_std)
        if not math.isfinite(self.min_edge_std) or self.min_edge_std < 0.0:
            raise ValueError("min_edge_std must be finite and >= 0")
        self.max_disp_frac = float(max_disp_frac)
        if not math.isfinite(self.max_disp_frac) or self.max_disp_frac <= 0.0:
            raise ValueError('max_disp_frac must be finite and > 0')
        self.use_phase_init = bool(use_phase_init)
        self.blur_sigma = float(blur_sigma)
        if not math.isfinite(self.blur_sigma) or self.blur_sigma < 0.0:
            raise ValueError("blur_sigma must be finite and >= 0")

    def estimate(self, rgb_img: np.ndarray, ir_img: np.ndarray) -> tuple[np.ndarray, float, float, bool, str]:
        """Estimate coarse warp mapping RGB (template) -> IR (input) coordinates."""
        if rgb_img.size == 0 or ir_img.size == 0 or rgb_img.ndim < 2 or ir_img.ndim < 2:
            identity = _identity_matrix(self.motion_model)
            return identity, 0.0, 0.0, False, 'empty_input'
        h, w = rgb_img.shape[:2]
        if ir_img.shape[:2] != (h, w):
            ir_work = cv2.resize(ir_img, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            ir_work = ir_img

        e_rgb = compute_modality_invariant_edges(rgb_img, blur_sigma=self.blur_sigma)
        e_ir = compute_modality_invariant_edges(ir_work, blur_sigma=self.blur_sigma)
        identity = _identity_matrix(self.motion_model)

        if float(e_rgb.std()) < self.min_edge_std or float(e_ir.std()) < self.min_edge_std:
            return identity, 0.0, 0.0, False, "low_edge_energy"

        ncc_before = masked_edge_ncc(e_rgb, e_ir)
        warp = identity.copy()

        if self.use_phase_init:
            try:
                hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
                (sx, sy), _ = cv2.phaseCorrelate(e_rgb * hann, e_ir * hann)
                if math.isfinite(sx) and math.isfinite(sy) and math.hypot(sx, sy) <= self.max_disp_frac * max(h, w):
                    cand = identity.copy()
                    cand[0, 2] = float(sx)
                    cand[1, 2] = float(sy)
                    e_seed = _warp_with_matrix(e_ir, cand, self.motion_model, (w, h))
                    m_seed = _warp_mask(h, w, cand, self.motion_model)
                    if masked_edge_ncc(e_rgb, e_seed, m_seed) > ncc_before:
                        warp = cand
            except cv2.error:
                pass

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, self.max_iter, self.eps)
        prev_scale = 1.0
        for si, sc in enumerate(self.scales):
            sw = max(32, int(round(w * sc)))
            sh = max(32, int(round(h * sc)))
            if si == 0:
                warp_s = _scale_warp(warp, self.motion_model, sc)
            else:
                warp_s = _scale_warp(warp, self.motion_model, sc / prev_scale)

            e_r_s = cv2.resize(e_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if sc < 0.999 else e_rgb
            e_i_s = cv2.resize(e_ir, (sw, sh), interpolation=cv2.INTER_AREA) if sc < 0.999 else e_ir

            try:
                _, warp_new = cv2.findTransformECC(
                    templateImage=e_r_s,
                    inputImage=e_i_s,
                    warpMatrix=warp_s.astype(np.float32),
                    motionType=self.cv_motion,
                    criteria=criteria,
                    inputMask=None,
                    gaussFiltSize=5,
                )
                if np.all(np.isfinite(warp_new)):
                    warp = warp_new.astype(np.float32)
                else:
                    warp = warp_s
            except cv2.error:
                warp = warp_s
            prev_scale = sc

        if abs(prev_scale - 1.0) > 1e-6:
            warp = _scale_warp(warp, self.motion_model, 1.0 / prev_scale)

        if not _is_geometrically_plausible(warp, self.motion_model, h, w, max_disp_frac=self.max_disp_frac):
            return identity, ncc_before, ncc_before, False, "implausible_geometry"

        e_warped = _warp_with_matrix(e_ir, warp, self.motion_model, (w, h))
        mask = _warp_mask(h, w, warp, self.motion_model)
        ncc_after = masked_edge_ncc(e_rgb, e_warped, mask)

        if ncc_after < self.min_ncc_after:
            return identity, ncc_before, ncc_after, False, "ncc_below_floor"
        if ncc_after < ncc_before + self.min_ncc_gain:
            return identity, ncc_before, ncc_after, False, "ncc_not_improved"

        return warp, ncc_before, ncc_after, True, "ok"

    def register(self, rgb_img: np.ndarray, ir_img: np.ndarray) -> RegistrationResult:
        """Align ``ir_img`` to ``rgb_img`` coordinates with safety fallback."""
        t0 = time.perf_counter()
        if rgb_img.size == 0 or ir_img.size == 0 or rgb_img.ndim < 2 or ir_img.ndim < 2:
            identity = _identity_matrix(self.motion_model)
            h = rgb_img.shape[0] if rgb_img.ndim >= 2 and rgb_img.shape[0] > 0 else 1
            w = rgb_img.shape[1] if rgb_img.ndim >= 2 and rgb_img.shape[1] > 0 else 1
            warped_ir = np.zeros((h, w), dtype=np.uint8)
            return RegistrationResult(
                warped_ir=warped_ir,
                warp_matrix=identity,
                motion_model=self.motion_model,
                ncc_before=0.0,
                ncc_after=0.0,
                accepted=False,
                reason='empty_input',
                elapsed_ms=round((time.perf_counter()-t0)*1000.0, 2),
            )
        h, w = rgb_img.shape[:2]
        ir_work = cv2.resize(ir_img, (w, h), interpolation=cv2.INTER_LINEAR) if ir_img.shape[:2] != (h, w) else ir_img
        warp, ncc_before, ncc_after, accepted, reason = self.estimate(rgb_img, ir_work)
        warped_ir = _warp_with_matrix(ir_work, warp, self.motion_model, (w, h)) if accepted else ir_work.copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RegistrationResult(
            warped_ir=warped_ir,
            warp_matrix=warp,
            motion_model=self.motion_model,
            ncc_before=round(float(ncc_before), 4),
            ncc_after=round(float(ncc_after), 4),
            accepted=accepted,
            reason=reason,
            elapsed_ms=round(float(elapsed_ms), 2),
        )
