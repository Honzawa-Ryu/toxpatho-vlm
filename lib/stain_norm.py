"""Stain normalization / background masking for H&E patches.

docs/plan.md 5.4 calls for Macenko normalization + background masking applied
upstream of every model. Macenko is an H&E-specific method (it decomposes the
optical density image into a hematoxylin and an eosin stain vector); it is
not meaningful for Masson trichrome (a 3-color stain), so it is only applied
when stain == "he". MT patches still get background masking, just no color
normalization. See extract_patch_embeddings/experiment.py for how the two
are dispatched.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Standard Macenko reference stain matrix + max concentrations (commonly used
# defaults, e.g. Vahadane/StainTools implementations), so every patch -- from
# every organ/model -- is normalized towards the same reference appearance.
_REF_STAIN_MATRIX = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
_REF_MAX_CONC = np.array([1.9705, 1.0308])

_OD_THRESHOLD = 0.15  # optical density below this is treated as background/white
_ANGULAR_PERCENTILE = 1  # robust extremes for the stain-vector angle


def is_background(patch_rgb: np.ndarray, white_threshold: int = 235, max_bg_frac: float = 0.9) -> bool:
    """Heuristic tissue/background mask: True if the patch is mostly blank slide."""
    gray = patch_rgb.mean(axis=-1)
    bg_frac = (gray > white_threshold).mean()
    return bg_frac > max_bg_frac


def macenko_normalize(image: Image.Image) -> Image.Image:
    """Normalize an H&E patch to a fixed reference stain appearance (Macenko et al. 2009).

    Returns the input image unchanged (rather than raising) if the patch has
    too few non-background pixels to estimate stain vectors from (can happen
    for near-blank patches at tissue edges).
    """
    rgb = np.asarray(image, dtype=np.float64)
    h, w, _ = rgb.shape
    pixels = rgb.reshape(-1, 3)

    od = -np.log10((pixels + 1.0) / 256.0)
    od_tissue = od[np.all(od > _OD_THRESHOLD, axis=1)]
    if od_tissue.shape[0] < 100:
        return image

    # Top-2 eigenvectors of the OD covariance span the stain plane.
    cov = np.cov(od_tissue.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    plane = eigvecs[:, [-1, -2]]

    proj = od_tissue @ plane
    angles = np.arctan2(proj[:, 1], proj[:, 0])
    min_angle = np.percentile(angles, _ANGULAR_PERCENTILE)
    max_angle = np.percentile(angles, 100 - _ANGULAR_PERCENTILE)

    v_min = plane @ np.array([np.cos(min_angle), np.sin(min_angle)])
    v_max = plane @ np.array([np.cos(max_angle), np.sin(max_angle)])
    # Order as (hematoxylin, eosin): hematoxylin has the larger red OD component.
    if v_min[0] > v_max[0]:
        stain_matrix = np.stack([v_min, v_max], axis=1)
    else:
        stain_matrix = np.stack([v_max, v_min], axis=1)
    stain_matrix = np.clip(stain_matrix, a_min=1e-6, a_max=None)

    concentrations, *_ = np.linalg.lstsq(stain_matrix, od.T, rcond=None)
    max_conc = np.percentile(concentrations, 99, axis=1)
    max_conc[max_conc == 0] = 1e-6

    normalized_conc = concentrations * (_REF_MAX_CONC / max_conc)[:, None]
    od_normalized = _REF_STAIN_MATRIX @ normalized_conc
    rgb_normalized = 256.0 * np.exp(-od_normalized.T * np.log(10)) - 1.0
    rgb_normalized = np.clip(rgb_normalized, 0, 255).reshape(h, w, 3).astype(np.uint8)

    return Image.fromarray(rgb_normalized)
