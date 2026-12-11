"""HSV-based lesion-area severity pseudo-labeling for tomato leaf images."""

from __future__ import annotations

import cv2
import numpy as np

# Tuned OpenCV HSV thresholds (H: 0-179, S: 0-255, V: 0-255)
# Tuned from baseline (S>40, H[35,85]) so healthy leaves sit near 0 by excluding
# low-saturation bluish-grey background cloth and dark shadow pixels.
DEFAULT_SAT_MIN = 60
DEFAULT_VAL_MIN = 40
DEFAULT_HUE_GREEN_LOW = 32
DEFAULT_HUE_GREEN_HIGH = 90


def estimate_severity(
    image_bgr: np.ndarray,
    sat_min: int = DEFAULT_SAT_MIN,
    val_min: int = DEFAULT_VAL_MIN,
    hue_low: int = DEFAULT_HUE_GREEN_LOW,
    hue_high: int = DEFAULT_HUE_GREEN_HIGH,
) -> float:
    """Estimate leaf disease severity on a 0-10 scale via non-green leaf area ratio.

    This is a color-heuristic proxy, not an expert agronomic severity score.
    """
    if image_bgr is None or image_bgr.size == 0:
        return 0.0

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)

    leaf_mask = (sat > sat_min) & (val > val_min)
    leaf_pixels = int(np.count_nonzero(leaf_mask))
    if leaf_pixels == 0:
        return 0.0

    healthy_mask = leaf_mask & (hue >= hue_low) & (hue <= hue_high)
    healthy_pixels = int(np.count_nonzero(healthy_mask))
    diseased_pixels = leaf_pixels - healthy_pixels

    severity = 10.0 * diseased_pixels / leaf_pixels
    return float(np.clip(severity, 0.0, 10.0))


if __name__ == "__main__":
    pure_green = np.full((64, 64, 3), (40, 180, 40), dtype=np.uint8)
    pure_brown = np.full((64, 64, 3), (30, 80, 140), dtype=np.uint8)
    pure_grey = np.full((64, 64, 3), (180, 180, 180), dtype=np.uint8)
    pure_dark = np.full((64, 64, 3), (10, 20, 10), dtype=np.uint8)
    assert estimate_severity(pure_green) == 0.0, f"Expected 0.0, got {estimate_severity(pure_green)}"
    assert estimate_severity(pure_brown) == 10.0, f"Expected 10.0, got {estimate_severity(pure_brown)}"
    assert estimate_severity(pure_grey) == 0.0, f"Expected 0.0, got {estimate_severity(pure_grey)}"
    assert estimate_severity(pure_dark) == 0.0, f"Expected 0.0, got {estimate_severity(pure_dark)}"
    print("severity.py self-check passed.")
