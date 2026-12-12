import numpy as np
import cv2


def order_corners(pts):
    """Order 4 points as near-left, near-right, far-right, far-left.
    'Near' = lower in the image (larger y). Assumes the camera isn't rolled much."""
    pts = np.asarray(pts, dtype=np.float64)
    by_y = pts[np.argsort(pts[:, 1])]
    far = by_y[:2][np.argsort(by_y[:2, 0])]     # far-left, far-right
    near = by_y[2:][np.argsort(by_y[2:, 0])]    # near-left, near-right
    return np.array([near[0], near[1], far[1], far[0]])


def mask_to_corners(mask):
    """Binary runway mask -> 4 ordered corner pixels, or None if no 4-sided shape found."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(c, True)
    # Simplify the outline a little more each time until only 4 corners remain.
    for eps in np.linspace(0.005, 0.1, 40):
        approx = cv2.approxPolyDP(c, eps * perimeter, True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2))
        if len(approx) < 4:
            break
    return None