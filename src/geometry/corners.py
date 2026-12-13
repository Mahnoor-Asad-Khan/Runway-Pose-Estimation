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

# risk of mislabelled corners with this one, so we won't be using it
# def order_corners_robust(pts):
#     """Order 4 runway corners as near-left, near-right, far-right, far-left
#     without assuming the camera is level (works with roll).
#     The runway's two long sides converge toward the horizon, the two ends stay
#     nearly parallel. The wider end is the near one. Left/right comes from direction."""
#     pts = np.asarray(pts, dtype=np.float64)
#     c = pts.mean(axis=0)
#     cyc = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
#     edges = [(cyc[i], cyc[(i + 1) % 4]) for i in range(4)]

#     def convergence(e1, e2):
#         a, b = e1[1] - e1[0], e2[1] - e2[0]
#         return abs(a[0] * b[1] - a[1] * b[0]) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

#     pair_a, pair_b = (edges[0], edges[2]), (edges[1], edges[3])
#     ends = pair_a if convergence(*pair_a) < convergence(*pair_b) else pair_b
#     length = lambda e: np.linalg.norm(e[1] - e[0])
#     near, far = (ends[0], ends[1]) if length(ends[0]) >= length(ends[1]) else (ends[1], ends[0])

#     nm, fm = (near[0] + near[1]) / 2, (far[0] + far[1]) / 2
#     fwd = fm - nm                                              # direction near -> far

#     def split(edge, mid):
#         a, b = edge
#         side = lambda p: fwd[0] * (p - mid)[1] - fwd[1] * (p - mid)[0]   # <0 means left
#         return (a, b) if side(a) < side(b) else (b, a)                     # (left, right)

#     nl, nr = split(near, nm)
#     fl, fr = split(far, fm)
#     return np.array([nl, nr, fr, fl])