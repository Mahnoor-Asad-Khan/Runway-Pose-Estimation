import numpy as np
import cv2


def runway_corners_3d(length=3000.0, width=45.0):
    """4 runway corners in the runway frame (meters).
    Order: near-left, near-right, far-right, far-left."""
    return np.array([[0,  width / 2, 0],
                     [0, -width / 2, 0],
                     [length, -width / 2, 0],
                     [length,  width / 2, 0]], dtype=np.float64)


def solve_pose(corners_3d, corners_px, K):
    """Return (R, t, camera_position) in the runway frame, or None if PnP fails."""
    ok, rvec, tvec = cv2.solvePnP(corners_3d, np.asarray(corners_px, dtype=np.float64),
                                  K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    return R, t, -R.T @ t