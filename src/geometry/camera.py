import numpy as np
import cv2

# Rotation from runway-frame axes to OpenCV camera axes for a level camera
# looking along +X. Runway: X along, Y left, Z up. Camera: x right, y down, z forward.
R_C2W_LEVEL = np.array([[0, 0, 1],
                        [-1, 0, 0],
                        [0, -1, 0]], dtype=np.float64)


def intrinsics_from_fov(width, height, hfov_deg):
    """Build the camera matrix K from image size and horizontal field of view."""
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2],
                     [0, f, height / 2],
                     [0, 0, 1]], dtype=np.float64)


def level_pose(camera_position):
    """World->camera rotation R and translation t for a level camera at a given spot."""
    R = R_C2W_LEVEL.T
    t = -R @ np.asarray(camera_position, dtype=np.float64)
    return R, t


def project_points(points_3d, R, t, K):
    """3D runway-frame points -> pixel coordinates (N x 2)."""
    rvec, _ = cv2.Rodrigues(R)
    px, _ = cv2.projectPoints(points_3d, rvec, t, K, None)
    return px.reshape(-1, 2)