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

def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def pose_from_attitude(camera_position, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """World->camera (R, t) for a camera with attitude relative to the runway frame.
    Our convention (map the dataset's own convention onto this later):
      yaw   > 0 : nose turned left of the runway heading
      pitch > 0 : nose up
      roll  > 0 : right wing down
    """
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
    R_b2w = _rz(yaw) @ _ry(-pitch) @ _rx(roll)
    R_c2w = R_b2w @ R_C2W_LEVEL
    R = R_c2w.T
    t = -R @ np.asarray(camera_position, dtype=np.float64)
    return R, t