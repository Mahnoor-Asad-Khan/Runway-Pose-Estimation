import numpy as np
import cv2
from src.geometry.camera import intrinsics_from_fov, level_pose, project_points
from src.geometry.pnp import runway_corners_3d, solve_pose
from src.geometry.corners import mask_to_corners

W_IMG, H_IMG = 1920, 1080
K = intrinsics_from_fov(W_IMG, H_IMG, hfov_deg=88)   # f ~ 1000 px
obj = runway_corners_3d(3000, 45)

for dist in [500, 1000, 1500, 3000]:
    C_true = np.array([-float(dist), 0.0, 100.0])
    R, t = level_pose(C_true)
    px_true = project_points(obj, R, t, K)

    mask = np.zeros((H_IMG, W_IMG), np.uint8)
    cv2.fillPoly(mask, [np.round(px_true).astype(np.int32)], 1)   # fake "model output"

    px_est = mask_to_corners(mask)
    corner_err = np.abs(px_est - px_true).max()
    _, _, C_est = solve_pose(obj, px_est, K)
    err = np.abs(C_est - C_true)
    print(f"dist {dist:>4} m | max corner error {corner_err:4.1f} px | "
          f"pose error [along, lateral, height] = {err.round(1)} m")