import numpy as np
from src.geometry.camera import intrinsics_from_fov, pose_from_attitude, project_points
from src.geometry.pnp import runway_corners_3d, solve_pose
from src.geometry.corners import order_corners, order_corners_robust

rng = np.random.default_rng(1)
K = intrinsics_from_fov(1024, 1024, 60)       # LARD v2: 1024x1024, 60 deg FOV
obj = runway_corners_3d(3000, 45)

n = ok_old = ok_new = 0
errs = []
while n < 3000:
    d = rng.uniform(280, 6000)                                   # along-track distance (m)
    lat = np.radians(rng.uniform(-3, 3))
    vert = np.radians(rng.uniform(1.8, 5.2))
    C = np.array([-d, d * np.tan(lat), (d + 305) * np.tan(vert)])
    roll_max = 30 if d > 4500 else 15 if d > 2500 else 10
    yaw_max = 24 if d > 2500 else 18.5
    R, t = pose_from_attitude(C, rng.uniform(-yaw_max, yaw_max),
                              rng.uniform(-15, 5), rng.uniform(-roll_max, roll_max))
    px = project_points(obj, R, t, K)
    if not ((px >= 0).all() and (px < 1024).all()):             # runway must be in view
        continue
    if ((R @ obj.T).T + t)[:, 2].min() <= 0:                    # must be in front of camera
        continue
    n += 1
    shuffled = px[rng.permutation(4)]
    ok_old += np.allclose(order_corners(shuffled), px)
    got = order_corners_robust(shuffled)
    ok_new += np.allclose(got, px)
    if np.allclose(got, px):
        _, _, C_est = solve_pose(obj, got, K)
        errs.append(np.abs(C_est - C))

print(f"{n} valid poses | old ordering correct: {ok_old/n:.1%} | robust ordering correct: {ok_new/n:.1%}")
print("pose error with perfect corners (max over all):", np.max(errs, axis=0).round(3), "m")