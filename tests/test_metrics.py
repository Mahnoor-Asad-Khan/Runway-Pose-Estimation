import numpy as np
from src.geometry.camera import intrinsics_from_fov, pose_from_attitude, project_points
from src.geometry.pnp import runway_corners_3d, solve_pose
from src.geometry.corners import order_corners
from src.eval.metrics import make_record, summarize_by_distance

rng = np.random.default_rng(2)
K = intrinsics_from_fov(1024, 1024, 60)
obj = runway_corners_3d(3000, 45)

for sigma in [0.0, 1.0]:
    records = []
    while len(records) < 2000:
        d = rng.uniform(280, 6000)
        lat, vert = np.radians(rng.uniform(-3, 3)), np.radians(rng.uniform(1.8, 5.2))
        C = np.array([-d, d * np.tan(lat), (d + 305) * np.tan(vert)])
        R, t = pose_from_attitude(C, rng.uniform(-15, 15), rng.uniform(-10, 3), rng.uniform(-10, 10))
        px = project_points(obj, R, t, K)
        if not ((px >= 0).all() and (px < 1024).all()) or ((R @ obj.T).T + t)[:, 2].min() <= 0:
            continue
        px_noisy = px + rng.normal(0, sigma, px.shape)           # stand-in for model error
        corners = order_corners(px_noisy[rng.permutation(4)])
        out = solve_pose(obj, corners, K)
        if out is None:
            records.append(make_record(C))                        # failure row
        else:
            R_e, _, C_e = out
            records.append(make_record(C, C_e, R, R_e, px, corners))
    print(f"\n=== corner noise {sigma} px ===")
    print(summarize_by_distance(records).to_string(index=False))