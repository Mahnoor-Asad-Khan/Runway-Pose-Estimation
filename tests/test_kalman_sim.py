import numpy as np
from src.geometry.camera import intrinsics_from_fov, level_pose, project_points
from src.geometry.pnp import runway_corners_3d, solve_pose
from src.tracking.kalman import ConstantVelocityKF

rng = np.random.default_rng(0)
K = intrinsics_from_fov(1920, 1080, 88)
obj = runway_corners_3d(3000, 45)

# --- Simulate an approach: 4000 m -> 300 m before threshold, 70 m/s, 3 degree glide slope
fps, speed = 10, 70.0
dt = 1 / fps
xs = np.arange(-4000, -300, speed * dt)
zs = 15.0 + np.tan(np.radians(3)) * (-xs)
truth = np.stack([xs, np.zeros_like(xs), zs], axis=1)

PIX_SIGMA = 1.0     # simulated corner-detection noise (pixels)
raw = []
for C in truth:
    R, t = level_pose(C)
    px = project_points(obj, R, t, K) + rng.normal(0, PIX_SIGMA, (4, 2))
    out = solve_pose(obj, px, K)
    raw.append(out[2])
raw = np.array(raw)

def sigma_for(d):                      # measurement noise grows fast with distance
    return np.array([1.5e-5 * d**2 + 5, 0.005 * d + 1, 0.004 * d + 1])

kf = ConstantVelocityKF(dt, accel_sigma=0.5)
filt = np.array([kf.step(z, sigma_for(-z[0])) for z in raw])

def rmse(a, mask):
    return np.sqrt(((a[mask] - truth[mask]) ** 2).mean(axis=0)).round(1)

for lo, hi in [(-4000, -3000), (-3000, -2000), (-2000, -1000), (-1000, -300)]:
    m = (truth[:, 0] >= lo) & (truth[:, 0] < hi)
    print(f"{lo:>5} to {hi:>5} m | raw RMSE {rmse(raw, m)} | filtered RMSE {rmse(filt, m)}  [along, lat, height] m")