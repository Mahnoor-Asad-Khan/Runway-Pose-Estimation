import numpy as np, cv2

rng = np.random.default_rng(0)

# Runway frame (meters): X = along runway, Y = left, Z = up. Origin = threshold centre.
L, W = 3000.0, 45.0
# Corner order: near-left, near-right, far-right, far-left (as a pilot sees them)
obj = np.array([[0,  W/2, 0],
                [0, -W/2, 0],
                [L, -W/2, 0],
                [L,  W/2, 0]], dtype=np.float64)

# Camera: 1920x1080, focal length 1000 px
K = np.array([[1000, 0, 960],
              [0, 1000, 540],
              [0,    0,   1]], dtype=np.float64)

# OpenCV camera axes: x right, y down, z forward. Camera looks along +X of the runway.
R_c2w = np.array([[0, 0, 1],
                  [-1, 0, 0],
                  [0, -1, 0]], dtype=np.float64)
R = R_c2w.T                                   # world -> camera
C_true = np.array([-1500.0, 0.0, 100.0])      # 1.5 km before threshold, 100 m up
t = -R @ C_true
rvec, _ = cv2.Rodrigues(R)

px, _ = cv2.projectPoints(obj, rvec, t, K, None)
px = px.reshape(-1, 2)
print("Ideal corner pixels:\n", px.round(1))

for sigma in [0, 0.5, 1, 2, 5]:
    errs = []
    for _ in range(200):
        noisy = px + rng.normal(0, sigma, px.shape)
        ok, rv, tv = cv2.solvePnP(obj, noisy, K, None, flags=cv2.SOLVEPNP_IPPE)
        Re, _ = cv2.Rodrigues(rv)
        C_est = -Re.T @ tv.ravel()
        errs.append(C_est - C_true)
    e = np.abs(np.array(errs)).mean(axis=0)
    print(f"corner noise {sigma} px -> mean abs error [along, lateral, height] = {e.round(1)} m")