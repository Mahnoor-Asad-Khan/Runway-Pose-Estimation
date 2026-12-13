import numpy as np


class ConstantVelocityKF:
    """Kalman filter for camera position in the runway frame.
    State = [X, Y, Z, vX, vY, vZ]. Measurement = [X, Y, Z] from PnP."""

    def __init__(self, dt, accel_sigma=1.0):
        self.dt = dt
        I = np.eye(3)
        self.F = np.block([[I, dt * I], [np.zeros((3, 3)), I]])
        self.H = np.hstack([I, np.zeros((3, 3))])
        # Process noise: the aircraft can accelerate a little (accel_sigma, m/s^2).
        q = accel_sigma ** 2
        self.Q = q * np.block([[dt**4 / 4 * I, dt**3 / 2 * I],
                               [dt**3 / 2 * I, dt**2 * I]])
        self.x = None
        self.P = None

    def step(self, z, meas_sigma):
        """z: measured position (3,). meas_sigma: std-dev per axis (3,) in meters."""
        R = np.diag(np.asarray(meas_sigma, dtype=np.float64) ** 2)
        if self.x is None:                       # first frame: trust the measurement
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag(np.concatenate([np.asarray(meas_sigma) ** 2, [50.0**2] * 3]))
            return self.x[:3].copy()
        # Predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        # Update
        y = z - self.H @ self.x                  # innovation
        S = self.H @ self.P @ self.H.T + R
        Kg = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + Kg @ y
        self.P = (np.eye(6) - Kg @ self.H) @ self.P
        return self.x[:3].copy()