"""
2D Robot Localization and Multi-Sensor Fusion Simulator
Sections:
  1. Simulate the true robot (the motion model we derived)
  2. Simulate two noisy position sensors
  3. Weighted-average (inverse-variance) fusion
  4. Kalman filter (constant-velocity model, sequential update with both sensors)
  5. Error metrics
  6. Plots
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)   # fixed seed -> repeatable results

# ----------------------------------------------------------------------
# 1. TRUE ROBOT
# State: [x, y, theta, v]   Inputs: a (acceleration), w (yaw rate)
# ----------------------------------------------------------------------
dt = 0.1
T = 60.0
N = int(T / dt)
t = np.arange(N) * dt

def inputs(time):
    """Inputs as a function of time, so the path is interesting."""
    a = 0.3 * np.sin(0.5 * time)
    w = 0.5 * np.sin(0.3 * time)
    return a, w

true = np.zeros((N, 4))
true[0] = [0.0, 0.0, np.pi / 2, 2.0]      # start facing +y at 2 m/s

for k in range(N - 1):
    x, y, th, v = true[k]
    a, w = inputs(t[k])
    true[k + 1] = [
        x + v * np.cos(th) * dt,          # Euler rules from our derivation
        y + v * np.sin(th) * dt,
        th + w * dt,
        v + a * dt,
    ]

true_pos = true[:, :2]

# ----------------------------------------------------------------------
# 2. SENSORS (both measure x, y only)
#   Sensor A: precise (sigma 0.5 m) but has a constant bias
#   Sensor B: noisy (sigma 1.5 m) but unbiased
# ----------------------------------------------------------------------
sigma_A, bias_A = 0.5, np.array([0.4, -0.3])
sigma_B, bias_B = 1.5, np.array([0.0, 0.0])

meas_A = true_pos + bias_A + rng.normal(0, sigma_A, true_pos.shape)
meas_B = true_pos + bias_B + rng.normal(0, sigma_B, true_pos.shape)

# ----------------------------------------------------------------------
# 3. WEIGHTED-AVERAGE FUSION (weights = 1 / variance)
# ----------------------------------------------------------------------
wA = 1 / sigma_A**2
wB = 1 / sigma_B**2
fused_wa = (wA * meas_A + wB * meas_B) / (wA + wB)

# ----------------------------------------------------------------------
# 4. KALMAN FILTER
# State: [x, y, vx, vy]. Model: constant velocity + random acceleration.
# Linear, so the standard KF applies.
# ----------------------------------------------------------------------
F = np.array([[1, 0, dt, 0],
              [0, 1, 0, dt],
              [0, 0, 1,  0],
              [0, 0, 0,  1]], dtype=float)

sigma_acc = 1.5   # process noise tuning knob. The robot really turns (lateral accel ~ v*w), so this must be fairly large
G = np.array([[0.5 * dt**2, 0],
              [0, 0.5 * dt**2],
              [dt, 0],
              [0, dt]])
Q = G @ G.T * sigma_acc**2

H = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)
R_A = np.eye(2) * sigma_A**2
R_B = np.eye(2) * sigma_B**2

def kf_update(x, P, z, R):
    S = H @ P @ H.T + R               # innovation covariance
    K = P @ H.T @ np.linalg.inv(S)    # Kalman gain
    x = x + K @ (z - H @ x)
    P = (np.eye(4) - K @ H) @ P
    return x, P

x_est = np.array([fused_wa[0, 0], fused_wa[0, 1], 0.0, 2.0])
P = np.diag([1.0, 1.0, 4.0, 4.0])
kf = np.zeros((N, 2))
kf[0] = x_est[:2]

for k in range(1, N):
    # predict
    x_est = F @ x_est
    P = F @ P @ F.T + Q
    # update with each sensor
    x_est, P = kf_update(x_est, P, meas_A[k], R_A)
    x_est, P = kf_update(x_est, P, meas_B[k], R_B)
    kf[k] = x_est[:2]

# ----------------------------------------------------------------------
# 5. ERRORS
# ----------------------------------------------------------------------
def err(est):
    return np.linalg.norm(est - true_pos, axis=1)   # Euclidean error per step

methods = {
    "Sensor A": meas_A,
    "Sensor B": meas_B,
    "Weighted average": fused_wa,
    "Kalman filter": kf,
}
errors = {name: err(est) for name, est in methods.items()}

print(f"{'Method':<18}{'RMSE (m)':>10}{'Mean (m)':>10}{'Max (m)':>10}")
for name, e in errors.items():
    rmse = np.sqrt(np.mean(e**2))
    print(f"{name:<18}{rmse:>10.3f}{e.mean():>10.3f}{e.max():>10.3f}")

# ----------------------------------------------------------------------
# 6. PLOTS
# ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(14, 6))

ax[0].scatter(*meas_B.T, s=4, c="tab:orange", alpha=0.4, label="Sensor B (noisy)")
ax[0].scatter(*meas_A.T, s=4, c="tab:green", alpha=0.5, label="Sensor A (biased)")
ax[0].plot(*fused_wa.T, c="tab:purple", lw=1, alpha=0.7, label="Weighted average")
ax[0].plot(*kf.T, c="tab:red", lw=1.5, label="Kalman filter")
ax[0].plot(*true_pos.T, c="k", lw=2, label="True path")
ax[0].set_aspect("equal")
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("y (m)")
ax[0].set_title("Trajectory")
ax[0].legend(markerscale=3)

for name, e in errors.items():
    ax[1].plot(t, e, label=name, lw=1)
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("position error (m)")
ax[1].set_title("Localization error over time")
ax[1].legend()

plt.tight_layout()
plt.savefig("fusion_results.png", dpi=150)
plt.show()
