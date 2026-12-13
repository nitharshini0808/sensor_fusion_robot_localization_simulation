# 2D Robot Localization and Multi-Sensor Fusion Simulator

A Python simulator that moves a virtual robot around a 2D plane, measures its position with two imperfect sensors, and compares three ways of estimating where the robot really is: using each sensor alone, a weighted-average fusion, and a Kalman filter.

## Goal

A robot never knows its true position. It only has noisy sensor readings. This project shows how combining several imperfect sensors, and using a model of how the robot moves, gives a better position estimate than any single reading.

## Requirements

- Python 3
- NumPy
- Matplotlib

```
pip install numpy matplotlib
```

## How to run

```
python fusion_sim.py
```

This prints an error table in the terminal, opens a plot window, and saves `fusion_results.png` in the same folder. Close the plot window to end the script.

## Project structure

| File | Purpose |
|---|---|
| `fusion_sim.py` | The whole simulator |
| `fusion_results.png` | Output plots (generated when you run the script) |
| `README.md` | This file |

## How it works

### 1. Robot model

The robot is described by four **states** and driven by two **inputs**.

- States: x, y, heading θ, speed v
- Inputs: acceleration a, yaw rate ω

Each time step of length dt uses Euler integration:

```
x_new     = x + v * cos(θ) * dt
y_new     = y + v * sin(θ) * dt
θ_new     = θ + ω * dt
v_new     = v + a * dt
```

Inputs are functions of time, so the robot speeds up, slows down and swerves. Setup values: dt = 0.100 s, duration 60.000 s, start at the origin facing +y at 2.000 m/s.

### 2. Sensors

Both sensors measure position (x, y) as the true position plus bias plus Gaussian noise.

| Sensor | Noise σ (m) | Bias (m) | Character |
|---|---|---|---|
| A | 0.500 | (0.400, -0.300) | Precise but systematically shifted |
| B | 1.500 | (0.000, 0.000) | Unbiased but scattered |

### 3. Weighted-average fusion

Each sensor is weighted by the inverse of its variance (1 / σ²), so the more precise sensor counts more. Each time step is handled independently, with no memory of earlier steps.

### 4. Kalman filter

A linear Kalman filter with state [x, y, vx, vy] and a constant-velocity motion model.

- **Predict:** move the estimate forward with F and increase the uncertainty P by the process noise Q.
- **Update:** correct the estimate with each sensor in turn, using the Kalman gain K, which weighs the prediction against the measurement according to their uncertainties.

The tuning parameter `sigma_acc` (1.500 here) sets how much the filter expects the real velocity to deviate from constant velocity. The robot actually turns, so this value has to be fairly large.

### 5. Error metrics

The error at each time step is the straight-line distance between the estimate and the true position. The script reports RMSE, mean error and maximum error for each method.

## Results (seed 42, 60 s run)

| Method | RMSE (m) | Mean error (m) | Max error (m) |
|---|---|---|---|
| Sensor A | 0.855 | 0.763 | 2.205 |
| Sensor B | 2.171 | 1.909 | 5.120 |
| Weighted average | 0.799 | 0.708 | 1.952 |
| Kalman filter | 0.595 | 0.534 | 1.133 |

The Kalman filter is best, then the weighted average, then the individual sensors. Changing the random seed changes the exact numbers, so the ranking is worth re-checking with several seeds.

## Observations

- Sensor A's constant bias limits every method that trusts it, because both fusion methods assume zero-mean noise. Random noise can be averaged out. A systematic offset needs to be modelled or calibrated.
- The Kalman filter is sensitive to `sigma_acc`. With a value of 0.200 it trusted its constant-velocity model too much and was worse than either sensor alone (RMSE 1.832 m). Too high a value makes it follow the noisy measurements.

## Limitations

- The filter's constant-velocity model is simpler than the robot's real motion model (speed and heading).
- Only position is measured, with no heading or speed sensors.
- Sensor noise is Gaussian and sensors never drop out or give outliers.
- Both sensors update at every step.

## Possible extensions

- Extended Kalman Filter using the true (v, θ) motion model
- A third sensor, or a sensor with a lower update rate
- Sensor dropouts and outlier measurements
- Estimating and removing sensor A's bias inside the filter
- Averaging results over many random seeds

## Author

Nitharshini V S , 13/12/2026
