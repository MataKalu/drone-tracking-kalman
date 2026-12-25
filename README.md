# Drone Tracking with Kalman Filters

**Tracks a maneuvering drone to about 5 m, using a sensor with 50 m of noise.**

A 3D tracking system in MATLAB and Python that combines two motion models to follow a drone through straight flight and sharp turns. It cuts the measurement error by 90% in simulation.

![A simulated drone being tracked](images/tracking.gif)

## Results

![True path, noisy measurements and filter output](images/results.png)

| RMSE | X | Y | Z |
|---|---|---|---|
| Raw measurement | 50 m | 50 m | 50 m |
| **Combined filter** | **5.5 m** | **5.5 m** | **4.6 m** |

These are averages over 60 random 5-minute flights, excluding the first 30 seconds while the filter settles.

## How it works

1. **Flight simulation.** Random 3D paths at 100 Hz, limited to 25 m/s, 8 m/s² and 50 m/s³ of jerk.
2. **Sensor simulation.** Gaussian noise with a 50 m standard deviation on each axis.
3. **Two motion models.** A constant-acceleration Kalman filter (9 states) and a turning-motion extended Kalman filter (6 states). An unscented Kalman filter is included for comparison.
4. **Model fusion.** Each sample, the filters are weighted by how well they explain the measurement, following the Interacting Multiple Model (IMM) approach.
5. **Automatic tuning.** A search based on reinforcement learning ideas tests noise settings on random flights and keeps the ones that stay accurate.

## Pole analysis and error classification

In real tracking the true error is unknown. We derived the filter's transfer function and studied its pole as a possible real-time error indicator.

### Derivation

In one dimension, the filter output $y_k$ combines the prediction $x_k$ and the noisy measurement $z_k$ using the Kalman gain $K$:

$$y_k = x_k + K(z_k - x_k) = (1-K) x_k + K z_k$$

Write the prediction as the previous output times a scalar, $x_k = t y_{k-1}$:

$$y_k - t(1-K) y_{k-1} = K z_k$$

Treating $K$ and $t$ as constant and applying the Z-transform:

$$Y(z) \left(1 - t(1-K) z^{-1}\right) = K Z(z)$$

This gives the transfer function from measurement to output, and its pole:

$$H(z) = \frac{Y(z)}{Z(z)} = \frac{K}{1 - t(1-K) z^{-1}} \qquad p = t(1-K)$$

### Error against the change in the pole

![Tracking error against the change in the pole](images/pole_vs_error.png)

### Classification results

Five classifiers used the change in the pole to decide whether the tracking error was above a limit. Accuracy with cross-validation:

| Error limit | SVM (RBF) | Decision tree | Random forest | Logistic regression | KNN |
|---|---|---|---|---|---|
| 5 m | 63.2% | 63.2% | 63.1% | 63.2% | 55.9% |
| 8 m | 84.2% | 84.2% | 84.2% | 84.2% | 81.6% |
| 10 m | 91.8% | 91.8% | 91.8% | 91.8% | 91.2% |
| 12 m | 96.0% | 96.0% | 96.0% | 96.0% | 95.9% |
| 15 m | 98.7% | 98.7% | 98.7% | 98.7% | 98.7% |

## Run it

**Python**

```
pip install numpy scipy
python compare_filters.py 60
```

For the pole experiment, also install `scikit-learn` and run `python pole_experiment.py`.

**MATLAB**

Open the `matlab` folder and run `compare_filters.m`.

## Files

| File | Purpose |
|---|---|
| `compare_filters.py` | Runs the filters over many flights and prints the average error |
| `pole_experiment.py` | Repeats the pole and SVM experiment |
| `matlab/compare_filters.m` | Runs all four filters on one flight and plots the results |
| `matlab/tune_q.m` | Tunes the turning-motion filter |
| `matlab/generate_flight.m` | Creates and plots a random flight |

## Scope

- Results come from simulation.
- The fusion beat the constant-acceleration filter alone in 52 of 60 flights (5.18 m against 5.24 m on average).
- The fusion is a simplified IMM, without state mixing between steps.

## Authors

Mata Kaluski and Arbel Zadok. B.Sc. final project in Electrical and Electronics Engineering, Ruppin Academic Center.
