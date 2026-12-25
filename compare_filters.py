"""Average tracking error of the filters over many random flights.

Same algorithms and tuned Q matrices as full_IMM_implementation.m.
Usage: python compare_filters.py [number_of_flights]
Needs numpy and scipy.
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import PchipInterpolator

T, DURATION, SKIP, NOISE = 0.01, 300, 3000, 50.0
R = NOISE**2 * np.eye(3)
TPM = np.array([[0.95, 0.05], [0.45, 0.55]])
Q_CA = np.diag([1.6929e-6, 1.1685e-6, 5.7749e-6, 0.1491, 0.1514, 0.0422,
                4.7873e-6, 3.5685e-5, 2.4633e-7])
Q_SPIRAL = np.diag([0.3809, 0.5186, 0.0576, 4.7967e-8, 1.2724e-8, 6.3331e-8])
F_CA = np.eye(9) + np.diag([T] * 6, 3) + np.diag([T**2 / 2] * 3, 6)


def trajectory(rng):
    n = int(DURATION / T)
    box = np.array([[-1200, 1200], [-1200, 1200], [40, 700]], float)
    tw = np.sort(np.r_[0, rng.random(rng.integers(10, 21)) * DURATION, DURATION])
    wp = box[:, 0] + (box[:, 1] - box[:, 0]) * rng.random((len(tw), 3))
    ref = PchipInterpolator(tw, wp)(np.linspace(0, DURATION, n))
    vel, acc, pos = np.zeros(3), np.zeros(3), np.empty((n, 3))
    pos[0] = ref[0]

    def limit(x, m):
        s = np.sqrt(x @ x)
        return x * m / s if s > m else x

    for k in range(1, n):
        a = limit((limit((ref[k] - ref[k - 1]) / T, 25) - vel) / T, 8)
        acc = acc + limit((a - acc) / T, 50) * T
        vel = vel + acc * T
        pos[k] = pos[k - 1] + vel * T
    return np.clip(pos, box[:, 0], box[:, 1])


def spiral_predict(x):
    th, v, w = x[3:]
    f = np.eye(6)
    xp = x.copy()
    if abs(w) < 1e-3:
        xp[:3] += v * T * np.array([np.cos(th), np.sin(th), 1])
        f[0, 3:5] = -v * np.sin(th) * T, np.cos(th) * T
        f[1, 3:5] = v * np.cos(th) * T, np.sin(th) * T
    else:
        d = th + w * T
        c, s = np.cos(d) - np.cos(th), np.sin(d) - np.sin(th)
        xp[:4] = x[0] + v / w * s, x[1] - v / w * c, x[2] + v * T, d
        f[0, 3:] = v / w * c, s / w, v / w**2 * (w * T * np.cos(d) - s)
        f[1, 3:] = v / w * s, -c / w, v / w**2 * (w * T * np.sin(d) + c)
    f[2, 4] = f[3, 5] = T
    return xp, f


def update(xp, pp, z):
    innov, s = z - xp[:3], pp[:3, :3] + R
    k = pp[:, :3] @ np.linalg.inv(s)
    return xp + k @ innov, pp - k @ pp[:3], innov, s, k


def log_like(e, s):
    return -0.5 * (e @ np.linalg.solve(s, e) + np.log(np.linalg.det(s)))


def flight(seed, full=False):
    rng = np.random.default_rng(seed)
    truth = trajectory(rng)
    meas = truth + NOISE * rng.standard_normal(truth.shape)
    x1, p1, x2, p2 = np.zeros(9), np.eye(9), np.zeros(6), np.eye(6)
    mu = np.array([0.5, 0.5])
    est = np.empty((3, len(truth), 3))
    for k, z in enumerate(meas):
        x1, p1, e1, s1, k1 = update(F_CA @ x1, F_CA @ p1 @ F_CA.T + Q_CA, z)
        xp, f = spiral_predict(x2)
        x2, p2, e2, _, k2 = update(xp, f @ p2 @ f.T + Q_SPIRAL, z)
        ll = np.array([log_like(e1, s1), log_like(e2, p2[:3, :3] + R)])
        mu = (TPM.T @ mu) * np.exp(ll - ll.max())
        mu /= mu.sum()
        xi = mu[0] * x1[:3] + mu[1] * x2[:3]
        pole1, pole2 = 1 - np.diag(k1[:3]), 1 - np.diag(k2[:3])
        if np.any(mu[0] * pole1 + mu[1] * pole2 > 2 * pole1):
            xi = x1[:3]
        est[:, k] = x1[:3], x2[:3], xi
    rmse = np.sqrt(((est - truth)[:, SKIP:] ** 2).mean(1))
    return (rmse, truth, meas, est) if full else rmse


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    with Pool() as pool:
        r = np.array(pool.map(flight, range(runs)))
    print(f"RMSE in metres, mean over {runs} flights (first {SKIP * T:.0f} s excluded)")
    for i, name in enumerate(("CA-KF", "Spiral EKF", "Combined")):
        print(f"{name:11s} X/Y/Z = {r[:, i].mean(0).round(2)}  mean = {r[:, i].mean():.2f}"
              f"  spread between flights = {r[:, i].mean(1).std():.2f}")
    print("Combined better than CA-KF in", int((r[:, 2].mean(1) < r[:, 0].mean(1)).sum()), "of", runs)
