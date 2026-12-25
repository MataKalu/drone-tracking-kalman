"""Can the filter's pole predict a large tracking error?

Trains an RBF SVM on the change of the pole (1 - K) and compares it with a
baseline that always gives the most common answer.
Usage: python pole_experiment.py
Needs numpy, scipy and scikit-learn.
"""
from multiprocessing import Pool

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from compare_filters import F_CA, NOISE, Q_CA, SKIP, trajectory, update


def flight(seed):
    """Pole and absolute error of the CA-KF on the X axis."""
    rng = np.random.default_rng(1000 + seed)
    truth = trajectory(rng)
    meas = truth + NOISE * rng.standard_normal(truth.shape)
    x, p = np.zeros(9), np.eye(9)
    pole, err = np.empty(len(truth)), np.empty(len(truth))
    for k, z in enumerate(meas):
        x, p, _, _, gain = update(F_CA @ x, F_CA @ p @ F_CA.T + Q_CA, z)
        pole[k], err[k] = 1 - gain[0, 0], abs(truth[k, 0] - x[0])
    return pole, err


if __name__ == "__main__":
    with Pool() as pool:
        flights = pool.map(flight, range(30))
    rng = np.random.default_rng(0)
    features, errors = [], []
    for pole, err in flights:
        i = rng.choice(np.arange(SKIP + 1, len(pole)), 3000, replace=False)
        features.append(abs(pole[i] - pole[i - 1]))
        errors.append(err[i])
    features, errors = np.hstack(features)[:, None], np.hstack(errors)
    pick = rng.permutation(len(errors))[:12000]
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    print("Threshold  SVM     Baseline")
    for limit in (5, 8, 10, 12, 15):
        x, y = features[pick], (errors[pick] > limit).astype(int)
        print(f"{limit:6d} m   {cross_val_score(svm, x, y, cv=5).mean():.1%}"
              f"   {cross_val_score(DummyClassifier(), x, y, cv=5).mean():.1%}")
