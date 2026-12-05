import numpy as np
import pytest

from dynamics import QuadrupedDynamics


@pytest.fixture
def model():
    return QuadrupedDynamics(30.4, 9.81, np.diag([0.9, 1.8, 1.9]))


@pytest.fixture
def state(model):
    feet = np.array([
        [0.34, 0.19, 0.0],
        [-0.34, 0.19, 0.0],
        [0.34, -0.19, 0.0],
        [-0.34, -0.19, 0.0],
    ])
    q = np.array([0.91, 0.12, -0.23, 0.31])
    q /= np.linalg.norm(q)
    return np.concatenate((
        [0.1, -0.2, 0.42], [0.03, -0.02, 0.01], q,
        [0.12, -0.07, 0.08], feet.ravel(),
    ))


def finite_difference_jacobian(function, x, step=1e-6):
    x = np.asarray(x, dtype=float)
    y = np.asarray(function(x), dtype=float).reshape(-1)
    jacobian = np.empty((y.size, x.size), dtype=float)
    for index in range(x.size):
        plus = x.copy()
        minus = x.copy()
        plus[index] += step
        minus[index] -= step
        jacobian[:, index] = (
            np.asarray(function(plus), dtype=float).reshape(-1)
            - np.asarray(function(minus), dtype=float).reshape(-1)
        ) / (2.0 * step)
    return jacobian


@pytest.fixture
def fd_jacobian():
    return finite_difference_jacobian
