import numpy as np

from dynamics import INTEGRATION_METHODS, QuadrupedDynamics
from math_utils import dRt_dq, q_to_R


def make_model():
    inertia = np.diag([0.9, 1.8, 2.0])
    return QuadrupedDynamics(30.0, 9.81, inertia)


def make_state(rng):
    x = rng.normal(size=25)
    q = x[6:10]
    x[6:10] = q / np.linalg.norm(q)
    return x


def test_quaternion_derivative_matches_finite_difference():
    rng = np.random.default_rng(4)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    t = rng.normal(size=3)
    analytic = dRt_dq(q, t)
    numeric = np.zeros((3, 4))
    epsilon = 1e-6
    for column in range(4):
        step = np.zeros(4)
        step[column] = epsilon
        numeric[:, column] = (q_to_R(q + step) @ t - q_to_R(q - step) @ t) / (2 * epsilon)
    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_integrator_jacobians_match_finite_difference():
    rng = np.random.default_rng(12)
    model = make_model()
    x = make_state(rng)
    u = rng.normal(size=model.M)
    contacts = np.array([True, False, True, False])
    dt = 0.05
    for method in INTEGRATION_METHODS:
        A, B = model.integrate_jacobians(x, u, contacts, dt, method)
        numeric_x = np.zeros_like(A)
        numeric_u = np.zeros_like(B)
        epsilon = 1e-6
        for column in range(model.N):
            step = np.zeros(model.N)
            step[column] = epsilon
            numeric_x[:, column] = (model.integrate(x + step, u, contacts, dt, method) - model.integrate(x - step, u, contacts, dt, method)) / (2 * epsilon)
        for column in range(model.M):
            step = np.zeros(model.M)
            step[column] = epsilon
            numeric_u[:, column] = (model.integrate(x, u + step, contacts, dt, method) - model.integrate(x, u - step, contacts, dt, method)) / (2 * epsilon)
        assert np.allclose(A, numeric_x, rtol=2e-5, atol=1e-7), method
        assert np.allclose(B, numeric_u, rtol=2e-5, atol=1e-7), method


def test_semi_implicit_euler_updates_velocity_before_position():
    model = make_model()
    x = np.zeros(model.N)
    x[6] = 1.0
    x[:3] = [1.0, 2.0, 3.0]
    u = np.zeros(model.M)
    contacts = np.ones(model.feet_number, dtype=bool)
    dt = 0.1
    result = model.integrate(x, u, contacts, dt, "Semi-implicit Euler")
    acceleration = model.dynamics(x, u, contacts)[3:6]
    velocity = x[3:6] + dt * acceleration
    assert np.allclose(result[3:6], velocity)
    assert np.allclose(result[:3], x[:3] + dt * velocity)
