import numpy as np
import pytest

from dynamics import INTEGRATION_METHODS


CONTACTS = np.array([True, False, True, True])


def test_dynamics_state_jacobian(model, state, fd_jacobian):
    rng = np.random.default_rng(23)
    control = rng.normal(size=model.M)
    numeric = fd_jacobian(lambda x: model.dynamics(x, control, CONTACTS), state)
    analytic = model.dynamics_dx(state, control, CONTACTS)
    np.testing.assert_allclose(analytic, numeric, atol=2e-7, rtol=2e-7)


def test_dynamics_control_jacobian(model, state, fd_jacobian):
    rng = np.random.default_rng(24)
    control = rng.normal(size=model.M)
    numeric = fd_jacobian(lambda u: model.dynamics(state, u, CONTACTS), control)
    analytic = model.dynamics_du(state, control, CONTACTS)
    np.testing.assert_allclose(analytic, numeric, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("method", INTEGRATION_METHODS)
def test_integrator_jacobians(model, state, fd_jacobian, method):
    rng = np.random.default_rng(25)
    control = rng.normal(scale=0.4, size=model.M)
    dt = 0.04
    numeric_x = fd_jacobian(lambda x: model.integrate(x, control, CONTACTS, dt, method), state)
    numeric_u = fd_jacobian(lambda u: model.integrate(state, u, CONTACTS, dt, method), control)
    analytic_x, analytic_u = model.integrate_jacobians(state, control, CONTACTS, dt, method)
    np.testing.assert_allclose(analytic_x, numeric_x, atol=3e-7, rtol=3e-7)
    np.testing.assert_allclose(analytic_u, numeric_u, atol=3e-7, rtol=3e-7)


def test_force_mask_does_not_mutate_input_and_accepts_column_contacts(model):
    control = np.arange(model.M, dtype=float)
    original = control.copy()
    model.effective_forces(control, CONTACTS)
    np.testing.assert_array_equal(control, original)
    derivative = model.dynamics_du(np.r_[np.zeros(6), [1.0, 0.0, 0.0, 0.0], np.zeros(3), np.zeros(12)], control, CONTACTS[:, None])
    assert derivative.shape == (model.body_state_dim, model.M)


def test_model_rejects_invalid_physical_parameters():
    from dynamics import QuadrupedDynamics

    with pytest.raises(ValueError, match="mass"):
        QuadrupedDynamics(0.0, 9.81, np.eye(3))
    with pytest.raises(ValueError, match="positive definite"):
        QuadrupedDynamics(1.0, 9.81, np.diag([1.0, 1.0, -1.0]))


def test_integrator_rejects_invalid_step(model, state):
    with pytest.raises(ValueError, match="dt"):
        model.integrate(state, np.zeros(model.M), CONTACTS, 0.0, "Euler")
