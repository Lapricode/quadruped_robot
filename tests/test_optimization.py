import numpy as np
import pytest

from config import DEFAULT_BODY_LENGTH_X, DEFAULT_BODY_LENGTH_Y, DEFAULT_BODY_LENGTH_Z, DEFAULT_CENTER_OF_MASS, DEFAULT_FEET_HEIGHT, DEFAULT_FEET_POS
from dynamics import INTEGRATION_METHODS, QuadrupedDynamics
from optimization import ConstraintSettings, TrajectoryOptimization


def make_problem(leg_length_mode="off", integration_method="Euler", max_body_tilt=30.0, swing_clearance=0.05):
    rng = np.random.default_rng(7)
    model = QuadrupedDynamics(30.0, 9.81, np.diag([0.9, 1.8, 2.0]))
    K = 4
    foot_offsets = DEFAULT_FEET_POS - DEFAULT_CENTER_OF_MASS
    x0 = np.zeros(model.N)
    x0[:3] = [1.0, 1.0, DEFAULT_FEET_HEIGHT + DEFAULT_BODY_LENGTH_Z / 2]
    x0[6] = 1.0
    x0[model.body_state_dim :] = (x0[:3] + foot_offsets).ravel()
    x_target = x0.copy()
    x_target[:3] = [2.0, 1.5, x0[2]]
    x_target[6:10] = x0[6:10]
    x_target[model.body_state_dim :] = (x_target[:3] + foot_offsets).ravel()
    feet_phases = np.array([
        [True, True, False, True],
        [True, False, False, True],
        [False, False, True, True],
        [False, True, True, True],
    ])
    leg_bounds = np.zeros((4, 3, 2))
    for foot in range(4):
        leg_bounds[foot, 0] = [DEFAULT_CENTER_OF_MASS[0] - DEFAULT_BODY_LENGTH_X / 2, DEFAULT_CENTER_OF_MASS[0] + DEFAULT_BODY_LENGTH_X / 2]
        leg_bounds[foot, 1] = [-DEFAULT_BODY_LENGTH_Y / 2, DEFAULT_BODY_LENGTH_Y / 2]
        leg_bounds[foot, 2] = [-0.7, -0.3]
    settings = ConstraintSettings(
        mu=0.8,
        leg_length_mode=leg_length_mode,
        leg_top_points_reference=DEFAULT_FEET_POS + np.array([0.0, 0.0, DEFAULT_FEET_HEIGHT]) - DEFAULT_CENTER_OF_MASS,
        leg_length=DEFAULT_FEET_HEIGHT,
        max_body_tilt=max_body_tilt,
        swing_clearance=swing_clearance,
        leg_bounds=leg_bounds,
        max_force=500.0,
    )
    problem = TrajectoryOptimization(model, x0, x_target, K, 0.05, feet_phases, settings, integration_method)
    problem.initial_guess_values = rng.normal(size=problem.x_dim) * 0.01
    return problem


@pytest.mark.parametrize("leg_length_mode", ["off", "fixed", "equal"])
@pytest.mark.parametrize("integration_method", INTEGRATION_METHODS)
def test_constraint_jacobian_matches_finite_difference(leg_length_mode, integration_method):
    problem = make_problem(leg_length_mode, integration_method)
    x = problem.initial_guess() + problem.initial_guess_values
    c = problem.constraints(x)
    values = problem.jacobian(x)
    jacobian = np.zeros((problem.m, problem.x_dim))
    jacobian[problem.jac_rows, problem.jac_cols] = values
    numeric = np.zeros_like(jacobian)
    epsilon = 1e-6
    for column in range(problem.x_dim):
        step = np.zeros(problem.x_dim)
        step[column] = epsilon
        numeric[:, column] = (problem.constraints(x + step) - problem.constraints(x - step)) / (2 * epsilon)
    assert np.allclose(jacobian, numeric, rtol=3e-4, atol=2e-6), (leg_length_mode, integration_method)


@pytest.mark.parametrize("leg_length_mode", ["fixed", "equal"])
def test_leg_length_constraints_vanish_for_nominal_geometry(leg_length_mode):
    problem = make_problem(leg_length_mode)
    x = np.zeros(problem.x_dim)
    for k in range(problem.K):
        start = k * problem.N
        x[start + 2] = DEFAULT_FEET_HEIGHT + DEFAULT_BODY_LENGTH_Z / 2
        x[start + 6] = 1.0
        x[start + problem.body_state_dim : start + problem.N] = (x[start : start + 3] + DEFAULT_FEET_POS - DEFAULT_CENTER_OF_MASS).ravel()
    c = problem.constraints(x)
    assert np.allclose(c[problem.leg_length_offset : problem.leg_length_offset + problem.leg_length_dim], 0.0, atol=1e-12)


def test_constraint_and_variable_bounds_shapes():
    problem = make_problem("fixed", "Runge-Kutta 4")
    lower, upper = problem.variable_bounds()
    cl, cu = problem.constraint_bounds()
    assert lower.shape == (problem.x_dim,)
    assert upper.shape == (problem.x_dim,)
    assert cl.shape == (problem.m,)
    assert cu.shape == (problem.m,)
    assert np.allclose(lower[: problem.N], problem.x0)
    assert np.allclose(upper[: problem.N], problem.x0)
    assert np.all(cl[problem.friction_offset : problem.friction_offset + problem.friction_dim] == -np.inf)
    assert np.allclose(cl[problem.leg_length_offset : problem.leg_length_offset + problem.leg_length_dim], 0.0)


@pytest.mark.parametrize("leg_length_mode", ["off", "fixed", "equal"])
@pytest.mark.parametrize("integration_method", INTEGRATION_METHODS)
def test_disabled_tilt_and_swing_constraints_have_no_phantom_rows(leg_length_mode, integration_method):
    problem = make_problem(leg_length_mode, integration_method, max_body_tilt=None, swing_clearance=0.0)
    assert len(problem.swing_contacts) > 0
    assert problem.tilt_dim == 0
    assert problem.swing_dim == 0
    assert problem.idx_tilt.shape == (0, 4)
    assert problem.idx_swing.shape == (0,)
    assert problem.m == problem.ineq_dim == problem.swing_offset
    assert problem.leg_bounds_offset + problem.K * problem.feet_state_dim == problem.swing_offset

    x = problem.initial_guess()
    c = problem.constraints(x)
    values = problem.jacobian(x)
    jacobian = np.zeros((problem.m, problem.x_dim))
    jacobian[problem.jac_rows, problem.jac_cols] = values
    assert c.shape == (problem.m,)
    assert np.all(np.isfinite(values))
    assert np.all(np.isfinite(jacobian))
    lower, upper = problem.constraint_bounds()
    assert lower.shape == (problem.m,)
    assert upper.shape == (problem.m,)


def test_missing_jacobian_pattern_key_is_rejected():
    problem = make_problem("off", "Euler", max_body_tilt=None, swing_clearance=0.0)
    with pytest.raises(ValueError, match="Jacobian index not found in sparsity pattern"):
        problem.jacobian_index(np.array([problem.m]), np.array([0]))
