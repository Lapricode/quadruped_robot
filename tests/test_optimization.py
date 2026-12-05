import numpy as np
import pytest

from dynamics import INTEGRATION_METHODS
from optimization import ConstraintSettings, ObjectiveSettings, TrajectoryOptimization, Waypoint


@pytest.fixture
def optimization_case(model, state):
    target = state.copy()
    target[:3] += np.array([0.08, -0.03, 0.02])
    target[6:10] *= -1.0  # antipodal quaternion representation
    feet_phases = np.array([
        [True, False, True],
        [True, True, True],
        [True, False, True],
        [True, True, True],
    ])
    leg_reference = np.array([
        [0.34, 0.19, -0.1],
        [-0.34, 0.19, -0.1],
        [0.34, -0.19, -0.1],
        [-0.34, -0.19, -0.1],
    ])
    settings = ConstraintSettings(
        mu=0.7,
        leg_length_mode="off",
        leg_top_points_reference=leg_reference,
        leg_length=0.42,
        max_body_tilt=45.0,
        swing_clearance=0.05,
        leg_bounds=np.tile(np.array([[-2.0, 2.0]] * 3), (4, 1, 1)),
        max_force=1000.0,
    )
    objective = ObjectiveSettings(
        control_effort=0.1,
        control_rate=0.1,
        body_motion=0.1,
        nominal_height=0.1,
        foot_clearance=1.0,
        upright=0.1,
        waypoint=1.0,
    )
    waypoint = Waypoint(
        knot=1,
        position=np.array([0.05, 0.0, 0.42]),
        orientation=np.array([-1.0, 0.0, 0.0, 0.0]),
        mode="soft",
        weight=1.0,
    )
    return target, feet_phases, settings, objective, [waypoint]


@pytest.mark.parametrize("method", INTEGRATION_METHODS)
@pytest.mark.parametrize("leg_mode", ["off", "fixed", "equal", "soft"])
def test_sparse_constraint_jacobian_and_objective_gradient(
    model, state, fd_jacobian, optimization_case, method, leg_mode
):
    target, phases, settings, objective, waypoints = optimization_case
    settings.leg_length_mode = leg_mode
    problem = TrajectoryOptimization(
        model, state, target, 3, 0.05, phases, settings,
        integration_method=method, objective_settings=objective, waypoints=waypoints,
    )
    rng = np.random.default_rng(42)
    point = problem.initial_guess() + rng.normal(scale=1e-3, size=problem.x_dim)

    numeric = fd_jacobian(problem.constraints, point)
    rows, columns = problem.jacobianstructure()
    sparse = np.zeros_like(numeric)
    sparse[rows, columns] = problem.jacobian(point)
    np.testing.assert_allclose(sparse, numeric, atol=3e-7, rtol=3e-7)

    numeric_gradient = fd_jacobian(lambda x: np.array([problem.objective(x)]), point).ravel()
    np.testing.assert_allclose(problem.gradient(point), numeric_gradient, atol=3e-7, rtol=3e-7)
    assert np.all(np.diff(problem.jac_keys) > 0)
    assert rows.size == columns.size == problem.jacobian(point).size


def test_default_leg_bounds_are_unbounded(model, state):
    target = state.copy()
    phases = np.ones((model.feet_number, 2), dtype=bool)
    problem = TrajectoryOptimization(model, state, target, 2, 0.1, phases, ConstraintSettings())
    lower, upper = problem.constraint_bounds()
    leg_start = problem.leg_bounds_offset
    leg_stop = leg_start + problem.K * problem.feet_state_dim
    assert np.all(np.isneginf(lower[leg_start:leg_stop]))
    assert np.all(np.isposinf(upper[leg_start:leg_stop]))


def test_endpoint_quaternion_sign_is_normalized_and_aligned(model, state):
    target = state.copy()
    target[6:10] *= -1.0
    phases = np.ones((model.feet_number, 2), dtype=bool)
    problem = TrajectoryOptimization(model, state, target, 2, 0.1, phases, ConstraintSettings())
    q0 = problem.x0[6:10]
    qf = problem.x_target[6:10]
    assert np.dot(q0, qf) >= 0.0
    np.testing.assert_allclose(np.linalg.norm(qf), 1.0, atol=1e-12)


def test_sparse_pattern_scales_with_nonzeros(model, state):
    target = state.copy()
    knot_count = 40
    phases = np.ones((model.feet_number, knot_count), dtype=bool)
    problem = TrajectoryOptimization(model, state, target, knot_count, 0.05, phases, ConstraintSettings())
    dense_size = problem.m * problem.x_dim
    assert problem.jac_rows.size < dense_size / 10


def test_invalid_waypoint_and_conflicting_hard_bounds_are_rejected(model, state):
    phases = np.ones((model.feet_number, 3), dtype=bool)
    with pytest.raises(ValueError, match="outside"):
        TrajectoryOptimization(model, state, state, 3, 0.1, phases, ConstraintSettings(), waypoints=[Waypoint(3)])
    problem = TrajectoryOptimization(
        model, state, state, 3, 0.1, phases, ConstraintSettings(),
        waypoints=[Waypoint(0, position=state[:3] + 1.0, mode="hard")],
    )
    with pytest.raises(ValueError, match="conflicts"):
        problem.variable_bounds()


def test_invalid_constraint_settings_are_rejected(model, state):
    phases = np.ones((model.feet_number, 2), dtype=bool)
    settings = ConstraintSettings(mu=float("nan"))
    with pytest.raises(ValueError, match="mu"):
        TrajectoryOptimization(model, state, state, 2, 0.1, phases, settings)
