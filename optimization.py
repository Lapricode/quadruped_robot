from dataclasses import dataclass, field

import numpy as np

from dynamics import INTEGRATION_METHODS
from math_utils import dRTt_dq, dRt_dq, q_to_R

LEG_LENGTH_MODES = ["off", "fixed", "equal", "soft"]
WAYPOINT_MODES = ["hard", "soft"]


@dataclass
class ConstraintSettings:
    mu: float = 1.0
    leg_length_mode: str = "off"
    leg_top_points_reference: np.ndarray = field(default_factory=lambda: np.zeros((4, 3)))
    leg_length: float = 0.0
    max_body_tilt: float | None = None
    swing_clearance: float = 0.0
    leg_bounds: np.ndarray = field(default_factory=lambda: np.broadcast_to(
        np.array([-np.inf, np.inf]), (4, 3, 2)
    ).copy())
    max_force: float = 1000.0
    leg_length_weight: float = 100.0
    fix_final_position: bool = True
    fix_final_orientation: bool = True
    fix_final_linear_velocity: bool = True
    fix_final_angular_velocity: bool = False
    fix_final_feet: bool = True


@dataclass
class ObjectiveSettings:
    control_effort: float = 1e-4
    control_rate: float = 1e-3
    body_motion: float = 1e-2
    nominal_height: float = 0.0
    foot_clearance: float = 0.0
    upright: float = 0.0
    waypoint: float = 1.0


@dataclass
class Waypoint:
    knot: int
    position: np.ndarray | None = None
    orientation: np.ndarray | None = None
    linear_velocity: np.ndarray | None = None
    angular_velocity: np.ndarray | None = None
    feet: np.ndarray | None = None
    mode: str = "hard"
    weight: float = 100.0
    label: str = ""


def _as_vector(value, size, name):
    if value is None:
        return None
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} must have {size} elements")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


class TrajectoryOptimization:
    def __init__(self, model, x0, x_target, K, dt, feet_phases, settings, integration_method="Euler", objective_settings=None, waypoints=None):
        if not isinstance(settings, ConstraintSettings):
            raise TypeError("settings must be a ConstraintSettings instance")
        if integration_method not in INTEGRATION_METHODS:
            raise ValueError(f"Unknown integration method: {integration_method}")
        if settings.leg_length_mode not in LEG_LENGTH_MODES:
            raise ValueError(f"Unknown leg length mode: {settings.leg_length_mode}")
        try:
            knot_count = int(K)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("K must be an integer of at least two") from exc
        if knot_count != K or knot_count < 2:
            raise ValueError("K must be an integer of at least two")
        step = float(dt)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError("dt must be a finite positive number")

        self.model = model
        self.dynamics = model.dynamics
        self.dynamics_dx = model.dynamics_dx
        self.dynamics_du = model.dynamics_du
        self.integration_method = integration_method
        self.x0 = np.asarray(x0, dtype=float).reshape(-1).copy()
        self.x_target = np.asarray(x_target, dtype=float).reshape(-1).copy()
        self.K = knot_count
        self.dt = step
        if self.x0.size != model.N or self.x_target.size != model.N:
            raise ValueError(f"x0 and x_target must each contain {model.N} state values")
        if not np.all(np.isfinite(self.x0)) or not np.all(np.isfinite(self.x_target)):
            raise ValueError("x0 and x_target must contain only finite values")
        for state_name, state in (("x0", self.x0), ("x_target", self.x_target)):
            quaternion = state[slice(model.body_com_dim, model.body_com_dim + 4)]
            norm = np.linalg.norm(quaternion)
            if not np.isfinite(norm) or norm < 1e-12:
                raise ValueError(f"{state_name} must contain a non-zero orientation quaternion")
            state[slice(model.body_com_dim, model.body_com_dim + 4)] = quaternion / norm

        self.feet_phases = np.asarray(feet_phases, dtype=bool)
        if self.feet_phases.shape != (model.feet_number, self.K):
            raise ValueError(f"feet_phases must have shape ({model.feet_number}, {self.K})")
        self.settings = settings
        self.objective_settings = objective_settings or ObjectiveSettings()
        if not isinstance(self.objective_settings, ObjectiveSettings):
            raise TypeError("objective_settings must be an ObjectiveSettings instance")
        self.feet_number = self.feet_phases.shape[0]
        self.body_state_dim = model.body_state_dim
        self.body_com_dim = model.body_com_dim
        self.body_position_dim = model.body_position_dim
        self.feet_state_dim = model.feet_state_dim
        self.N = model.N
        self.M = model.M
        self.eye_body_state = np.eye(self.body_state_dim)
        self.eye_body_state_N = np.eye(self.body_state_dim, self.N)
        self.control_offset = self.K * self.N

        self._validate_settings()

        # q and -q represent the same rotation.  Keep the endpoint sign on the
        # shortest quaternion arc so that the interpolated initial guess also
        # satisfies a fixed final-orientation bound.
        q0 = self.x0[self.body_com_dim : self.body_com_dim + 4]
        qf = self.x_target[self.body_com_dim : self.body_com_dim + 4]
        if np.dot(q0, qf) < 0.0:
            self.x_target[self.body_com_dim : self.body_com_dim + 4] *= -1.0

        self.waypoints = self._normalize_waypoints(waypoints or [])
        self.hard_waypoints = [waypoint for waypoint in self.waypoints if waypoint.mode == "hard"]
        self.soft_waypoints = [waypoint for waypoint in self.waypoints if waypoint.mode == "soft"]
        self._validate_hard_waypoints()

        self.fix_feet_pairs = [
            (foot, index)
            for foot in range(self.feet_number)
            for index in range(self.K - 1)
            if self.feet_phases[foot, index] and self.feet_phases[foot, index + 1]
        ]
        self.friction_contacts = [
            (foot, index)
            for foot in range(self.feet_number)
            for index in range(self.K - 1)
            if self.feet_phases[foot, index]
        ]
        self.swing_contacts = [
            (foot, index)
            for foot in range(self.feet_number)
            for index in range(1, self.K - 1)
            if not self.feet_phases[foot, index]
        ]
        self.fix_feet_dim = 2 * len(self.fix_feet_pairs)
        self.friction_dim = 4 * len(self.friction_contacts)
        self.tilt_enabled = settings.max_body_tilt is not None and settings.max_body_tilt < 90.0
        self.tilt_dim = self.K if self.tilt_enabled else 0
        self.tilt_minimum = np.cos(np.deg2rad(settings.max_body_tilt)) if self.tilt_enabled else 0.0
        # swing clearance is handled as a soft objective by default; hard mode is used when weight is non-positive but clearance requested
        self.swing_hard = settings.swing_clearance > 0.0 and self.objective_settings.foot_clearance <= 0.0
        self.swing_dim = len(self.swing_contacts) if self.swing_hard else 0
        self.leg_length_mode = settings.leg_length_mode
        if self.leg_length_mode == "fixed":
            self.leg_length_dim = self.K * self.feet_number
        elif self.leg_length_mode == "equal":
            self.leg_length_dim = self.K * (self.feet_number - 1)
        else:
            self.leg_length_dim = 0

        self.x_dim = self.K * self.N + (self.K - 1) * self.M
        self.fix_offset = (self.K - 1) * self.body_state_dim
        self.quat_offset = self.fix_offset + self.fix_feet_dim
        self.leg_length_offset = self.quat_offset + self.K
        self.eq_dim = self.leg_length_offset + self.leg_length_dim
        self.friction_offset = self.eq_dim
        self.tilt_offset = self.friction_offset + self.friction_dim
        self.leg_bounds_offset = self.tilt_offset + self.tilt_dim
        self.swing_offset = self.leg_bounds_offset + self.K * self.feet_state_dim
        self.ineq_dim = self.swing_offset + self.swing_dim
        self.m = self.ineq_dim

        self.friction_jac = np.array([
            [1.0, 0.0, -settings.mu],
            [-1.0, 0.0, -settings.mu],
            [0.0, 1.0, -settings.mu],
            [0.0, -1.0, -settings.mu],
        ])
        self.fix_current_indices = np.array(
            [index * self.N + self.body_state_dim + 3 * foot + coordinate for foot, index in self.fix_feet_pairs for coordinate in range(2)],
            dtype=int,
        ).reshape(-1, 2)
        self.fix_next_indices = np.array(
            [(index + 1) * self.N + self.body_state_dim + 3 * foot + coordinate for foot, index in self.fix_feet_pairs for coordinate in range(2)],
            dtype=int,
        ).reshape(-1, 2)
        self.friction_indices = np.array(
            [self.control_offset + index * self.M + 3 * foot + force for foot, index in self.friction_contacts for force in range(3)],
            dtype=int,
        ).reshape(-1, 3)
        self.swing_indices = np.array(
            [index * self.N + self.body_state_dim + 3 * foot + 2 for foot, index in self.swing_contacts],
            dtype=int,
        )
        self.nominal_height = self.x0[2] if self.x0.size > 2 else 0.0
        self.build_jacobian_structure()

    @staticmethod
    def body_quaternion_slice(model):
        return slice(model.body_com_dim, model.body_com_dim + 4)

    def _validate_settings(self):
        constraint_scalars = {
            "mu": self.settings.mu,
            "leg_length": self.settings.leg_length,
            "swing_clearance": self.settings.swing_clearance,
            "max_force": self.settings.max_force,
            "leg_length_weight": self.settings.leg_length_weight,
        }
        for name, value in constraint_scalars.items():
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be finite") from exc
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            setattr(self.settings, name, value)
        if self.settings.mu < 0.0:
            raise ValueError("mu must be non-negative")
        if self.settings.leg_length < 0.0 or self.settings.swing_clearance < 0.0:
            raise ValueError("leg_length and swing_clearance must be non-negative")
        if self.settings.max_force <= 0.0:
            raise ValueError("max_force must be positive")
        if self.settings.leg_length_weight < 0.0:
            raise ValueError("leg_length_weight must be non-negative")
        if self.settings.max_body_tilt is not None:
            tilt = float(self.settings.max_body_tilt)
            if not np.isfinite(tilt) or not 0.0 <= tilt <= 90.0:
                raise ValueError("max_body_tilt must be between 0 and 90 degrees")
            self.settings.max_body_tilt = tilt
        reference = np.asarray(self.settings.leg_top_points_reference, dtype=float)
        if reference.shape != (self.feet_number, 3) or not np.all(np.isfinite(reference)):
            raise ValueError(f"leg_top_points_reference must be finite with shape ({self.feet_number}, 3)")
        self.settings.leg_top_points_reference = reference
        bounds = np.asarray(self.settings.leg_bounds, dtype=float)
        if bounds.shape != (self.feet_number, 3, 2) or np.any(np.isnan(bounds)):
            raise ValueError(f"leg_bounds must have shape ({self.feet_number}, 3, 2) and contain no NaNs")
        if np.any(bounds[..., 0] > bounds[..., 1]):
            raise ValueError("each leg lower bound must be less than or equal to its upper bound")
        self.settings.leg_bounds = bounds

        objective_fields = (
            "control_effort", "control_rate", "body_motion", "nominal_height",
            "foot_clearance", "upright", "waypoint",
        )
        for name in objective_fields:
            value = float(getattr(self.objective_settings, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"objective weight {name} must be finite and non-negative")
            setattr(self.objective_settings, name, value)

    def _normalize_waypoints(self, waypoints):
        normalized = []
        for waypoint in waypoints:
            if not isinstance(waypoint, Waypoint):
                waypoint = Waypoint(**waypoint)
            try:
                knot = int(waypoint.knot)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Waypoint knot must be an integer") from exc
            if knot != waypoint.knot:
                raise ValueError("Waypoint knot must be an integer")
            if knot < 0 or knot >= self.K:
                raise ValueError(f"Waypoint knot {knot} is outside [0, {self.K - 1}]")
            if waypoint.mode not in WAYPOINT_MODES:
                raise ValueError(f"Unknown waypoint mode: {waypoint.mode}")
            orientation = _as_vector(waypoint.orientation, 4, "orientation")
            if orientation is not None:
                norm = np.linalg.norm(orientation)
                if norm < 1e-12:
                    raise ValueError("Waypoint orientation quaternion must be non-zero")
                orientation = orientation / norm
            weight = float(waypoint.weight)
            if not np.isfinite(weight) or weight < 0.0:
                raise ValueError("waypoint weight must be finite and non-negative")
            normalized.append(Waypoint(
                knot=knot,
                position=_as_vector(waypoint.position, 3, "position"),
                orientation=orientation,
                linear_velocity=_as_vector(waypoint.linear_velocity, 3, "linear_velocity"),
                angular_velocity=_as_vector(waypoint.angular_velocity, 3, "angular_velocity"),
                feet=_as_vector(waypoint.feet, self.feet_state_dim, "feet"),
                mode=waypoint.mode,
                weight=weight,
                label=waypoint.label,
            ))
        return normalized

    def _validate_hard_waypoints(self):
        """Reject contradictory hard waypoints at the same knot."""
        by_knot = {}
        for waypoint in self.hard_waypoints:
            previous = by_knot.setdefault(waypoint.knot, {})
            for name in ("position", "orientation", "linear_velocity", "angular_velocity", "feet"):
                value = getattr(waypoint, name)
                if value is None:
                    continue
                if name in previous:
                    old = previous[name]
                    equivalent = np.allclose(old, value, atol=1e-9, rtol=1e-9)
                    if name == "orientation":
                        equivalent = equivalent or np.allclose(old, -value, atol=1e-9, rtol=1e-9)
                    if not equivalent:
                        raise ValueError(f"Conflicting hard waypoint {name} values at knot {waypoint.knot}")
                else:
                    previous[name] = value

    def build_jacobian_structure(self):
        """Build the exact Jacobian sparsity pattern using O(nnz) storage."""
        row_parts = []
        col_parts = []

        def add(rows, cols):
            row_array, col_array = np.broadcast_arrays(
                np.asarray(rows, dtype=np.int64),
                np.asarray(cols, dtype=np.int64),
            )
            row_parts.append(row_array.ravel())
            col_parts.append(col_array.ravel())

        # Dynamics equality blocks.
        for k in range(self.K - 1):
            rows = np.arange(k * self.body_state_dim, (k + 1) * self.body_state_dim)
            add(rows[:, None], np.arange(k * self.N, (k + 1) * self.N)[None, :])
            add(rows[:, None], np.arange((k + 1) * self.N, (k + 1) * self.N + self.body_state_dim)[None, :])
            add(rows[:, None], np.arange(self.control_offset + k * self.M, self.control_offset + (k + 1) * self.M)[None, :])

        # Horizontal foot-fixation equalities.
        for counter, (foot, index) in enumerate(self.fix_feet_pairs):
            for coordinate in range(2):
                row = self.fix_offset + 2 * counter + coordinate
                add(row, index * self.N + self.body_state_dim + 3 * foot + coordinate)
                add(row, (index + 1) * self.N + self.body_state_dim + 3 * foot + coordinate)

        for k in range(self.K):
            add(
                self.quat_offset + k,
                k * self.N + self.body_com_dim + np.arange(4),
            )

            if self.leg_length_mode == "fixed":
                for foot in range(self.feet_number):
                    row = self.leg_length_offset + k * self.feet_number + foot
                    add(row, np.arange(k * self.N, k * self.N + self.body_position_dim))
                    add(row, np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4))
                    add(row, np.arange(
                        k * self.N + self.body_state_dim + 3 * foot,
                        k * self.N + self.body_state_dim + 3 * (foot + 1),
                    ))
            elif self.leg_length_mode == "equal":
                rows = self.leg_length_offset + k * (self.feet_number - 1) + np.arange(self.feet_number - 1)
                add(rows[:, None], np.arange(k * self.N, k * self.N + self.body_position_dim)[None, :])
                add(rows[:, None], np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4)[None, :])
                for foot in range(self.feet_number):
                    add(
                        rows[:, None],
                        np.arange(
                            k * self.N + self.body_state_dim + 3 * foot,
                            k * self.N + self.body_state_dim + 3 * (foot + 1),
                        )[None, :],
                    )

            # Body-frame leg-displacement bounds.
            for foot in range(self.feet_number):
                rows = self.leg_bounds_offset + k * self.feet_state_dim + 3 * foot + np.arange(3)
                columns = np.concatenate((
                    np.arange(k * self.N, k * self.N + self.body_position_dim),
                    np.arange(
                        k * self.N + self.body_state_dim + 3 * foot,
                        k * self.N + self.body_state_dim + 3 * (foot + 1),
                    ),
                    np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4),
                ))
                add(rows[:, None], columns[None, :])

        # Friction-cone inequalities.
        for counter, (foot, index) in enumerate(self.friction_contacts):
            rows = self.friction_offset + 4 * counter + np.arange(4)
            columns = self.control_offset + index * self.M + 3 * foot + np.arange(3)
            add(rows[:, None], columns[None, :])

        # Body-tilt and swing-clearance constraints.
        if self.tilt_enabled:
            for k in range(self.K):
                add(self.tilt_offset + k, k * self.N + self.body_com_dim + np.arange(4))
        if self.swing_dim:
            add(
                self.swing_offset + np.arange(self.swing_dim),
                self.swing_indices[: self.swing_dim],
            )

        if row_parts:
            all_rows = np.concatenate(row_parts)
            all_cols = np.concatenate(col_parts)
            keys = np.unique(all_rows * self.x_dim + all_cols)
        else:
            keys = np.empty(0, dtype=np.int64)
        self.jac_rows = (keys // self.x_dim).astype(int)
        self.jac_cols = (keys % self.x_dim).astype(int)
        self.jac_keys = keys
        self.jacobian_values = np.zeros(len(keys), dtype=float)

        self.idx_dynamics_x0 = []
        self.idx_dynamics_x1 = []
        self.idx_dynamics_u = []
        for k in range(self.K - 1):
            rows = np.arange(k * self.body_state_dim, (k + 1) * self.body_state_dim)[:, None]
            self.idx_dynamics_x0.append(self.jacobian_index(rows, np.arange(k * self.N, (k + 1) * self.N)[None, :]))
            self.idx_dynamics_x1.append(self.jacobian_index(rows, np.arange((k + 1) * self.N, (k + 1) * self.N + self.body_state_dim)[None, :]))
            self.idx_dynamics_u.append(self.jacobian_index(rows, np.arange(self.control_offset + k * self.M, self.control_offset + (k + 1) * self.M)[None, :]))
        self.idx_fix_current = self.jacobian_index(
            np.arange(self.fix_offset, self.fix_offset + self.fix_feet_dim),
            self.fix_current_indices.ravel(),
        ).reshape(-1, 2)
        self.idx_fix_next = self.jacobian_index(
            np.arange(self.fix_offset, self.fix_offset + self.fix_feet_dim),
            self.fix_next_indices.ravel(),
        ).reshape(-1, 2)
        self.idx_quaternion = np.array([
            self.jacobian_index(self.quat_offset + k, k * self.N + self.body_com_dim + np.arange(4))
            for k in range(self.K)
        ])
        self.idx_friction = np.array([
            self.jacobian_index(
                (self.friction_offset + 4 * counter + np.arange(4))[:, None],
                (self.control_offset + index * self.M + 3 * foot + np.arange(3))[None, :],
            )
            for counter, (foot, index) in enumerate(self.friction_contacts)
        ])
        self.idx_legs_bounds = np.array([
            [
                self.jacobian_index(
                    (self.leg_bounds_offset + k * self.feet_state_dim + 3 * foot + np.arange(3))[:, None],
                    np.concatenate((
                        np.arange(k * self.N, k * self.N + self.body_position_dim),
                        np.arange(
                            k * self.N + self.body_state_dim + 3 * foot,
                            k * self.N + self.body_state_dim + 3 * (foot + 1),
                        ),
                        np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4),
                    ))[None, :],
                )
                for foot in range(self.feet_number)
            ]
            for k in range(self.K)
        ])
        self.idx_tilt = np.array([
            self.jacobian_index(self.tilt_offset + k, k * self.N + self.body_com_dim + np.arange(4))
            for k in range(self.K)
        ]) if self.tilt_enabled else np.empty((0, 4), dtype=int)
        self.idx_swing = self.jacobian_index(
            self.swing_offset + np.arange(self.swing_dim),
            self.swing_indices[: self.swing_dim],
        ) if self.swing_dim else np.empty((0,), dtype=int)
        self.idx_leg_length = self._build_leg_length_indices()
        self.jacobian_values[self.idx_fix_current] = -1.0
        self.jacobian_values[self.idx_fix_next] = 1.0
        if self.friction_contacts:
            self.jacobian_values[self.idx_friction] = np.broadcast_to(self.friction_jac, self.idx_friction.shape)

    def _build_leg_length_indices(self):
        indices = []
        for k in range(self.K):
            if self.leg_length_mode == "fixed":
                rows = self.leg_length_offset + k * self.feet_number + np.arange(self.feet_number)
                idx_com = self.jacobian_index(rows[:, None], np.arange(k * self.N, k * self.N + 3)[None, :])
                idx_quat = self.jacobian_index(rows[:, None], np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4)[None, :])
                idx_foot = [
                    self.jacobian_index(rows[foot], np.arange(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1)))
                    for foot in range(self.feet_number)
                ]
                indices.append((idx_com, idx_quat, idx_foot, None))
            elif self.leg_length_mode == "equal":
                rows = self.leg_length_offset + k * (self.feet_number - 1) + np.arange(self.feet_number - 1)
                idx_com = self.jacobian_index(rows[:, None], np.arange(k * self.N, k * self.N + 3)[None, :])
                idx_quat = self.jacobian_index(rows[:, None], np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4)[None, :])
                idx_foot = [
                    self.jacobian_index(rows[:, None], np.arange(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1))[None, :])
                    for foot in range(1, self.feet_number)
                ]
                idx_foot_reference = self.jacobian_index(rows[:, None], np.arange(k * self.N + self.body_state_dim, k * self.N + self.body_state_dim + 3)[None, :])
                indices.append((idx_com, idx_quat, idx_foot, idx_foot_reference))
            else:
                indices.append(None)
        return indices

    def jacobian_index(self, rows, cols):
        row_array = np.asarray(rows)
        col_array = np.asarray(cols)
        keys = (row_array * self.x_dim + col_array).ravel().astype(int)
        positions = np.searchsorted(self.jac_keys, keys)
        if keys.size and (np.any(positions >= self.jac_keys.size) or not np.array_equal(self.jac_keys[positions], keys)):
            raise ValueError("Jacobian index not found in sparsity pattern")
        return positions.reshape(np.broadcast(row_array, col_array).shape)

    def _state(self, x, k):
        return x[k * self.N : (k + 1) * self.N]

    def objective(self, x):
        x = np.asarray(x).reshape(self.x_dim)
        obj = 0.0
        settings = self.objective_settings
        states = x[: self.K * self.N].reshape(self.K, self.N)
        controls = x[self.control_offset :].reshape(max(0, self.K - 1), self.M)
        if settings.control_effort > 0.0 and controls.size:
            obj += 0.5 * settings.control_effort * np.sum(controls ** 2) / controls.shape[0]
        if settings.control_rate > 0.0 and controls.shape[0] > 1:
            delta = controls[1:] - controls[:-1]
            obj += 0.5 * settings.control_rate * np.sum(delta ** 2) / delta.shape[0]
        if settings.body_motion > 0.0 and self.K > 1:
            delta_com = states[1:, :3] - states[:-1, :3]
            delta_v = states[1:, 3:6] - states[:-1, 3:6]
            delta_omega = states[1:, 10:13] - states[:-1, 10:13]
            obj += 0.5 * settings.body_motion * (np.sum(delta_com ** 2) + 0.2 * np.sum(delta_v ** 2) + 0.05 * np.sum(delta_omega ** 2)) / (self.K - 1)
        if settings.nominal_height > 0.0:
            obj += 0.5 * settings.nominal_height * np.sum((states[:, 2] - self.nominal_height) ** 2) / self.K
        if settings.upright > 0.0:
            for k in range(self.K):
                q = states[k, self.body_com_dim : self.body_com_dim + 4]
                R = q_to_R(q)
                obj += 0.5 * settings.upright * (R[2, 2] - 1.0) ** 2 / self.K
        if settings.foot_clearance > 0.0 and self.settings.swing_clearance > 0.0 and self.swing_contacts:
            for foot, index in self.swing_contacts:
                z = states[index, self.body_state_dim + 3 * foot + 2]
                deficit = self.settings.swing_clearance - z
                if deficit > 0.0:
                    obj += 0.5 * settings.foot_clearance * deficit ** 2 / len(self.swing_contacts)
        if self.leg_length_mode == "soft" and self.settings.leg_length_weight > 0.0:
            _, _, _, _, difference = self._leg_data(states)
            squared = np.einsum("kli,kli->kl", difference, difference) - self.settings.leg_length ** 2
            obj += 0.5 * self.settings.leg_length_weight * np.sum(squared ** 2) / (self.K * self.feet_number)
        for waypoint in self.soft_waypoints:
            state = states[waypoint.knot]
            weight = settings.waypoint * waypoint.weight
            if waypoint.position is not None:
                obj += 0.5 * weight * np.sum((state[:3] - waypoint.position) ** 2)
            if waypoint.linear_velocity is not None:
                obj += 0.5 * weight * 0.2 * np.sum((state[3:6] - waypoint.linear_velocity) ** 2)
            if waypoint.orientation is not None:
                q = state[self.body_com_dim : self.body_com_dim + 4]
                dot = float(np.dot(q, waypoint.orientation))
                obj += 0.5 * weight * (1.0 - dot * dot)
            if waypoint.angular_velocity is not None:
                obj += 0.5 * weight * 0.05 * np.sum((state[10:13] - waypoint.angular_velocity) ** 2)
            if waypoint.feet is not None:
                obj += 0.5 * weight * np.sum((state[self.body_state_dim : self.N] - waypoint.feet) ** 2)
        return obj

    def gradient(self, x):
        x = np.asarray(x).reshape(self.x_dim)
        grad = np.zeros(self.x_dim)
        settings = self.objective_settings
        states = x[: self.K * self.N].reshape(self.K, self.N)
        controls = x[self.control_offset :].reshape(max(0, self.K - 1), self.M)
        if settings.control_effort > 0.0 and controls.size:
            grad[self.control_offset :] += settings.control_effort * controls.ravel() / controls.shape[0]
        if settings.control_rate > 0.0 and controls.shape[0] > 1:
            delta = controls[1:] - controls[:-1]
            for k in range(delta.shape[0]):
                start = self.control_offset + k * self.M
                grad[start : start + self.M] -= settings.control_rate * delta[k] / delta.shape[0]
                grad[start + self.M : start + 2 * self.M] += settings.control_rate * delta[k] / delta.shape[0]
        if settings.body_motion > 0.0 and self.K > 1:
            weight = settings.body_motion / (self.K - 1)
            for k in range(self.K - 1):
                delta_com = states[k + 1, :3] - states[k, :3]
                delta_v = states[k + 1, 3:6] - states[k, 3:6]
                delta_omega = states[k + 1, 10:13] - states[k, 10:13]
                i0 = k * self.N
                i1 = (k + 1) * self.N
                grad[i0 : i0 + 3] -= weight * delta_com
                grad[i1 : i1 + 3] += weight * delta_com
                grad[i0 + 3 : i0 + 6] -= weight * 0.2 * delta_v
                grad[i1 + 3 : i1 + 6] += weight * 0.2 * delta_v
                grad[i0 + 10 : i0 + 13] -= weight * 0.05 * delta_omega
                grad[i1 + 10 : i1 + 13] += weight * 0.05 * delta_omega
        if settings.nominal_height > 0.0:
            for k in range(self.K):
                grad[k * self.N + 2] += settings.nominal_height * (states[k, 2] - self.nominal_height) / self.K
        if settings.upright > 0.0:
            for k in range(self.K):
                q = states[k, self.body_com_dim : self.body_com_dim + 4]
                R = q_to_R(q)
                grad[k * self.N + self.body_com_dim : k * self.N + self.body_com_dim + 4] += settings.upright * (R[2, 2] - 1.0) * dRTt_dq(q, np.array([0.0, 0.0, 1.0]))[2] / self.K
        if settings.foot_clearance > 0.0 and self.settings.swing_clearance > 0.0 and self.swing_contacts:
            for foot, index in self.swing_contacts:
                idx = index * self.N + self.body_state_dim + 3 * foot + 2
                z = x[idx]
                deficit = self.settings.swing_clearance - z
                if deficit > 0.0:
                    grad[idx] += -settings.foot_clearance * deficit / len(self.swing_contacts)
        if self.leg_length_mode == "soft" and self.settings.leg_length_weight > 0.0:
            _, _, _, _, difference = self._leg_data(states)
            squared = np.einsum("kli,kli->kl", difference, difference) - self.settings.leg_length ** 2
            for k in range(self.K):
                q = states[k, self.body_com_dim : self.body_com_dim + 4]
                for foot in range(self.feet_number):
                    coeff = 2.0 * self.settings.leg_length_weight * squared[k, foot] / (self.K * self.feet_number)
                    grad[k * self.N : k * self.N + 3] += coeff * difference[k, foot]
                    grad[k * self.N + self.body_com_dim : k * self.N + self.body_com_dim + 4] += coeff * dRt_dq(q, self.settings.leg_top_points_reference[foot]).T @ difference[k, foot]
                    foot_slice = slice(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1))
                    grad[foot_slice] += -coeff * difference[k, foot]
        for waypoint in self.soft_waypoints:
            start = waypoint.knot * self.N
            state = states[waypoint.knot]
            weight = settings.waypoint * waypoint.weight
            if waypoint.position is not None:
                grad[start : start + 3] += weight * (state[:3] - waypoint.position)
            if waypoint.linear_velocity is not None:
                grad[start + 3 : start + 6] += weight * 0.2 * (state[3:6] - waypoint.linear_velocity)
            if waypoint.orientation is not None:
                q = state[self.body_com_dim : self.body_com_dim + 4]
                dot = float(np.dot(q, waypoint.orientation))
                grad[start + self.body_com_dim : start + self.body_com_dim + 4] += -weight * dot * waypoint.orientation
            if waypoint.angular_velocity is not None:
                grad[start + 10 : start + 13] += weight * 0.05 * (state[10:13] - waypoint.angular_velocity)
            if waypoint.feet is not None:
                grad[start + self.body_state_dim : start + self.N] += weight * (state[self.body_state_dim : self.N] - waypoint.feet)
        return grad

    def jacobianstructure(self):
        return self.jac_rows, self.jac_cols

    def _leg_data(self, states):
        com = states[:, : self.body_position_dim]
        feet = states[:, self.body_state_dim :].reshape(self.K, self.feet_number, 3)
        q = states[:, self.body_com_dim : self.body_com_dim + 4]
        rotations = np.array([q_to_R(qk) for qk in q])
        leg_top = np.einsum("kij,lj->kli", rotations, self.settings.leg_top_points_reference) + com[:, None, :]
        difference = leg_top - feet
        return com, feet, q, rotations, difference

    def constraints(self, x):
        x = np.asarray(x).reshape(self.x_dim)
        c = np.zeros(self.m)
        states = x[: self.K * self.N].reshape(self.K, self.N)
        for k in range(self.K - 1):
            x0 = states[k]
            u = x[self.control_offset + k * self.M : self.control_offset + (k + 1) * self.M]
            x_new = self.model.integrate(x0, u, self.feet_phases[:, k], self.dt, self.integration_method)
            c[k * self.body_state_dim : (k + 1) * self.body_state_dim] = states[k + 1, : self.body_state_dim] - x_new
        if len(self.fix_feet_pairs):
            c[self.fix_offset : self.fix_offset + self.fix_feet_dim] = (x[self.fix_next_indices] - x[self.fix_current_indices]).ravel()
        q = states[:, self.body_com_dim : self.body_com_dim + 4]
        c[self.quat_offset : self.quat_offset + self.K] = np.einsum("ij,ij->i", q, q) - 1.0
        if self.leg_length_dim:
            _, _, _, _, difference = self._leg_data(states)
            squared = np.einsum("kli,kli->kl", difference, difference)
            if self.leg_length_mode == "fixed":
                c[self.leg_length_offset : self.leg_length_offset + self.leg_length_dim] = (squared - self.settings.leg_length**2).ravel()
            else:
                c[self.leg_length_offset : self.leg_length_offset + self.leg_length_dim] = (squared[:, 1:] - squared[:, [0]]).ravel()
        if len(self.friction_contacts):
            forces = x[self.friction_indices]
            c[self.friction_offset : self.friction_offset + self.friction_dim] = np.stack((
                forces[:, 0] - self.settings.mu * forces[:, 2],
                -forces[:, 0] - self.settings.mu * forces[:, 2],
                forces[:, 1] - self.settings.mu * forces[:, 2],
                -forces[:, 1] - self.settings.mu * forces[:, 2],
            ), axis=1).ravel()
        if self.tilt_enabled:
            c[self.tilt_offset : self.tilt_offset + self.K] = np.array([q_to_R(qk)[2, 2] for qk in q])
        com = states[:, : self.body_position_dim]
        feet = states[:, self.body_state_dim :].reshape(self.K, self.feet_number, 3)
        rotations = np.array([q_to_R(qk) for qk in q])
        c[self.leg_bounds_offset : self.leg_bounds_offset + self.K * self.feet_state_dim] = np.einsum("kji,kfj->kfi", rotations, feet - com[:, None, :]).ravel()
        if self.swing_dim:
            c[self.swing_offset : self.swing_offset + self.swing_dim] = x[self.swing_indices]
        return c

    def jacobian(self, x):
        x = np.asarray(x).reshape(self.x_dim)
        values = self.jacobian_values
        states = x[: self.K * self.N].reshape(self.K, self.N)
        com, feet, q, rotations, difference = self._leg_data(states)
        for k in range(self.K - 1):
            x0 = states[k]
            u = x[self.control_offset + k * self.M : self.control_offset + (k + 1) * self.M]
            dynamics_x, dynamics_u = self.model.integrate_jacobians(x0, u, self.feet_phases[:, k], self.dt, self.integration_method)
            values[self.idx_dynamics_x0[k].ravel()] = -dynamics_x.ravel()
            values[self.idx_dynamics_x1[k].ravel()] = self.eye_body_state.ravel()
            values[self.idx_dynamics_u[k].ravel()] = -dynamics_u.ravel()
        if len(self.fix_feet_pairs):
            values[self.idx_fix_current] = -1.0
            values[self.idx_fix_next] = 1.0
        for k in range(self.K):
            values[self.idx_quaternion[k]] = 2.0 * q[k]
        if self.leg_length_dim:
            for k in range(self.K):
                idx_com, idx_quat, idx_foot, idx_foot_reference = self.idx_leg_length[k]
                if self.leg_length_mode == "fixed":
                    values[idx_com] = 2.0 * difference[k]
                    values[idx_quat] = np.array([
                        2.0 * difference[k, foot] @ dRt_dq(q[k], self.settings.leg_top_points_reference[foot])
                        for foot in range(self.feet_number)
                    ])
                    for foot in range(self.feet_number):
                        values[idx_foot[foot]] = -2.0 * difference[k, foot]
                else:
                    values[idx_com] = 2.0 * (difference[k, 1:] - difference[k, 0])
                    values[idx_quat] = np.array([
                        2.0 * difference[k, foot] @ dRt_dq(q[k], self.settings.leg_top_points_reference[foot])
                        - 2.0 * difference[k, 0] @ dRt_dq(q[k], self.settings.leg_top_points_reference[0])
                        for foot in range(1, self.feet_number)
                    ])
                    for row in range(self.feet_number - 1):
                        for foot in range(1, self.feet_number):
                            values[idx_foot[foot - 1][row]] = 0.0
                        values[idx_foot[row][row]] = -2.0 * difference[k, row + 1]
                    values[idx_foot_reference] = np.broadcast_to(2.0 * difference[k, 0], idx_foot_reference.shape)
        if len(self.friction_contacts):
            values[self.idx_friction] = np.broadcast_to(self.friction_jac, self.idx_friction.shape)
        if self.tilt_enabled:
            vertical = np.array([0.0, 0.0, 1.0])
            for k in range(self.K):
                values[self.idx_tilt[k]] = dRTt_dq(q[k], vertical)[2]
        for k in range(self.K):
            for foot in range(self.feet_number):
                relative_position = feet[k, foot] - com[k]
                values[self.idx_legs_bounds[k, foot].ravel()] = np.concatenate((
                    -rotations[k].T,
                    rotations[k].T,
                    dRTt_dq(q[k], relative_position),
                ), axis=1).ravel()
        if self.swing_dim:
            values[self.idx_swing] = 1.0
        return values

    def variable_bounds(self):
        lower = np.full(self.x_dim, -np.inf)
        upper = np.full(self.x_dim, np.inf)
        lower[: self.N] = self.x0
        upper[: self.N] = self.x0
        final_indices = []
        if self.settings.fix_final_position:
            final_indices += list(range(0, 3))
        if self.settings.fix_final_linear_velocity:
            final_indices += list(range(3, 6))
        if self.settings.fix_final_orientation:
            final_indices += list(range(6, 10))
        if self.settings.fix_final_angular_velocity:
            final_indices += list(range(10, 13))
        if self.settings.fix_final_feet:
            final_indices += list(range(self.body_state_dim, self.N))
        for index in final_indices:
            lower[(self.K - 1) * self.N + index] = self.x_target[index]
            upper[(self.K - 1) * self.N + index] = self.x_target[index]
        for foot in range(self.feet_number):
            for k in range(self.K):
                lower[k * self.N + self.body_state_dim + 3 * foot + 2] = 0.0
            for index in range(self.K):
                if self.feet_phases[foot, index]:
                    lower[index * self.N + self.body_state_dim + 3 * foot + 2] = 0.0
                    upper[index * self.N + self.body_state_dim + 3 * foot + 2] = 0.0
        for k in range(self.K - 1):
            start = self.control_offset + k * self.M
            lower[start : start + self.M] = -self.settings.max_force
            upper[start : start + self.M] = self.settings.max_force
        for foot, index in self.friction_contacts:
            lower[self.control_offset + index * self.M + 3 * foot + 2] = 0.0
        for foot in range(self.feet_number):
            for index in range(self.K - 1):
                if not self.feet_phases[foot, index]:
                    start = self.control_offset + index * self.M + 3 * foot
                    lower[start : start + 3] = 0.0
                    upper[start : start + 3] = 0.0
        self._apply_hard_waypoints(lower, upper)
        if np.any(lower > upper):
            index = int(np.flatnonzero(lower > upper)[0])
            raise ValueError(
                f"A hard waypoint conflicts with a fixed state bound at decision variable {index}"
            )
        return lower, upper

    def _apply_hard_waypoints(self, lower, upper):
        def intersect_with_equality(variable_slice, target):
            target = np.asarray(target, dtype=float)
            lower[variable_slice] = np.maximum(lower[variable_slice], target)
            upper[variable_slice] = np.minimum(upper[variable_slice], target)

        for waypoint in self.hard_waypoints:
            start = waypoint.knot * self.N
            if waypoint.position is not None:
                intersect_with_equality(slice(start, start + 3), waypoint.position)
            if waypoint.linear_velocity is not None:
                intersect_with_equality(slice(start + 3, start + 6), waypoint.linear_velocity)
            if waypoint.orientation is not None:
                q_index = slice(start + self.body_com_dim, start + self.body_com_dim + 4)
                # Choose the quaternion sign nearest the fixed endpoint/initial
                # orientation while preserving any bounds already on this state.
                lo = lower[q_index]
                hi = upper[q_index]
                if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
                    current = 0.5 * (lo + hi)
                else:
                    current = self.x0[self.body_com_dim : self.body_com_dim + 4]
                if np.linalg.norm(current) < 1e-9:
                    current = self.x0[self.body_com_dim : self.body_com_dim + 4]
                target = waypoint.orientation.copy()
                if np.dot(current, target) < 0.0:
                    target = -target
                intersect_with_equality(q_index, target)
            if waypoint.angular_velocity is not None:
                intersect_with_equality(slice(start + 10, start + 13), waypoint.angular_velocity)
            if waypoint.feet is not None:
                intersect_with_equality(slice(start + self.body_state_dim, start + self.N), waypoint.feet)

    def constraint_bounds(self):
        lower = np.zeros(self.m)
        upper = np.zeros(self.m)
        lower[self.friction_offset : self.friction_offset + self.friction_dim] = -np.inf
        if self.tilt_enabled:
            lower[self.tilt_offset : self.tilt_offset + self.tilt_dim] = self.tilt_minimum
            upper[self.tilt_offset : self.tilt_offset + self.tilt_dim] = 1.0
        bounds = self.settings.leg_bounds
        for k in range(self.K):
            for foot in range(self.feet_number):
                start = self.leg_bounds_offset + k * self.feet_state_dim + 3 * foot
                lower[start : start + 3] = bounds[foot, :, 0]
                upper[start : start + 3] = bounds[foot, :, 1]
        if self.swing_dim:
            swing_slice = slice(self.swing_offset, self.swing_offset + self.swing_dim)
            lower[swing_slice] = self.settings.swing_clearance
            upper[swing_slice] = np.inf
        return lower, upper

    def initial_guess(self):
        guess = np.zeros(self.x_dim)
        # Merge waypoint properties by knot.  Separate waypoints may constrain
        # different parts of the same state, so replacing an entire anchor for
        # each waypoint would silently discard earlier properties.
        anchor_states = {0: self.x0.copy(), self.K - 1: self.x_target.copy()}
        for waypoint in self.waypoints:
            # Initial and final states remain authoritative anchors.  Any hard
            # endpoint waypoint is checked against those bounds separately.
            if waypoint.knot in (0, self.K - 1):
                continue
            state = anchor_states.setdefault(waypoint.knot, self.x0.copy())
            if waypoint.position is not None:
                state[:3] = waypoint.position
            if waypoint.linear_velocity is not None:
                state[3:6] = waypoint.linear_velocity
            if waypoint.orientation is not None:
                state[self.body_com_dim : self.body_com_dim + 4] = waypoint.orientation
            if waypoint.angular_velocity is not None:
                state[10:13] = waypoint.angular_velocity
            if waypoint.feet is not None:
                state[self.body_state_dim : self.N] = waypoint.feet

        anchors = sorted(anchor_states.items(), key=lambda item: item[0])
        for k in range(self.K):
            left = anchors[0]
            right = anchors[-1]
            for index in range(len(anchors) - 1):
                if anchors[index][0] <= k <= anchors[index + 1][0]:
                    left = anchors[index]
                    right = anchors[index + 1]
                    break
            k0, state0 = left
            k1, state1 = right
            ratio = 0.0 if k1 == k0 else (k - k0) / (k1 - k0)
            start = k * self.N
            guess[start : start + 3] = state0[:3] + ratio * (state1[:3] - state0[:3])
            guess[start + 3 : start + 6] = state0[3:6] + ratio * (state1[3:6] - state0[3:6])
            guess[start + 10 : start + 13] = state0[10:13] + ratio * (state1[10:13] - state0[10:13])
            feet0 = state0[self.body_state_dim : self.N]
            feet1 = state1[self.body_state_dim : self.N]
            feet_guess = feet0 + ratio * (feet1 - feet0)
            # Give swing feet a simple arc above ground when clearance is requested.
            if self.settings.swing_clearance > 0.0:
                for foot in range(self.feet_number):
                    if not self.feet_phases[foot, k]:
                        arc = 4.0 * ratio * (1.0 - ratio) if k1 != k0 else 1.0
                        feet_guess[3 * foot + 2] = max(
                            feet_guess[3 * foot + 2], self.settings.swing_clearance * arc
                        )
            guess[start + self.body_state_dim : start + self.N] = feet_guess
            qa = state0[self.body_com_dim : self.body_com_dim + 4]
            qb = state1[self.body_com_dim : self.body_com_dim + 4]
            guess[start + self.body_com_dim : start + self.body_com_dim + 4] = self._slerp(qa, qb, ratio)

        # Enforce hard waypoint values exactly in the initial guess.  Variable
        # bounds still validate endpoint consistency before IPOPT is called.
        for waypoint in self.hard_waypoints:
            start = waypoint.knot * self.N
            if waypoint.position is not None:
                guess[start : start + 3] = waypoint.position
            if waypoint.linear_velocity is not None:
                guess[start + 3 : start + 6] = waypoint.linear_velocity
            if waypoint.orientation is not None:
                q = waypoint.orientation.copy()
                q_slice = slice(start + self.body_com_dim, start + self.body_com_dim + 4)
                if np.dot(q, guess[q_slice]) < 0.0:
                    q = -q
                guess[q_slice] = q
            if waypoint.angular_velocity is not None:
                guess[start + 10 : start + 13] = waypoint.angular_velocity
            if waypoint.feet is not None:
                guess[start + self.body_state_dim : start + self.N] = waypoint.feet
        return guess

    def _slerp(self, q0, q1, ratio):
        q0 = np.asarray(q0, dtype=float).reshape(4)
        q1 = np.asarray(q1, dtype=float).reshape(4)
        q0 = q0 / max(np.linalg.norm(q0), 1e-12)
        q1 = q1 / max(np.linalg.norm(q1), 1e-12)
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        dot = np.clip(dot, -1.0, 1.0)
        if dot > 0.9995:
            q = q0 + ratio * (q1 - q0)
            return q / max(np.linalg.norm(q), 1e-12)
        theta = np.arccos(dot)
        q = (np.sin((1.0 - ratio) * theta) * q0 + np.sin(ratio * theta) * q1) / np.sin(theta)
        return q / max(np.linalg.norm(q), 1e-12)

    def solve(self, max_iter=100, print_level=3):
        try:
            import cyipopt
        except ImportError as exc:
            raise RuntimeError("cyipopt is required to run the trajectory optimization. Install it with 'pip install cyipopt'.") from exc
        lower, upper = self.variable_bounds()
        cl, cu = self.constraint_bounds()
        solver = cyipopt.Problem(
            n=self.x_dim,
            m=self.m,
            problem_obj=self,
            lb=lower,
            ub=upper,
            cl=cl,
            cu=cu,
        )
        solver.add_option("jacobian_approximation", "exact")
        solver.add_option("print_level", print_level)
        solver.add_option("nlp_scaling_method", "none")
        solver.add_option("tol", 1e-5)
        solver.add_option("max_iter", max_iter)
        return solver.solve(self.initial_guess())
