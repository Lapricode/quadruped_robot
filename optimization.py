from dataclasses import dataclass, field

import numpy as np

from dynamics import INTEGRATION_METHODS
from math_utils import L_matrix, dRTt_dq, dRt_dq, q_to_R

LEG_LENGTH_MODES = ["off", "fixed", "equal"]


@dataclass
class ConstraintSettings:
    mu: float = 1.0
    leg_length_mode: str = "off"
    leg_top_points_reference: np.ndarray = field(default_factory=lambda: np.zeros((4, 3)))
    leg_length: float = 0.0
    max_body_tilt: float | None = None
    swing_clearance: float = 0.0
    leg_bounds: np.ndarray = field(default_factory=lambda: np.zeros((4, 3, 2)))
    max_force: float = 1000.0


class TrajectoryOptimization:
    def __init__(self, model, x0, x_target, K, dt, feet_phases, settings, integration_method="Euler"):
        if integration_method not in INTEGRATION_METHODS:
            raise ValueError(f"Unknown integration method: {integration_method}")
        if settings.leg_length_mode not in LEG_LENGTH_MODES:
            raise ValueError(f"Unknown leg length mode: {settings.leg_length_mode}")
        self.model = model
        self.dynamics = model.dynamics
        self.dynamics_dx = model.dynamics_dx
        self.dynamics_du = model.dynamics_du
        self.integration_method = integration_method
        self.x0 = np.asarray(x0, dtype=float).reshape(-1)
        self.x_target = np.asarray(x_target, dtype=float).reshape(-1)
        self.K = int(K)
        self.dt = float(dt)
        self.feet_phases = np.asarray(feet_phases, dtype=bool)
        self.settings = settings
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
        self.swing_dim = len(self.swing_contacts) if settings.swing_clearance > 0.0 else 0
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
        self.build_jacobian_structure()

    def build_jacobian_structure(self):
        pattern = np.zeros((self.m, self.x_dim), dtype=bool)
        for k in range(self.K - 1):
            rows = np.arange(k * self.body_state_dim, (k + 1) * self.body_state_dim)[:, None]
            pattern[rows, np.arange(k * self.N, (k + 1) * self.N)[None, :]] = True
            pattern[rows, np.arange((k + 1) * self.N, (k + 1) * self.N + self.body_state_dim)[None, :]] = True
            pattern[rows, np.arange(self.control_offset + k * self.M, self.control_offset + (k + 1) * self.M)[None, :]] = True
        for counter, (foot, index) in enumerate(self.fix_feet_pairs):
            rows = self.fix_offset + 2 * counter + np.arange(2)
            for coordinate in range(2):
                pattern[rows, index * self.N + self.body_state_dim + 3 * foot + coordinate] = True
                pattern[rows, (index + 1) * self.N + self.body_state_dim + 3 * foot + coordinate] = True
        for k in range(self.K):
            pattern[self.quat_offset + k, k * self.N + self.body_com_dim : k * self.N + self.body_com_dim + 4] = True
            if self.leg_length_mode == "fixed":
                rows = self.leg_length_offset + k * self.feet_number + np.arange(self.feet_number)
                for foot in range(self.feet_number):
                    columns = np.concatenate((
                        np.arange(k * self.N, k * self.N + self.body_position_dim),
                        np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4),
                        np.arange(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1)),
                    ))
                    pattern[rows[foot], columns] = True
            elif self.leg_length_mode == "equal":
                rows = self.leg_length_offset + k * (self.feet_number - 1) + np.arange(self.feet_number - 1)
                columns = np.arange(k * self.N, k * self.N + self.body_position_dim)
                pattern[rows[:, None], columns[None, :]] = True
                columns = np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4)
                pattern[rows[:, None], columns[None, :]] = True
                columns = np.arange(k * self.N + self.body_state_dim, k * self.N + self.body_state_dim + 3)
                pattern[rows[:, None], columns[None, :]] = True
                for foot in range(1, self.feet_number):
                    columns = np.arange(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1))
                    pattern[rows[:, None], columns[None, :]] = True
            for foot in range(self.feet_number):
                row = self.leg_bounds_offset + k * self.feet_state_dim + 3 * foot
                columns = np.concatenate((
                    np.arange(k * self.N, k * self.N + self.body_position_dim),
                    np.arange(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1)),
                    np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4),
                ))
                pattern[row : row + 3, columns] = True
        for counter, (foot, index) in enumerate(self.friction_contacts):
            rows = self.friction_offset + 4 * counter + np.arange(4)
            columns = self.control_offset + index * self.M + 3 * foot + np.arange(3)
            pattern[rows[:, None], columns[None, :]] = True
        if self.tilt_enabled:
            for k in range(self.K):
                pattern[self.tilt_offset + k, k * self.N + self.body_com_dim : k * self.N + self.body_com_dim + 4] = True
        if self.swing_dim:
            for counter, (foot, index) in enumerate(self.swing_contacts[: self.swing_dim]):
                pattern[self.swing_offset + counter, index * self.N + self.body_state_dim + 3 * foot + 2] = True
        self.jac_rows, self.jac_cols = np.nonzero(pattern)
        self.jac_keys = self.jac_rows * self.x_dim + self.jac_cols
        self.jacobian_values = np.zeros(len(self.jac_rows))
        self.idx_dynamics_x0 = []
        self.idx_dynamics_x1 = []
        self.idx_dynamics_u = []
        for k in range(self.K - 1):
            rows = np.arange(k * self.body_state_dim, (k + 1) * self.body_state_dim)[:, None]
            self.idx_dynamics_x0.append(self.jacobian_index(rows, np.arange(k * self.N, (k + 1) * self.N)[None, :]))
            self.idx_dynamics_x1.append(self.jacobian_index(rows, np.arange((k + 1) * self.N, (k + 1) * self.N + self.body_state_dim)[None, :]))
            self.idx_dynamics_u.append(self.jacobian_index(rows, np.arange(self.control_offset + k * self.M, self.control_offset + (k + 1) * self.M)[None, :]))
        self.idx_fix_current = self.jacobian_index(
            np.arange(self.fix_offset, self.fix_offset + self.fix_feet_dim).reshape(-1, 2, 1),
            self.fix_current_indices.reshape(-1, 1, 2),
        )
        self.idx_fix_next = self.jacobian_index(
            np.arange(self.fix_offset, self.fix_offset + self.fix_feet_dim).reshape(-1, 2, 1),
            self.fix_next_indices.reshape(-1, 1, 2),
        )
        self.idx_quaternion = np.array([
            self.jacobian_index(self.quat_offset + k, k * self.N + self.body_com_dim + np.arange(4)) for k in range(self.K)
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
                        np.arange(k * self.N + self.body_state_dim + 3 * foot, k * self.N + self.body_state_dim + 3 * (foot + 1)),
                        np.arange(k * self.N + self.body_com_dim, k * self.N + self.body_com_dim + 4),
                    ))[None, :],
                )
                for foot in range(self.feet_number)
            ]
            for k in range(self.K)
        ])
        self.idx_tilt = np.array([
            self.jacobian_index(self.tilt_offset + k, k * self.N + self.body_com_dim + np.arange(4)) for k in range(self.K)
        ]) if self.tilt_enabled else np.empty((0, 4), dtype=int)
        self.idx_swing = self.jacobian_index(
            self.swing_offset + np.arange(self.swing_dim),
            self.swing_indices[: self.swing_dim],
        ) if self.swing_dim else np.empty((0,), dtype=int)
        self.idx_leg_length = self._build_leg_length_indices()
        self.jacobian_values[self.idx_fix_current] = np.broadcast_to(-np.eye(2), self.idx_fix_current.shape)
        self.jacobian_values[self.idx_fix_next] = np.broadcast_to(np.eye(2), self.idx_fix_next.shape)
        if len(self.friction_contacts):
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
        return indices

    def jacobian_index(self, rows, cols):
        row_array = np.asarray(rows)
        col_array = np.asarray(cols)
        keys = (row_array * self.x_dim + col_array).ravel().astype(int)
        positions = np.searchsorted(self.jac_keys, keys)
        if keys.size and (np.any(positions >= self.jac_keys.size) or not np.array_equal(self.jac_keys[positions], keys)):
            raise ValueError("Jacobian index not found in sparsity pattern")
        return positions.reshape(np.broadcast(row_array, col_array).shape)

    def objective(self, x):
        return 0.0

    def gradient(self, x):
        return np.zeros(self.x_dim)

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
            values[self.idx_fix_current] = np.broadcast_to(-np.eye(2), self.idx_fix_current.shape)
            values[self.idx_fix_next] = np.broadcast_to(np.eye(2), self.idx_fix_next.shape)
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
        final_indices = list(range(self.body_state_dim - 3)) + list(range(self.body_state_dim, self.N))
        for index in final_indices:
            lower[(self.K - 1) * self.N + index] = self.x_target[index]
            upper[(self.K - 1) * self.N + index] = self.x_target[index]
        for foot in range(self.feet_number):
            for k in range(self.K):
                lower[k * self.N + self.body_state_dim + 3 * foot + 2] = 0.0
            for foot_index, index in enumerate(index for index in range(self.K) if self.feet_phases[foot, index]):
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
        return lower, upper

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
        q0 = self.x0[self.body_com_dim : self.body_com_dim + 4]
        q_target = self.x_target[self.body_com_dim : self.body_com_dim + 4]
        difference = L_matrix(q0).T @ q_target
        if difference[0] < 0.0:
            difference = -difference
        vector = difference[1:]
        norm = np.linalg.norm(vector)
        axis = vector / norm if norm > 1e-12 else np.zeros(3)
        angle = 2.0 * np.arctan2(norm, difference[0]) if norm > 1e-12 else 0.0
        for k in range(self.K):
            ratio = k / max(1, self.K - 1)
            state_start = k * self.N
            guess[state_start : state_start + self.body_position_dim] = (
                self.x0[: self.body_position_dim] + ratio * (self.x_target[: self.body_position_dim] - self.x0[: self.body_position_dim])
            )
            guess[state_start + self.body_state_dim : state_start + self.N] = (
                self.x0[self.body_state_dim :] + ratio * (self.x_target[self.body_state_dim :] - self.x0[self.body_state_dim :])
            )
            half_angle = angle * ratio / 2.0
            q_step = np.concatenate(([np.cos(half_angle)], axis * np.sin(half_angle)))
            q_k = (L_matrix(q0) @ q_step).ravel()
            q_k /= np.linalg.norm(q_k)
            guess[state_start + self.body_com_dim : state_start + self.body_com_dim + 4] = q_k
        return guess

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
