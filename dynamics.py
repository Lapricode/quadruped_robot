import numpy as np

from math_utils import L_matrix, dRTt_dq, hat, q_to_R

INTEGRATION_METHODS = ["Euler", "Semi-implicit Euler", "Runge-Kutta 4"]

BODY_STATE_DIM = 13
BODY_POSITION_DIM = 3
BODY_COM_DIM = 6
QUATERNION_DIM = 4
ANGULAR_VELOCITY_DIM = 3
FEET_NUMBER = 4
FEET_STATE_DIM = 3 * FEET_NUMBER
STATE_DIM = BODY_STATE_DIM + FEET_STATE_DIM
CONTROL_DIM = FEET_STATE_DIM

QUATERNION_SLICE = slice(BODY_COM_DIM, BODY_COM_DIM + QUATERNION_DIM)
ANGULAR_VELOCITY_SLICE = slice(BODY_COM_DIM + QUATERNION_DIM, BODY_STATE_DIM)
FEET_SLICE = slice(BODY_STATE_DIM, STATE_DIM)


class QuadrupedDynamics:
    def __init__(self, mass, gravity, inertia, feet_number=FEET_NUMBER):
        self.mass = float(mass)
        self.g = float(gravity)
        try:
            feet_count = int(feet_number)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("feet_number must be a positive integer") from exc
        if feet_count != feet_number:
            raise ValueError("feet_number must be a positive integer")
        self.feet_number = feet_count
        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ValueError("mass must be a finite positive number")
        if not np.isfinite(self.g) or self.g <= 0.0:
            raise ValueError("gravity must be a finite positive number")
        if self.feet_number < 1:
            raise ValueError("feet_number must be at least one")
        self.I = np.asarray(inertia, dtype=float)
        if self.I.shape != (3, 3) or not np.all(np.isfinite(self.I)):
            raise ValueError("inertia must be a finite 3x3 matrix")
        if not np.allclose(self.I, self.I.T, rtol=1e-9, atol=1e-12):
            raise ValueError("inertia must be symmetric")
        try:
            np.linalg.cholesky(self.I)
        except np.linalg.LinAlgError as exc:
            raise ValueError("inertia must be positive definite") from exc
        self.inv_I = np.linalg.inv(self.I)
        self.body_state_dim = BODY_STATE_DIM
        self.body_position_dim = BODY_POSITION_DIM
        self.body_com_dim = BODY_COM_DIM
        self.feet_state_dim = 3 * self.feet_number
        self.N = self.body_state_dim + self.feet_state_dim
        self.M = self.feet_state_dim

    def effective_forces(self, u, contacts):
        forces = np.asarray(u, dtype=float).reshape(self.feet_number, 3).copy()
        contact_mask = np.asarray(contacts, dtype=bool).reshape(-1)
        if contact_mask.size != self.feet_number:
            raise ValueError(f"contacts must contain {self.feet_number} values")
        if not np.all(np.isfinite(forces)):
            raise ValueError("control forces must be finite")
        for foot in range(self.feet_number):
            if not contact_mask[foot]:
                forces[foot] = 0.0
        return forces

    def dynamics(self, x_quad, u, contacts):
        x = np.asarray(x_quad, dtype=float).reshape(self.N)
        forces = self.effective_forces(u, contacts)
        com = x[:3]
        q = x[QUATERNION_SLICE]
        omega = x[ANGULAR_VELOCITY_SLICE]
        feet = x[FEET_SLICE].reshape(self.feet_number, 3)
        total_force = forces.sum(axis=0) + np.array([0.0, 0.0, -self.mass * self.g])
        total_torque = sum(hat(feet[foot] - com) @ forces[foot] for foot in range(self.feet_number))
        com_acceleration = total_force / self.mass
        q_dot = 0.5 * L_matrix(q) @ np.concatenate(([0.0], omega))
        R = q_to_R(q)
        omega_dot = self.inv_I @ (R.T @ total_torque - hat(omega) @ (self.I @ omega))
        return np.concatenate((x[3:6], com_acceleration, q_dot, omega_dot))

    def dynamics_dx(self, x_quad, u, contacts):
        x = np.asarray(x_quad, dtype=float).reshape(self.N)
        forces = self.effective_forces(u, contacts)
        com = x[:3]
        q = x[QUATERNION_SLICE]
        omega = x[ANGULAR_VELOCITY_SLICE]
        feet = x[FEET_SLICE].reshape(self.feet_number, 3)
        total_torque = sum(hat(feet[foot] - com) @ forces[foot] for foot in range(self.feet_number))
        R = q_to_R(q)
        H = np.concatenate((np.zeros((1, 3)), np.eye(3)), axis=0)
        derivative = np.zeros((self.body_state_dim, self.N))
        derivative[:3, 3:6] = np.eye(3)
        derivative[QUATERNION_SLICE, QUATERNION_SLICE] = _quaternion_rate_dq(omega)
        derivative[QUATERNION_SLICE, ANGULAR_VELOCITY_SLICE] = 0.5 * L_matrix(q) @ H
        derivative[ANGULAR_VELOCITY_SLICE, :3] = self.inv_I @ R.T @ sum(hat(force) for force in forces)
        derivative[ANGULAR_VELOCITY_SLICE, QUATERNION_SLICE] = self.inv_I @ dRTt_dq(q, total_torque)
        derivative[ANGULAR_VELOCITY_SLICE, ANGULAR_VELOCITY_SLICE] = self.inv_I @ (hat(self.I @ omega) - hat(omega) @ self.I)
        for foot in range(self.feet_number):
            start = self.body_state_dim + 3 * foot
            derivative[ANGULAR_VELOCITY_SLICE, start : start + 3] = -self.inv_I @ R.T @ hat(forces[foot])
        return derivative

    def dynamics_du(self, x_quad, u, contacts):
        x = np.asarray(x_quad, dtype=float).reshape(self.N)
        forces = self.effective_forces(u, contacts)
        contact_mask = np.asarray(contacts, dtype=bool).reshape(-1)
        com = x[:3]
        q = x[QUATERNION_SLICE]
        feet = x[FEET_SLICE].reshape(self.feet_number, 3)
        R = q_to_R(q)
        derivative = np.zeros((self.body_state_dim, self.M))
        for foot in range(self.feet_number):
            contact = 1.0 if contact_mask[foot] else 0.0
            derivative[3:6, 3 * foot : 3 * (foot + 1)] = np.eye(3) / self.mass * contact
            derivative[ANGULAR_VELOCITY_SLICE, 3 * foot : 3 * (foot + 1)] = self.inv_I @ R.T @ hat(feet[foot] - com) * contact
        return derivative

    def integrate(self, x, u, contacts, dt, method):
        return integrate_body_state(x, u, self, contacts, dt, method)

    def integrate_jacobians(self, x, u, contacts, dt, method):
        return integrate_body_state_jacobians(x, u, self, contacts, dt, method)


def _zero_foot_derivative(model, columns):
    return np.zeros((model.N - model.body_state_dim, columns))


def _quaternion_rate_dq(omega):
    omega = np.asarray(omega, dtype=float).reshape(3)
    return 0.5 * np.block([[np.zeros((1, 1)), -omega.reshape(1, 3)], [omega[:, None], -hat(omega)]])


def integrate_body_state(x, u, model, contacts, dt, method):
    x = np.asarray(x, dtype=float).reshape(model.N)
    u = np.asarray(u, dtype=float).reshape(model.M)
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a finite positive number")
    if method == "Euler":
        return x[: model.body_state_dim] + model.dynamics(x, u, contacts) * dt
    if method == "Semi-implicit Euler":
        result = x[: model.body_state_dim].copy()
        velocity = x[3:6] + dt * model.dynamics(x, u, contacts)[3:6]
        omega = x[ANGULAR_VELOCITY_SLICE] + dt * model.dynamics(x, u, contacts)[ANGULAR_VELOCITY_SLICE]
        q_dot = 0.5 * L_matrix(x[QUATERNION_SLICE]) @ np.concatenate(([0.0], omega))
        result[:3] = x[:3] + dt * velocity
        result[3:6] = velocity
        result[QUATERNION_SLICE] = x[QUATERNION_SLICE] + dt * q_dot
        result[ANGULAR_VELOCITY_SLICE] = omega
        return result
    if method == "Runge-Kutta 4":
        return runge_kutta_4(x, u, model, contacts, dt)
    raise ValueError(f"Unknown integration method: {method}")


def integrate_body_state_jacobians(x, u, model, contacts, dt, method):
    x = np.asarray(x, dtype=float).reshape(model.N)
    u = np.asarray(u, dtype=float).reshape(model.M)
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a finite positive number")
    if method == "Euler":
        return np.eye(model.body_state_dim, model.N) + model.dynamics_dx(x, u, contacts) * dt, model.dynamics_du(x, u, contacts) * dt
    if method == "Semi-implicit Euler":
        return _semi_implicit_euler_jacobians(x, u, model, contacts, dt)
    if method == "Runge-Kutta 4":
        return runge_kutta_4_jacobians(x, u, model, contacts, dt)
    raise ValueError(f"Unknown integration method: {method}")


def _semi_implicit_euler_jacobians(x, u, model, contacts, dt):
    dx = model.dynamics_dx(x, u, contacts)
    du = model.dynamics_du(x, u, contacts)
    omega_next = x[ANGULAR_VELOCITY_SLICE] + dt * model.dynamics(x, u, contacts)[ANGULAR_VELOCITY_SLICE]
    q_dot_dq = _quaternion_rate_dq(omega_next)
    q_dot_domega = dx[QUATERNION_SLICE, ANGULAR_VELOCITY_SLICE]
    quaternion_columns = np.eye(model.N)[QUATERNION_SLICE]
    angular_columns = np.eye(model.N)[ANGULAR_VELOCITY_SLICE]
    A = np.zeros((model.body_state_dim, model.N))
    B = np.zeros((model.body_state_dim, model.M))
    A[:3] = np.eye(model.body_state_dim, model.N)[:3] + dt * np.eye(model.body_state_dim, model.N)[3:6] + dt**2 * dx[3:6]
    B[:3] = dt**2 * du[3:6]
    A[3:6] = np.eye(model.body_state_dim, model.N)[3:6] + dt * dx[3:6]
    B[3:6] = dt * du[3:6]
    A[QUATERNION_SLICE] = quaternion_columns + dt * (q_dot_dq @ quaternion_columns + q_dot_domega @ (angular_columns + dt * dx[ANGULAR_VELOCITY_SLICE]))
    B[QUATERNION_SLICE] = dt**2 * q_dot_domega @ du[ANGULAR_VELOCITY_SLICE]
    A[ANGULAR_VELOCITY_SLICE] = angular_columns + dt * dx[ANGULAR_VELOCITY_SLICE]
    B[ANGULAR_VELOCITY_SLICE] = dt * du[ANGULAR_VELOCITY_SLICE]
    return A, B


def runge_kutta_4(x, u, model, contacts, dt):
    x = np.asarray(x, dtype=float).reshape(model.N)
    feet_derivative = _zero_foot_derivative(model, 1)
    f1 = np.vstack((model.dynamics(x, u, contacts).reshape(-1, 1), feet_derivative))
    x2 = x + dt / 2 * f1.ravel()
    f2 = np.vstack((model.dynamics(x2, u, contacts).reshape(-1, 1), feet_derivative))
    x3 = x + dt / 2 * f2.ravel()
    f3 = np.vstack((model.dynamics(x3, u, contacts).reshape(-1, 1), feet_derivative))
    x4 = x + dt * f3.ravel()
    f4 = np.vstack((model.dynamics(x4, u, contacts).reshape(-1, 1), feet_derivative))
    next_state = x + dt / 6 * (f1 + 2 * f2 + 2 * f3 + f4).ravel()
    return next_state[: model.body_state_dim]


def runge_kutta_4_jacobians(x, u, model, contacts, dt):
    x = np.asarray(x, dtype=float).reshape(model.N)
    I = np.eye(model.N)
    zero_foot = _zero_foot_derivative(model, 1).ravel()
    zero_foot_x = _zero_foot_derivative(model, model.N)
    zero_foot_u = _zero_foot_derivative(model, model.M)
    f1 = np.concatenate((model.dynamics(x, u, contacts), zero_foot))
    df1_dx = np.vstack((model.dynamics_dx(x, u, contacts), zero_foot_x))
    df1_du = np.vstack((model.dynamics_du(x, u, contacts), zero_foot_u))
    x2 = x + dt / 2 * f1
    f2 = np.concatenate((model.dynamics(x2, u, contacts), zero_foot))
    dx2 = model.dynamics_dx(x2, u, contacts)
    df2_dx = np.vstack((dx2 @ (I + dt / 2 * df1_dx), zero_foot_x))
    df2_du = np.vstack((dx2 @ (dt / 2 * df1_du) + model.dynamics_du(x2, u, contacts), zero_foot_u))
    x3 = x + dt / 2 * f2
    f3 = np.concatenate((model.dynamics(x3, u, contacts), zero_foot))
    dx3 = model.dynamics_dx(x3, u, contacts)
    df3_dx = np.vstack((dx3 @ (I + dt / 2 * df2_dx), zero_foot_x))
    df3_du = np.vstack((dx3 @ (dt / 2 * df2_du) + model.dynamics_du(x3, u, contacts), zero_foot_u))
    x4 = x + dt * f3
    dx4 = model.dynamics_dx(x4, u, contacts)
    df4_dx = np.vstack((dx4 @ (I + dt * df3_dx), zero_foot_x))
    df4_du = np.vstack((dx4 @ (dt * df3_du) + model.dynamics_du(x4, u, contacts), zero_foot_u))
    A = I + dt / 6 * (df1_dx + 2 * df2_dx + 2 * df3_dx + df4_dx)
    B = dt / 6 * (df1_du + 2 * df2_du + 2 * df3_du + df4_du)
    return A[: model.body_state_dim], B[: model.body_state_dim]
