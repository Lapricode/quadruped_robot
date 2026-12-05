import numpy as np


def hat(vector):
    v = np.asarray(vector).reshape(3)
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def L_matrix(q):
    q = np.asarray(q).reshape(4, -1)
    s = q[0]
    v = q[1:]
    return np.block([[s, -v.T], [v, s * np.eye(3) + hat(v)]])


def R_matrix(q):
    q = np.asarray(q).reshape(4, -1)
    s = q[0]
    v = q[1:]
    return np.block([[s, -v.T], [v, s * np.eye(3) - hat(v)]])


def q_to_R(q):
    q = np.asarray(q).reshape(4)
    s, v1, v2, v3 = q
    r00 = 2.0 * (s**2 + v1**2) - 1.0
    r01 = 2.0 * (v1 * v2 - s * v3)
    r02 = 2.0 * (v1 * v3 + s * v2)
    r10 = 2.0 * (v1 * v2 + s * v3)
    r11 = 2.0 * (s**2 + v2**2) - 1.0
    r12 = 2.0 * (v2 * v3 - s * v1)
    r20 = 2.0 * (v1 * v3 - s * v2)
    r21 = 2.0 * (v2 * v3 + s * v1)
    r22 = 2.0 * (s**2 + v3**2) - 1.0
    return np.array([[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]])


def q_to_R_2(q):
    H = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    return H.T @ L_matrix(q) @ R_matrix(q).T @ H


def R_to_q(R):
    rotation = np.asarray(R, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("R must be a finite 3x3 rotation matrix")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-6
    ):
        raise ValueError("R must be orthonormal with determinant +1")

    # Select the largest of the four diagonal expressions.  This avoids the
    # division by a near-zero scalar quaternion component at rotations near
    # 180 degrees.
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(max(0.0, trace + 1.0))
        q = np.array([
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        ])
    else:
        diagonal = np.diag(rotation)
        axis = int(np.argmax(diagonal))
        if axis == 0:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]))
            q = np.array([
                (rotation[2, 1] - rotation[1, 2]) / scale,
                0.25 * scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
            ])
        elif axis == 1:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2]))
            q = np.array([
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
            ])
        else:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2]))
            q = np.array([
                (rotation[1, 0] - rotation[0, 1]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                0.25 * scale,
            ])
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Could not convert the rotation matrix to a quaternion")
    return q / norm


def ZYX_to_R(z, y, x):
    """Convert yaw, pitch, roll (degrees) to a body-to-world rotation.

    The stated ZYX convention is ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
    """
    x = np.deg2rad(x)
    y = np.deg2rad(y)
    z = np.deg2rad(z)
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_ZYX(R):
    """Return yaw, pitch, roll (degrees) for a ZYX rotation matrix."""
    rotation = np.asarray(R, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("R must be a finite 3x3 rotation matrix")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-6
    ):
        raise ValueError("R must be orthonormal with determinant +1")

    sin_pitch = np.clip(-rotation[2, 0], -1.0, 1.0)
    pitch = np.arcsin(sin_pitch)
    cos_pitch = np.cos(pitch)
    if abs(cos_pitch) > 1e-8:
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    else:
        # At gimbal lock yaw and roll are not independently observable.
        # Use roll=0 and retain the combined rotation in yaw.
        yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
        roll = 0.0
    return np.rad2deg(np.array([yaw, pitch, roll]))


def dRTt_dq(q, t):
    q = np.asarray(q).reshape(4)
    t = np.asarray(t).reshape(3)
    s, v1, v2, v3 = q
    t1, t2, t3 = t
    deriv = np.zeros((3, 4))
    deriv[0, 0] = 4.0 * s * t1 + 2.0 * v3 * t2 - 2.0 * v2 * t3
    deriv[0, 1] = 4.0 * v1 * t1 + 2.0 * v2 * t2 + 2.0 * v3 * t3
    deriv[0, 2] = 2.0 * v1 * t2 - 2.0 * s * t3
    deriv[0, 3] = 2.0 * s * t2 + 2.0 * v1 * t3
    deriv[1, 0] = -2.0 * v3 * t1 + 4.0 * s * t2 + 2.0 * v1 * t3
    deriv[1, 1] = 2.0 * v2 * t1 + 2.0 * s * t3
    deriv[1, 2] = 2.0 * v1 * t1 + 4.0 * v2 * t2 + 2.0 * v3 * t3
    deriv[1, 3] = -2.0 * s * t1 + 2.0 * v2 * t3
    deriv[2, 0] = 2.0 * v2 * t1 - 2.0 * v1 * t2 + 4.0 * s * t3
    deriv[2, 1] = 2.0 * v3 * t1 - 2.0 * s * t2
    deriv[2, 2] = 2.0 * s * t1 + 2.0 * v3 * t2
    deriv[2, 3] = 2.0 * v1 * t1 + 2.0 * v2 * t2 + 4.0 * v3 * t3
    return deriv


def dRt_dq(q, t):
    q = np.asarray(q).reshape(4)
    conjugate = np.array([q[0], -q[1], -q[2], -q[3]])
    return dRTt_dq(conjugate, t) * np.array([1.0, -1.0, -1.0, -1.0])
