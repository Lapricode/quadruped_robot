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
    r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
    r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
    r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]
    s = 0.5 * np.sqrt(max(0.0, 1.0 + r00 + r11 + r22))
    if s < 1e-12:
        if r00 > r11 and r00 > r22:
            v1 = np.sqrt(max(0.0, (1.0 + r00 - r11 - r22) / 4.0))
            s = 0.0
            v2 = (r01 + r10) / (4 * v1)
            v3 = (r02 + r20) / (4 * v1)
        elif r11 > r22:
            v2 = np.sqrt(max(0.0, (1.0 + r11 - r00 - r22) / 4.0))
            s = 0.0
            v1 = (r01 + r10) / (4 * v2)
            v3 = (r12 + r21) / (4 * v2)
        else:
            v3 = np.sqrt(max(0.0, (1.0 + r22 - r00 - r11) / 4.0))
            s = 0.0
            v1 = (r02 + r20) / (4 * v3)
            v2 = (r12 + r21) / (4 * v3)
    else:
        v1 = (r21 - r12) / (4 * s)
        v2 = (r02 - r20) / (4 * s)
        v3 = (r10 - r01) / (4 * s)
    q = np.array([s, v1, v2, v3])
    return q / np.linalg.norm(q)


def ZYX_to_R(z, y, x):
    x = np.deg2rad(x)
    y = np.deg2rad(y)
    z = np.deg2rad(z)
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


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
