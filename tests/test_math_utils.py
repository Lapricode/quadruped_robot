import numpy as np
import pytest

from math_utils import R_to_ZYX, R_to_q, ZYX_to_R, dRTt_dq, dRt_dq, q_to_R


def test_zyx_uses_standard_z_y_x_composition():
    yaw, pitch, roll = 31.0, -22.0, 17.0
    z = np.deg2rad(yaw)
    y = np.deg2rad(pitch)
    x = np.deg2rad(roll)
    rz = np.array([[np.cos(z), -np.sin(z), 0.0], [np.sin(z), np.cos(z), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[np.cos(y), 0.0, np.sin(y)], [0.0, 1.0, 0.0], [-np.sin(y), 0.0, np.cos(y)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(x), -np.sin(x)], [0.0, np.sin(x), np.cos(x)]])
    np.testing.assert_allclose(ZYX_to_R(yaw, pitch, roll), rz @ ry @ rx, atol=1e-14)


@pytest.mark.parametrize("angles", [
    (0.0, 0.0, 0.0),
    (30.0, 20.0, 10.0),
    (-140.0, 35.0, 179.0),
    (90.0, 90.0, -40.0),
    (-70.0, -90.0, 15.0),
])
def test_zyx_round_trip(angles):
    rotation = ZYX_to_R(*angles)
    recovered = R_to_ZYX(rotation)
    np.testing.assert_allclose(ZYX_to_R(*recovered), rotation, atol=1e-10)


def test_rotation_matrix_to_quaternion_handles_half_turns():
    axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 2.0, -3.0]) / np.sqrt(14.0),
    ]
    for axis in axes:
        q = np.concatenate(([0.0], axis))
        recovered = R_to_q(q_to_R(q))
        assert abs(float(np.dot(q, recovered))) == pytest.approx(1.0, abs=1e-12)


def test_rotation_matrix_to_quaternion_rejects_non_rotation():
    with pytest.raises(ValueError):
        R_to_q(np.diag([1.0, 1.0, 2.0]))


def test_rotation_quaternion_derivatives(fd_jacobian):
    rng = np.random.default_rng(2026)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    vector = rng.normal(size=3)
    jacobian_rt = fd_jacobian(lambda value: q_to_R(value).T @ vector, q)
    jacobian_r = fd_jacobian(lambda value: q_to_R(value) @ vector, q)
    np.testing.assert_allclose(dRTt_dq(q, vector), jacobian_rt, atol=2e-8, rtol=2e-8)
    np.testing.assert_allclose(dRt_dq(q, vector), jacobian_r, atol=2e-8, rtol=2e-8)
