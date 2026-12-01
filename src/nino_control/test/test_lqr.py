"""Unit tests for coupled differential-drive LQI (exact 2x2 CARE)."""

import numpy as np
import pytest

from nino_control.lqr import DifferentialDriveLQI, solve_lqi_care_1d


def test_solve_lqi_care_1d_satisfies_riccati_equation_exactly():
    a, b, q_e, q_i, r_u = 1.977, 3.089, 120.0, 800.0, 1.0
    k_p, k_i, (p11, p12, p22) = solve_lqi_care_1d(a, b, q_e, q_i, r_u)
    A = np.array([[-a, 0.0], [1.0, 0.0]])
    B = np.array([[-b], [0.0]])
    Q = np.diag([q_e, q_i])
    R = np.array([[r_u]])
    P = np.array([[p11, p12], [p12, p22]])

    # Exact CARE residual: A^T P + P A - P B R^-1 B^T P + Q == 0
    residual = A.T @ P + P @ A - P @ B @ np.linalg.inv(R) @ B.T @ P + Q
    assert np.allclose(residual, 0.0, atol=1e-10)
    # P must be strictly positive definite and closed-loop A - B K must be Hurwitz.
    assert np.all(np.linalg.eigvalsh(P) > 0.0)
    K = np.array([[-k_p, -k_i]])
    assert np.all(np.real(np.linalg.eigvals(A - B @ K)) < 0.0)


def test_lqi_tracks_linear_and_yaw_under_asymmetric_disturbance():
    lqr = DifferentialDriveLQI(
        wheel_radius=0.0625, wheel_separation=0.34273666,
        mass_eff=5.18, yaw_inertia_eff=0.120, joint_damping=0.02,
        q_linear=120.0, q_linear_int=800.0, r_linear=1.0,
        q_yaw=25.0, q_yaw_int=100.0, r_yaw=1.0,
        integral_limit_linear=0.5, integral_limit_yaw=1.0,
        max_wheel_torque=2.0,
    )
    # Simulate linear + yaw rigid body with asymmetric wheel drag (e.g., pothole on right wheel)
    v, w = 0.0, 0.0
    dt = 0.001
    v_ref, w_ref = 0.75, 0.0
    target_w = [v_ref / lqr.r, v_ref / lqr.r]
    tau_load_l, tau_load_r = -0.15, -0.45  # Asymmetric load
    for _ in range(1500):
        measured_w = [(v - 0.5 * lqr.L * w) / lqr.r, (v + 0.5 * lqr.L * w) / lqr.r]
        tau_l, tau_r = lqr.update(target_w, [0.0, 0.0], measured_w, dt)
        tau_l = max(-2.0, min(2.0, tau_l))
        tau_r = max(-2.0, min(2.0, tau_r))
        tau_c = (tau_r + tau_load_r) + (tau_l + tau_load_l)
        tau_d = (tau_r + tau_load_r) - (tau_l + tau_load_l)
        v += ((tau_c / lqr.r - lqr.b_linear * v) / lqr.mass_eff) * dt
        w += ((0.5 * lqr.L * tau_d / lqr.r - lqr.b_yaw * w) / lqr.yaw_inertia_eff) * dt

    assert v == pytest.approx(v_ref, abs=0.01)
    assert w == pytest.approx(w_ref, abs=0.02)
