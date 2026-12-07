"""Unit tests for the 1st-order LADRC / 2nd-order Linear ESO wheel controller."""

import math
import pytest

from nino_control.adrc import DecoupledBodyADRC, LinearWheelADRC


def test_adrc_rejects_constant_load_disturbance_and_viscous_drag():
    """Simulate a physical wheel with unknown ramp load + viscous drag + inertia mismatch."""
    j_true = 0.0115  # 14% heavier than nominal J_n = 1 / 99 = 0.0101 kg.m^2
    b_viscous = 0.02
    tau_load = -0.45  # Opposing torque (e.g., climbing ramp / obstacle drag)
    ctrl = LinearWheelADRC(b0=99.0, omega_c=30.0, omega_o=25.0, disturbance_torque_limit=1.5)

    omega = 0.0
    tau_applied = 0.0
    dt = 0.001
    target = 12.0  # 0.75 m/s at r=0.0625 m
    for _ in range(1500):  # 1.5 s
        tau_cmd = ctrl.update(target, omega, tau_applied, dt)
        tau_applied = max(-2.0, min(2.0, tau_cmd))
        omega_dot = (tau_applied - b_viscous * omega + tau_load) / j_true
        omega += omega_dot * dt

    # Steady-state velocity error must vanish and ESO must estimate total load
    # (tau_load - b_viscous * omega = -0.45 - 0.24 = -0.69 N.m).
    assert omega == pytest.approx(target, abs=0.02)
    expected_disturbance = tau_load - b_viscous * target
    assert ctrl.disturbance_torque == pytest.approx(expected_disturbance, abs=0.03)


def test_adrc_exact_zoh_remains_stable_at_coarse_dt():
    """Exact ZOH LESO must stay finite and converge even when omega_o * dt > 1."""
    ctrl = LinearWheelADRC(b0=99.0, omega_c=20.0, omega_o=50.0, disturbance_torque_limit=1.5)
    dt = 0.05  # omega_o * dt = 2.5 (explicit Euler would diverge immediately!)
    for _ in range(50):
        tau = ctrl.update(10.0, 10.0, 0.35, dt)
        assert math.isfinite(tau)
    assert ctrl.z1 == pytest.approx(10.0, abs=1e-4)
    assert ctrl.disturbance_torque == pytest.approx(-0.35, abs=1e-3)


def test_adrc_clamps_disturbance_and_resets_cleanly():
    ctrl = LinearWheelADRC(b0=99.0, omega_c=30.0, omega_o=30.0, disturbance_torque_limit=1.0)
    for _ in range(500):
        ctrl.update(10.0, 0.0, 5.0, 0.01)
    assert abs(ctrl.disturbance_torque) <= 1.0 + 1e-12

    ctrl.reset()
    assert not ctrl.initialized
    assert ctrl.z1 == 0.0
    assert ctrl.z2 == 0.0
    assert ctrl.update(float("nan"), 1.0, 0.0, 0.01) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(b0=0.0, omega_c=30.0, omega_o=25.0, disturbance_torque_limit=1.5),
        dict(b0=99.0, omega_c=-1.0, omega_o=25.0, disturbance_torque_limit=1.5),
        dict(b0=99.0, omega_c=30.0, omega_o=float("inf"), disturbance_torque_limit=1.5),
        dict(b0=99.0, omega_c=30.0, omega_o=25.0, disturbance_torque_limit=0.0),
    ],
)
def test_adrc_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        LinearWheelADRC(**kwargs)


def test_eso_disturbance_estimate_is_orthogonal_to_rl_residual_torque():
    """Feeding total applied torque (tau_adrc + tau_res) keeps ESO invariant to tau_res."""
    j_nom = 1.0 / 99.0
    tau_load = -0.35
    dt = 0.001
    target = 10.0

    def simulate(with_residual: bool):
        ctrl = LinearWheelADRC(b0=99.0, omega_c=30.0, omega_o=25.0, disturbance_torque_limit=1.5)
        omega = target
        tau_applied = -tau_load
        # Warm up ESO to steady state on external load.
        for _ in range(400):
            tau_adrc = ctrl.update(target, omega, tau_applied, dt)
            tau_applied = max(-2.0, min(2.0, tau_adrc))
            omega += ((tau_applied + tau_load) / j_nom) * dt
        estimates = []
        for k in range(500):
            tau_adrc = ctrl.update(target, omega, tau_applied, dt)
            tau_res = 0.25 * math.sin(2.0 * math.pi * 2.0 * k * dt) if with_residual else 0.0
            tau_applied = max(-2.0, min(2.0, tau_adrc + tau_res))
            omega += ((tau_applied + tau_load) / j_nom) * dt
            estimates.append(ctrl.disturbance_torque)
        return estimates

    est_no_res = simulate(with_residual=False)
    est_with_res = simulate(with_residual=True)
    max_diff = max(abs(a - b) for a, b in zip(est_no_res, est_with_res))
    assert max_diff < 1e-12, f"ESO reacted to RL residual torque (max_diff={max_diff:.3e} N.m)"


def test_decoupled_body_adrc_separates_linear_and_yaw_channels_with_feedforward():
    """Verify nominal gains b0_v/b0_Omega, channel decoupling, and acceleration feedforward."""
    ctrl = DecoupledBodyADRC(
        wheel_radius=0.0625,
        wheel_separation=0.34273666,
        mass_eff=5.18,
        yaw_inertia_eff=0.120,
        omega_c_linear=45.0,
        omega_o_linear=135.0,
        omega_c_yaw=85.0,
        omega_o_yaw=255.0,
        disturbance_torque_limit_linear=2.5,
        disturbance_torque_limit_yaw=2.0,
    )
    assert ctrl.b0_linear == pytest.approx(1.0 / (0.0625 * 5.18), rel=1e-9)
    assert ctrl.b0_yaw == pytest.approx(0.34273666 / (2.0 * 0.0625 * 0.120), rel=1e-9)

    # Pure linear acceleration feedforward with zero velocity error -> symmetric torque [tau, tau].
    a_wheel = 8.0
    a_lin = 0.0625 * a_wheel  # 0.5 m/s^2
    tau_ff = ctrl.update([4.0, 4.0], [a_wheel, a_wheel], [4.0, 4.0], [0.0, 0.0], 0.001)
    expected_tau_c = a_lin / ctrl.b0_linear
    assert tau_ff[0] == pytest.approx(0.5 * expected_tau_c, abs=1e-12)
    assert tau_ff[1] == pytest.approx(0.5 * expected_tau_c, abs=1e-12)

    # Pure yaw acceleration feedforward with zero velocity error -> antisymmetric [-tau, +tau].
    ctrl.reset()
    alpha_wheel = 6.0
    alpha_yaw = 0.0625 * (2.0 * alpha_wheel) / 0.34273666
    tau_yaw = ctrl.update([0.0, 0.0], [-alpha_wheel, alpha_wheel], [0.0, 0.0], [0.0, 0.0], 0.001)
    expected_tau_d = alpha_yaw / ctrl.b0_yaw
    assert tau_yaw[0] == pytest.approx(-0.5 * expected_tau_d, abs=1e-12)
    assert tau_yaw[1] == pytest.approx(0.5 * expected_tau_d, abs=1e-12)
    assert tau_yaw[0] + tau_yaw[1] == pytest.approx(0.0, abs=1e-12)


def test_decoupled_body_adrc_rejects_coupled_load_disturbances_independently():
    """Simulate planar rigid body under simultaneous ramp drag (tau_c) and cable kick (tau_d)."""
    r = 0.0625
    L = 0.34273666
    m_true = 5.95  # +15% payload mismatch
    i_true = 0.138  # +15% yaw inertia mismatch
    b_v = 2.0 * 0.02 / (r * r)
    b_w = 0.02 * (L * L) / (2.0 * r * r)
    tau_c_load = -0.90  # Opposing ramp load on total common torque
    tau_d_load = 0.35   # Asymmetric yaw kick on differential torque

    ctrl = DecoupledBodyADRC(wheel_radius=r, wheel_separation=L)
    v, w = 0.0, 0.0
    tau_applied = [0.0, 0.0]
    dt = 0.001
    v_target, w_target = 0.75, 0.40
    target_wheels = [(v_target - 0.5 * w_target * L) / r, (v_target + 0.5 * w_target * L) / r]

    for _ in range(1500):
        meas_wheels = [(v - 0.5 * w * L) / r, (v + 0.5 * w * L) / r]
        tau_cmd = ctrl.update(target_wheels, [0.0, 0.0], meas_wheels, tau_applied, dt)
        tau_applied = [max(-2.0, min(2.0, t)) for t in tau_cmd]
        tau_c = tau_applied[1] + tau_applied[0]
        tau_d = tau_applied[1] - tau_applied[0]
        v += ((tau_c + tau_c_load) / r - b_v * v) / m_true * dt
        w += ((tau_d + tau_d_load) * L / (2.0 * r) - b_w * w) / i_true * dt

    assert v == pytest.approx(v_target, abs=0.005)
    assert w == pytest.approx(w_target, abs=0.005)
    d_v_hat, d_w_hat = ctrl.disturbance_body
    # Total effective disturbance torque in channel units: load - viscous_drag.
    assert d_v_hat == pytest.approx(tau_c_load - r * b_v * v_target, abs=0.03)
    assert d_w_hat == pytest.approx(tau_d_load - (2.0 * r / L) * b_w * w_target, abs=0.03)


def test_decoupled_body_adrc_eso_invariant_to_rl_residual_torque():
    """Feeding total applied [tau_L, tau_R] keeps both body LESOs orthogonal to tau_rl."""
    r = 0.0625
    L = 0.34273666
    m_nom = 5.18
    i_nom = 0.120
    tau_c_load = -0.50
    tau_d_load = 0.25
    dt = 0.001
    v_target, w_target = 0.75, 0.0
    target_wheels = [v_target / r, v_target / r]

    def simulate(with_residual: bool):
        ctrl = DecoupledBodyADRC(wheel_radius=r, wheel_separation=L, mass_eff=m_nom, yaw_inertia_eff=i_nom)
        v, w = v_target, w_target
        tau_applied = [-0.5 * (tau_c_load - tau_d_load), -0.5 * (tau_c_load + tau_d_load)]
        for _ in range(400):
            meas_wheels = [(v - 0.5 * w * L) / r, (v + 0.5 * w * L) / r]
            tau_base = ctrl.update(target_wheels, [0.0, 0.0], meas_wheels, tau_applied, dt)
            tau_applied = [max(-2.0, min(2.0, t)) for t in tau_base]
            v += ((tau_applied[1] + tau_applied[0] + tau_c_load) / (r * m_nom)) * dt
            w += ((tau_applied[1] - tau_applied[0] + tau_d_load) * L / (2.0 * r * i_nom)) * dt
        estimates = []
        for k in range(500):
            meas_wheels = [(v - 0.5 * w * L) / r, (v + 0.5 * w * L) / r]
            tau_base = ctrl.update(target_wheels, [0.0, 0.0], meas_wheels, tau_applied, dt)
            if with_residual:
                tau_res_c = 0.15 * math.sin(2.0 * math.pi * 2.0 * k * dt)
                tau_res_d = 0.25 * math.cos(2.0 * math.pi * 3.0 * k * dt)
                tau_res = [0.5 * (tau_res_c - tau_res_d), 0.5 * (tau_res_c + tau_res_d)]
            else:
                tau_res = [0.0, 0.0]
            tau_applied = [max(-2.0, min(2.0, b + res)) for b, res in zip(tau_base, tau_res)]
            v += ((tau_applied[1] + tau_applied[0] + tau_c_load) / (r * m_nom)) * dt
            w += ((tau_applied[1] - tau_applied[0] + tau_d_load) * L / (2.0 * r * i_nom)) * dt
            estimates.append(ctrl.disturbance_body)
        return estimates

    est_no_res = simulate(with_residual=False)
    est_with_res = simulate(with_residual=True)
    max_v_diff = max(abs(a[0] - b[0]) for a, b in zip(est_no_res, est_with_res))
    max_w_diff = max(abs(a[1] - b[1]) for a, b in zip(est_no_res, est_with_res))
    assert max_v_diff < 1e-12, f"Linear LESO reacted to tau_rl (max_diff={max_v_diff:.3e})"
    assert max_w_diff < 1e-12, f"Yaw LESO reacted to tau_rl (max_diff={max_w_diff:.3e})"


def test_decoupled_body_adrc_clamps_resets_and_validates():
    ctrl = DecoupledBodyADRC(disturbance_torque_limit_linear=1.2, disturbance_torque_limit_yaw=0.8)
    for _ in range(500):
        ctrl.update([10.0, 10.0], [0.0, 0.0], [0.0, 0.0], [5.0, -5.0], 0.01)
    d_v, d_w = ctrl.disturbance_body
    assert abs(d_v) <= 1.2 + 1e-12
    assert abs(d_w) <= 0.8 + 1e-12

    ctrl.reset()
    assert not ctrl.initialized
    assert ctrl.z1_v == 0.0 and ctrl.z2_v == 0.0
    assert ctrl.z1_omega == 0.0 and ctrl.z2_omega == 0.0
    assert ctrl.update([float("nan"), 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.01) == [0.0, 0.0]

    with pytest.raises(ValueError):
        DecoupledBodyADRC(mass_eff=0.0)
    with pytest.raises(ValueError):
        DecoupledBodyADRC(omega_c_yaw=-5.0)
    with pytest.raises(ValueError):
        DecoupledBodyADRC(disturbance_torque_limit_linear=0.0)
