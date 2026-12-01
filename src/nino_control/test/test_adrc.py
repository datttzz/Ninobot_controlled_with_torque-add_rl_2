"""Unit tests for the 1st-order LADRC / 2nd-order Linear ESO wheel controller."""

import math
import pytest

from nino_control.adrc import LinearWheelADRC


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
