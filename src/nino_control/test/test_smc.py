"""Unit tests for per-wheel Integral Sliding Mode Control (ISMC)."""

import pytest

from nino_control.smc import IntegralWheelSMC


def test_smc_tracks_velocity_under_constant_ramp_disturbance():
    j_true = 0.0115  # 14% mismatch vs nominal 0.0101
    b_viscous = 0.02
    tau_load = -0.45
    ctrl = IntegralWheelSMC(
        inertia=0.0101, damping=0.02, sliding_lambda=6.0,
        switching_gain=0.55, boundary_phi=1.2, linear_gain=0.15,
        integral_limit=4.0, torque_limit=2.0,
    )
    omega = 0.0
    dt = 0.001
    target = 12.0
    for _ in range(1500):
        tau = max(-2.0, min(2.0, ctrl.update(target, 0.0, omega, dt)))
        omega += ((tau - b_viscous * omega + tau_load) / j_true) * dt
    assert omega == pytest.approx(target, abs=0.02)


def test_smc_anti_windup_halts_integral_under_saturation():
    ctrl = IntegralWheelSMC(
        inertia=0.0101, damping=0.02, sliding_lambda=6.0,
        switching_gain=0.55, boundary_phi=1.2, linear_gain=0.15,
        integral_limit=4.0, torque_limit=2.0,
    )
    ctrl.error_integral = 1.0
    tau = ctrl.update(15.0, 0.0, 0.0, 0.01)
    assert tau > 2.0
    assert ctrl.error_integral == 1.0


def test_smc_rejects_invalid_parameters_and_resets_on_nan():
    with pytest.raises(ValueError):
        IntegralWheelSMC(0.0, 0.02, 6.0, 0.55, 1.2, 0.15, 4.0, 2.0)
    ctrl = IntegralWheelSMC(0.0101, 0.02, 6.0, 0.55, 1.2, 0.15, 4.0, 2.0)
    assert ctrl.update(float("nan"), 0.0, 0.0, 0.01) == 0.0
    assert ctrl.error_integral == 0.0 and ctrl.surface == 0.0
