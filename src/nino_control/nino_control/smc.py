"""Per-wheel Integral Sliding Mode Control (ISMC) with smooth tanh boundary layer.

Wheel dynamics:
    J_eff * d(omega)/dt + b_n * omega = tau + d(t)

Sliding surface:
    s = e + lambda * integral(e dt),    e = omega_ref - omega

Control law:
    tau_eq = J_eff * (omega_ref_dot + lambda * e) + b_n * omega
    tau_sw = k_s * tanh(s / phi) + k_lin * s
    tau    = tau_eq + tau_sw
"""

from math import isfinite, tanh

from nino_control.kinematics import clamp


class IntegralWheelSMC:
    """Per-wheel Integral Sliding Mode Controller with anti-windup."""

    def __init__(
        self,
        inertia: float,
        damping: float,
        sliding_lambda: float,
        switching_gain: float,
        boundary_phi: float,
        linear_gain: float,
        integral_limit: float,
        torque_limit: float,
    ) -> None:
        for name, value in (
            ("smc_inertia", inertia),
            ("smc_sliding_lambda", sliding_lambda),
            ("smc_switching_gain", switching_gain),
            ("smc_boundary_phi", boundary_phi),
            ("smc_integral_limit", integral_limit),
            ("torque_limit", torque_limit),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        for name, value in (("smc_damping", damping), ("smc_linear_gain", linear_gain)):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        self.inertia = float(inertia)
        self.damping = float(damping)
        self.sliding_lambda = float(sliding_lambda)
        self.switching_gain = float(switching_gain)
        self.boundary_phi = float(boundary_phi)
        self.linear_gain = float(linear_gain)
        self.integral_limit = float(integral_limit)
        self.torque_limit = float(torque_limit)
        self.error_integral = 0.0
        self.surface = 0.0

    def reset(self) -> None:
        self.error_integral = 0.0
        self.surface = 0.0

    def update(
        self,
        reference_velocity: float,
        reference_acceleration: float,
        measured_velocity: float,
        dt: float,
    ) -> float:
        """Compute smooth ISMC wheel torque with conditional anti-windup."""
        if (
            not isfinite(reference_velocity)
            or not isfinite(reference_acceleration)
            or not isfinite(measured_velocity)
            or not isfinite(dt)
            or dt <= 0.0
        ):
            self.reset()
            return 0.0

        error = float(reference_velocity) - float(measured_velocity)
        candidate_integral = clamp(
            self.error_integral + error * dt,
            -self.integral_limit,
            self.integral_limit,
        )
        surface = error + self.sliding_lambda * candidate_integral
        tau_eq = (
            self.inertia * (float(reference_acceleration) + self.sliding_lambda * error)
            + self.damping * float(measured_velocity)
        )
        tau_sw = (
            self.switching_gain * tanh(surface / self.boundary_phi)
            + self.linear_gain * surface
        )
        tau_raw = tau_eq + tau_sw

        winding_up = (
            (tau_raw > self.torque_limit and error > 0.0)
            or (tau_raw < -self.torque_limit and error < 0.0)
        )
        if winding_up:
            surface = error + self.sliding_lambda * self.error_integral
            tau_sw = (
                self.switching_gain * tanh(surface / self.boundary_phi)
                + self.linear_gain * surface
            )
            tau_raw = tau_eq + tau_sw
        else:
            self.error_integral = candidate_integral

        self.surface = surface
        return tau_raw
