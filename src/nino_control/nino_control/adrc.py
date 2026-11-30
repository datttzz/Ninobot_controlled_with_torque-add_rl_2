"""First-order Linear Active Disturbance Rejection Control (LADRC) with 2nd-order LESO.

Models each drive wheel as:
    d(omega)/dt = b0 * tau_exec + f(t)
where b0 = 1 / J_eff is the nominal input gain and f(t) lumps viscous damping,
terrain slope gravity, obstacle impact torque, caster drag, and inertia mismatch.

Implements the Schur-stable Current-Estimator Discrete LESO (Miklosovic & Gao 2006)
with double pole at lambda_o = exp(-omega_o * dt):
    Predict:
        z1_pred = z1 + dt * z2 + b0 * dt * tau_exec_prev
        z2_pred = z2
    Correct (with current encoder measurement omega_meas):
        e_o = omega_meas - z1_pred
        z1  = z1_pred + l1 * e_o,   l1 = 1 - lambda_o^2
        z2  = z2_pred + l2 * e_o,   l2 = (1 - lambda_o)^2 / dt
    Control law:
        tau_ladrc = (omega_c * (omega_ref - z1) - z2) / b0

Because tau_exec_prev is the total post-saturation, post-slew torque
sat(tau_ladrc + tau_rl), tau_rl cancels identically from the observer error
dynamics, eliminating Observer-RL cancellation and windup.
"""

from math import exp, isfinite

from nino_control.kinematics import clamp


class LinearWheelADRC:
    """Per-wheel 1st-order LADRC with Current-Estimator Discrete 2nd-order LESO."""

    def __init__(
        self,
        b0: float,
        omega_c: float,
        omega_o: float,
        disturbance_torque_limit: float,
    ) -> None:
        for name, value in (
            ("adrc_b0", b0),
            ("adrc_omega_c", omega_c),
            ("adrc_omega_o", omega_o),
            ("adrc_disturbance_limit", disturbance_torque_limit),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        self.b0 = float(b0)
        self.omega_c = float(omega_c)
        self.omega_o = float(omega_o)
        self.disturbance_torque_limit = float(disturbance_torque_limit)
        self.z1 = 0.0  # Estimated wheel angular velocity [rad/s]
        self.z2 = 0.0  # Estimated lumped disturbance acceleration [rad/s^2]
        self.initialized = False

    def reset(self, velocity: float = 0.0) -> None:
        self.z1 = float(velocity) if isfinite(velocity) else 0.0
        self.z2 = 0.0
        self.initialized = False

    @property
    def disturbance_torque(self) -> float:
        """Estimated load disturbance torque d_hat = z2 / b0 [N.m], bounded."""
        return clamp(
            self.z2 / self.b0,
            -self.disturbance_torque_limit,
            self.disturbance_torque_limit,
        )

    def update(
        self,
        reference_velocity: float,
        measured_velocity: float,
        applied_torque: float,
        dt: float,
    ) -> float:
        """Advance the Current-Estimator Discrete LESO and return LADRC torque."""
        if (
            not isfinite(reference_velocity)
            or not isfinite(measured_velocity)
            or not isfinite(applied_torque)
            or not isfinite(dt)
            or dt <= 0.0
        ):
            self.reset()
            return 0.0

        if not self.initialized:
            self.z1 = float(measured_velocity)
            self.z2 = 0.0
            self.initialized = True
        else:
            # Predict using actual post-saturation, post-slew torque tau_exec[k-1].
            z1_pred = self.z1 + dt * self.z2 + self.b0 * dt * float(applied_torque)
            z2_pred = self.z2
            # Correct using current encoder measurement omega_meas[k].
            lam = exp(-self.omega_o * dt)
            l1 = 1.0 - lam * lam
            l2 = ((1.0 - lam) ** 2) / dt
            err_o = float(measured_velocity) - z1_pred
            self.z1 = z1_pred + l1 * err_o
            max_z2 = self.b0 * self.disturbance_torque_limit
            self.z2 = clamp(z2_pred + l2 * err_o, -max_z2, max_z2)

        # Control law: tau = (omega_c * (omega_ref - z1) - z2) / b0
        u0 = self.omega_c * (float(reference_velocity) - self.z1)
        return u0 / self.b0 - self.disturbance_torque
