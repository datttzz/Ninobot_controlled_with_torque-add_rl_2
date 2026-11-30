"""Coupled planar differential-drive LQI (LQR with Integral Action) via exact CARE.

Transforms wheel velocities (omega_L, omega_R) and wheel torques (tau_L, tau_R)
into physical body-frame channels:
    Linear velocity v     = r * (omega_R + omega_L) / 2,   tau_c = tau_R + tau_L
    Yaw rate        Omega = r * (omega_R - omega_L) / L,   tau_d = tau_R - tau_L

Decoupled nominal rigid-body dynamics:
    M_eff * dv/dt     + B_v * v         = (1 / r) * tau_c
    I_eff * dOmega/dt + B_Omega * Omega = (L / (2*r)) * tau_d

For each channel, solves the 2x2 Continuous-Time Algebraic Riccati Equation
(CARE) analytically for the augmented state [error, integral(error)]^T minimizing:
    J = integral (q_e * e^2 + q_i * z^2 + r_u * u^2) dt
yielding guaranteed Hurwitz-stable optimal gains (K_p, K_i), combined with
nominal rigid-body feedforward and conditional anti-windup.
"""

from math import isfinite, sqrt

from nino_control.kinematics import clamp


def solve_lqi_care_1d(
    a: float,
    b: float,
    q_error: float,
    q_integral: float,
    r_control: float,
) -> tuple[float, float, tuple[float, float, float]]:
    """Analytically solve the 2x2 CARE for dx1/dt=-a*x1-b*u, dx2/dt=x1.

    Returns (k_p, k_i, (p11, p12, p22)) where P = [[p11, p12], [p12, p22]] > 0
    satisfies A^T P + P A - P B R^{-1} B^T P + Q = 0.
    """
    for name, value in (
        ("b", b),
        ("q_integral", q_integral),
        ("r_control", r_control),
    ):
        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {value}")
    for name, value in (("a", a), ("q_error", q_error)):
        if not isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {value}")

    sb = (b * b) / r_control
    p12 = sqrt(q_integral * r_control) / b
    p11 = (-a + sqrt(a * a + sb * (q_error + 2.0 * p12))) / sb
    p22 = p12 * (a + sb * p11)
    k_p = (b / r_control) * p11
    k_i = (b / r_control) * p12
    return k_p, k_i, (p11, p12, p22)


class DifferentialDriveLQI:
    """Coupled linear + yaw LQI controller for differential-drive wheel torques."""

    def __init__(
        self,
        wheel_radius: float,
        wheel_separation: float,
        mass_eff: float,
        yaw_inertia_eff: float,
        joint_damping: float,
        q_linear: float,
        q_linear_int: float,
        r_linear: float,
        q_yaw: float,
        q_yaw_int: float,
        r_yaw: float,
        integral_limit_linear: float,
        integral_limit_yaw: float,
        max_wheel_torque: float,
    ) -> None:
        for name, value in (
            ("wheel_radius", wheel_radius),
            ("wheel_separation", wheel_separation),
            ("lqr_mass_eff", mass_eff),
            ("lqr_yaw_inertia_eff", yaw_inertia_eff),
            ("lqr_integral_limit_linear", integral_limit_linear),
            ("lqr_integral_limit_yaw", integral_limit_yaw),
            ("max_wheel_torque", max_wheel_torque),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not isfinite(joint_damping) or joint_damping < 0.0:
            raise ValueError(f"lqr_joint_damping must be finite and non-negative, got {joint_damping}")

        self.r = float(wheel_radius)
        self.L = float(wheel_separation)
        self.mass_eff = float(mass_eff)
        self.yaw_inertia_eff = float(yaw_inertia_eff)
        self.b_linear = 2.0 * float(joint_damping) / (self.r * self.r)
        self.b_yaw = float(joint_damping) * (self.L * self.L) / (2.0 * self.r * self.r)

        a_v = self.b_linear / self.mass_eff
        b_v = 1.0 / (self.r * self.mass_eff)
        a_w = self.b_yaw / self.yaw_inertia_eff
        b_w = self.L / (2.0 * self.r * self.yaw_inertia_eff)

        self.kp_v, self.ki_v, self.p_linear = solve_lqi_care_1d(
            a_v, b_v, q_linear, q_linear_int, r_linear
        )
        self.kp_w, self.ki_w, self.p_yaw = solve_lqi_care_1d(
            a_w, b_w, q_yaw, q_yaw_int, r_yaw
        )
        self.int_lim_v = float(integral_limit_linear)
        self.int_lim_w = float(integral_limit_yaw)
        self.max_wheel_torque = float(max_wheel_torque)
        self.int_v = 0.0
        self.int_w = 0.0

    def reset(self) -> None:
        self.int_v = 0.0
        self.int_w = 0.0

    def update(
        self,
        target_wheels: list[float],
        target_wheel_accels: list[float],
        measured_wheels: list[float],
        dt: float,
    ) -> list[float]:
        """Compute optimal [tau_L, tau_R] from ramped wheel targets and measurements."""
        if (
            not isfinite(dt)
            or dt <= 0.0
            or not all(isfinite(v) for v in (*target_wheels, *target_wheel_accels, *measured_wheels))
        ):
            self.reset()
            return [0.0, 0.0]

        v_ref = 0.5 * self.r * (target_wheels[0] + target_wheels[1])
        w_ref = self.r * (target_wheels[1] - target_wheels[0]) / self.L
        a_ref = 0.5 * self.r * (target_wheel_accels[0] + target_wheel_accels[1])
        alpha_ref = self.r * (target_wheel_accels[1] - target_wheel_accels[0]) / self.L
        v_meas = 0.5 * self.r * (measured_wheels[0] + measured_wheels[1])
        w_meas = self.r * (measured_wheels[1] - measured_wheels[0]) / self.L

        err_v = v_ref - v_meas
        err_w = w_ref - w_meas
        cand_int_v = clamp(self.int_v + err_v * dt, -self.int_lim_v, self.int_lim_v)
        cand_int_w = clamp(self.int_w + err_w * dt, -self.int_lim_w, self.int_lim_w)

        tau_c_ff = self.r * (self.mass_eff * a_ref + self.b_linear * v_ref)
        tau_d_ff = (2.0 * self.r / self.L) * (self.yaw_inertia_eff * alpha_ref + self.b_yaw * w_ref)

        tau_c = tau_c_ff + self.kp_v * err_v + self.ki_v * cand_int_v
        tau_d = tau_d_ff + self.kp_w * err_w + self.ki_w * cand_int_w

        tau_l = 0.5 * (tau_c - tau_d)
        tau_r = 0.5 * (tau_c + tau_d)

        # Conditional anti-windup on common (linear) and differential (yaw) channels.
        sat_high = tau_l > self.max_wheel_torque or tau_r > self.max_wheel_torque
        sat_low = tau_l < -self.max_wheel_torque or tau_r < -self.max_wheel_torque
        windup_v = (sat_high and err_v > 0.0 and tau_c > 0.0) or (
            sat_low and err_v < 0.0 and tau_c < 0.0
        )
        windup_w = (
            ((tau_r > self.max_wheel_torque or tau_l < -self.max_wheel_torque) and err_w > 0.0)
            or ((tau_l > self.max_wheel_torque or tau_r < -self.max_wheel_torque) and err_w < 0.0)
        )

        if not windup_v:
            self.int_v = cand_int_v
        else:
            tau_c = tau_c_ff + self.kp_v * err_v + self.ki_v * self.int_v
        if not windup_w:
            self.int_w = cand_int_w
        else:
            tau_d = tau_d_ff + self.kp_w * err_w + self.ki_w * self.int_w

        return [0.5 * (tau_c - tau_d), 0.5 * (tau_c + tau_d)]
