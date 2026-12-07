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


class DecoupledBodyADRC:
    """Decoupled body-frame (v, Omega) 1st-order LADRC with 2nd-order LESOs + feedforward.

    Transforms wheel velocities (omega_L, omega_R) and wheel torques (tau_L, tau_R)
    into planar body-frame channels matching DifferentialDriveLQI:
        v     = (r / 2) * (omega_R + omega_L),   tau_c = tau_R + tau_L,   b0_v     = 1 / (r * M_eff)
        Omega = (r / L) * (omega_R - omega_L),   tau_d = tau_R - tau_L,   b0_Omega = L / (2 * r * I_eff)

    Each channel runs an independent Schur-stable Current-Estimator Discrete 2nd-order
    LESO fed the actual post-saturation, post-slew executed body torque (tau_c_exec,
    tau_d_exec) from the previous step so RL residual torque cancels identically from
    the observer error dynamics, combined with reference acceleration feedforward.
    """

    def __init__(
        self,
        wheel_radius: float = 0.0625,
        wheel_separation: float = 0.34273666,
        mass_eff: float = 5.18,
        yaw_inertia_eff: float = 0.120,
        omega_c_linear: float = 45.0,
        omega_o_linear: float = 135.0,
        omega_c_yaw: float = 85.0,
        omega_o_yaw: float = 255.0,
        disturbance_torque_limit_linear: float = 2.5,
        disturbance_torque_limit_yaw: float = 2.0,
    ) -> None:
        for name, value in (
            ("wheel_radius", wheel_radius),
            ("wheel_separation", wheel_separation),
            ("adrc_mass_eff", mass_eff),
            ("adrc_yaw_inertia_eff", yaw_inertia_eff),
            ("adrc_omega_c_linear", omega_c_linear),
            ("adrc_omega_o_linear", omega_o_linear),
            ("adrc_omega_c_yaw", omega_c_yaw),
            ("adrc_omega_o_yaw", omega_o_yaw),
            ("adrc_disturbance_limit_linear", disturbance_torque_limit_linear),
            ("adrc_disturbance_limit_yaw", disturbance_torque_limit_yaw),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")

        self.r = float(wheel_radius)
        self.L = float(wheel_separation)
        self.mass_eff = float(mass_eff)
        self.yaw_inertia_eff = float(yaw_inertia_eff)
        self.b0_linear = 1.0 / (self.r * self.mass_eff)
        self.b0_yaw = self.L / (2.0 * self.r * self.yaw_inertia_eff)

        self.omega_c_linear = float(omega_c_linear)
        self.omega_o_linear = float(omega_o_linear)
        self.omega_c_yaw = float(omega_c_yaw)
        self.omega_o_yaw = float(omega_o_yaw)
        self.disturbance_torque_limit_linear = float(disturbance_torque_limit_linear)
        self.disturbance_torque_limit_yaw = float(disturbance_torque_limit_yaw)

        self.z1_v = 0.0  # Estimated linear velocity v [m/s]
        self.z2_v = 0.0  # Estimated lumped linear disturbance acceleration [m/s^2]
        self.z1_omega = 0.0  # Estimated yaw rate Omega [rad/s]
        self.z2_omega = 0.0  # Estimated lumped yaw disturbance acceleration [rad/s^2]
        self.initialized = False

    def reset(self, linear_velocity: float = 0.0, angular_velocity: float = 0.0) -> None:
        self.z1_v = float(linear_velocity) if isfinite(linear_velocity) else 0.0
        self.z2_v = 0.0
        self.z1_omega = float(angular_velocity) if isfinite(angular_velocity) else 0.0
        self.z2_omega = 0.0
        self.initialized = False

    @property
    def disturbance_body(self) -> tuple[float, float]:
        """Estimated body-channel disturbance torques (d_v_hat, d_omega_hat) [N.m], bounded."""
        d_v_hat = clamp(
            self.z2_v / self.b0_linear,
            -self.disturbance_torque_limit_linear,
            self.disturbance_torque_limit_linear,
        )
        d_omega_hat = clamp(
            self.z2_omega / self.b0_yaw,
            -self.disturbance_torque_limit_yaw,
            self.disturbance_torque_limit_yaw,
        )
        return (d_v_hat, d_omega_hat)

    def update(
        self,
        target_wheels: list[float],
        target_wheel_accels: list[float],
        measured_wheels: list[float],
        applied_torques: list[float],
        dt: float,
    ) -> list[float]:
        """Advance both body-frame LESOs and return wheel torques [tau_L, tau_R]."""
        if (
            not isfinite(dt)
            or dt <= 0.0
            or len(target_wheels) != 2
            or len(target_wheel_accels) != 2
            or len(measured_wheels) != 2
            or len(applied_torques) != 2
            or not all(
                isfinite(v)
                for v in (*target_wheels, *target_wheel_accels, *measured_wheels, *applied_torques)
            )
        ):
            self.reset()
            return [0.0, 0.0]

        v_ref = 0.5 * self.r * (float(target_wheels[0]) + float(target_wheels[1]))
        w_ref = self.r * (float(target_wheels[1]) - float(target_wheels[0])) / self.L
        a_ref = 0.5 * self.r * (float(target_wheel_accels[0]) + float(target_wheel_accels[1]))
        alpha_ref = (
            self.r * (float(target_wheel_accels[1]) - float(target_wheel_accels[0])) / self.L
        )
        v_meas = 0.5 * self.r * (float(measured_wheels[0]) + float(measured_wheels[1]))
        w_meas = self.r * (float(measured_wheels[1]) - float(measured_wheels[0])) / self.L
        tau_c_exec = float(applied_torques[1]) + float(applied_torques[0])
        tau_d_exec = float(applied_torques[1]) - float(applied_torques[0])

        if not self.initialized:
            self.z1_v = v_meas
            self.z2_v = 0.0
            self.z1_omega = w_meas
            self.z2_omega = 0.0
            self.initialized = True
        else:
            # Linear velocity Current-Estimator Discrete LESO.
            z1_v_pred = self.z1_v + dt * self.z2_v + self.b0_linear * dt * tau_c_exec
            lam_v = exp(-self.omega_o_linear * dt)
            l1_v = 1.0 - lam_v * lam_v
            l2_v = ((1.0 - lam_v) ** 2) / dt
            err_v = v_meas - z1_v_pred
            self.z1_v = z1_v_pred + l1_v * err_v
            max_z2_v = self.b0_linear * self.disturbance_torque_limit_linear
            self.z2_v = clamp(self.z2_v + l2_v * err_v, -max_z2_v, max_z2_v)

            # Yaw rate Current-Estimator Discrete LESO.
            z1_w_pred = self.z1_omega + dt * self.z2_omega + self.b0_yaw * dt * tau_d_exec
            lam_w = exp(-self.omega_o_yaw * dt)
            l1_w = 1.0 - lam_w * lam_w
            l2_w = ((1.0 - lam_w) ** 2) / dt
            err_w = w_meas - z1_w_pred
            self.z1_omega = z1_w_pred + l1_w * err_w
            max_z2_w = self.b0_yaw * self.disturbance_torque_limit_yaw
            self.z2_omega = clamp(self.z2_omega + l2_w * err_w, -max_z2_w, max_z2_w)

        d_v_hat, d_omega_hat = self.disturbance_body
        tau_c = (a_ref + self.omega_c_linear * (v_ref - self.z1_v)) / self.b0_linear - d_v_hat
        tau_d = (alpha_ref + self.omega_c_yaw * (w_ref - self.z1_omega)) / self.b0_yaw - d_omega_hat
        return [0.5 * (tau_c - tau_d), 0.5 * (tau_c + tau_d)]
