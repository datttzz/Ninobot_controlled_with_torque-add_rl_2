"""Closed-loop /cmd_vel to wheel-torque adapter for JointGroupEffortController."""

from math import cos, isfinite, sin
import json
from time import monotonic

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String
from nino_control.adrc import DecoupledBodyADRC, LinearWheelADRC
from nino_control.lqr import DifferentialDriveLQI
from nino_control.smc import IntegralWheelSMC
from nino_control.residual import ResidualGate
from nino_control.derivative import MeasurementDerivative
from tf2_ros import TransformBroadcaster

from nino_control.kinematics import (
    clamp,
    integrate_wheel_odometry,
    limit_effort_commands,
    wheel_angular_targets,
)


class EffortDrive(Node):
    """Track differential wheel speeds with bounded torque commands."""

    def __init__(self) -> None:
        super().__init__("effort_drive")

        self.declare_parameter("left_wheel_joint", "left_wheel_joint")
        self.declare_parameter("right_wheel_joint", "right_wheel_joint")
        self.declare_parameter("wheel_radius", 0.0625)
        self.declare_parameter("wheel_separation", 0.34273666)
        # The URDF hard limit is 24 rad/s.  Keep a margin so direct torque
        # cannot drive controller_manager into that hard limit.
        self.declare_parameter("max_wheel_speed", 12.0)
        self.declare_parameter("max_wheel_acceleration", 12.0)
        self.declare_parameter("max_wheel_torque", 12.0)
        self.declare_parameter("max_velocity_control_torque", 2.0)
        self.declare_parameter("max_effort_rate", 10.0)
        self.declare_parameter("velocity_kp", 0.30)
        self.declare_parameter("velocity_ki", 0.10)
        self.declare_parameter("velocity_kd", 0.0)
        self.declare_parameter("derivative_filter_seconds", 0.05)
        self.declare_parameter("integral_limit", 4.0)
        self.declare_parameter("command_timeout", 0.5)
        self.declare_parameter("torque_command_timeout", 0.25)
        self.declare_parameter("control_rate", 1000.0)
        self.declare_parameter("odom_publish_rate", 50.0)
        self.declare_parameter("torque_status_publish_rate", 50.0)
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("odom_frame_id", "odom")
        self.declare_parameter("base_frame_id", "base_footprint")
        self.declare_parameter("publish_odom_tf", True)
        self.declare_parameter("enable_residual", False)
        self.declare_parameter("max_residual_torque", 0.3)
        self.declare_parameter("residual_timeout", 0.2)
        self.declare_parameter("speed_scale_filter_tau", 0.0)
        self.declare_parameter("speed_scale_release_low_speed", 0.0)
        self.declare_parameter("speed_scale_release_high_speed", 0.0)
        self.declare_parameter("adrc_enabled", False)
        self.declare_parameter("adrc_b0", 99.0)
        self.declare_parameter("adrc_omega_c", 30.0)
        self.declare_parameter("adrc_omega_o", 25.0)
        self.declare_parameter("adrc_disturbance_limit", 1.5)
        self.declare_parameter("adrc_decoupled_enabled", False)
        self.declare_parameter("adrc_mass_eff", 5.18)
        self.declare_parameter("adrc_yaw_inertia_eff", 0.120)
        self.declare_parameter("adrc_omega_c_linear", 45.0)
        self.declare_parameter("adrc_omega_o_linear", 135.0)
        self.declare_parameter("adrc_omega_c_yaw", 85.0)
        self.declare_parameter("adrc_omega_o_yaw", 255.0)
        self.declare_parameter("adrc_disturbance_limit_linear", 2.5)
        self.declare_parameter("adrc_disturbance_limit_yaw", 2.0)
        self.declare_parameter("smc_enabled", False)
        self.declare_parameter("smc_inertia", 0.0101)
        self.declare_parameter("smc_damping", 0.02)
        self.declare_parameter("smc_sliding_lambda", 6.0)
        self.declare_parameter("smc_switching_gain", 0.55)
        self.declare_parameter("smc_boundary_phi", 1.2)
        self.declare_parameter("smc_linear_gain", 0.15)
        self.declare_parameter("smc_integral_limit", 4.0)
        self.declare_parameter("lqr_enabled", False)
        self.declare_parameter("lqr_mass_eff", 5.18)
        self.declare_parameter("lqr_yaw_inertia_eff", 0.120)
        self.declare_parameter("lqr_joint_damping", 0.02)
        self.declare_parameter("lqr_q_linear", 120.0)
        self.declare_parameter("lqr_q_linear_int", 800.0)
        self.declare_parameter("lqr_r_linear", 1.0)
        self.declare_parameter("lqr_q_yaw", 25.0)
        self.declare_parameter("lqr_q_yaw_int", 100.0)
        self.declare_parameter("lqr_r_yaw", 1.0)
        self.declare_parameter("lqr_integral_limit_linear", 0.5)
        self.declare_parameter("lqr_integral_limit_yaw", 1.0)
        self.residual = ResidualGate(
            enabled=bool(self.get_parameter("enable_residual").value),
            limit=float(self.get_parameter("max_residual_torque").value),
            timeout=float(self.get_parameter("residual_timeout").value))

        self.left_joint = str(self.get_parameter("left_wheel_joint").value)
        self.right_joint = str(self.get_parameter("right_wheel_joint").value)
        self.wheel_radius = float(self.get_parameter("wheel_radius").value)
        self.wheel_separation = float(self.get_parameter("wheel_separation").value)
        self.max_wheel_speed = float(self.get_parameter("max_wheel_speed").value)
        self.max_wheel_acceleration = float(
            self.get_parameter("max_wheel_acceleration").value
        )
        requested_max_torque = float(self.get_parameter("max_wheel_torque").value)
        if not isfinite(requested_max_torque) or requested_max_torque <= 0.0:
            raise ValueError("max_wheel_torque must be finite and positive")
        self.max_torque = min(requested_max_torque, 12.0)
        requested_velocity_torque = float(
            self.get_parameter("max_velocity_control_torque").value
        )
        if not isfinite(requested_velocity_torque) or requested_velocity_torque <= 0.0:
            raise ValueError("max_velocity_control_torque must be finite and positive")
        self.max_velocity_torque = min(requested_velocity_torque, self.max_torque)
        self.max_effort_rate = float(self.get_parameter("max_effort_rate").value)
        self.kp = float(self.get_parameter("velocity_kp").value)
        self.ki = float(self.get_parameter("velocity_ki").value)
        self.kd = float(self.get_parameter("velocity_kd").value)
        self.derivatives = [MeasurementDerivative(float(
            self.get_parameter("derivative_filter_seconds").value)) for _ in range(2)]
        self.adrc_enabled = bool(self.get_parameter("adrc_enabled").value)
        self.adrc_decoupled_enabled = bool(
            self.get_parameter("adrc_decoupled_enabled").value
        )
        self.smc_enabled = bool(self.get_parameter("smc_enabled").value)
        self.lqr_enabled = bool(self.get_parameter("lqr_enabled").value)
        if sum((self.adrc_enabled, self.adrc_decoupled_enabled, self.smc_enabled, self.lqr_enabled)) > 1:
            raise ValueError(
                "At most one of adrc_enabled, adrc_decoupled_enabled, smc_enabled, lqr_enabled may be true"
            )
        self.adrc_b0 = float(self.get_parameter("adrc_b0").value)
        self.adrc_omega_c = float(self.get_parameter("adrc_omega_c").value)
        self.adrc_omega_o = float(self.get_parameter("adrc_omega_o").value)
        self.adrc_disturbance_limit = min(
            float(self.get_parameter("adrc_disturbance_limit").value),
            self.max_velocity_torque,
        )
        self.adrc = (
            [
                LinearWheelADRC(
                    self.adrc_b0,
                    self.adrc_omega_c,
                    self.adrc_omega_o,
                    self.adrc_disturbance_limit,
                )
                for _ in range(2)
            ]
            if self.adrc_enabled
            else []
        )
        self.adrc_decoupled = (
            DecoupledBodyADRC(
                wheel_radius=self.wheel_radius,
                wheel_separation=self.wheel_separation,
                mass_eff=float(self.get_parameter("adrc_mass_eff").value),
                yaw_inertia_eff=float(self.get_parameter("adrc_yaw_inertia_eff").value),
                omega_c_linear=float(self.get_parameter("adrc_omega_c_linear").value),
                omega_o_linear=float(self.get_parameter("adrc_omega_o_linear").value),
                omega_c_yaw=float(self.get_parameter("adrc_omega_c_yaw").value),
                omega_o_yaw=float(self.get_parameter("adrc_omega_o_yaw").value),
                disturbance_torque_limit_linear=min(
                    float(self.get_parameter("adrc_disturbance_limit_linear").value),
                    2.0 * self.max_velocity_torque,
                ),
                disturbance_torque_limit_yaw=min(
                    float(self.get_parameter("adrc_disturbance_limit_yaw").value),
                    2.0 * self.max_velocity_torque,
                ),
            )
            if self.adrc_decoupled_enabled
            else None
        )
        self.smc = (
            [
                IntegralWheelSMC(
                    inertia=float(self.get_parameter("smc_inertia").value),
                    damping=float(self.get_parameter("smc_damping").value),
                    sliding_lambda=float(self.get_parameter("smc_sliding_lambda").value),
                    switching_gain=float(self.get_parameter("smc_switching_gain").value),
                    boundary_phi=float(self.get_parameter("smc_boundary_phi").value),
                    linear_gain=float(self.get_parameter("smc_linear_gain").value),
                    integral_limit=float(self.get_parameter("smc_integral_limit").value),
                    torque_limit=self.max_velocity_torque,
                )
                for _ in range(2)
            ]
            if self.smc_enabled
            else []
        )
        self.lqr = (
            DifferentialDriveLQI(
                wheel_radius=self.wheel_radius,
                wheel_separation=self.wheel_separation,
                mass_eff=float(self.get_parameter("lqr_mass_eff").value),
                yaw_inertia_eff=float(self.get_parameter("lqr_yaw_inertia_eff").value),
                joint_damping=float(self.get_parameter("lqr_joint_damping").value),
                q_linear=float(self.get_parameter("lqr_q_linear").value),
                q_linear_int=float(self.get_parameter("lqr_q_linear_int").value),
                r_linear=float(self.get_parameter("lqr_r_linear").value),
                q_yaw=float(self.get_parameter("lqr_q_yaw").value),
                q_yaw_int=float(self.get_parameter("lqr_q_yaw_int").value),
                r_yaw=float(self.get_parameter("lqr_r_yaw").value),
                integral_limit_linear=float(self.get_parameter("lqr_integral_limit_linear").value),
                integral_limit_yaw=float(self.get_parameter("lqr_integral_limit_yaw").value),
                max_wheel_torque=self.max_velocity_torque,
            )
            if self.lqr_enabled
            else None
        )
        self.integral_limit = float(self.get_parameter("integral_limit").value)
        self.command_timeout = float(self.get_parameter("command_timeout").value)
        self.torque_timeout = float(self.get_parameter("torque_command_timeout").value)
        self.control_rate = float(self.get_parameter("control_rate").value)
        self.odom_publish_rate = float(self.get_parameter("odom_publish_rate").value)
        self.torque_status_publish_rate = float(
            self.get_parameter("torque_status_publish_rate").value
        )
        self.odom_frame = str(self.get_parameter("odom_frame_id").value)
        self.base_frame = str(self.get_parameter("base_frame_id").value)
        self.publish_odom_tf = bool(self.get_parameter("publish_odom_tf").value)

        positive_parameters = {
            "wheel_radius": self.wheel_radius,
            "wheel_separation": self.wheel_separation,
            "max_wheel_speed": self.max_wheel_speed,
            "max_wheel_acceleration": self.max_wheel_acceleration,
            "max_wheel_torque": self.max_torque,
            "max_velocity_control_torque": self.max_velocity_torque,
            "max_effort_rate": self.max_effort_rate,
            "control_rate": self.control_rate,
            "odom_publish_rate": self.odom_publish_rate,
            "torque_status_publish_rate": self.torque_status_publish_rate,
        }
        for name, value in positive_parameters.items():
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        for name, value in {"velocity_kp": self.kp, "velocity_ki": self.ki,
                            "velocity_kd": self.kd}.items():
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        if requested_max_torque > 12.0:
            self.get_logger().info(
                "max_wheel_torque is capped at the URDF limit of 12.0 N.m"
            )

        self.effort_publisher = self.create_publisher(
            Float64MultiArray, "/wheel_effort_controller/commands", 10
        )
        self.applied_torque_publisher = self.create_publisher(
            Float64MultiArray, "/wheel_torque_applied", 10
        )
        self.base_torque_publisher = self.create_publisher(Float64MultiArray, "/wheel_torque_base", 10)
        self.residual_publisher = self.create_publisher(Float64MultiArray, "/wheel_residual_applied", 10)
        self.residual_watchdog_cycles = 0
        # ACK nhận lệnh, không phải bằng chứng mô-men đã tác động lên bánh.
        self.residual_receipt_publisher = self.create_publisher(String, '/wheel_residual_receipt', 1)
        self.diagnostics_publisher = self.create_publisher(String, '/wheel_control_status', 10)
        self.min_speed_scale = 0.65
        self.speed_scale_filter_tau = float(
            self.get_parameter("speed_scale_filter_tau").value
        )
        self.speed_scale_release_low_speed = float(
            self.get_parameter("speed_scale_release_low_speed").value
        )
        self.speed_scale_release_high_speed = float(
            self.get_parameter("speed_scale_release_high_speed").value
        )
        if not isfinite(self.speed_scale_filter_tau) or self.speed_scale_filter_tau < 0.0:
            raise ValueError(
                f"speed_scale_filter_tau must be finite and non-negative, got {self.speed_scale_filter_tau}"
            )
        if (
            not isfinite(self.speed_scale_release_low_speed)
            or not isfinite(self.speed_scale_release_high_speed)
            or self.speed_scale_release_low_speed < 0.0
            or self.speed_scale_release_high_speed < self.speed_scale_release_low_speed
        ):
            raise ValueError(
                "speed_scale_release speeds must satisfy 0 <= low <= high"
            )
        self.speed_scale_command = 1.0
        self.speed_scale_filtered = 1.0
        self.speed_scale_received = None
        if self.residual.enabled:
            self.create_subscription(Float64MultiArray, "/wheel_torque_residual",
                                     self._residual_callback, 1)
            self.create_subscription(Float64, "/wheel_speed_scale",
                                     self._speed_scale_callback, 1)
            self.create_subscription(String, "/episode/state", self._episode_callback,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.odom_publisher = self.create_publisher(
            Odometry, str(self.get_parameter("odom_topic").value), 10
        )
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_odom_tf else None

        self.create_subscription(Twist, "/cmd_vel", self._cmd_vel_callback, 10)
        self.create_subscription(
            Float64MultiArray,
            "/wheel_torque_commands",
            self._torque_callback,
            10,
        )
        wheel_state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(
            JointState, "/joint_states", self._joint_state_callback, wheel_state_qos
        )

        now_ns = self.get_clock().now().nanoseconds
        self.last_control_ns = now_ns
        self.last_cmd_ns = 0
        self.last_torque_ns = 0
        self.last_odom_publish_ns = 0
        self.last_torque_status_publish_ns = 0
        self.requested_linear = 0.0
        self.requested_angular = 0.0
        self.override_torque = [0.0, 0.0]
        self.applied_effort = [0.0, 0.0]
        self.wheel_velocity = [0.0, 0.0]
        self.have_wheel_state = False
        self.last_joint_stamp_ns = None
        self.feedback_status = 'missing'
        self.odometry_resume_pending = True
        self.target_velocity = [0.0, 0.0]
        self.error_integral = [0.0, 0.0]
        self.control_cycles = 0
        self.slew_cycles = [0, 0]
        self.saturation_cycles = [0, 0]
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        self.timer = self.create_timer(1.0 / self.control_rate, self._control_update)
        self.get_logger().info(
            "Effort drive ready: /cmd_vel and /wheel_torque_commands -> "
            "/wheel_effort_controller/commands"
        )

    def _clear_speed_scale(self) -> None:
        self.speed_scale_command = 1.0
        self.speed_scale_filtered = 1.0
        self.speed_scale_received = None

    def _speed_scale_callback(self, message: Float64) -> None:
        value = float(message.data)
        if not isfinite(value) or not self.residual.enabled or not self.residual.following:
            self._clear_speed_scale()
            return
        self.speed_scale_command = clamp(value, self.min_speed_scale, 1.0)
        self.speed_scale_received = monotonic()

    def _cmd_vel_callback(self, message: Twist) -> None:
        if not isfinite(message.linear.x) or not isfinite(message.angular.z):
            self.get_logger().error("Ignoring non-finite /cmd_vel command")
            return
        self.requested_linear = float(message.linear.x)
        self.requested_angular = float(message.angular.z)
        self.last_cmd_ns = self.get_clock().now().nanoseconds
        if abs(self.requested_linear) < 1e-9 and abs(self.requested_angular) < 1e-9:
            self.residual.clear()
            self._clear_speed_scale()
            for derivative in self.derivatives:
                derivative.reset()
            for observer in self.adrc:
                observer.reset()
            if self.adrc_decoupled is not None:
                self.adrc_decoupled.reset()
            for controller in self.smc:
                controller.reset()
            if self.lqr is not None:
                self.lqr.reset()

    def _residual_callback(self, message):
        received_wall = monotonic()
        accepted = self.residual.update(message.data, received_wall)
        self.residual_receipt_publisher.publish(String(data=json.dumps(dict(
            received_wall_s=received_wall, accepted=accepted,
            values=list(self.residual.command), following=self.residual.following))))

    def _episode_callback(self, message):
        try:
            following = json.loads(message.data).get('state') == 'FOLLOWING'
        except (ValueError, AttributeError):
            following = False
        if not following or following != self.residual.following:
            self._clear_speed_scale()
        self.residual.set_following(following)

    def _torque_callback(self, message: Float64MultiArray) -> None:
        if len(message.data) != 2:
            self.get_logger().error(
                "/wheel_torque_commands requires [left_Nm, right_Nm]"
            )
            return
        if not all(isfinite(value) for value in message.data):
            self.get_logger().error("Ignoring non-finite wheel torque command")
            return
        self.override_torque = [
            clamp(float(message.data[0]), -self.max_torque, self.max_torque),
            clamp(float(message.data[1]), -self.max_torque, self.max_torque),
        ]
        self.last_torque_ns = self.get_clock().now().nanoseconds
        self.last_cmd_ns = 0
        self.requested_linear = 0.0
        self.requested_angular = 0.0
        self.target_velocity = [0.0, 0.0]
        self.error_integral = [0.0, 0.0]
        for derivative in self.derivatives:
            derivative.reset()
        for observer in self.adrc:
            observer.reset()
        if self.adrc_decoupled is not None:
            self.adrc_decoupled.reset()
        for controller in self.smc:
            controller.reset()
        if self.lqr is not None:
            self.lqr.reset()
        self.residual.clear()
        self._clear_speed_scale()

    def _invalidate_feedback(self, reason):
        """Không đóng dấu mới cho tốc độ cũ; dùng chung cho PI và PID."""
        if self.feedback_status != reason:
            self.get_logger().warning('Wheel feedback unavailable: '+reason)
        self.feedback_status = reason
        self.have_wheel_state = False
        self.odometry_resume_pending = True
        self.error_integral = [0.0, 0.0]
        self.target_velocity = [0.0, 0.0]
        self.residual.clear()
        self._clear_speed_scale()
        for derivative in self.derivatives:
            derivative.reset()
        for observer in self.adrc:
            observer.reset()
        if self.adrc_decoupled is not None:
            self.adrc_decoupled.reset()
        for controller in self.smc:
            controller.reset()
        if self.lqr is not None:
            self.lqr.reset()

    def _joint_state_callback(self, message: JointState) -> None:
        velocity_by_name = dict(zip(message.name, message.velocity))
        if self.left_joint not in velocity_by_name or self.right_joint not in velocity_by_name:
            self._invalidate_feedback('missing_joint')
            return
        measured = [float(velocity_by_name[self.left_joint]), float(velocity_by_name[self.right_joint])]
        if not all(isfinite(v) for v in measured):
            self._invalidate_feedback('nonfinite')
            return
        stamp_ns = message.header.stamp.sec*1000000000+message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds-stamp_ns)*1e-9
        if not -0.1 <= age <= 0.25:
            self._invalidate_feedback('source_stamp_stale_or_future')
            return
        if self.last_joint_stamp_ns is not None:
            if stamp_ns == self.last_joint_stamp_ns:
                return  # Không làm mới tuổi dữ liệu, D hoặc mốc odometry.
            if stamp_ns < self.last_joint_stamp_ns:
                self._invalidate_feedback('backwards_joint_stamp')
                return
            if (stamp_ns-self.last_joint_stamp_ns)*1e-9 > 0.25:
                self._invalidate_feedback('joint_gap')
        self.wheel_velocity = measured
        self.last_joint_stamp_ns = stamp_ns
        if self.kd > 0:
            for derivative, velocity in zip(self.derivatives, self.wheel_velocity):
                derivative.update(velocity, stamp_ns*1e-9)
                if derivative.status in ('gap','invalid','backwards'):
                    self.error_integral = [0.0, 0.0]
        self.have_wheel_state = True
        self.feedback_status = 'fresh'

    def _control_update(self) -> None:
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        dt = (now_ns - self.last_control_ns) * 1.0e-9
        self.last_control_ns = now_ns
        if dt <= 0.0 or dt > 0.25:
            self._invalidate_feedback('control_clock_jump_or_gap')
            if dt <= 0.0:
                self.last_joint_stamp_ns = None  # Cho phép epoch ROS mới sau rewind.
            dt = 1.0 / self.control_rate

        if self.have_wheel_state:
            age = (now_ns-self.last_joint_stamp_ns)*1e-9 if self.last_joint_stamp_ns is not None else float('inf')
            if not -0.1 <= age <= 0.25:
                self._invalidate_feedback('feedback_timeout')

        torque_override_active = (
            self.last_torque_ns > 0
            and (now_ns - self.last_torque_ns) * 1.0e-9 <= self.torque_timeout
        )
        base_efforts, residual_applied = [0.0, 0.0], [0.0, 0.0]
        applied_speed_scale = 1.0
        residual_evaluated_wall = None
        saturated = [False, False]
        if torque_override_active:
            efforts = list(self.override_torque)
        elif not self.have_wheel_state:
            efforts = [0.0, 0.0]
        else:
            command_is_fresh = (
                self.last_cmd_ns > 0
                and (now_ns - self.last_cmd_ns) * 1.0e-9 <= self.command_timeout
            )
            linear = self.requested_linear if command_is_fresh else 0.0
            angular = self.requested_angular if command_is_fresh else 0.0
            if abs(linear) < 1.0e-9 and abs(angular) < 1.0e-9:
                # Do not let stored integral torque push the robot after stop.
                self.error_integral = [0.0, 0.0]
                if self.kd > 0:
                    for derivative in self.derivatives:
                        derivative.reset()
                for observer in self.adrc:
                    observer.reset()
                if self.adrc_decoupled is not None:
                    self.adrc_decoupled.reset()
                for controller in self.smc:
                    controller.reset()
                if self.lqr is not None:
                    self.lqr.reset()
            else:
                speed_scale_wall = monotonic()
                speed_scale_active = (
                    self.residual.enabled
                    and self.residual.following
                    and command_is_fresh
                    and self.speed_scale_received is not None
                    and 0.0 <= speed_scale_wall - self.speed_scale_received <= self.residual.timeout
                )
                if speed_scale_active:
                    target_scale = self.speed_scale_command
                    if self.speed_scale_release_high_speed > self.speed_scale_release_low_speed:
                        span = (
                            self.speed_scale_release_high_speed
                            - self.speed_scale_release_low_speed
                        )
                        blend = clamp(
                            (abs(linear) - self.speed_scale_release_low_speed) / span,
                            0.0,
                            1.0,
                        )
                        target_scale = 1.0 - blend * (1.0 - target_scale)
                    if self.speed_scale_filter_tau > 0.0:
                        alpha = dt / (self.speed_scale_filter_tau + dt)
                        self.speed_scale_filtered += alpha * (
                            target_scale - self.speed_scale_filtered
                        )
                        applied_speed_scale = clamp(
                            self.speed_scale_filtered, self.min_speed_scale, 1.0
                        )
                    else:
                        self.speed_scale_filtered = target_scale
                        applied_speed_scale = target_scale
                    linear = linear * applied_speed_scale
                else:
                    self.speed_scale_filtered = 1.0
            requested_targets = wheel_angular_targets(
                linear, angular, self.wheel_radius, self.wheel_separation
            )
            max_step = self.max_wheel_acceleration * dt
            efforts = []
            prev_integrals = list(self.error_integral)
            candidate_integrals = []
            wheel_errors = []
            raw_base_efforts = []
            target_accels = []
            for index, requested in enumerate(requested_targets):
                requested = clamp(requested, -self.max_wheel_speed, self.max_wheel_speed)
                delta = clamp(
                    requested - self.target_velocity[index], -max_step, max_step
                )
                self.target_velocity[index] += delta
                target_accels.append(delta / dt)
                wheel_errors.append(self.target_velocity[index] - self.wheel_velocity[index])

            if self.lqr_enabled:
                raw_base_efforts = self.lqr.update(
                    self.target_velocity,
                    target_accels,
                    self.wheel_velocity,
                    dt,
                )
                candidate_integrals = [0.0, 0.0]
                for index, effort in enumerate(raw_base_efforts):
                    saturated[index] = abs(effort) >= self.max_velocity_torque
                    efforts.append(
                        clamp(effort, -self.max_velocity_torque, self.max_velocity_torque)
                    )
            elif self.adrc_decoupled_enabled:
                raw_base_efforts = self.adrc_decoupled.update(
                    self.target_velocity,
                    target_accels,
                    self.wheel_velocity,
                    self.applied_effort,
                    dt,
                )
                candidate_integrals = [0.0, 0.0]
                for index, effort in enumerate(raw_base_efforts):
                    saturated[index] = abs(effort) >= self.max_velocity_torque
                    efforts.append(
                        clamp(effort, -self.max_velocity_torque, self.max_velocity_torque)
                    )
            else:
                for index in range(2):
                    error = wheel_errors[index]
                    if self.adrc_enabled:
                        candidate_integral = 0.0
                        effort = self.adrc[index].update(
                            self.target_velocity[index],
                            self.wheel_velocity[index],
                            self.applied_effort[index],
                            dt,
                        )
                    elif self.smc_enabled:
                        candidate_integral = 0.0
                        effort = self.smc[index].update(
                            self.target_velocity[index],
                            target_accels[index],
                            self.wheel_velocity[index],
                            dt,
                        )
                    else:
                        candidate_integral = clamp(
                            prev_integrals[index] + error * dt,
                            -self.integral_limit,
                            self.integral_limit,
                        )
                        effort = self.kp * error + self.ki * candidate_integral
                        if self.kd > 0:
                            # D_raw=-Kd*d(omega đo)/dt; LPF tính trên timestamp joint_states.
                            effort -= self.kd * self.derivatives[index].value
                    candidate_integrals.append(candidate_integral)
                    raw_base_efforts.append(effort)
                    saturated[index] = abs(effort) >= self.max_velocity_torque
                    efforts.append(
                        clamp(effort, -self.max_velocity_torque, self.max_velocity_torque)
                    )
            base_efforts = list(efforts)
            residual_evaluated_wall = monotonic()
            efforts, residual_applied = self.residual.combine(
                base_efforts, residual_evaluated_wall,
                moving=command_is_fresh and (abs(linear) > 1e-9 or abs(angular) > 1e-9),
                total_limit=self.max_velocity_torque)
            # Conditional anti-windup: halt further integration when the combined
            # PI + residual command saturates in the same direction as the error.
            for index in range(2):
                total_raw = raw_base_efforts[index] + residual_applied[index]
                winding_up = (
                    (total_raw > self.max_velocity_torque and wheel_errors[index] > 0.0)
                    or (total_raw < -self.max_velocity_torque and wheel_errors[index] < 0.0)
                )
                self.error_integral[index] = (
                    prev_integrals[index] if winding_up else candidate_integrals[index]
                )

        requested_efforts = list(efforts)
        if (residual_evaluated_wall is not None and self.residual.enabled and self.residual.following
                and self.residual.received is not None
                and residual_evaluated_wall-self.residual.received > self.residual.timeout):
            self.residual_watchdog_cycles += 1
        for index, value in enumerate(requested_efforts):
            saturated[index] |= abs(value) >= self.max_velocity_torque
        slew_limited = [abs(value-old) > self.max_effort_rate*dt
                        for value, old in zip(requested_efforts, self.applied_effort)]
        efforts = limit_effort_commands(
            efforts,
            self.applied_effort,
            self.wheel_velocity,
            dt,
            self.max_torque,
            self.max_effort_rate,
            self.max_wheel_speed,
        )
        self.applied_effort = efforts
        self.control_cycles += 1
        for i in range(2):
            self.slew_cycles[i] += int(slew_limited[i])
            self.saturation_cycles[i] += int(saturated[i])

        command = Float64MultiArray()
        command.data = efforts
        self.effort_publisher.publish(command)
        torque_status_period_ns = int(1.0e9 / self.torque_status_publish_rate)
        if now_ns - self.last_torque_status_publish_ns >= torque_status_period_ns:
            diagnostic_wall = residual_evaluated_wall if residual_evaluated_wall is not None else monotonic()
            if not self.residual.enabled:
                residual_gate_reason = 'disabled'
            elif torque_override_active:
                residual_gate_reason = 'direct_torque_override'
            elif not self.have_wheel_state:
                residual_gate_reason = 'feedback_missing'
            elif not self.residual.following:
                residual_gate_reason = 'not_following'
            elif not command_is_fresh:
                residual_gate_reason = 'cmd_vel_stale'
            elif abs(linear) < 1e-9 and abs(angular) < 1e-9:
                residual_gate_reason = 'cmd_vel_stopped'
            elif self.residual.received is None:
                residual_gate_reason = 'no_residual_command'
            elif not 0 <= diagnostic_wall-self.residual.received <= self.residual.timeout:
                residual_gate_reason = 'residual_watchdog'
            else:
                residual_gate_reason = 'active'
            self.applied_torque_publisher.publish(command)
            self.base_torque_publisher.publish(Float64MultiArray(data=base_efforts))
            self.residual_publisher.publish(Float64MultiArray(data=residual_applied))
            self.diagnostics_publisher.publish(String(data=json.dumps(dict(
                stamp_s=now_ns*1e-9, wheel_velocity=self.wheel_velocity,
                wheel_target=self.target_velocity, saturated=saturated,
                control_cycles=self.control_cycles, slew_cycles=self.slew_cycles,
                saturation_cycles=self.saturation_cycles,
                slew_limited=slew_limited, velocity_kp=self.kp, velocity_ki=self.ki,
                velocity_kd=self.kd, derivative_alpha=[d.alpha for d in self.derivatives],
                adrc_enabled=self.adrc_enabled,
                adrc_disturbance_torque=[obs.disturbance_torque for obs in self.adrc] if self.adrc_enabled else [0.0, 0.0],
                adrc_decoupled_enabled=self.adrc_decoupled_enabled,
                adrc_body_disturbance_torque=(
                    list(self.adrc_decoupled.disturbance_body)
                    if self.adrc_decoupled is not None
                    else [0.0, 0.0]
                ),
                speed_scale_applied=applied_speed_scale,
                speed_scale_requested=self.speed_scale_command,
                smc_enabled=self.smc_enabled,
                smc_surface=[ctrl.surface for ctrl in self.smc] if self.smc_enabled else [0.0, 0.0],
                lqr_enabled=self.lqr_enabled,
                lqr_gains=dict(kp_v=self.lqr.kp_v, ki_v=self.lqr.ki_v, kp_w=self.lqr.kp_w, ki_w=self.lqr.ki_w) if self.lqr is not None else None,
                feedback_valid=self.have_wheel_state, feedback_status=self.feedback_status,
                feedback_stamp_s=self.last_joint_stamp_ns*1e-9 if self.last_joint_stamp_ns is not None else None,
                residual_requested=list(self.residual.command),
                residual_gate_reason=residual_gate_reason,
                residual_accepted_before_slew=list(residual_applied),
                base_torque_command=list(base_efforts),
                final_torque_command=list(efforts),
                residual_watchdog_cycles=self.residual_watchdog_cycles,
                residual_received_wall_s=self.residual.received,
                residual_age_wall_s=(diagnostic_wall-self.residual.received
                    if self.residual.received is not None else None),
                residual_watchdog_expired=(self.residual.received is not None
                    and diagnostic_wall-self.residual.received > self.residual.timeout),
                direct_torque_without_feedback=torque_override_active and not self.have_wheel_state))))
            self.last_torque_status_publish_ns = now_ns

        if self.have_wheel_state:
            if self.odometry_resume_pending:
                # Mẫu đầu/recovery chỉ tái lập mốc; không tích phân qua mất feedback.
                self.odometry_resume_pending = False
                return
            self.x, self.y, self.yaw, linear, angular = integrate_wheel_odometry(
                self.x,
                self.y,
                self.yaw,
                self.wheel_velocity[0],
                self.wheel_velocity[1],
                self.wheel_radius,
                self.wheel_separation,
                dt,
            )
            odom_period_ns = int(1.0e9 / self.odom_publish_rate)
            if now_ns - self.last_odom_publish_ns >= odom_period_ns:
                self._publish_odometry(now, linear, angular)
                self.last_odom_publish_ns = now_ns

    def _publish_odometry(self, stamp, linear: float, angular: float) -> None:
        half_yaw = 0.5 * self.yaw
        orientation_z = sin(half_yaw)
        orientation_w = cos(half_yaw)

        message = Odometry()
        message.header.stamp = stamp.to_msg()
        message.header.frame_id = self.odom_frame
        message.child_frame_id = self.base_frame
        message.pose.pose.position.x = self.x
        message.pose.pose.position.y = self.y
        message.pose.pose.orientation.z = orientation_z
        message.pose.pose.orientation.w = orientation_w
        message.twist.twist.linear.x = linear
        message.twist.twist.angular.z = angular
        message.pose.covariance[0] = 0.02
        message.pose.covariance[7] = 0.02
        message.pose.covariance[14] = 1.0e6
        message.pose.covariance[21] = 1.0e6
        message.pose.covariance[28] = 1.0e6
        message.pose.covariance[35] = 0.05
        message.twist.covariance[0] = 0.02
        message.twist.covariance[7] = 0.02
        message.twist.covariance[14] = 1.0e6
        message.twist.covariance[21] = 1.0e6
        message.twist.covariance[28] = 1.0e6
        message.twist.covariance[35] = 0.05
        self.odom_publisher.publish(message)

        if self.tf_broadcaster is not None:
            transform = TransformStamped()
            transform.header = message.header
            transform.child_frame_id = self.base_frame
            transform.transform.translation.x = self.x
            transform.transform.translation.y = self.y
            transform.transform.rotation.z = orientation_z
            transform.transform.rotation.w = orientation_w
            self.tf_broadcaster.sendTransform(transform)

    def stop(self) -> None:
        if not self.context.ok():
            return
        message = Float64MultiArray()
        message.data = [0.0, 0.0]
        try:
            self.effort_publisher.publish(message)
        except RuntimeError:
            # SIGINT may invalidate the context between ok() and publish().
            pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EffortDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RuntimeError:
        # A subscription can be invalidated between SIGINT and executor exit.
        # Preserve real runtime failures while treating that shutdown race as clean.
        if rclpy.ok():
            raise
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
