"""20 Hz pure-NumPy ROS 2 deployment node for Opt1 SAC v3 residual control.

Hardware contract (STM32H723 micro-ROS + Raspberry Pi 5 + Laptop):
- Sub /motor_fb    (sensor_msgs/JointState, Best Effort, 50 Hz, ["left_wheel", "right_wheel"])
- Sub /imu/data    (sensor_msgs/Imu, Best Effort, 50 Hz, frame imu_link, gravity-inclusive)
- Sub /adrc_state  (std_msgs/Float64MultiArray, Best Effort, 50 Hz, 10 floats:
                    [tau_base_L, tau_base_R, tau_res_L, tau_res_R,
                     eso_z2_v, eso_z2_omega, vel_err_v, vel_err_omega,
                     base_sat_L, base_sat_R])
- Sub /cmd_vel     (geometry_msgs/Twist)
- Sub /plan        (nav_msgs/Path, optional when allow_teleop_without_plan=true)
- Pub /rl_action   (std_msgs/Float64MultiArray, Best Effort, 20 Hz, 4 floats:
                    [speed_scale, res_left, res_right, ctrl_mode])
- Pub /sac_residual_status (std_msgs/String, 5 Hz JSON diagnostics)
- Optional sim_topic_mode: also publishes /wheel_speed_scale and /wheel_torque_residual
  for Gazebo SIL evaluation.
"""

from __future__ import annotations

import json
from math import atan2, isfinite
from pathlib import Path
from time import monotonic
from typing import Any

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path as NavPath
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64, Float64MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener

from nino_control.sac_policy import (
    MODE_PURE_ADRC,
    NumpySACActor,
    PolicyStepOutput,
    SACResidualController,
    SafetyConfig,
    compute_path_features,
)


def resolve_default_model_path() -> Path:
    """Locate the installed opt1_100k_actor.npz inside nino_control share or source tree."""
    try:
        share_dir = Path(get_package_share_directory("nino_control"))
        candidate = share_dir / "config" / "opt1_100k_actor.npz"
        if candidate.is_file():
            return candidate
    except PackageNotFoundError:
        pass
    local_candidate = Path(__file__).resolve().parent.parent / "config" / "opt1_100k_actor.npz"
    return local_candidate


def _parse_rpy_deg(raw: Any) -> tuple[float, float, float]:
    """Parse imu_to_base_rpy_deg from a 3-element sequence or string."""
    if isinstance(raw, str):
        text = raw.strip().strip("[]()")
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"imu_to_base_rpy_deg must have 3 values, got {raw!r}")
        vals = [float(p) for p in parts]
    else:
        vals = [float(v) for v in raw]
    if len(vals) != 3 or not all(isfinite(v) for v in vals):
        raise ValueError(f"imu_to_base_rpy_deg must be 3 finite floats, got {raw!r}")
    return (vals[0], vals[1], vals[2])


class SACResidualNode(Node):
    """20 Hz pure-NumPy SAC residual policy node for real robot and Gazebo SIL."""

    def __init__(self) -> None:
        super().__init__("sac_residual_node")

        # Declare parameters with safe real-robot defaults.
        self.declare_parameter("model_path", "")
        self.declare_parameter("wheel_radius", 0.060)
        self.declare_parameter("wheel_separation", 0.345)
        self.declare_parameter("dry_run", True)
        self.declare_parameter("residual_gain_scale", 0.3)
        self.declare_parameter("ctrl_mode", 0)
        self.declare_parameter("enable_speed_scale", True)
        self.declare_parameter("allow_teleop_without_plan", True)
        self.declare_parameter("imu_to_base_rpy_deg", [0.0, 0.0, 0.0])
        self.declare_parameter("imu_filter_type", "first_order")
        self.declare_parameter("sensor_timeout_s", 0.15)
        self.declare_parameter("cmd_vel_timeout_s", 0.50)
        self.declare_parameter("stop_speed_threshold", 0.05)
        self.declare_parameter("max_tilt_deg", 25.0)
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("status_rate_hz", 5.0)

        self.declare_parameter("motor_fb_topic", "/motor_fb")
        self.declare_parameter("left_wheel_joint", "left_wheel")
        self.declare_parameter("right_wheel_joint", "right_wheel")
        self.declare_parameter("imu_topic", "/imu/data")
        self.declare_parameter("adrc_state_topic", "/adrc_state")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("plan_topic", "/plan")
        self.declare_parameter("rl_action_topic", "/rl_action")
        self.declare_parameter("status_topic", "/sac_residual_status")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("sim_topic_mode", False)

        raw_model_path = str(self.get_parameter("model_path").value).strip()
        self.model_path = (
            Path(raw_model_path).expanduser().resolve()
            if raw_model_path
            else resolve_default_model_path()
        )
        self.actor = NumpySACActor.from_npz(self.model_path)

        self.safety = SafetyConfig(
            wheel_radius=float(self.get_parameter("wheel_radius").value),
            wheel_separation=float(self.get_parameter("wheel_separation").value),
            dry_run=bool(self.get_parameter("dry_run").value),
            residual_gain_scale=float(self.get_parameter("residual_gain_scale").value),
            ctrl_mode=int(self.get_parameter("ctrl_mode").value),
            enable_speed_scale=bool(self.get_parameter("enable_speed_scale").value),
            imu_to_base_rpy_deg=_parse_rpy_deg(self.get_parameter("imu_to_base_rpy_deg").value),
            imu_filter_type=str(self.get_parameter("imu_filter_type").value),
            sensor_timeout_s=float(self.get_parameter("sensor_timeout_s").value),
            cmd_vel_timeout_s=float(self.get_parameter("cmd_vel_timeout_s").value),
            stop_speed_threshold=float(self.get_parameter("stop_speed_threshold").value),
            max_tilt_deg=float(self.get_parameter("max_tilt_deg").value),
            allow_teleop_without_plan=bool(
                self.get_parameter("allow_teleop_without_plan").value
            ),
        )
        self.controller = SACResidualController(self.actor, self.safety)

        self.control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        self.status_rate_hz = float(self.get_parameter("status_rate_hz").value)
        if not isfinite(self.control_rate_hz) or self.control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be finite and positive")
        if not isfinite(self.status_rate_hz) or self.status_rate_hz <= 0.0:
            raise ValueError("status_rate_hz must be finite and positive")

        self.left_wheel_joint = str(self.get_parameter("left_wheel_joint").value)
        self.right_wheel_joint = str(self.get_parameter("right_wheel_joint").value)
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.sim_topic_mode = bool(self.get_parameter("sim_topic_mode").value)

        motor_fb_topic = str(self.get_parameter("motor_fb_topic").value)
        imu_topic = str(self.get_parameter("imu_topic").value)
        adrc_state_topic = str(self.get_parameter("adrc_state_topic").value)
        cmd_vel_topic = str(self.get_parameter("cmd_vel_topic").value)
        plan_topic = str(self.get_parameter("plan_topic").value)
        rl_action_topic = str(self.get_parameter("rl_action_topic").value)
        status_topic = str(self.get_parameter("status_topic").value)

        # Latest sensor caches (all timestamps use monotonic() for jitter-free timeout checks).
        self._motor_fb: tuple[float, float] | None = None
        self._motor_fb_stamp_s: float | None = None
        self._adrc_state: list[float] | None = None
        self._adrc_state_stamp_s: float | None = None
        self._cmd_vel: tuple[float, float] | None = None
        self._cmd_vel_stamp_s: float | None = None
        self._plan_points: list[tuple[float, float]] = []
        self._last_output: PolicyStepOutput | None = None
        self._last_status_publish_s: float = 0.0

        # Optional Gazebo SIL caches used when sim_topic_mode=True and /adrc_state is absent.
        self._sim_base_torque: list[float] | None = None
        self._sim_base_stamp_s: float | None = None
        self._sim_res_applied: list[float] | None = None
        self._sim_res_stamp_s: float | None = None
        self._sim_eso_body: list[float] | None = None
        self._sim_status_stamp_s: float | None = None
        self._sim_odom_twist: tuple[float, float] | None = None
        self._sim_odom_stamp_s: float | None = None

        # TF2 listener for optional map -> base_footprint path tracking features.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Real-robot Best Effort sensor subscribers (matching STM32 micro-ROS QoS).
        self.create_subscription(
            JointState, motor_fb_topic, self._on_motor_fb, qos_profile_sensor_data
        )
        self.create_subscription(
            Imu, imu_topic, self._on_imu, qos_profile_sensor_data
        )
        self.create_subscription(
            Float64MultiArray, adrc_state_topic, self._on_adrc_state, qos_profile_sensor_data
        )
        self.create_subscription(Twist, cmd_vel_topic, self._on_cmd_vel, 10)
        self.create_subscription(NavPath, plan_topic, self._on_plan, 10)

        # Primary 20 Hz /rl_action publisher (Best Effort for STM32 micro-ROS) + 5 Hz JSON status.
        self.rl_action_pub = self.create_publisher(
            Float64MultiArray, rl_action_topic, qos_profile_sensor_data
        )
        self.status_pub = self.create_publisher(String, status_topic, 10)

        self.sim_speed_scale_pub = None
        self.sim_residual_pub = None
        if self.sim_topic_mode:
            self.sim_speed_scale_pub = self.create_publisher(Float64, "/wheel_speed_scale", 1)
            self.sim_residual_pub = self.create_publisher(
                Float64MultiArray, "/wheel_torque_residual", 1
            )
            self.create_subscription(
                Float64MultiArray, "/wheel_torque_base", self._on_sim_base, 10
            )
            self.create_subscription(
                Float64MultiArray, "/wheel_residual_applied", self._on_sim_res, 10
            )
            self.create_subscription(
                String, "/wheel_control_status", self._on_sim_control_status, 10
            )
            self.create_subscription(Odometry, "/odom", self._on_sim_odom, 10)

        self.add_on_set_parameters_callback(self._on_set_parameters)
        self.control_timer = self.create_timer(1.0 / self.control_rate_hz, self._on_control_tick)

        self.get_logger().info(
            f"SACResidualNode ready: model={self.model_path.name} "
            f"(obs={self.actor.obs_dim}, act={self.actor.action_dim}, "
            f"sha256={self.actor.metadata.checkpoint_sha256[:12]}), "
            f"dry_run={self.safety.dry_run}, gain={self.safety.residual_gain_scale:.2f}, "
            f"ctrl_mode={self.safety.ctrl_mode}, rate={self.control_rate_hz:.1f}Hz, "
            f"sim_topic_mode={self.sim_topic_mode}"
        )

    def _on_set_parameters(self, params: list[Any]) -> SetParametersResult:
        """Allow safe runtime updates to dry_run, residual_gain_scale, ctrl_mode, etc."""
        candidate = SafetyConfig(
            wheel_radius=self.safety.wheel_radius,
            wheel_separation=self.safety.wheel_separation,
            dry_run=self.safety.dry_run,
            residual_gain_scale=self.safety.residual_gain_scale,
            ctrl_mode=self.safety.ctrl_mode,
            enable_speed_scale=self.safety.enable_speed_scale,
            imu_to_base_rpy_deg=self.safety.imu_to_base_rpy_deg,
            imu_filter_type=self.safety.imu_filter_type,
            sensor_timeout_s=self.safety.sensor_timeout_s,
            cmd_vel_timeout_s=self.safety.cmd_vel_timeout_s,
            stop_speed_threshold=self.safety.stop_speed_threshold,
            max_tilt_deg=self.safety.max_tilt_deg,
            allow_teleop_without_plan=self.safety.allow_teleop_without_plan,
        )
        for p in params:
            name = p.name
            val = p.value
            if name == "dry_run":
                candidate.dry_run = bool(val)
            elif name == "residual_gain_scale":
                candidate.residual_gain_scale = float(val)
            elif name == "ctrl_mode":
                candidate.ctrl_mode = int(val)
            elif name == "enable_speed_scale":
                candidate.enable_speed_scale = bool(val)
            elif name == "allow_teleop_without_plan":
                candidate.allow_teleop_without_plan = bool(val)
            elif name == "stop_speed_threshold":
                candidate.stop_speed_threshold = float(val)
            elif name == "max_tilt_deg":
                candidate.max_tilt_deg = float(val)
            elif name == "sensor_timeout_s":
                candidate.sensor_timeout_s = float(val)
            elif name == "imu_to_base_rpy_deg":
                try:
                    candidate.imu_to_base_rpy_deg = _parse_rpy_deg(val)
                except ValueError as exc:
                    return SetParametersResult(successful=False, reason=str(exc))
        try:
            SACResidualController._validate_safety(candidate)
        except ValueError as exc:
            return SetParametersResult(successful=False, reason=str(exc))

        self.safety = candidate
        self.controller.safety = candidate
        return SetParametersResult(successful=True)

    def _on_motor_fb(self, msg: JointState) -> None:
        vel_map = dict(zip(msg.name, msg.velocity))
        left_name, right_name = self.left_wheel_joint, self.right_wheel_joint
        if left_name not in vel_map or right_name not in vel_map:
            if (
                self.sim_topic_mode
                and "left_wheel_joint" in vel_map
                and "right_wheel_joint" in vel_map
            ):
                left_name, right_name = "left_wheel_joint", "right_wheel_joint"
            else:
                return
        self._motor_fb = (float(vel_map[left_name]), float(vel_map[right_name]))
        self._motor_fb_stamp_s = monotonic()

    def _on_imu(self, msg: Imu) -> None:
        a = msg.linear_acceleration
        w = msg.angular_velocity
        q = msg.orientation
        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.controller.update_imu(
            accel=(a.x, a.y, a.z),
            gyro=(w.x, w.y, w.z),
            quat_xyzw=(q.x, q.y, q.z, q.w),
            stamp_s=stamp_s if stamp_s > 0.0 else None,
            received_monotonic_s=monotonic(),
        )

    def _on_adrc_state(self, msg: Float64MultiArray) -> None:
        self._adrc_state = [float(v) for v in msg.data]
        self._adrc_state_stamp_s = monotonic()

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._cmd_vel = (float(msg.linear.x), float(msg.angular.z))
        self._cmd_vel_stamp_s = monotonic()

    def _on_plan(self, msg: NavPath) -> None:
        self._plan_points = [
            (float(p.pose.position.x), float(p.pose.position.y)) for p in msg.poses
        ]

    def _on_sim_base(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2:
            self._sim_base_torque = [float(msg.data[0]), float(msg.data[1])]
            self._sim_base_stamp_s = monotonic()

    def _on_sim_res(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2:
            self._sim_res_applied = [float(msg.data[0]), float(msg.data[1])]
            self._sim_res_stamp_s = monotonic()

    def _on_sim_control_status(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            dist = payload.get("adrc_body_disturbance_torque")
            if isinstance(dist, list) and len(dist) >= 2:
                self._sim_eso_body = [float(dist[0]), float(dist[1])]
                self._sim_status_stamp_s = monotonic()
        except (ValueError, TypeError):
            pass

    def _on_sim_odom(self, msg: Odometry) -> None:
        tw = msg.twist.twist
        self._sim_odom_twist = (float(tw.linear.x), float(tw.angular.z))
        self._sim_odom_stamp_s = monotonic()

    def _resolve_adrc_state(
        self, now_s: float
    ) -> tuple[list[float] | None, float | None, tuple[float, float] | None]:
        """Return (adrc_state_10, stamp_s, optional_odom_twist).

        Prefers native STM32 /adrc_state; in sim_topic_mode falls back to synthesizing
        the exact 10-float layout from Gazebo effort_drive topics.
        """
        if (
            self._adrc_state is not None
            and self._adrc_state_stamp_s is not None
            and (now_s - self._adrc_state_stamp_s) <= self.safety.sensor_timeout_s
        ):
            return self._adrc_state, self._adrc_state_stamp_s, None

        if not self.sim_topic_mode:
            return self._adrc_state, self._adrc_state_stamp_s, None

        if (
            self._sim_base_torque is None
            or self._sim_base_stamp_s is None
            or self._sim_res_applied is None
            or self._sim_res_stamp_s is None
            or self._sim_eso_body is None
            or self._sim_status_stamp_s is None
        ):
            return None, None, self._sim_odom_twist

        oldest_stamp = min(self._sim_base_stamp_s, self._sim_res_stamp_s, self._sim_status_stamp_s)
        if self._sim_odom_twist is not None and self._sim_odom_stamp_s is not None:
            v_meas, w_meas = self._sim_odom_twist
        elif self._motor_fb is not None:
            r = self.safety.wheel_radius
            sep = self.safety.wheel_separation
            v_meas = 0.5 * r * (self._motor_fb[0] + self._motor_fb[1])
            w_meas = r * (self._motor_fb[1] - self._motor_fb[0]) / sep
        else:
            v_meas, w_meas = 0.0, 0.0

        cmd_lin, cmd_ang = (0.0, 0.0)
        if (
            self._cmd_vel is not None
            and self._cmd_vel_stamp_s is not None
            and (now_s - self._cmd_vel_stamp_s) <= self.safety.cmd_vel_timeout_s
        ):
            cmd_lin, cmd_ang = self._cmd_vel

        base_lim = self.actor.metadata.scaling["base_torque_limit"]
        synthesized = [
            self._sim_base_torque[0],
            self._sim_base_torque[1],
            self._sim_res_applied[0],
            self._sim_res_applied[1],
            self._sim_eso_body[0],
            self._sim_eso_body[1],
            cmd_lin - v_meas,
            cmd_ang - w_meas,
            abs(self._sim_base_torque[0]) / base_lim,
            abs(self._sim_base_torque[1]) / base_lim,
        ]
        return synthesized, oldest_stamp, self._sim_odom_twist

    def _compute_path_errors(self) -> tuple[float, float, bool]:
        """Compute (cross_track, heading_error, nav_path_active) from /plan + TF."""
        if len(self._plan_points) < 2:
            return 0.0, 0.0, False
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except TransformException:
            return 0.0, 0.0, False
        p = tf.transform.translation
        q = tf.transform.rotation
        norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        if not isfinite(norm_sq) or norm_sq < 1e-12:
            return 0.0, 0.0, False
        inv_norm = 1.0 / (norm_sq ** 0.5)
        qx, qy, qz, qw = q.x * inv_norm, q.y * inv_norm, q.z * inv_norm, q.w * inv_norm
        yaw = atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        try:
            cross_track, heading_error, _, _ = compute_path_features(
                float(p.x), float(p.y), yaw, self._plan_points
            )
        except ValueError:
            return 0.0, 0.0, False
        return cross_track, heading_error, True

    def _publish_neutral_shutdown(self) -> None:
        neutral = Float64MultiArray(data=[1.0, 0.0, 0.0, float(MODE_PURE_ADRC)])
        self.rl_action_pub.publish(neutral)
        if self.sim_topic_mode:
            if self.sim_speed_scale_pub is not None:
                self.sim_speed_scale_pub.publish(Float64(data=1.0))
            if self.sim_residual_pub is not None:
                self.sim_residual_pub.publish(Float64MultiArray(data=[0.0, 0.0]))

    def _on_control_tick(self) -> None:
        now_s = monotonic()
        cross_track, heading_error, nav_path_active = self._compute_path_errors()
        adrc_state, adrc_stamp_s, odom_twist = self._resolve_adrc_state(now_s)

        output = self.controller.step(
            now_s=now_s,
            motor_fb=self._motor_fb,
            motor_fb_stamp_s=self._motor_fb_stamp_s,
            adrc_state=adrc_state,
            adrc_state_stamp_s=adrc_stamp_s,
            cmd_vel=self._cmd_vel,
            cmd_vel_stamp_s=self._cmd_vel_stamp_s,
            cross_track=cross_track,
            heading_error=heading_error,
            nav_path_active=nav_path_active,
            odom_twist=odom_twist,
        )
        self._last_output = output

        action_msg = Float64MultiArray(data=[float(v) for v in output.rl_action])
        self.rl_action_pub.publish(action_msg)

        if self.sim_topic_mode:
            if self.sim_speed_scale_pub is not None:
                self.sim_speed_scale_pub.publish(Float64(data=float(output.applied_speed_scale)))
            if self.sim_residual_pub is not None:
                self.sim_residual_pub.publish(
                    Float64MultiArray(
                        data=[float(output.applied_res[0]), float(output.applied_res[1])]
                    )
                )

        if (now_s - self._last_status_publish_s) >= (1.0 / self.status_rate_hz):
            payload = output.to_status_dict()
            payload["model_path"] = str(self.model_path)
            payload["checkpoint_sha256"] = self.actor.metadata.checkpoint_sha256
            payload["residual_gain_scale"] = self.safety.residual_gain_scale
            payload["ctrl_mode_param"] = self.safety.ctrl_mode
            self.status_pub.publish(String(data=json.dumps(payload, separators=(",", ":"))))
            self._last_status_publish_s = now_s


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SACResidualNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._publish_neutral_shutdown()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
