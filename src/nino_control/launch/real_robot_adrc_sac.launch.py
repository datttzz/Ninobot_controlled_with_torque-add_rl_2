"""Launch the 20 Hz pure-NumPy Opt1 SAC v3 residual node for real robot or Gazebo SIL."""

from __future__ import annotations

import ast
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _parse_bool(text: str) -> bool:
    val = text.strip().lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"Expected boolean launch argument, got {text!r}")


def _parse_rpy_list(text: str) -> list[float]:
    stripped = text.strip()
    try:
        parsed = ast.literal_eval(stripped)
        if isinstance(parsed, (list, tuple)) and len(parsed) == 3:
            return [float(v) for v in parsed]
    except (SyntaxError, ValueError):
        pass
    parts = [p.strip() for p in stripped.strip("[]()").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"imu_to_base_rpy_deg must contain 3 numbers, got {text!r}")
    return [float(p) for p in parts]


def _build_nodes(context):
    params_file = Path(LaunchConfiguration("params_file").perform(context)).expanduser().resolve()
    if not params_file.is_file():
        raise RuntimeError(f"SAC parameter file not found: {params_file}")

    model_path = LaunchConfiguration("model_path").perform(context).strip()
    sim_topic_mode = _parse_bool(LaunchConfiguration("sim_topic_mode").perform(context))
    motor_fb_topic = LaunchConfiguration("motor_fb_topic").perform(context).strip()

    overrides: dict[str, object] = {
        "use_sim_time": _parse_bool(LaunchConfiguration("use_sim_time").perform(context)),
        "dry_run": _parse_bool(LaunchConfiguration("dry_run").perform(context)),
        "residual_gain_scale": float(LaunchConfiguration("residual_gain_scale").perform(context)),
        "ctrl_mode": int(LaunchConfiguration("ctrl_mode").perform(context)),
        "imu_to_base_rpy_deg": _parse_rpy_list(
            LaunchConfiguration("imu_to_base_rpy_deg").perform(context)
        ),
        "allow_teleop_without_plan": _parse_bool(
            LaunchConfiguration("allow_teleop_without_plan").perform(context)
        ),
        "sim_topic_mode": sim_topic_mode,
    }
    if model_path:
        overrides["model_path"] = str(Path(model_path).expanduser().resolve())
    if motor_fb_topic:
        overrides["motor_fb_topic"] = motor_fb_topic
    elif sim_topic_mode:
        overrides["motor_fb_topic"] = "/joint_states"
        overrides["left_wheel_joint"] = "left_wheel_joint"
        overrides["right_wheel_joint"] = "right_wheel_joint"
        overrides["wheel_radius"] = 0.0625
        overrides["wheel_separation"] = 0.34273666

    return [
        Node(
            package="nino_control",
            executable="sac_residual_node",
            name="sac_residual_node",
            output="screen",
            parameters=[str(params_file), overrides],
        )
    ]


def generate_launch_description() -> LaunchDescription:
    share = FindPackageShare("nino_control")
    default_params = PathJoinSubstitution([share, "config", "real_robot_sac.yaml"])
    default_model = PathJoinSubstitution([share, "config", "opt1_100k_actor.npz"])

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to real_robot_sac.yaml parameter file",
            ),
            DeclareLaunchArgument(
                "model_path",
                default_value=default_model,
                description="Path to exported pure-NumPy SAC actor .npz archive",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                choices=["true", "false"],
                description="Use ROS /clock simulation time",
            ),
            DeclareLaunchArgument(
                "dry_run",
                default_value="true",
                choices=["true", "false"],
                description="Shadow Mode: run actor & log diagnostics but output neutral PURE_ADRC",
            ),
            DeclareLaunchArgument(
                "residual_gain_scale",
                default_value="0.3",
                description="Progressive differential residual torque multiplier in [0.0, 1.0]",
            ),
            DeclareLaunchArgument(
                "ctrl_mode",
                default_value="0",
                choices=["0", "1", "2", "3"],
                description="Control mode: 0=ADRC+SAC, 1=PURE_ADRC, 2=VELOCITY_PI, 3=ESTOP",
            ),
            DeclareLaunchArgument(
                "imu_to_base_rpy_deg",
                default_value="[0.0, 0.0, 0.0]",
                description="Static IMU-to-base ZYX Euler mounting rotation in degrees",
            ),
            DeclareLaunchArgument(
                "allow_teleop_without_plan",
                default_value="true",
                choices=["true", "false"],
                description="Allow manual laptop teleop when /plan or map->base_footprint TF is absent",
            ),
            DeclareLaunchArgument(
                "sim_topic_mode",
                default_value="false",
                choices=["true", "false"],
                description="Also publish /wheel_speed_scale and /wheel_torque_residual for Gazebo SIL",
            ),
            DeclareLaunchArgument(
                "motor_fb_topic",
                default_value="",
                description="Optional override for JointState feedback topic (/motor_fb or /joint_states)",
            ),
            OpaqueFunction(function=_build_nodes),
        ]
    )
