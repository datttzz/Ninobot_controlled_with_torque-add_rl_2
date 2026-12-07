"""Gymnasium environment owning one Gazebo + fixed-path Nav2 session.

Reset restarts only the child processes created here. No teleport-only reset:
encoder integration, PI state, TF and localization all start fresh together.
"""

from datetime import datetime
from collections import deque
import hashlib
import json
from math import atan2, isfinite
import os
from pathlib import Path
import signal
import subprocess
from threading import Event, Lock, Thread
from time import monotonic, sleep

import gymnasium as gym
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry, Path as PathMessage
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.context import Context
from rclpy.clock import Clock, ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64, Float64MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from features import (calculate_reward, imu_features, path_features,
                      TimedSamples, SensorWindowError, AsymmetricGate,
                      decode_gated_residual, decode_speed_diff_residual,
                      ObservationHistory)
from episode_outcome import InfrastructureFault, navigation_outcome
from startup import StartupFault, retry_startup
from experiment_guard import ResourceGuard
from mission_measurement import pose_evidence, mission_conditions

INTEGRATED_REWARD_VERSIONS = (
    'integrated_tracking_vibration_v2',
    'integrated_tracking_vibration_v3',
)

OBSERVATIONS = [
    'cross_track', 'heading_error', 'remaining', 'roll', 'pitch',
    'acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z',
    'speed', 'yaw_rate', 'cmd_speed', 'cmd_yaw_rate', 'wheel_left', 'wheel_right',
    'base_left', 'base_right', 'previous_action_left', 'previous_action_right',
    'residual_left', 'residual_right',
]
OBSERVATIONS_GATED = [*OBSERVATIONS, 'asymmetric_gate']


def observation_names_for_config(env_cfg):
    """Return (frame_names, stacked_names) matching environment config flags."""
    frame = list(OBSERVATIONS)
    if not env_cfg.get('include_remaining', True):
        frame.remove('remaining')
    if env_cfg.get('action_mode', 'direct') in ('common_diff_gated', 'speed_diff_gated'):
        frame.append('asymmetric_gate')
    if env_cfg.get('include_eso_disturbance', False):
        frame.extend(['eso_dist_left', 'eso_dist_right'])
    if env_cfg.get('include_body_eso_disturbance', False):
        frame.extend(['eso_body_v', 'eso_body_omega'])
    if env_cfg.get('include_body_vel_error', False):
        frame.extend(['vel_err_linear', 'vel_err_yaw'])
    if env_cfg.get('include_base_sat_ratio', False):
        frame.extend(['base_sat_left', 'base_sat_right'])
    steps = int(env_cfg.get('history_steps', 1))
    if steps < 1:
        raise ValueError('history_steps must be a positive integer')
    if steps == 1:
        return frame, frame
    stacked = [f't-{steps-1-i}:{name}' if i < steps-1 else f't0:{name}'
               for i in range(steps) for name in frame]
    return frame, stacked


def _step_clip_norm(info):
    """Normalized [0, 1] saturation/slew clipping rate over the transition."""
    samples = info.get('control_timing_samples') or []
    if samples:
        vals = []
        for sample in samples:
            sat = sample.get('saturated') or (False, False)
            slew = sample.get('slew_limited') or (False, False)
            vals.append(0.5 * sum(int(bool(a) or bool(b)) for a, b in zip(sat, slew)))
        return float(np.mean(vals))
    sat = info.get('saturated') or (False, False)
    slew = info.get('slew_limited') or (False, False)
    return float(0.5 * sum(int(bool(a) or bool(b)) for a, b in zip(sat, slew)))

TRANSITION_TIMING_FIELDS = (
    'transition_start_sim_s', 'step_entry_sim_s', 'reward_start_sim_s',
    'action_request_sim_s', 'action_publish_return_sim_s', 'transition_end_sim_s',
    'decision_gap_sim_s', 'transition_elapsed_sim_s', 'reward_dt_s',
    'unaccounted_reward_sim_s', 'outside_step_wall_s', 'step_wall_s',
)


def transition_fields(*, start_sim, entry_sim, reward_start_sim, request_sim,
                      publish_return_sim, end_sim, previous_return_wall,
                      entry_wall, end_wall, reward_dt):
    """Chỉ số học chẩn đoán: giữ hiệu có dấu, không trộn clock hoặc sửa dt."""
    values = dict(transition_start_sim_s=start_sim, step_entry_sim_s=entry_sim,
        reward_start_sim_s=reward_start_sim, action_request_sim_s=request_sim,
        action_publish_return_sim_s=publish_return_sim, transition_end_sim_s=end_sim,
        decision_gap_sim_s=entry_sim-start_sim,
        transition_elapsed_sim_s=end_sim-start_sim, reward_dt_s=reward_dt,
        unaccounted_reward_sim_s=(end_sim-start_sim)-reward_dt,
        outside_step_wall_s=entry_wall-previous_return_wall,
        step_wall_s=end_wall-entry_wall)
    reasons = []
    sim = [start_sim, entry_sim, reward_start_sim, request_sim, publish_return_sim, end_sim]
    if any(not isfinite(v) for v in values.values()):
        reasons.append('nonfinite_clock_or_duration')
    if any(b<a for a,b in zip(sim,sim[1:])):
        reasons.append('sampled_sim_clock_moved_backwards')
    if entry_wall<previous_return_wall or end_wall<entry_wall:
        reasons.append('monotonic_clock_moved_backwards')
    # Chỉ nguồn clock ngoài hợp đồng mới không hữu hạn: null, không tạo 0 giả.
    values = {key:value if isfinite(value) else None for key,value in values.items()}
    values.update(transition_timing_valid=not reasons,
                  transition_timing_status='valid' if not reasons else '; '.join(reasons))
    return values


def same_world_statistics_publishers(root_publishers, world_publishers, topics):
    """Chỉ dùng /stats nhanh khi discovery chứng minh đúng một world/server."""
    worlds = {t for t in topics if t.startswith('/world/') and t.endswith('/stats')}
    if worlds != {'/world/long_hall/stats'} or len(root_publishers) != 1 or len(world_publishers) != 1:
        return False
    root, world = root_publishers[0], world_publishers[0]
    return (bool(root.ctrl) and root.ctrl == world.ctrl
            and root.msg_type_name == world.msg_type_name == 'gz.msgs.WorldStatistics')


def residual_receipt_matches(receipt, physical, limit, request_wall):
    """ACK trả giá trị đã clamp của controller, không phải float32 phía actor."""
    try:
        stamp = float(receipt['received_wall_s'])
        values = np.asarray(receipt['values'],dtype=float)
        expected = np.clip(np.asarray(physical,dtype=float),-limit,limit)
        return bool(receipt['accepted'] is True and isfinite(stamp) and stamp >= request_wall
            and values.shape == expected.shape == (2,) and np.isfinite(values).all()
            and np.allclose(values,expected,atol=1e-8,rtol=0))
    except (KeyError,TypeError,ValueError):
        return False


class ObservationNotReady(RuntimeError):
    """Data may become valid after the executor processes queued callbacks."""


class RosWaitTimeout(RuntimeError):
    pass


class Bridge(Node):
    def __init__(self, context, name):
        super().__init__(name, context=context,
                         parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.data, self.received = {}, {}
        self.data_lock = Lock()
        self.control_timing_enabled = False
        self.control_timing = deque(maxlen=512)
        self.control_timing_dropped = 0
        self.reward_imu = self.reward_pose = None
        self.mission_max_cross_track = None
        self.state, self.reference, self.reference_hash = {}, None, None
        self.reference_points = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        for topic, kind, key, qos in [
            ('/imu/data', Imu, 'imu', qos_profile_sensor_data),
            ('/joint_states', JointState, 'joints', qos_profile_sensor_data),
            ('/odom', Odometry, 'odom', 1), ('/cmd_vel', Twist, 'cmd', 1),
            ('/wheel_torque_base', Float64MultiArray, 'base', 1),
            ('/wheel_torque_applied', Float64MultiArray, 'total', 1),
            ('/wheel_residual_applied', Float64MultiArray, 'residual', 1),
            ('/wheel_control_status', String, 'control_status', 1),
            ('/wheel_residual_receipt', String, 'residual_receipt', 1),
            ('/episode/simulation_lease_ack', String, 'simulation_lease_ack', 1),
        ]:
            self.create_subscription(kind, topic, lambda m, k=key: self.receive(k, m), qos)
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/episode/state', self.on_state, latch)
        self.create_subscription(PathMessage, '/episode/reference_path', self.on_path, latch)
        self.residual_pub = self.create_publisher(Float64MultiArray, '/wheel_torque_residual', 1)
        self.speed_scale_pub = self.create_publisher(Float64, '/wheel_speed_scale', 1)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        self.lease_pub = self.create_publisher(String, '/episode/simulation_lease', 1)
        self.navigator = ActionClient(self, NavigateToPose, '/navigate_to_pose')

    def receive(self, key, message):
        with self.data_lock:
            self.data[key], self.received[key] = message, monotonic()
            if key == 'control_status' and self.control_timing_enabled:
                if len(self.control_timing) == self.control_timing.maxlen:
                    self.control_timing_dropped += 1
                self.control_timing.append(json.loads(message.data))
            if key == 'imu' and getattr(self, 'reward_imu', None) is not None:
                q, a, w = message.orientation, message.linear_acceleration, message.angular_velocity
                quaternion, raw, gyro = [q.x,q.y,q.z,q.w], [a.x,a.y,a.z], [w.x,w.y,w.z]
                try:
                    acceleration, _, _ = imu_features(raw, quaternion)
                    if not np.isfinite(gyro).all():
                        raise ValueError('Nonfinite IMU gyro')
                    stamp = message.header.stamp.sec+message.header.stamp.nanosec*1e-9
                    self.reward_imu.append(stamp, acceleration, dict(
                        raw_acceleration=raw, quaternion=quaternion, gyro=gyro))
                except ValueError as exc:
                    self.reward_imu.fault = str(exc)

    def configure_reward_samples(self, settings):
        self.reward_imu = TimedSamples(settings['imu_max_gap_s'], settings['cutoff_hz'],
            expected_period=settings.get('imu_period_s',.02))
        self.reward_pose = TimedSamples(settings['pose_max_gap_s'], strict_duplicates=False)
        self.reward_pose_timer = self.create_timer(.005, self.collect_reward_pose,
            clock=Clock(clock_type=ClockType.STEADY_TIME))

    def collect_reward_pose(self):
        if self.reference is None:
            return
        try:
            transform = self.tf.lookup_transform('map', 'base_footprint', Time())
        except TransformException:
            return  # consume() sẽ phát hiện thiếu pose, không tạo số thay thế.
        stamp = Time.from_msg(transform.header.stamp).nanoseconds*1e-9
        with self.data_lock:
            previous = self.reward_pose.last_received
            if previous is not None and stamp == previous[0]:
                return  # Polling TF lặp lại không phải một mẫu nguồn mới.
        p, q = transform.transform.translation, transform.transform.rotation
        norm = np.linalg.norm([q.x,q.y,q.z,q.w])
        if not isfinite(norm) or norm < 1e-6:
            with self.data_lock:
                self.reward_pose.fault = 'Invalid map/base quaternion'
            return
        x,y,z,w = np.asarray([q.x,q.y,q.z,q.w])/norm
        yaw = atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        points = self.reference_points
        error, heading, progress, remaining = path_features(p.x,p.y,yaw,points)
        with self.data_lock:
            self.reward_pose.append(stamp,[error,heading],dict(
                x=p.x,y=p.y,yaw=yaw,progress=progress,remaining=remaining,
                episode_state=self.state.get('state')))
            if self.state.get('state') == 'FOLLOWING':
                self.mission_max_cross_track = max(self.mission_max_cross_track or 0.,abs(error))

    def prepare_reward_reset(self, start, *, commit):
        # The steady-time TF timer and IMU subscription fill these buffers.
        # Validate both before consuming either so a failed probe can retry.
        if hasattr(self, 'collect_reward_pose'):
            self.collect_reward_pose()
        with self.data_lock:
            for source, samples in [('IMU', self.reward_imu), ('AMCL TF', self.reward_pose)]:
                try:
                    samples.reset_boundary_sample(start)
                except SensorWindowError as exc:
                    raise SensorWindowError(f'{source}: {exc}') from exc
            if commit:
                self.reward_imu.reset(start)
                self.reward_pose.reset(start)

    def reward_samples_ready(self, end):
        self.collect_reward_pose()
        with self.data_lock:
            return self.reward_imu.ready(end) and self.reward_pose.ready(end)

    def take_reward_samples(self, start, end):
        self.collect_reward_pose()
        with self.data_lock:
            try:
                imu = self.reward_imu.consume(start,end)
            except SensorWindowError as exc:
                raise SensorWindowError(f'IMU: {exc}') from exc
            try:
                pose = self.reward_pose.consume(start,end)
            except SensorWindowError as exc:
                raise SensorWindowError(f'AMCL TF: {exc}') from exc
        return dict(covered_s=end-start,imu_squared_s=imu['squared_integral'],
                    pose_squared_s=pose['squared_integral']), dict(imu=imu,pose=pose)

    def take_control_timing(self, start, end):
        """Chẩn đoán 50 Hz trong (start,end], không gọi là đo mô-men thực."""
        rows = []
        with self.data_lock:
            while self.control_timing and self.control_timing[0]['stamp_s'] <= end+1e-9:
                row = self.control_timing.popleft()
                if row['stamp_s'] > start+1e-9:
                    rows.append(row)
            dropped, self.control_timing_dropped = self.control_timing_dropped, 0
        return rows, dropped

    def snapshot(self):
        with self.data_lock:
            return self.data.copy(), self.received.copy(), self.reference, self.reference_hash, self.state.copy()

    def on_state(self, message):
        with self.data_lock:
            self.state = json.loads(message.data)

    def on_path(self, message):
        # Canonical geometry avoids transport-dependent CDR padding bytes.
        geometry = [message.header.frame_id, [
            [p.header.frame_id, p.pose.position.x, p.pose.position.y, p.pose.position.z,
             p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w]
            for p in message.poses]]
        digest = hashlib.sha256(json.dumps(geometry, separators=(',', ':')).encode()).hexdigest()
        if self.reference_hash is not None and digest != self.reference_hash:
            raise RuntimeError('Reference path changed within the RL episode')
        with self.data_lock:
            self.reference, self.reference_hash = message, digest
            self.reference_points = [(v.pose.position.x,v.pose.position.y) for v in message.poses]

    def command(self, values):
        self.residual_pub.publish(Float64MultiArray(data=[float(v) for v in values]))

    def command_speed_scale(self, scale):
        self.speed_scale_pub.publish(Float64(data=float(scale)))


class NinoResidualEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, config, map_path, run_dir, residual_enabled=True):
        super().__init__()
        self.cfg = dict(config['environment'])
        self.cfg.setdefault('startup_progress_timeout', 15.0)
        self.cfg.setdefault('startup_attempts', 3)
        for key in ('reference_path_file','effort_drive_config','nav2_params_file'):
            if self.cfg.get(key) and not Path(self.cfg[key]).is_absolute():
                self.cfg[key] = str((Path(__file__).resolve().parents[1]/self.cfg[key]).resolve())
        self.weights = dict(config['reward'])
        self.sensor_processing = config.get('sensor_processing')
        if self.weights.get('version') in INTEGRATED_REWARD_VERSIONS:
            if not self.cfg.get('synchronous_steps') or self.sensor_processing is None:
                raise ValueError('Integrated reward requires synchronous_steps and sensor_processing')
            for key in ('cross_track_ref_m','heading_ref_rad','ay_ref_m_s2','az_ref_m_s2'):
                if not isfinite(self.weights[key]) or self.weights[key] <= 0:
                    raise ValueError(f'{key} must be finite and positive')
            if self.weights.get('version') == 'integrated_tracking_vibration_v3':
                for key in ('pbrs_ct', 'speed_hold', 'clip_penalty'):
                    if key in self.weights and (not isfinite(self.weights[key]) or self.weights[key] < 0):
                        raise ValueError(f'{key} must be finite and non-negative')
        self.map_path = Path(map_path).expanduser().resolve()
        if not self.map_path.is_file():
            raise ValueError(f'Map not found: {self.map_path}')
        for name in ('residual_limit', 'step_seconds', 'max_episode_seconds', 'sensor_timeout',
                     'startup_timeout', 'startup_progress_timeout', 'max_path_deviation'):
            if not np.isfinite(self.cfg[name]) or self.cfg[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not isinstance(self.cfg['startup_attempts'], int) or self.cfg['startup_attempts'] < 1:
            raise ValueError('startup_attempts must be a positive integer')
        if self.cfg['residual_limit'] > 0.3:
            raise ValueError('First-stage residual_limit must be <= 0.3 N.m')
        self.action_mode = self.cfg.get('action_mode', 'direct')
        if self.action_mode not in ('direct', 'common_diff_gated', 'speed_diff_gated'):
            raise ValueError(f'Unknown action_mode: {self.action_mode}')
        if self.action_mode == 'common_diff_gated':
            self.common_limit = float(self.cfg.get('common_residual_limit', self.cfg['residual_limit']))
            self.diff_limit = float(self.cfg.get('diff_residual_limit', 0.5*self.cfg['residual_limit']))
            self.min_speed_scale = None
            if (not isfinite(self.common_limit) or not 0 < self.common_limit <= self.cfg['residual_limit']
                    or not isfinite(self.diff_limit) or not 0 <= self.diff_limit <= self.cfg['residual_limit']):
                raise ValueError('common_residual_limit and diff_residual_limit must be within residual_limit')
            self.asymmetric_gate = AsymmetricGate(**self.cfg.get('asymmetric_gate', {}))
        elif self.action_mode == 'speed_diff_gated':
            self.common_limit = None
            self.min_speed_scale = float(self.cfg.get('min_speed_scale', 0.65))
            self.diff_limit = float(self.cfg.get('diff_residual_limit', self.cfg['residual_limit']))
            if (not isfinite(self.min_speed_scale) or not 0.0 < self.min_speed_scale <= 1.0
                    or not isfinite(self.diff_limit) or not 0.0 <= self.diff_limit <= self.cfg['residual_limit']):
                raise ValueError('min_speed_scale must be in (0, 1] and diff_residual_limit within residual_limit')
            self.asymmetric_gate = AsymmetricGate(**self.cfg.get('asymmetric_gate', {}))
        else:
            self.common_limit = self.diff_limit = self.min_speed_scale = None
            self.asymmetric_gate = None
        gate_override = self.cfg.get('gate_override')
        if gate_override is not None:
            gate_override = float(gate_override)
            if not isfinite(gate_override) or not 0.0 <= gate_override <= 1.0:
                raise ValueError('gate_override must be in [0, 1]')
        self.gate_override = gate_override
        self.include_remaining = bool(self.cfg.get('include_remaining', True))
        self.include_eso_disturbance = bool(self.cfg.get('include_eso_disturbance', False))
        self.eso_disturbance_scale = float(self.cfg.get('eso_disturbance_scale', 1.5))
        if not isfinite(self.eso_disturbance_scale) or self.eso_disturbance_scale <= 0.0:
            raise ValueError('eso_disturbance_scale must be finite and positive')
        self.include_body_eso_disturbance = bool(self.cfg.get('include_body_eso_disturbance', False))
        self.eso_body_linear_scale = float(self.cfg.get('eso_body_linear_scale', 2.5))
        self.eso_body_yaw_scale = float(self.cfg.get('eso_body_yaw_scale', 2.0))
        self.include_body_vel_error = bool(self.cfg.get('include_body_vel_error', False))
        self.include_base_sat_ratio = bool(self.cfg.get('include_base_sat_ratio', False))
        self.base_torque_limit = float(self.cfg.get('base_torque_limit', 2.0))
        for name, val in (
            ('eso_body_linear_scale', self.eso_body_linear_scale),
            ('eso_body_yaw_scale', self.eso_body_yaw_scale),
            ('base_torque_limit', self.base_torque_limit),
        ):
            if not isfinite(val) or val <= 0.0:
                raise ValueError(f'{name} must be finite and positive')
        self.use_filtered_imu_obs = bool(self.cfg.get('use_filtered_imu_obs', False))
        self.action_ema_alpha = float(self.cfg.get('action_ema_alpha', 1.0))
        if not isfinite(self.action_ema_alpha) or not 0.0 < self.action_ema_alpha <= 1.0:
            raise ValueError('action_ema_alpha must be in (0, 1]')
        alpha0_key = (
            'action_ema_alpha_speed'
            if self.action_mode == 'speed_diff_gated' and 'action_ema_alpha_speed' in self.cfg
            else 'action_ema_alpha_common'
        )
        alpha0 = float(self.cfg.get(alpha0_key, self.action_ema_alpha))
        alpha1 = float(self.cfg.get('action_ema_alpha_diff', self.action_ema_alpha))
        for name, val in ((alpha0_key, alpha0), ('action_ema_alpha_diff', alpha1)):
            if not isfinite(val) or not 0.0 < val <= 1.0:
                raise ValueError(f'{name} must be in (0, 1]')
        self.action_ema_alphas = np.array([alpha0, alpha1], dtype=np.float32)
        self.history_steps = int(self.cfg.get('history_steps', 1))
        if self.history_steps < 1:
            raise ValueError('history_steps must be a positive integer')
        self.frame_names, self.observation_names = observation_names_for_config(self.cfg)
        self.obs_history = (ObservationHistory(len(self.frame_names), self.history_steps)
                            if self.history_steps > 1 else None)
        self._last_frame_obs = None
        worlds = self.cfg.get('worlds')
        if worlds is not None:
            if not isinstance(worlds, list) or not worlds or not all(isinstance(w, str) and w for w in worlds):
                raise ValueError('environment.worlds must be a non-empty list of world filenames')
            self.worlds = list(worlds)
        else:
            self.worlds = [self.cfg.get('world', 'long_hall.sdf')]
        self.current_world = self.worlds[0]
        self.episode_slot = -1
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.guard = ResourceGuard(self.run_dir, self.cfg.get("resource_guard")) if (
            self.cfg.get("benchmark_controller") or self.cfg.get('synchronous_steps')) else None
        self.residual_enabled = residual_enabled
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (len(self.observation_names),), dtype=np.float32)
        self.context = Context()
        rclpy.init(context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor_thread = None
        self.executor_error = None
        self.bridge = None
        self.children = []
        self.log_handles = []
        self.goal_handle = self.result_future = None
        self.closed = self.finished = False
        self.episode_index = 0
        self.records = None
        self.telemetry = None
        self.telemetry_lock = Lock()
        self.telemetry_last = None
        self.last_action = np.zeros(2, dtype=np.float32)
        self.sync_transport = None
        self.sync_stats_lock = Lock()
        self.sync_command_lock = Lock()
        self.sync_stats = None
        self.sync_stats_topic = '/world/long_hall/stats'
        self.sync_lease = None
        self.sync_physical = None
        self.sync_speed_scale = None
        self.previous_cross_track = 0.0
        self.sync_sequence = 0
        self.sync_heartbeat_thread = None
        self.sync_heartbeat_error = None
        self.sync_last_heartbeat_wall = None

    def _sync_heartbeat(self):
        """Lease không chạy vật lý; chỉ keepalive action trong cửa sổ đang step."""
        with self.sync_command_lock:
            if self.sync_lease is not None:
                self.bridge.lease_pub.publish(String(data=json.dumps(self.sync_lease)))
                self.sync_last_heartbeat_wall = monotonic()
            sync_speed_scale = getattr(self, 'sync_speed_scale', None)
            if sync_speed_scale is not None and hasattr(self.bridge, 'command_speed_scale'):
                scale = sync_speed_scale if self.bridge.state.get('state') == 'FOLLOWING' else 1.0
                self.bridge.command_speed_scale(scale)
            if self.sync_physical is not None:
                values = self.sync_physical if self.bridge.state.get('state') == 'FOLLOWING' else (0., 0.)
                self.bridge.command(values)

    def _run_sync_heartbeat(self):
        try:
            while not self.sync_heartbeat_stop.wait(.02):
                self._sync_heartbeat()
        except Exception as exc:
            self.sync_heartbeat_error = exc

    def _sync_world_control(self, **fields):
        from ros_gz_interfaces.srv import ControlWorld
        request = ControlWorld.Request()
        for key, value in fields.items():
            setattr(request.world_control, key, value)
        # ROS async qua bridge riêng: không block GIL của callback transport.
        reply = self._result(self.sync_control.call_async(request), timeout=2.)
        if not reply.success:
            raise InfrastructureFault(f'Gazebo world-control request failed: {fields}')

    def _sync_physics_snapshot(self):
        with self.sync_stats_lock:
            return dict(self.sync_stats) if self.sync_stats is not None else None

    def _sync_set_phase(self, phase, sim_s, timeout=.5):
        with self.sync_command_lock:
            self.sync_sequence += 1
            self.sync_lease = dict(phase=phase, sim_s=sim_s,
                sequence=self.sync_sequence, episode_id=self.bridge.state['episode_id'])
        self._sync_heartbeat()

        def acknowledged():
            data, *_ = self.bridge.snapshot()
            ack = data.get('simulation_lease_ack')
            return ack is not None and json.loads(ack.data) == self.sync_lease

        self._wait(acknowledged, timeout=timeout)

    def _sync_pause_barrier(self, expected_iteration=None):
        """Boolean service reply chỉ nhận request; stats mới xác nhận hoàn tất."""
        def paused():
            stats = self._sync_physics_snapshot()
            return (stats is not None and stats['paused']
                    and (expected_iteration is None or stats['iterations'] >= expected_iteration)
                    and abs(self.bridge.get_clock().now().nanoseconds*1e-9-stats['sim_s']) < 1e-8)
        self._wait(paused, timeout=3.)
        stats = self._sync_physics_snapshot()
        if expected_iteration is not None and stats['iterations'] != expected_iteration:
            raise InfrastructureFault('Gazebo advanced beyond the requested transition')
        with self.sync_command_lock:
            self.sync_physical = None
            self.sync_speed_scale = None
        # EpisodeManager runs on its own single-threaded executor and waits for
        # /clock to reach anchor before acknowledging 'paused'; 0.5s is too tight
        # under brief WSL2/Nav2 bringup CPU spikes.
        self._sync_set_phase('paused', stats['sim_s'], timeout=2.0)
        self.sync_boundary = stats
        return stats

    def _sync_setup(self):
        from ament_index_python.packages import get_package_share_directory
        from xml.etree import ElementTree
        from gz.transport13 import Node as TransportNode
        from gz.msgs10.world_stats_pb2 import WorldStatistics
        from ros_gz_interfaces.srv import ControlWorld
        os.environ.setdefault('GZ_IP', '127.0.0.1')
        active_world = getattr(self, 'current_world', None) or self.cfg.get('world', 'long_hall.sdf')
        sdf = (Path(get_package_share_directory('nino_description'))/'worlds'/active_world)
        physics_dt = float(ElementTree.parse(sdf).findtext('world/physics/max_step_size'))
        self.sync_iterations = round(self.cfg['step_seconds']/physics_dt)
        if self.sync_iterations < 1 or abs(self.sync_iterations*physics_dt-self.cfg['step_seconds']) > 1e-9:
            raise ValueError('step_seconds must be an integer number of physics iterations')
        self.sync_transport = TransportNode()
        transport = self.sync_transport
        self.sync_sequence = 0

        def receive_stats(message, topic):
            with self.sync_stats_lock:
                if self.sync_transport is not transport:
                    return  # Callback muộn của world/episode cũ.
                if topic != self.sync_stats_topic:
                    return
                self.sync_stats = dict(paused=message.paused, iterations=message.iterations,
                    sim_s=message.sim_time.sec+message.sim_time.nsec*1e-9,
                    received_wall_s=monotonic())

        self.sync_stats_topic = '/world/long_hall/stats'
        self.sync_transport.subscribe(WorldStatistics, '/world/long_hall/stats',
            lambda message: receive_stats(message, '/world/long_hall/stats'))
        self._start('simulation_control_bridge', ['ros2', 'run', 'ros_gz_bridge',
            'parameter_bridge', '/world/long_hall/control@ros_gz_interfaces/srv/ControlWorld',
            '--ros-args', '-r', '__node:=rl_world_control_bridge'])
        self.sync_control = self.bridge.create_client(ControlWorld, '/world/long_hall/control')
        self._service_ready(self.sync_control)
        self.sync_heartbeat_error = self.sync_last_heartbeat_wall = None
        self.sync_heartbeat_stop = Event()
        self.sync_heartbeat_thread = Thread(target=self._run_sync_heartbeat,
                                            name='nino-simulation-heartbeat', daemon=True)
        self.sync_heartbeat_thread.start()
        self._wait(lambda: self._sync_physics_snapshot() is not None, timeout=3.)
        # Gazebo Sim 8 giới hạn world/stats ở 10 Hz, còn /stats không throttle.
        # Giữ nguyên nội dung proof paused/iterations/clock, chỉ giảm độ trễ nhận.
        if self.cfg.get('sync_fast_statistics', True) and self._sync_root_stats_owned():
            with self.sync_stats_lock:
                self.sync_stats_topic = '/stats'
                self.sync_stats = None
            self.sync_transport.subscribe(WorldStatistics, '/stats',
                lambda message: receive_stats(message, '/stats'))
            self._wait(lambda: self._sync_physics_snapshot() is not None, timeout=3.)

    def _sync_root_stats_owned(self):
        root, _ = self.sync_transport.topic_info('/stats')
        world, _ = self.sync_transport.topic_info('/world/long_hall/stats')
        return same_world_statistics_publishers(root, world, self.sync_transport.topic_list())

    def _sync_start(self):
        self._sync_world_control(pause=True)
        self._sync_pause_barrier()
        self.bridge.control_timing_enabled = True

    def _wait_reward_reset(self, boundary=None, *, commit):
        start = None
        last_error = None

        def ready():
            nonlocal start, last_error
            if self.result_future.done():
                raise InfrastructureFault('Navigation ended before the reward start boundary was ready')
            start = (self.bridge.get_clock().now().nanoseconds*1e-9
                     if boundary is None else boundary)
            try:
                self.bridge.prepare_reward_reset(start, commit=commit)
            except SensorWindowError as exc:
                last_error = exc
                return False
            return True

        try:
            self._wait(ready, timeout=self.cfg['sensor_timeout'])
        except RosWaitTimeout as exc:
            raise SensorWindowError(f'{last_error}; {exc}') from exc
        return start

    def _start_synchronous_episode(self, use_reward_samples):
        if use_reward_samples:
            self._wait_reward_reset(commit=False)
        self._sync_start()
        start = self.sync_boundary['sim_s']
        if use_reward_samples:
            try:
                self._wait_reward_reset(start, commit=True)
            except SensorWindowError as exc:
                # A pause can land between source samples. Let sensors produce
                # new data for one bounded interval before the first SAC step.
                print(f'Reward reset at pause needs another sensor interval: {exc}', flush=True)
                self._sync_set_phase('stepping', start)
                start = self._sync_advance()['sim_s']
                self._wait_reward_reset(start, commit=True)
        return start

    def _sync_prepare_action(self, physical, speed_scale=None):
        if getattr(self,'sync_stats_topic',None) == '/stats' and not self._sync_root_stats_owned():
            raise InfrastructureFault('Fast statistics publisher ownership changed')
        stats = self._sync_physics_snapshot()
        clock = self.bridge.get_clock().now().nanoseconds*1e-9
        if (stats is None or not stats['paused'] or stats['iterations'] != self.sync_boundary['iterations']
                or abs(clock-self.sync_boundary['sim_s']) > 1e-8):
            raise InfrastructureFault('Simulation moved outside env.step')
        # Vật lý và lease vẫn paused khi đợi truyền/nhận action. Ngân sách
        # giao tiếp không phải thời hạn watchdog của lệnh tại controller.
        budget = float(self.cfg['sensor_timeout'])
        freshness = self.controller_residual_timeout
        if not isfinite(budget) or budget <= 0:
            raise InfrastructureFault('Invalid action acknowledgement wait budget')
        with self.sync_command_lock:
            self.sync_physical = np.asarray(physical).copy()
            self.sync_speed_scale = None if speed_scale is None else float(speed_scale)
        request_wall = monotonic()
        deadline = request_wall+budget
        if speed_scale is not None and hasattr(self.bridge, 'command_speed_scale'):
            self.bridge.command_speed_scale(speed_scale)
        self.bridge.command(physical)
        limit = getattr(self,'controller_residual_limit',self.cfg['residual_limit'])

        def received():
            if not self.residual_enabled:
                return True
            if self.bridge.state.get('state') != 'FOLLOWING':
                return True  # STOPPING/terminal không được nhận residual.
            data, *_ = self.bridge.snapshot()
            receipt = data.get('residual_receipt')
            if receipt is None:
                return False
            try:
                receipt = json.loads(receipt.data)
                age = monotonic()-float(receipt['received_wall_s'])
                return (0 <= age <= freshness
                        and residual_receipt_matches(receipt,physical,limit,request_wall))
            except (ValueError,TypeError,KeyError):
                return False

        def remaining():
            seconds = deadline-monotonic()
            if seconds <= 0:
                raise RosWaitTimeout(f'Action acknowledgement deadline; see {self.session_dir}')
            return seconds

        try:
            while True:
                # Keepalive 20 ms đã publish cùng action; không thêm vòng gửi
                # 500 Hz vào hàng đợi DDS trong khi chờ ACK.
                self._wait(received, timeout=remaining())
                self._sync_set_phase('stepping', clock, timeout=min(.5,remaining()))
                if received():
                    remaining()
                    break
                # Handshake lease có thể tốn wall time. ACK quá cũ không được
                # dùng để chạy physics; quay về paused và đợi ACK mới có hạn.
                self._sync_set_phase('paused', clock, timeout=min(.5,remaining()))
        except RosWaitTimeout:
            # Giữ chẩn đoán trước khi caller cleanup/destroy bridge.
            data, _, _, _, state = self.bridge.snapshot()
            evidence = dict(request_wall_s=request_wall,observed_wall_s=monotonic(),
                deadline_wall_s=deadline,wait_budget_wall_s=budget,
                residual_freshness_wall_s=freshness,lease=getattr(self,'sync_lease',None),
                requested_residual=np.asarray(physical,dtype=float).tolist(),
                controller_residual_limit=limit,
                expected_receipt=np.clip(np.asarray(physical,dtype=float),-limit,limit).tolist(),
                episode_state=state,physics=self._sync_physics_snapshot(),
                last_heartbeat_publish_wall_s=getattr(self,'sync_last_heartbeat_wall',None))
            for key in ('residual_receipt','control_status','simulation_lease_ack'):
                message = data.get(key)
                try:evidence[key]=json.loads(message.data) if message is not None else None
                except (ValueError,AttributeError):evidence[key]=repr(message)
            try:
                with (self.session_dir/'residual_ack_timeout.json').open('x') as stream:
                    json.dump(evidence,stream,indent=2)
            except OSError:
                pass  # Không để lỗi ghi chẩn đoán ngăn cleanup an toàn.
            raise
        return request_wall

    def _sync_advance(self):
        expected = self.sync_boundary['iterations']+self.sync_iterations
        self._sync_world_control(pause=True, multi_step=self.sync_iterations)
        boundary = self._sync_pause_barrier(expected)
        return boundary

    def _start(self, name, command):
        stream = (self.session_dir/(name+'.log')).open('w')
        self.log_handles.append(stream)
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append(child)

    def _wait(self, predicate, timeout=None, residual=None, speed_scale=None):
        deadline = monotonic()+(timeout or self.cfg['startup_timeout'])
        while not predicate():
            if getattr(self, "guard", None) is not None: self.guard.check()
            if monotonic() > deadline:
                # Callback có thể đến sau phép kiểm tra ở đầu vòng lặp nhưng
                # trước khi kiểm tra deadline. Kiểm tra lại, không bỏ ACK mới.
                if predicate():
                    return
                raise RosWaitTimeout(f'ROS timeout; see {self.session_dir}')
            if any(c.poll() is not None for c in self.children):
                raise RuntimeError(f'Simulation/navigation process exited; see {self.session_dir}')
            if getattr(self, 'executor_error', None) is not None:
                raise InfrastructureFault(f'ROS callback failed: {self.executor_error}')
            if getattr(self, 'sync_heartbeat_error', None) is not None:
                raise InfrastructureFault(f'Simulation heartbeat publisher failed: {self.sync_heartbeat_error}')
            if speed_scale is not None and hasattr(self.bridge, 'command_speed_scale'):
                scale = speed_scale if self.bridge.state.get('state') == 'FOLLOWING' else 1.0
                self.bridge.command_speed_scale(scale)
            if residual is not None:
                values = residual if self.bridge.state.get('state') == 'FOLLOWING' else (0.0, 0.0)
                self.bridge.command(values)
            if getattr(self, 'executor_thread', None) is not None:
                sleep(0.002)  # ROS callbacks continue while Torch computes.
            else:
                self.executor.spin_once(timeout_sec=0.02)

    def _spin_ros(self):
        try:
            self.executor.spin()
        except Exception as exc:
            self.executor_error = exc

    def _result(self, future, timeout=None):
        self._wait(future.done, timeout)
        return future.result()

    def _service_ready(self, service):
        self._wait(service.service_is_ready)

    def _renew_ros_context(self):
        # A new node on the old participant can inherit stale DDS graph
        # entries. Cleanup has already stopped/joined callbacks and destroyed
        # the old node. Replace the participant, not the learned policy.
        self.executor.shutdown()
        if self.context.ok():
            self.context.shutdown()
        self.context = Context()
        rclpy.init(context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)

    def _wait_clear_graph(self):
        try:
            self._wait(lambda: self.bridge.count_publishers('/clock') == 0
                       and self.bridge.count_publishers('/cmd_vel') == 0,
                       timeout=self.cfg['startup_progress_timeout'])
        except RosWaitTimeout as exc:
            counts = {topic: self.bridge.count_publishers(topic)
                      for topic in ('/clock', '/cmd_vel')}
            raise StartupFault(f'ROS graph still has publishers {counts}; '
                               'no simulation was started and no external nodes were stopped; '
                               f'see {self.session_dir}') from exc

    def _wait_active(self, names):
        from lifecycle_msgs.srv import GetState
        deadline = monotonic()+self.cfg['startup_timeout']
        stall_limit = self.cfg.get('startup_progress_timeout', 15.0)
        for name in names:
            client = self.bridge.create_client(GetState, '/'+name+'/get_state')
            last_state, last_change = None, monotonic()
            description = 'service unavailable'
            try:
                while True:
                    now = monotonic()
                    if now >= deadline or now-last_change >= stall_limit:
                        raise StartupFault(f'/{name} did not activate: {description}; '
                                           f'see {self.session_dir}/navigation.log')
                    if client.service_is_ready():
                        future = client.call_async(GetState.Request())
                        try:
                            reply = self._result(future, timeout=min(2.0, deadline-now))
                        except RosWaitTimeout:
                            future.cancel()
                            self.bridge.destroy_client(client)
                            client = self.bridge.create_client(GetState, '/'+name+'/get_state')
                            description = 'get_state response timed out'
                            continue
                        state = reply.current_state
                        description = f'{state.label} (id={state.id})'
                        if state.id == 3:
                            break
                        if state.id != last_state:
                            last_state, last_change = state.id, monotonic()
                    start = monotonic()
                    self._wait(lambda: monotonic()-start >= 0.2)
            finally:
                self.bridge.destroy_client(client)

    def _report_startup_retry(self, attempt, attempts, reason):
        event = dict(attempt=attempt, max_attempts=attempts, reason=reason,
                     session=str(self.session_dir), goal_submitted=False)
        with (self.run_dir/'startup_recovery.jsonl').open('a') as stream:
            stream.write(json.dumps(event)+'\n')
        print(f'Startup {attempt}/{attempts} failed before navigation: {reason}', flush=True)
        if attempt < attempts:
            print('Restarting owned simulation/Nav2; policy/replay are kept, no reward added.', flush=True)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seed_label = seed
        self.episode_slot = getattr(self, 'episode_slot', -1)+1
        worlds = getattr(self, 'worlds', None)
        if worlds:
            self.current_world = worlds[self.episode_slot % len(worlds)]
        return retry_startup(self._reset_once, self.cfg.get('startup_attempts', 3),
                             self._report_startup_retry)

    def _pre_goal_tf_fresh(self):
        try:
            transform = self.bridge.tf.lookup_transform('map', 'base_footprint', Time())
        except TransformException:
            return False
        now_s = self.bridge.get_clock().now().nanoseconds*1e-9
        stamp_s = Time.from_msg(transform.header.stamp).nanoseconds*1e-9
        age = now_s-stamp_s
        processing = getattr(self, 'sensor_processing', None)
        if processing is not None:
            if not -1e-9 <= age <= float(processing['pose_max_gap_s'])+1e-9:
                return False
            reward_imu = getattr(self.bridge, 'reward_imu', None)
            if reward_imu is not None:
                try:
                    with self.bridge.data_lock:
                        reward_imu.reset_boundary_sample(now_s)
                except SensorWindowError:
                    return False
            return True
        return -0.1 <= age <= self.cfg['sensor_timeout']

    def _before_goal(self):
        """Optional demo gate; training submits the goal immediately."""
        pass

    def _reset_once(self):
        if self.closed:
            raise RuntimeError('Environment is closed')
        # Chỉ trạng thái chẩn đoán; mỗi startup attempt bỏ mốc episode cũ.
        self._transition_start_sim = None
        self._previous_step_return_wall = None
        self._timing_episode_step = 0
        self._cleanup()
        self._renew_ros_context()
        self.episode_index += 1
        self.session_dir = self.run_dir/f'episode_{self.episode_index:05d}_{datetime.now().strftime("%H%M%S_%f")}'
        self.session_dir.mkdir()
        self.bridge = Bridge(self.context, f'nino_rl_env_{self.episode_index}')
        if getattr(self, 'sensor_processing', None) is not None:
            self.bridge.configure_reward_samples(self.sensor_processing)
        self.executor.add_node(self.bridge)
        self.executor_error = None
        self.executor_thread = Thread(target=self._spin_ros, name='nino-rl-ros', daemon=True)
        self.executor_thread.start()
        goal_submitted = False
        startup_stage = 'ROS graph discovery'
        try:
            # Discover other sessions before creating any process of our own.
            start = monotonic()
            self._wait(lambda: monotonic()-start > 2.0)
            # DDS discovery can retain a just-stopped publisher briefly. Wait
            # for disposal announcements instead of calling it another live
            # simulation immediately after a reset. Never kill external nodes.
            self._wait_clear_graph()
            simulation = ['ros2', 'launch', 'nino_description', 'sim.launch.py',
                        'headless:='+str(self.cfg['headless']).lower(),
                        'enable_residual:='+str(self.residual_enabled).lower()]
            active_world = getattr(self, 'current_world', None) or self.cfg.get('world')
            if active_world:
                simulation.append('world:='+active_world)
            if self.cfg.get('effort_drive_config'):
                simulation.append('effort_drive_config:='+self.cfg['effort_drive_config'])
            if self.cfg.get('urdf_file'):
                simulation.append('urdf_file:='+str(self.cfg['urdf_file']))
            self._start('simulation', simulation)
            startup_stage = 'simulation odometry/IMU'
            self._wait(lambda: 'odom' in self.bridge.data and 'imu' in self.bridge.data)
            if self.cfg.get('synchronous_steps'):
                startup_stage = 'synchronous simulation control bridge'
                self._sync_setup()
            # Let control/bridge discovery settle before lifecycle bringup.
            settle = monotonic()
            self._wait(lambda: monotonic()-settle > 2.0)
            navigation = ['ros2', 'launch', 'nino_navigation', 'navigation.launch.py',
                        'rviz:=false', 'fixed_path:=true', 'map:='+str(self.map_path),
                        'max_path_deviation:='+str(self.cfg['max_path_deviation'])]
            if self.cfg.get('synchronous_steps'):
                navigation.append('synchronous_simulation:=true')
            for key, argument in [('nav2_params_file', 'params_file'),
                                  ('reference_path_file', 'reference_path_file')]:
                if self.cfg.get(key):
                    navigation.append(argument+':='+self.cfg[key])
            self._start('navigation', navigation)
            # AMCL subscribes before activation and can discard an early pose.
            self._wait_active(('map_server', 'amcl'))
            startup_stage = 'AMCL /initialpose subscriber discovery'
            self._wait(lambda: self.bridge.pose_pub.get_subscription_count() > 0)
            initial = PoseWithCovarianceStamped()
            initial.header.frame_id = 'map'
            initial.pose.pose.orientation.w = 1.0
            initial.pose.covariance[0] = initial.pose.covariance[7] = 0.01
            initial.pose.covariance[35] = 0.01
            self.bridge.pose_pub.publish(initial)
            # Wait for all needed lifecycle nodes, rather than only discovery.
            self._wait_active(('controller_server', 'planner_server', 'velocity_smoother', 'collision_monitor'))
            startup_stage = 'effort_drive residual parameter service'
            params = self.bridge.create_client(GetParameters, '/effort_drive/get_parameters')
            self._service_ready(params)
            request = GetParameters.Request(names=['enable_residual', 'max_residual_torque',
                                                  'residual_timeout'])
            values = self._result(params.call_async(request)).values
            self.controller_residual_limit = float(values[1].double_value)
            self.controller_residual_timeout = float(values[2].double_value)
            if (values[0].bool_value != self.residual_enabled
                    or not isfinite(self.controller_residual_limit)
                    or not isfinite(self.controller_residual_timeout)
                    or self.controller_residual_timeout <= 0
                    or self.controller_residual_limit < self.cfg['residual_limit']):
                raise RuntimeError('Residual control configuration mismatch')
            if self.cfg.get('benchmark_controller'):
                expected = self.cfg['benchmark_controller']
                request = GetParameters.Request(names=list(expected))
                values = self._result(params.call_async(request)).values
                for (key, value), actual in zip(expected.items(), values):
                    if actual.type != 3 or abs(actual.double_value-value) > 1e-12:
                        raise RuntimeError(f'Controller parameter mismatch: {key}')
                self._wait(lambda: self.bridge.count_publishers('/wheel_effort_controller/commands') == 1)
                self._wait(lambda: self.bridge.count_publishers('/wheel_torque_commands') == 0)
                self._wait(lambda: 'control_status' in self.bridge.data)
            startup_stage = 'EpisodeManager action/state discovery'
            self._wait(lambda: self.bridge.navigator.server_is_ready()
                       and self.bridge.state.get('state') == 'IDLE')
            if self.cfg.get('synchronous_steps'):
                startup_stage = 'EpisodeManager simulation lease discovery'
                self._wait(lambda: self.bridge.lease_pub.get_subscription_count() == 1
                           and self.bridge.count_publishers('/episode/simulation_lease_ack') == 1)
            startup_stage = 'map to base_footprint transform'
            self._wait(lambda: self.bridge.tf.can_transform('map', 'base_footprint', Time()))
            # The manager has its own TF buffer; readiness in this node does not
            # imply that its buffer has received the same transforms yet.
            ready = self.bridge.create_client(Trigger, '/episode/ready')
            startup_stage = 'EpisodeManager readiness'
            self._service_ready(ready)
            deadline = monotonic()+self.cfg['startup_timeout']

            def wait_ready_and_fresh():
                nonlocal startup_stage
                startup_stage = 'EpisodeManager readiness'
                consecutive = 0
                while consecutive < 3:
                    reply = self._result(ready.call_async(Trigger.Request()))
                    consecutive = consecutive+1 if reply.success else 0
                    if monotonic() > deadline:
                        raise StartupFault(f'EpisodeManager not ready: {reply.message}; '
                                           f'see {self.session_dir}/navigation.log')
                    if consecutive < 3:
                        start = monotonic()
                        self._wait(lambda: monotonic()-start > 0.1)
                # Confirm AMCL map->base_footprint TF (and IMU) are fresh before
                # submitting the goal; if AMCL stalled during bringup, timing out
                # here raises StartupFault so retry_startup can recover cleanly.
                startup_stage = 'fresh AMCL map->base_footprint transform'
                self._wait(self._pre_goal_tf_fresh, timeout=self.cfg['startup_progress_timeout'])

            wait_ready_and_fresh()
            self._before_goal()
            goal = NavigateToPose.Goal()
            goal.pose.header.frame_id = 'map'
            goal.pose.pose.position.x = self.cfg['goal_x']
            goal.pose.pose.position.y = self.cfg['goal_y']
            goal.pose.pose.orientation.w = 1.0
            # Once sent, a lost acceptance response must not trigger a startup
            # retry because the server may already be executing. An explicit
            # rejection (accepted == False) guarantees no goal started, so we
            # re-verify readiness in place before falling back to StartupFault.
            for goal_attempt in range(3):
                goal_submitted = True
                self.goal_handle = self._result(self.bridge.navigator.send_goal_async(goal))
                if self.goal_handle.accepted:
                    break
                goal_submitted = False
                if goal_attempt == 2 or monotonic() > deadline:
                    raise StartupFault('Episode rejected; inspect navigation.log')
                wait_ready_and_fresh()
            self.result_future = self.goal_handle.get_result_async()
            self._wait(lambda: self.bridge.state.get('state') == 'FOLLOWING' or self.result_future.done())
            if self.result_future.done():
                wrapped = self.result_future.result()
                navigation_outcome(wrapped.status, wrapped.result.error_code, wrapped.result.error_msg)
                raise RuntimeError(f'Navigation failed during reset: {wrapped}')
            required_keys = ('imu', 'odom', 'joints', 'cmd', 'base', 'residual', 'total')
            if (getattr(self, 'include_eso_disturbance', False)
                    or getattr(self, 'include_body_eso_disturbance', False)):
                required_keys = (*required_keys, 'control_status')
            self._wait(lambda: self.bridge.reference is not None and all(k in self.bridge.data for k in required_keys))
            self.last_action = np.zeros(2, dtype=np.float32)
            if getattr(self, 'asymmetric_gate', None) is not None:
                self.asymmetric_gate.reset()
            if getattr(self, 'obs_history', None) is not None:
                self.obs_history.reset()
            observation, info = self._fresh_observation()
            use_reward_samples = getattr(self, 'sensor_processing', None) is not None
            if self.cfg.get('synchronous_steps'):
                self.start_sim = self._start_synchronous_episode(use_reward_samples)
                observation, info = self._fresh_observation()
            elif use_reward_samples:
                self.start_sim = self._wait_reward_reset(commit=True)
            else:
                self.start_sim = self.bridge.get_clock().now().nanoseconds*1e-9
            if getattr(self, 'asymmetric_gate', None) is not None:
                self.asymmetric_gate.commit(info['asymmetric_gate'])
            if getattr(self, 'obs_history', None) is not None:
                self.obs_history.commit(self._last_frame_obs)
            self._reset_transition_timing(self.start_sim, monotonic())
            self.previous_progress = info['progress']
            self.previous_cross_track = info.get('cross_track', 0.0)
            self.finished = False
            self.records = (self.session_dir/'steps.jsonl').open('w')
            if self.cfg.get('benchmark_controller'):
                self.telemetry = (self.session_dir/'telemetry.jsonl').open('w')
                self.telemetry_last = None
                self.bridge.create_timer(0.02, self._record_benchmark)
            return observation, info
        except SensorWindowError as exc:
            self._cleanup()
            raise InfrastructureFault(f'Source sensor data unavailable at reset: {exc}') from exc
        except RosWaitTimeout as exc:
            self._cleanup()
            if not goal_submitted:
                raise StartupFault(f'{startup_stage} timed out before goal submission; '
                                   f'see {self.session_dir}') from exc
            raise InfrastructureFault(f'ROS timeout after goal submission; '
                                      f'see {self.session_dir}') from exc
        except BaseException:
            self._cleanup()
            raise

    def _observe(self):
        if self.executor_error is not None:
            raise InfrastructureFault(f'ROS callback failed: {self.executor_error}')
        b = self.bridge
        data, received, reference, reference_hash, state = b.snapshot()
        if self.cfg.get('benchmark_controller') and (
                b.count_publishers('/wheel_effort_controller/commands') != 1
                or b.count_publishers('/wheel_torque_commands') != 0
                or b.count_publishers('/cmd_vel') != 1):
            raise InfrastructureFault('Conflicting actuator/cmd_vel publisher detected')
        stale = [k for k in ('imu', 'joints', 'odom', 'cmd', 'base', 'residual', 'total')
                 if monotonic()-received.get(k, 0) > self.cfg['sensor_timeout']]
        if stale:
            raise ObservationNotReady('Sensor delivery timeout: '+', '.join(stale))
        try:
            transform = b.tf.lookup_transform('map', 'base_footprint', Time())
        except TransformException as exc:
            raise ObservationNotReady(str(exc)) from exc
        stamp = Time.from_msg(transform.header.stamp).nanoseconds
        age = (b.get_clock().now().nanoseconds-stamp)*1e-9
        if not -0.1 <= age <= self.cfg['sensor_timeout']:
            raise ObservationNotReady(f'Stale map pose: age={age:.3f}s')
        p, q = transform.transform.translation, transform.transform.rotation
        yaw = atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        points = [(v.pose.position.x, v.pose.position.y) for v in reference.poses]
        error, heading, progress, remaining = path_features(p.x, p.y, yaw, points)
        imu = data['imu']
        a, orientation, w = imu.linear_acceleration, imu.orientation, imu.angular_velocity
        acceleration, roll, pitch = imu_features([a.x, a.y, a.z],
                                                [orientation.x, orientation.y, orientation.z, orientation.w])
        obs_acceleration = acceleration
        if getattr(self, 'use_filtered_imu_obs', False) and getattr(b, 'reward_imu', None) is not None:
            with b.data_lock:
                if b.reward_imu.seed is not None:
                    obs_acceleration = np.asarray(b.reward_imu.seed[3], dtype=float)
        v, cmd = data['odom'].twist.twist, data['cmd']
        joint = dict(zip(data['joints'].name, data['joints'].velocity))
        left, right = joint['left_wheel_joint'], joint['right_wheel_joint']
        base = np.asarray(data['base'].data)
        accepted = np.asarray(data['residual'].data)
        obs_values = [error/self.cfg['max_path_deviation'], heading/np.pi]
        if self.cfg.get('include_remaining', True):
            obs_values.append(remaining/10)
        obs_values.extend([
            roll/0.5, pitch/0.5, *(obs_acceleration/10), w.x/3, w.y/3, w.z/3,
            v.linear.x/0.5, v.angular.z, cmd.linear.x/0.5, cmd.angular.z,
            left/12, right/12, *(base/2), *self.last_action,
            *(accepted/self.cfg['residual_limit']),
        ])
        gate_val = None
        if getattr(self, 'asymmetric_gate', None) is not None:
            override = getattr(self, 'gate_override', None)
            gate_val = self.asymmetric_gate.peek(roll, w.x, cross_track_m=error) if override is None else float(override)
            obs_values.append(gate_val)
        status = None
        if 'control_status' in data and monotonic()-received['control_status'] <= self.cfg['sensor_timeout']:
            status = json.loads(data['control_status'].data)
        eso_dist = None
        if getattr(self, 'include_eso_disturbance', False):
            if status is None or 'adrc_disturbance_torque' not in status:
                raise ObservationNotReady('Waiting for fresh ESO disturbance estimate')
            eso_dist = [float(x) for x in status['adrc_disturbance_torque']]
            scale = float(getattr(self, 'eso_disturbance_scale', 1.5))
            obs_values.extend([eso_dist[0]/scale, eso_dist[1]/scale])
        body_eso_dist = None
        if getattr(self, 'include_body_eso_disturbance', False):
            if status is None or 'adrc_body_disturbance_torque' not in status:
                raise ObservationNotReady('Waiting for fresh body ESO disturbance estimate')
            body_eso_dist = [float(x) for x in status['adrc_body_disturbance_torque']]
            v_scale = float(getattr(self, 'eso_body_linear_scale', 2.5))
            w_scale = float(getattr(self, 'eso_body_yaw_scale', 2.0))
            obs_values.extend([body_eso_dist[0]/v_scale, body_eso_dist[1]/w_scale])
        if getattr(self, 'include_body_vel_error', False):
            obs_values.extend([(cmd.linear.x - v.linear.x)/0.5, cmd.angular.z - v.angular.z])
        if getattr(self, 'include_base_sat_ratio', False):
            base_limit = float(getattr(self, 'base_torque_limit', 2.0))
            obs_values.extend([abs(float(base[0]))/base_limit, abs(float(base[1]))/base_limit])
        frame_obs = np.array(obs_values, dtype=np.float32)
        self._last_frame_obs = frame_obs
        if getattr(self, 'obs_history', None) is not None:
            observation = self.obs_history.peek(frame_obs)
        else:
            observation = frame_obs
        if observation.shape != self.observation_space.shape or not np.all(np.isfinite(observation)):
            raise RuntimeError('Invalid observation')
        info = dict(cross_track=error, heading_error=heading, progress=progress, remaining=remaining,
                    seed_label=getattr(self, 'seed_label', None),
                    world=getattr(self, 'current_world', self.cfg.get('world', 'long_hall.sdf')),
                    requested_goal=[self.cfg['goal_x'], self.cfg['goal_y']],
                    reference_goal=list(points[-1]),
                    acceleration=acceleration.tolist(), roll=roll, pitch=pitch,
                    base_torque=base.tolist(), residual_applied=accepted.tolist(),
                    total_torque=list(data['total'].data),
                    path_sha256=state.get('path_sha256'), reference_geometry_sha256=reference_hash,
                    planning_requests=state.get('planning_requests'))
        if gate_val is not None:
            info['asymmetric_gate'] = gate_val
        # Telemetry bổ sung không thay đổi observation hay công thức reward.
        info.update(amcl_x=p.x, amcl_y=p.y, amcl_yaw=yaw,
                    amcl_stamp_s=stamp*1e-9,
                    imu_stamp_s=imu.header.stamp.sec+imu.header.stamp.nanosec*1e-9,
                    gyro=[w.x, w.y, w.z], wheel_velocity=[left, right])
        info.update(pose_evidence(transform, b.get_clock().now().nanoseconds*1e-9, state),
                    odom_stamp_s=data['odom'].header.stamp.sec+data['odom'].header.stamp.nanosec*1e-9,
                    body_speed_m_s=float(v.linear.x), body_yaw_rate_rad_s=float(v.angular.z),
                    body_velocity_source='encoder-derived /odom estimate',
                    torque_source='controller command after limiter; not measured torque')
        if status is not None:
            info.update(wheel_target=status['wheel_target'], saturated=status['saturated'],
                        slew_limited=status['slew_limited'], control_stamp_s=status['stamp_s'],
                        control_cycles=status['control_cycles'], slew_cycles=status['slew_cycles'],
                        saturation_cycles=status['saturation_cycles'])
            # Mục tiêu và vận tốc trong cùng callback của controller.
            info['wheel_velocity'] = status['wheel_velocity']
            info.update({key: status.get(key) for key in
                         ('feedback_valid', 'feedback_status', 'feedback_stamp_s',
                          'direct_torque_without_feedback')})
            if eso_dist is not None:
                info['eso_disturbance_torque'] = eso_dist
            if body_eso_dist is not None:
                info['eso_body_disturbance_torque'] = body_eso_dist
        elif self.cfg.get('benchmark_controller'):
            raise ObservationNotReady('Waiting for fresh controller diagnostics')
        return np.clip(observation, -10, 10), info

    def _write_telemetry(self, row):
        with self.telemetry_lock:
            if self.telemetry is None:
                return
            row = dict(row)
            previous = self.telemetry_last['simulation_time'] if self.telemetry_last else 0.0
            if row['simulation_time'] < previous:
                raise InfrastructureFault('Benchmark telemetry clock moved backwards')
            row['step_duration'] = row['simulation_time']-previous
            self.telemetry.write(json.dumps(row)+'\n')
            self.telemetry.flush()
            self.telemetry_last = row

    def _record_benchmark(self):
        # 50 Hz độc lập actor: ghi cảm biến mới nhất, không đổi observation/reward.
        if self.telemetry is None or self.finished or self.result_future.done():
            return
        clock_s = self.bridge.get_clock().now().nanoseconds*1e-9
        now = clock_s-self.start_sim
        if now >= self.cfg['max_episode_seconds']:
            return
        data, received, _, reference_hash, state = self.bridge.snapshot()
        if any(monotonic()-received.get(k, 0) > self.cfg['sensor_timeout'] for k in
               ('imu', 'odom', 'control_status', 'base', 'total', 'residual')):
            return
        try:
            transform = self.bridge.tf.lookup_transform('map', 'base_footprint', Time())
        except TransformException:
            return
        p, q = transform.transform.translation, transform.transform.rotation
        imu, odom = data['imu'], data['odom']
        a, o = imu.linear_acceleration, imu.orientation
        acceleration, roll, pitch = imu_features([a.x,a.y,a.z], [o.x,o.y,o.z,o.w])
        status = json.loads(data['control_status'].data)
        row = dict(simulation_time=now, simulation_origin_clock_s=self.start_sim,
                   pose_samples_synchronized=False, outcome=None, seed_label=self.seed_label,
                   imu_stamp_s=imu.header.stamp.sec+imu.header.stamp.nanosec*1e-9,
                   amcl_stamp_s=Time.from_msg(transform.header.stamp).nanoseconds*1e-9,
                   control_stamp_s=status['stamp_s'],
                   amcl_x=p.x, amcl_y=p.y,
                   amcl_yaw=atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),
                   odom_stamp_s=odom.header.stamp.sec+odom.header.stamp.nanosec*1e-9,
                   body_speed_m_s=float(odom.twist.twist.linear.x),
                   body_yaw_rate_rad_s=float(odom.twist.twist.angular.z),
                   body_velocity_source='encoder-derived /odom estimate',
                   torque_source='controller command after limiter; not measured torque',
                   acceleration=acceleration.tolist(), roll=roll, pitch=pitch,
                   gyro=[imu.angular_velocity.x,imu.angular_velocity.y,imu.angular_velocity.z],
                   base_torque=list(data['base'].data), total_torque=list(data['total'].data),
                   residual_applied=list(data['residual'].data),
                   reference_geometry_sha256=reference_hash,
                   sensor_stamps_s={k: received[k] for k in ('imu','odom','control_status')})
        row.update({key: status[key] for key in ('wheel_target','wheel_velocity','saturated',
                   'slew_limited','control_cycles','slew_cycles','saturation_cycles','derivative_alpha')})
        row.update({key: status.get(key) for key in
                    ('feedback_valid', 'feedback_status', 'feedback_stamp_s',
                     'direct_torque_without_feedback')})
        row.update(pose_evidence(transform, clock_s, state))
        self._write_telemetry(row)

    def _terminal_pose_support(self, terminal_clock_s):
        """Ghi TF thụ động bao terminal cố định, không chọn pose tốt nhất."""
        support=[]
        def ready():
            _,_,_,_,state=self.bridge.snapshot()
            try:tr=self.bridge.tf.lookup_transform('map','base_footprint',Time())
            except TransformException:return False
            p,q=tr.transform.translation,tr.transform.rotation
            row=dict(support_only=True,amcl_stamp_s=Time.from_msg(tr.header.stamp).nanoseconds*1e-9,
                amcl_x=p.x,amcl_y=p.y,amcl_yaw=atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
            row.update(pose_evidence(tr,self.bridge.get_clock().now().nanoseconds*1e-9,state))
            if not support or row['amcl_stamp_s']!=support[-1]['amcl_stamp_s']:
                support.append(row)
            return row['amcl_stamp_s']>=terminal_clock_s
        try:
            self._wait(ready,timeout=.5)
            status='amcl_samples_bracket_terminal'
        except RosWaitTimeout:
            status='missing_terminal_bracket_no_extrapolation'
        return support,status

    def _fresh_observation(self, residual=None, speed_scale=None):
        # CUDA/optimizer work can delay the single-threaded ROS executor. A
        # /clock callback alone can finish the step wait before sensor/TF
        # callbacks run. Pump callbacks until data passes the existing checks.
        captured, last_error = [], []

        def capture():
            try:
                captured.append(self._observe())
                return True
            except ObservationNotReady as exc:
                last_error[:] = [str(exc)]
                return False

        try:
            wait_kwargs = dict(timeout=self.cfg['sensor_timeout'], residual=residual)
            if speed_scale is not None:
                wait_kwargs['speed_scale'] = speed_scale
            self._wait(capture, **wait_kwargs)
        except RosWaitTimeout as exc:
            raise RosWaitTimeout(f'{exc}; last observation error: {last_error}') from exc
        return captured[0]

    def _reset_transition_timing(self, start_sim, start_wall):
        """Cặp mốc tại start_sim đã có; không di chuyển gốc episode/observation."""
        self._transition_start_sim = start_sim
        self._previous_step_return_wall = start_wall
        self._timing_episode_step = 0

    def step(self, action):
        step_entry_wall = monotonic()
        if self.finished or self.bridge is None:
            raise RuntimeError('Call reset before step')
        step_entry_sim = self.bridge.get_clock().now().nanoseconds*1e-9
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            self.bridge.command([0, 0])
            raise ValueError('Action must be a finite 2-vector')
        raw_action = np.clip(action, -1, 1)
        ema_alphas = getattr(self, 'action_ema_alphas', None)
        if ema_alphas is None:
            ema_alpha = float(getattr(self, 'action_ema_alpha', 1.0))
            ema_alphas = np.array([ema_alpha, ema_alpha], dtype=np.float32)
        if not self.residual_enabled:
            effective_action = np.zeros(2, dtype=np.float32)
        elif np.any(ema_alphas < 1.0):
            effective_action = ((1.0 - ema_alphas) * self.last_action + ema_alphas * raw_action).astype(np.float32)
        else:
            effective_action = raw_action
        action_mode = self.cfg.get('action_mode', 'direct')
        gate_applied = common_nm = diff_nm = speed_scale_cmd = None
        if not self.residual_enabled:
            physical = np.zeros(2)
            if action_mode == 'speed_diff_gated':
                speed_scale_cmd = 1.0
        elif action_mode == 'speed_diff_gated':
            gate_applied = self.asymmetric_gate.value
            physical, speed_scale_cmd, diff_nm = decode_speed_diff_residual(
                effective_action, gate_applied, self.min_speed_scale, self.diff_limit, self.cfg['residual_limit'])
        elif getattr(self, 'asymmetric_gate', None) is not None:
            gate_applied = self.asymmetric_gate.value
            physical, common_nm, diff_nm = decode_gated_residual(
                effective_action, gate_applied, self.common_limit, self.diff_limit, self.cfg['residual_limit'])
        else:
            physical = effective_action*self.cfg['residual_limit']
        before = self.bridge.get_clock().now().nanoseconds*1e-9
        previous_action = self.last_action.copy()
        action_request_sim = self.bridge.get_clock().now().nanoseconds*1e-9
        try:
            if self.cfg.get('synchronous_steps'):
                if speed_scale_cmd is not None:
                    action_receipt_request_wall = self._sync_prepare_action(physical, speed_scale=speed_scale_cmd)
                else:
                    action_receipt_request_wall = self._sync_prepare_action(physical)
            else:
                if speed_scale_cmd is not None and hasattr(self.bridge, 'command_speed_scale'):
                    self.bridge.command_speed_scale(speed_scale_cmd)
                self.bridge.command(physical)
        except RosWaitTimeout as exc:
            self._cleanup()
            raise InfrastructureFault(f'Residual/lease acknowledgement timeout: {exc}') from exc
        except BaseException:
            self._cleanup()
            raise
        action_publish_return_sim = self.bridge.get_clock().now().nanoseconds*1e-9
        try:
            if self.cfg.get('synchronous_steps'):
                boundary = self._sync_advance()
            else:
                wait_kwargs = dict(timeout=5.0, residual=physical)
                if speed_scale_cmd is not None:
                    wait_kwargs['speed_scale'] = speed_scale_cmd
                self._wait(lambda: self.result_future.done() or
                           self.bridge.get_clock().now().nanoseconds*1e-9-before >= self.cfg['step_seconds'],
                           **wait_kwargs)
            if getattr(self, 'sensor_processing', None) is not None:
                end = self.bridge.get_clock().now().nanoseconds*1e-9
                self._wait(lambda: self.bridge.reward_samples_ready(end),
                           timeout=self.cfg['sensor_timeout'])
            self.last_action = effective_action if self.residual_enabled else np.zeros(2, dtype=np.float32)
            if speed_scale_cmd is not None:
                observation, info = self._fresh_observation(residual=physical, speed_scale=speed_scale_cmd)
            else:
                observation, info = self._fresh_observation(residual=physical)
            if getattr(self, 'asymmetric_gate', None) is not None:
                self.asymmetric_gate.commit(info['asymmetric_gate'])
            if getattr(self, 'obs_history', None) is not None:
                self.obs_history.commit(self._last_frame_obs)
            now = self.bridge.get_clock().now().nanoseconds*1e-9
            transition_end_wall = monotonic()
            dt = max(now-before, 1e-6)
            if self.cfg.get('synchronous_steps'):
                if abs((now-before)-self.cfg['step_seconds']) > 1e-8:
                    raise InfrastructureFault('Synchronous transition duration differs from physics request')
                info.update(synchronous_transition=True, physics_iterations=self.sync_iterations,
                    physics_statistics_topic=getattr(self,'sync_stats_topic',None),
                    physics_end_iteration=boundary['iterations'],
                    action_receipt_request_wall_s=action_receipt_request_wall,
                    residual_receipt=json.loads(self.bridge.snapshot()[0]['residual_receipt'].data)
                        if self.residual_enabled else None)
                samples, dropped = self.bridge.take_control_timing(before, now)
                info.update(control_timing_samples=samples, control_timing_dropped=dropped,
                    control_timing_source='controller diagnostics 50 Hz; cycle counter covers 1 kHz watchdog')
            terminated = self.result_future.done()
            truncated = not terminated and now-self.start_sim >= self.cfg['max_episode_seconds']
            outcome = None
            if terminated:
                result = self.result_future.result()
                outcome = navigation_outcome(result.status, result.result.error_code, result.result.error_msg)
                info['reason'] = result.result.error_msg
            elif truncated:
                outcome = 'TIME_LIMIT'
                self._cancel()
            integrals = None
            if getattr(self, 'sensor_processing', None) is not None:
                integrals, windows = self.bridge.take_reward_samples(before,now)
                info.update(sensor_windows=windows,reward_integrals=integrals,
                            mission_max_cross_track_m=self.bridge.mission_max_cross_track)
                # Pose không lọc: filtered trùng values, không ghi lặp vào log mới.
                for sample in [windows['pose']['left_sample'],*windows['pose']['samples']]:
                    sample.pop('filtered',None)
                if self.weights.get('version') in INTEGRATED_REWARD_VERSIONS:
                    samples=info.get('control_timing_samples',[])
                    if samples:
                        keys=('velocity_kp','velocity_ki','velocity_kd')
                        info['controller_gains']={key:samples[-1][key] for key in keys}
                        for sample in samples:
                            for key in (*keys,'derivative_alpha'):
                                sample.pop(key,None)
            reward_outcome = outcome
            if self.weights.get('version') in INTEGRATED_REWARD_VERSIONS and outcome:
                pose_age = now-info['amcl_stamp_s']
                if not -1e-9 <= pose_age <= self.sensor_processing['pose_max_gap_s']+1e-9:
                    raise SensorWindowError('Terminal AMCL estimate missing/stale/future')
                xy = float(np.hypot(info['amcl_x']-self.cfg['goal_x'],info['amcl_y']-self.cfg['goal_y']))
                yaw = abs(float(np.arctan2(np.sin(info['amcl_yaw']),np.cos(info['amcl_yaw']))))
                task = mission_conditions(outcome,xy,yaw,self.bridge.mission_max_cross_track)
                if task['mission_pass'] is None:
                    raise SensorWindowError('Missing mandatory terminal mission evidence')
                info.update(**task,terminal_clock_s=info['amcl_stamp_s'],terminal_decision_clock_s=now,
                    terminal_measurement_method='latest causal AMCL TF at terminal; bounded source age',
                    amcl_goal_xy_m=xy,amcl_goal_yaw_rad=yaw,
                    terminal_pose_age_s=pose_age)
                reward_outcome = 'SUCCEEDED' if task['mission_pass'] else 'FAILED'
            reward_kwargs = dict(integrals=integrals) if integrals is not None else {}
            if self.weights.get('version') == 'integrated_tracking_vibration_v3':
                clip_norm = _step_clip_norm(info)
                reward_kwargs.update(
                    previous_cross_track=getattr(self, 'previous_cross_track', info['cross_track']),
                    gate=0.0 if gate_applied is None else gate_applied,
                    speed_scale=1.0 if speed_scale_cmd is None else speed_scale_cmd,
                    clip_norm=clip_norm,
                )
                info['clip_norm'] = clip_norm
            reward, terms = calculate_reward(
                self.previous_progress, info['progress'], info['cross_track'], info['heading_error'],
                np.asarray(info['acceleration']), self.last_action, previous_action, dt, reward_outcome,
                self.weights, **reward_kwargs)
            self.previous_progress = info['progress']
            self.previous_cross_track = info.get('cross_track', 0.0)
            info.update(outcome=outcome, reward_terms=terms, simulation_time=now-self.start_sim,
                        step_duration=dt,reward_version=self.weights.get('version','legacy_v1'),
                        action_mode=action_mode,
                        raw_action=raw_action.tolist(),
                        action=self.last_action.tolist(), commanded_residual=physical.tolist())
            if gate_applied is not None:
                info.update(asymmetric_gate_applied=gate_applied,
                            commanded_common_nm=common_nm,
                            commanded_diff_nm=diff_nm)
            if speed_scale_cmd is not None:
                info['commanded_speed_scale'] = speed_scale_cmd
            info.update(transition_fields(
                start_sim=self._transition_start_sim, entry_sim=step_entry_sim,
                reward_start_sim=before, request_sim=action_request_sim,
                publish_return_sim=action_publish_return_sim, end_sim=now,
                previous_return_wall=self._previous_step_return_wall,
                entry_wall=step_entry_wall, end_wall=transition_end_wall, reward_dt=dt))
            info.update(timing_episode_index=self.episode_index,
                        timing_episode_step=self._timing_episode_step+1,
                        outside_step_wall_origin=('episode_start_during_reset'
                            if self._timing_episode_step==0 else 'previous_step_return'))
            if self.telemetry is not None and (terminated or truncated):
                info.update(simulation_origin_clock_s=self.start_sim,
                            pose_samples_synchronized=False)
                info.setdefault('terminal_clock_s',now)
                info['terminal_support'],info['terminal_sync_status']=self._terminal_pose_support(info['terminal_clock_s'])
            self.records.write(json.dumps(info,separators=(',',':'),allow_nan=False)+'\n')
            self.records.flush()
            if self.telemetry is not None and (terminated or truncated):
                self._write_telemetry(info)
            self.finished = terminated or truncated
            if self.finished:
                if speed_scale_cmd is not None and hasattr(self.bridge, 'command_speed_scale'):
                    self.bridge.command_speed_scale(1.0)
                self.bridge.command([0, 0])
            # now vẫn là mốc sim tiếp theo. Wall lấy sát return, sau reward/log/
            # stop command: outside_step_wall không chứa bookkeeping của step này.
            self._transition_start_sim = now
            self._timing_episode_step += 1
            self._previous_step_return_wall = monotonic()
            return observation, float(reward), terminated, truncated, info
        except SensorWindowError as exc:
            self._cleanup()
            raise InfrastructureFault(f'Source sensor interval invalid: {exc}') from exc
        except RosWaitTimeout as exc:
            self._cleanup()
            raise InfrastructureFault(f'ROS data/clock timeout during episode: {exc}') from exc
        except BaseException:
            self._cleanup()
            raise

    def _cancel(self):
        if not self.context.ok():
            return
        if self.bridge:
            if hasattr(self.bridge, 'command_speed_scale'):
                self.bridge.command_speed_scale(1.0)
            self.bridge.command([0, 0])
        if self.goal_handle and self.result_future and not self.result_future.done():
            try:
                self._result(self.goal_handle.cancel_goal_async(), timeout=2.0)
                self._result(self.result_future, timeout=7.0)
            except Exception:
                pass  # Cleanup also terminates our processes; controller watchdog remains active.

    def _cleanup(self):
        # Hủy action cần /clock chạy; unpause trước logic cancel/stop hiện có.
        if getattr(self, 'sync_transport', None) is not None:
            try:
                try:
                    if self.bridge is not None:
                        with self.sync_command_lock:
                            self.sync_physical = None
                            self.sync_speed_scale = None
                        if hasattr(self.bridge, 'command_speed_scale'):
                            self.bridge.command_speed_scale(1.0)
                        self.bridge.command((0., 0.))
                        self._sync_set_phase('stepping', self.bridge.get_clock().now().nanoseconds*1e-9)
                finally:
                    self._sync_world_control(pause=False)
            except Exception as exc:
                # Không để lỗi transport ngăn kill/join các child thuộc env.
                try:
                    with (self.run_dir/'sync_cleanup_errors.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(reason=str(exc),
                            session=str(getattr(self, 'session_dir', ''))))+'\n')
                except OSError:
                    pass  # Lỗi ghi log cũng không được ngăn teardown.
            finally:
                if getattr(self, 'sync_heartbeat_thread', None) is not None:
                    self.sync_heartbeat_stop.set()
                with self.sync_command_lock:
                    self.sync_physical = self.sync_speed_scale = self.sync_lease = None
                self.sync_transport.unsubscribe('/world/long_hall/stats')
                if getattr(self, 'sync_stats_topic', None) == '/stats':
                    self.sync_transport.unsubscribe('/stats')
                self.sync_transport = None
                self.sync_stats = None
        self._cancel()
        alive = [child for child in reversed(self.children) if child.poll() is None]
        # Send SIGINT to all owned launch/bridge children in parallel so
        # navigation, simulation_control_bridge and simulation tear down together
        # instead of stacking 5-15 s timeouts sequentially.
        for child in alive:
            try:
                child.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
        for escalate_sig, phase_timeout in ((None, 7.0), (signal.SIGTERM, 4.0), (signal.SIGKILL, 3.0)):
            if escalate_sig is not None:
                for child in alive:
                    if child.poll() is None:
                        try:
                            os.killpg(child.pid, escalate_sig)
                        except ProcessLookupError:
                            pass
            deadline = monotonic() + phase_timeout
            while alive:
                remaining = []
                for child in alive:
                    if child.poll() is None:
                        remaining.append(child)
                alive = remaining
                if not alive or monotonic() >= deadline:
                    break
                sleep(0.05)
            if not alive:
                break
        for child in self.children:
            if child.poll() is None:
                try:
                    child.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        self.children.clear()
        for handle in self.log_handles:
            handle.close()
        self.log_handles.clear()
        if self.records:
            self.records.close()
            self.records = None
        if self.bridge:
            if getattr(self, 'sync_heartbeat_thread', None) is not None:
                self.sync_heartbeat_thread.join(timeout=2.0)
                if self.sync_heartbeat_thread.is_alive():
                    raise RuntimeError('Simulation heartbeat thread did not stop')
                self.sync_heartbeat_thread = None
                self.sync_heartbeat_error = None
            self.executor.shutdown(timeout_sec=2.0)
            if self.executor_thread is not None:
                self.executor_thread.join(timeout=2.0)
                if self.executor_thread.is_alive():
                    raise RuntimeError('ROS callback thread did not stop')
            self.executor.remove_node(self.bridge)
            self.bridge.destroy_node()
            self.bridge = None
            self.executor_thread = None
            self.executor_error = None
            self.executor = SingleThreadedExecutor(context=self.context)
        with self.telemetry_lock:
            if self.telemetry is not None:
                self.telemetry.close()
                self.telemetry = None
        self.goal_handle = self.result_future = None

    def close(self):
        if not self.closed:
            self._cleanup()
            self.executor.shutdown()
            if self.context.ok():
                self.context.shutdown()
            self.closed = True
