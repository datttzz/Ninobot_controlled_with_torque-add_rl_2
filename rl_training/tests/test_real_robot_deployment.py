"""Tests for the Raspberry Pi 5 / Laptop pure-NumPy SAC v3 real-robot deployment stack."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rl_training"))
sys.path.insert(0, str(ROOT / "src" / "nino_control"))

from export_actor_npz import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    export_sac_actor_npz,
)
from features import (
    AsymmetricGate as TrainAsymmetricGate,
    ObservationHistory as TrainObservationHistory,
    TimedSamples,
    decode_speed_diff_residual as train_decode_speed_diff,
    imu_features as train_imu_features,
    path_features as train_path_features,
)
import ros_env
from nino_control.sac_policy import (
    AsymmetricGate,
    CausalFirstOrderLPF,
    LowPass2ndOrder,
    MODE_ADRC_SAC,
    MODE_ESTOP,
    MODE_PURE_ADRC,
    NumpySacActor,
    ObservationHistory,
    PolicyMetadata,
    RealRobotPolicyRunner,
    SafetyConfig,
    build_frame_observation,
    decode_speed_diff_residual,
    imu_features,
    path_features,
    rotate_imu_to_base,
)


def _quat_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float64,
    )


def _rot_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def test_sac_policy_has_zero_heavy_ml_or_ros_imports():
    source = (ROOT / "src" / "nino_control" / "nino_control" / "sac_policy.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    banned = {"torch", "stable_baselines3", "gymnasium", "scipy", "rclpy", "rl_training"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(banned), f"Unexpected heavy imports in sac_policy.py: {imported & banned}"


def test_export_actor_npz_exact_parity_against_opt1_100k_sb3(tmp_path):
    from stable_baselines3 import SAC
    import torch

    out_npz = tmp_path / "opt1_100k_actor_test.npz"
    summary = export_sac_actor_npz(
        DEFAULT_CHECKPOINT,
        DEFAULT_CONFIG,
        out_npz,
        verify_samples=100,
        seed=123,
    )
    assert summary["obs_dim"] == 87
    assert summary["frame_dim"] == 29
    assert summary["history_steps"] == 3
    assert summary["max_abs_error"] < 1e-6
    assert summary["max_abs_error_wide_f64"] < 1e-12

    # Verify the committed production artifact matches SB3 directly through NumpySacActor.
    assert DEFAULT_OUTPUT.is_file()
    actor = NumpySacActor.from_npz(DEFAULT_OUTPUT)
    assert actor.obs_dim == 87
    assert actor.action_dim == 2
    assert actor.metadata.frame_dim == 29
    assert actor.metadata.history_steps == 3
    assert actor.metadata.action_mode == "speed_diff_gated"
    assert actor.metadata.min_speed_scale == pytest.approx(0.65)
    assert actor.metadata.diff_residual_limit == pytest.approx(0.25)
    assert actor.metadata.action_ema_alpha_speed == pytest.approx(0.35)
    assert actor.metadata.action_ema_alpha_diff == pytest.approx(0.75)
    assert actor.metadata.sensor_cutoff_hz == pytest.approx(5.0)
    assert actor.metadata.checkpoint_sha256 == summary["checkpoint_sha256"]

    model = SAC.load(str(DEFAULT_CHECKPOINT), device="cpu")
    rng = np.random.default_rng(7)
    obs_batch = rng.uniform(-0.5, 0.5, size=(100, 87)).astype(np.float32)

    t0 = perf_counter()
    np_actions = np.array([actor.predict(o) for o in obs_batch], dtype=np.float32)
    per_step_ms = (perf_counter() - t0) * 1000.0 / len(obs_batch)
    sb3_actions = np.array([model.predict(o, deterministic=True)[0] for o in obs_batch], dtype=np.float32)

    max_diff = float(np.max(np.abs(sb3_actions - np_actions)))
    assert max_diff < 1e-6, f"NumpySacActor max abs error {max_diff:.3e} >= 1e-6"
    assert per_step_ms < 1.0, f"Pure-NumPy inference too slow: {per_step_ms:.3f} ms"

    # Also verify exact algebraic parity over wide [-10, 10]^87 inputs in float64.
    wide_obs = rng.uniform(-10.0, 10.0, size=(100, 87)).astype(np.float32)
    model.policy.actor.double()
    with torch.no_grad():
        th_wide = torch.tanh(
            model.policy.actor.mu(model.policy.actor.latent_pi(torch.as_tensor(wide_obs, dtype=torch.float64)))
        ).numpy().astype(np.float32)
    np_wide = actor.predict(wide_obs)
    assert float(np.max(np.abs(th_wide - np_wide))) < 1e-6


def test_observation_87dim_exact_parity_with_ros_env_and_features():
    from std_msgs.msg import String
    from test_amcl_pipeline import fixture

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    env_cfg = cfg["environment"]

    env = fixture()
    env.cfg.update(env_cfg)
    gate_cfg = env_cfg["asymmetric_gate"]
    env.asymmetric_gate = TrainAsymmetricGate(**gate_cfg)
    env.gate_override = None
    env.include_eso_disturbance = False
    env.include_body_eso_disturbance = True
    env.eso_body_linear_scale = float(env_cfg["eso_body_linear_scale"])
    env.eso_body_yaw_scale = float(env_cfg["eso_body_yaw_scale"])
    env.include_body_vel_error = True
    env.include_base_sat_ratio = True
    env.base_torque_limit = float(env_cfg["base_torque_limit"])
    env.use_filtered_imu_obs = False
    env.obs_history = TrainObservationHistory(frame_dim=29, steps=3)
    env.observation_space = NS(shape=(87,))
    env.last_action = np.array([-0.22, 0.41], dtype=np.float32)

    data, received, reference, ref_hash, state = env.bridge.snapshot()
    q_imu = _quat_from_rpy_deg(1.8, -1.2, 0.0)
    data["imu"].orientation.x, data["imu"].orientation.y, data["imu"].orientation.z, data["imu"].orientation.w = (
        float(q_imu[0]),
        float(q_imu[1]),
        float(q_imu[2]),
        float(q_imu[3]),
    )
    data["imu"].linear_acceleration.x = 0.35
    data["imu"].linear_acceleration.y = -0.60
    data["imu"].linear_acceleration.z = 10.12
    data["imu"].angular_velocity.x = 0.28
    data["imu"].angular_velocity.y = -0.14
    data["imu"].angular_velocity.z = 0.19
    data["odom"].twist.twist.linear.x = 0.62
    data["odom"].twist.twist.angular.z = 0.12
    data["cmd"].linear.x = 0.75
    data["cmd"].angular.z = 0.25
    data["joints"].name = ["left_wheel_joint", "right_wheel_joint"]
    data["joints"].velocity = [9.5, 10.3]
    data["base"].data = [-1.1, 0.85]
    data["residual"].data = [-0.07, 0.07]
    status_payload = dict(
        stamp_s=1.0,
        wheel_velocity=[9.5, 10.3],
        wheel_target=[11.0, 12.0],
        saturated=[False, False],
        slew_limited=[False, False],
        control_cycles=50,
        slew_cycles=[0, 0],
        saturation_cycles=[0, 0],
        adrc_decoupled_enabled=True,
        adrc_body_disturbance_torque=[-0.95, 0.44],
    )
    data["control_status"] = String(data=json.dumps(status_payload))
    env.bridge.snapshot = lambda: (data, {k: received["odom"] for k in data}, reference, ref_hash, state)

    actor = NumpySacActor.from_npz(DEFAULT_OUTPUT)
    dep_gate = AsymmetricGate(**actor.metadata.asymmetric_gate)
    dep_history = ObservationHistory(frame_dim=29, steps=3)

    points = [(v.pose.position.x, v.pose.position.y) for v in reference.poses]
    for step_idx in range(4):
        # Slightly vary inputs across steps to exercise multi-frame history stacking.
        data["odom"].twist.twist.linear.x = 0.60 + 0.03 * step_idx
        data["imu"].angular_velocity.x = 0.20 + 0.10 * step_idx
        env_obs, env_info = env._observe()
        env.asymmetric_gate.commit(env_info["asymmetric_gate"])
        env.obs_history.commit(env._last_frame_obs)

        lin_acc, roll, pitch = imu_features(
            [data["imu"].linear_acceleration.x, data["imu"].linear_acceleration.y, data["imu"].linear_acceleration.z],
            [data["imu"].orientation.x, data["imu"].orientation.y, data["imu"].orientation.z, data["imu"].orientation.w],
        )
        t_lin_acc, t_roll, t_pitch = train_imu_features(
            [data["imu"].linear_acceleration.x, data["imu"].linear_acceleration.y, data["imu"].linear_acceleration.z],
            [data["imu"].orientation.x, data["imu"].orientation.y, data["imu"].orientation.z, data["imu"].orientation.w],
        )
        assert np.allclose(lin_acc, t_lin_acc, atol=1e-12)
        assert roll == pytest.approx(t_roll, abs=1e-12)
        assert pitch == pytest.approx(t_pitch, abs=1e-12)

        ct, he, prog, rem = path_features(env_info["amcl_x"], env_info["amcl_y"], env_info["amcl_yaw"], points)
        t_ct, t_he, t_prog, t_rem = train_path_features(
            env_info["amcl_x"], env_info["amcl_y"], env_info["amcl_yaw"], points
        )
        assert (ct, he, prog, rem) == pytest.approx((t_ct, t_he, t_prog, t_rem), abs=1e-12)

        gate_val = dep_gate.peek(roll, data["imu"].angular_velocity.x, cross_track_m=ct)
        frame = build_frame_observation(
            cross_track=ct,
            heading_error=he,
            roll=roll,
            pitch=pitch,
            obs_acceleration=lin_acc,
            gyro=[data["imu"].angular_velocity.x, data["imu"].angular_velocity.y, data["imu"].angular_velocity.z],
            v_meas=data["odom"].twist.twist.linear.x,
            omega_meas=data["odom"].twist.twist.angular.z,
            cmd_linear_x=data["cmd"].linear.x,
            cmd_angular_z=data["cmd"].angular.z,
            wheel_vel_left=data["joints"].velocity[0],
            wheel_vel_right=data["joints"].velocity[1],
            tau_base_left=data["base"].data[0],
            tau_base_right=data["base"].data[1],
            last_action=env.last_action,
            tau_res_left=data["residual"].data[0],
            tau_res_right=data["residual"].data[1],
            asymmetric_gate_val=gate_val,
            eso_dist_torque_linear=-0.95,
            eso_dist_torque_yaw=0.44,
            metadata=actor.metadata,
        )
        dep_obs = np.clip(dep_history.peek(frame), -10.0, 10.0)
        dep_gate.commit(gate_val)
        dep_history.commit(frame)

        assert dep_obs.shape == (87,)
        assert np.allclose(dep_obs, env_obs, atol=1e-6), f"Step {step_idx} obs mismatch"

        # Verify decode_speed_diff_residual parity as well.
        dep_dec = decode_speed_diff_residual([-0.4, 0.7], gate_val, 0.65, 0.25, 0.25)
        trn_dec = train_decode_speed_diff([-0.4, 0.7], gate_val, 0.65, 0.25, 0.25)
        assert np.allclose(dep_dec[0], trn_dec[0], atol=1e-12)
        assert dep_dec[1] == pytest.approx(trn_dec[1], abs=1e-12)
        assert dep_dec[2] == pytest.approx(trn_dec[2], abs=1e-12)


@pytest.mark.parametrize(
    "mount_rpy_deg",
    [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 90.0),
        (0.0, 0.0, 180.0),
        (90.0, 0.0, 0.0),
        (180.0, 0.0, 0.0),
        (0.0, 90.0, 0.0),
        (0.0, 180.0, 0.0),
        (180.0, 0.0, 90.0),
    ],
)
def test_rotate_imu_to_base_all_mountings(mount_rpy_deg):
    # Robot base has true roll=+7 deg, pitch=-5 deg, yaw=+20 deg, plus body gyro and linear accel.
    base_rpy_deg = (7.0, -5.0, 20.0)
    q_w_b = _quat_from_rpy_deg(*base_rpy_deg)
    r_w_b = _rot_from_rpy_deg(*base_rpy_deg)
    r_b_i = _rot_from_rpy_deg(*mount_rpy_deg)
    q_b_i = _quat_from_rpy_deg(*mount_rpy_deg)

    true_lin_acc_b = np.array([0.8, -0.4, 0.3], dtype=np.float64)
    true_gyro_b = np.array([0.25, -0.15, 0.40], dtype=np.float64)
    gravity_w = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
    specific_force_b = true_lin_acc_b + r_w_b.T @ gravity_w

    # Simulate what the mounted IMU measures in imu_link: v_I = R_{B<-I}^T v_B, q_{W<-I} = q_{W<-B} * q_{B<-I}.
    accel_i = r_b_i.T @ specific_force_b
    gyro_i = r_b_i.T @ true_gyro_b
    q_w_i = _quat_mul_xyzw(q_w_b, q_b_i)

    acc_b, gyro_b, quat_b = rotate_imu_to_base(accel_i, gyro_i, q_w_i, mount_rpy_deg)
    assert np.allclose(acc_b, specific_force_b, atol=1e-10)
    assert np.allclose(gyro_b, true_gyro_b, atol=1e-10)

    lin_acc, roll, pitch = imu_features(acc_b, quat_b)
    assert np.allclose(lin_acc, true_lin_acc_b, atol=1e-10)
    assert math.degrees(roll) == pytest.approx(base_rpy_deg[0], abs=1e-8)
    assert math.degrees(pitch) == pytest.approx(base_rpy_deg[1], abs=1e-8)


def test_lpf_parity_with_features_timed_samples_and_butterworth_response():
    # 1. Exact bit-for-bit parity between CausalFirstOrderLPF and rl_training/features.py TimedSamples.
    dt = 0.02  # 50 Hz
    cutoff_hz = 5.0
    ts = TimedSamples(max_gap=0.03, cutoff_hz=cutoff_hz, expected_period=dt)
    lpf = CausalFirstOrderLPF(cutoff_hz=cutoff_hz, default_dt=dt)

    rng = np.random.default_rng(99)
    raw_samples = rng.normal(0.0, 2.0, size=(60, 3))
    stamps = [1.0 + i * dt for i in range(60)]
    for t, sample in zip(stamps, raw_samples):
        ts.append(t, sample)
    ts.reset(stamps[0])
    consumed = ts.consume(stamps[0], stamps[-1])

    ts_filtered = [np.asarray(consumed["left_sample"]["filtered"], dtype=np.float64)] + [
        np.asarray(s["filtered"], dtype=np.float64) for s in consumed["samples"]
    ]
    lpf_filtered = [lpf.update(sample, stamp_s=t) for t, sample in zip(stamps, raw_samples)]
    assert len(ts_filtered) == len(lpf_filtered) == 60
    for expected, actual in zip(ts_filtered, lpf_filtered):
        assert np.allclose(actual, expected, atol=1e-12)

    # 2. LowPass2ndOrder pure-NumPy 2nd-order Butterworth 5 Hz @ 50 Hz checks:
    #    unity DC gain (steady-state parity with TimedSamples), -3 dB at 5 Hz, strong rejection at 20 Hz.
    butter = LowPass2ndOrder(cutoff_hz=5.0, sample_rate_hz=50.0)
    dc_vec = np.array([1.2, -0.7, 0.4])
    for _ in range(50):
        out_dc = butter.update(dc_vec)
    assert np.allclose(out_dc, dc_vec, atol=1e-12)

    # Measure sinusoidal steady-state gain at cutoff (5 Hz -> ~1/sqrt(2)) and stopband (20 Hz -> << 0.1).
    def sine_gain(freq_hz: float) -> float:
        flt = LowPass2ndOrder(cutoff_hz=5.0, sample_rate_hz=50.0)
        ys = []
        for k in range(400):
            x = np.array([math.sin(2.0 * math.pi * freq_hz * k * dt)])
            ys.append(float(flt.update(x)[0]))
        tail = np.asarray(ys[200:])
        return float(np.sqrt(2.0 * np.mean(tail * tail)))

    assert sine_gain(5.0) == pytest.approx(1.0 / math.sqrt(2.0), abs=0.02)
    assert sine_gain(20.0) < 0.05


def _make_runner(**safety_kwargs) -> RealRobotPolicyRunner:
    actor = NumpySacActor.from_npz(DEFAULT_OUTPUT)
    return RealRobotPolicyRunner(actor, SafetyConfig(**safety_kwargs))


def _feed_nominal_imu(runner: RealRobotPolicyRunner, now_s: float, *, roll_deg=3.5, pitch_deg=0.5, gx=0.6):
    q = _quat_from_rpy_deg(roll_deg, pitch_deg, 0.0)
    r_w_b = _rot_from_rpy_deg(roll_deg, pitch_deg, 0.0)
    accel = r_w_b.T @ np.array([0.0, 0.0, 9.80665]) + np.array([0.1, 0.5, 0.4])
    runner.update_imu(accel, (gx, 0.05, 0.1), q, stamp_s=now_s, received_monotonic_s=now_s)


def test_shadow_mode_gain_scale_deadband_watchdog_and_tilt_estop():
    adrc_state = [0.6, 0.7, 0.0, 0.0, -0.3, 0.25, 0.55, 0.05, 0.30, 0.35]
    motor_fb = (9.0, 9.4)
    cmd_vel = (0.75, 0.10)

    # 1. Shadow Mode (dry_run=True): computes full policy output, publishes neutral PURE_ADRC.
    runner = _make_runner(dry_run=True, residual_gain_scale=0.3, sensor_timeout_s=0.15)
    t = 10.0
    _feed_nominal_imu(runner, t, roll_deg=4.0, gx=0.7)
    out_shadow = runner.step(
        now_s=t,
        motor_fb=motor_fb,
        motor_fb_stamp_s=t,
        adrc_state=adrc_state,
        adrc_state_stamp_s=t,
        cmd_vel=cmd_vel,
        cmd_vel_stamp_s=t,
        cross_track=0.06,
        heading_error=0.05,
        nav_path_active=True,
    )
    assert out_shadow.dry_run is True
    assert out_shadow.watchdog_ok is True
    assert out_shadow.gate > 0.5
    assert out_shadow.rl_action == (1.0, 0.0, 0.0, MODE_PURE_ADRC)
    assert out_shadow.applied_res == (0.0, 0.0)
    assert out_shadow.applied_speed_scale == pytest.approx(1.0)
    assert out_shadow.inference_ms >= 0.0

    # 2. Active Mode + residual_gain_scale progressive scaling (0.3 vs 1.0) & enable_speed_scale toggle.
    runner_03 = _make_runner(dry_run=False, residual_gain_scale=0.3, enable_speed_scale=True)
    runner_10 = _make_runner(dry_run=False, residual_gain_scale=1.0, enable_speed_scale=False)
    _feed_nominal_imu(runner_03, t, roll_deg=4.0, gx=0.7)
    _feed_nominal_imu(runner_10, t, roll_deg=4.0, gx=0.7)
    out_03 = runner_03.step(
        now_s=t, motor_fb=motor_fb, motor_fb_stamp_s=t, adrc_state=adrc_state,
        adrc_state_stamp_s=t, cmd_vel=cmd_vel, cmd_vel_stamp_s=t, cross_track=0.06,
    )
    out_10 = runner_10.step(
        now_s=t, motor_fb=motor_fb, motor_fb_stamp_s=t, adrc_state=adrc_state,
        adrc_state_stamp_s=t, cmd_vel=cmd_vel, cmd_vel_stamp_s=t, cross_track=0.06,
    )
    assert out_03.mode_cmd == MODE_ADRC_SAC
    assert out_03.rl_action[3] == MODE_ADRC_SAC
    assert out_03.raw_diff_nm == pytest.approx(out_10.raw_diff_nm, abs=1e-6)
    assert out_03.applied_res[0] == pytest.approx(-out_03.applied_res[1], abs=1e-9)
    assert out_03.applied_res[1] == pytest.approx(0.3 * out_03.raw_diff_nm, abs=1e-7)
    assert out_10.applied_res[1] == pytest.approx(out_10.raw_diff_nm, abs=1e-7)
    assert out_10.applied_speed_scale == pytest.approx(1.0)

    # 3. Stop-speed deadband zeroes residual torque and forces speed_scale=1.0 at rest.
    t2 = t + 0.05
    _feed_nominal_imu(runner_03, t2, roll_deg=4.0, gx=0.7)
    out_stop = runner_03.step(
        now_s=t2, motor_fb=(0.0, 0.0), motor_fb_stamp_s=t2, adrc_state=adrc_state,
        adrc_state_stamp_s=t2, cmd_vel=(0.02, -0.03), cmd_vel_stamp_s=t2, cross_track=0.06,
    )
    assert out_stop.stop_deadband_active is True
    assert out_stop.rl_action == (1.0, 0.0, 0.0, MODE_ADRC_SAC)

    # 4. 150 ms stale-sensor watchdog drops to PURE_ADRC for stale IMU, motor_fb, adrc_state, or NaN.
    out_stale_motor = runner_03.step(
        now_s=t2 + 0.20, motor_fb=motor_fb, motor_fb_stamp_s=t2, adrc_state=adrc_state,
        adrc_state_stamp_s=t2 + 0.20, cmd_vel=cmd_vel, cmd_vel_stamp_s=t2 + 0.20,
    )
    assert out_stale_motor.watchdog_ok is False
    assert out_stale_motor.rl_action == (1.0, 0.0, 0.0, MODE_PURE_ADRC)
    assert "motor_fb_stale" in out_stale_motor.watchdog_reason
    assert "imu_stale" in out_stale_motor.watchdog_reason

    t3 = t2 + 0.30
    _feed_nominal_imu(runner_03, t3, roll_deg=1.0, gx=0.0)
    bad_adrc = list(adrc_state)
    bad_adrc[4] = float("nan")
    out_nan = runner_03.step(
        now_s=t3, motor_fb=motor_fb, motor_fb_stamp_s=t3, adrc_state=bad_adrc,
        adrc_state_stamp_s=t3, cmd_vel=cmd_vel, cmd_vel_stamp_s=t3,
    )
    assert out_nan.watchdog_ok is False
    assert out_nan.rl_action == (1.0, 0.0, 0.0, MODE_PURE_ADRC)
    assert "adrc_state_invalid" in out_nan.watchdog_reason

    # 5. 25 deg tilt E-stop overrides even dry_run=True and commands MODE_ESTOP (3.0).
    t4 = t3 + 0.05
    _feed_nominal_imu(runner, t4, roll_deg=26.5, pitch_deg=0.0, gx=0.1)
    out_roll_estop = runner.step(
        now_s=t4, motor_fb=motor_fb, motor_fb_stamp_s=t4, adrc_state=adrc_state,
        adrc_state_stamp_s=t4, cmd_vel=cmd_vel, cmd_vel_stamp_s=t4,
    )
    assert out_roll_estop.tilt_estop is True
    assert out_roll_estop.rl_action == (1.0, 0.0, 0.0, MODE_ESTOP)

    t5 = t4 + 0.05
    _feed_nominal_imu(runner_03, t5, roll_deg=0.0, pitch_deg=-27.0, gx=0.0)
    out_pitch_estop = runner_03.step(
        now_s=t5, motor_fb=motor_fb, motor_fb_stamp_s=t5, adrc_state=adrc_state,
        adrc_state_stamp_s=t5, cmd_vel=cmd_vel, cmd_vel_stamp_s=t5,
    )
    assert out_pitch_estop.tilt_estop is True
    assert out_pitch_estop.rl_action == (1.0, 0.0, 0.0, MODE_ESTOP)


def test_real_robot_yaml_and_launch_file_contract():
    yaml_path = ROOT / "src" / "nino_control" / "config" / "real_robot_sac.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    params = cfg["sac_residual_node"]["ros__parameters"]
    assert params["dry_run"] is True
    assert params["residual_gain_scale"] == pytest.approx(0.3)
    assert params["imu_to_base_rpy_deg"] == [0.0, 0.0, 0.0]
    assert params["control_rate_hz"] == pytest.approx(20.0)
    assert params["sensor_timeout_s"] == pytest.approx(0.15)
    assert params["stop_speed_threshold"] == pytest.approx(0.05)
    assert params["max_tilt_deg"] == pytest.approx(25.0)
    assert params["allow_teleop_without_plan"] is True
    assert params["wheel_radius"] == pytest.approx(0.060)
    assert params["wheel_separation"] == pytest.approx(0.345)

    # Verify launch file loads cleanly and declares all expected CLI launch arguments.
    import importlib.util

    launch_path = ROOT / "src" / "nino_control" / "launch" / "real_robot_adrc_sac.launch.py"
    spec = importlib.util.spec_from_file_location("real_robot_adrc_sac_launch", launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    arg_names = {
        entity.name
        for entity in ld.entities
        if hasattr(entity, "name") and isinstance(entity.name, str)
    }
    for required_arg in ("dry_run", "residual_gain_scale", "ctrl_mode", "imu_to_base_rpy_deg"):
        assert required_arg in arg_names


def test_sac_residual_node_ros2_roundtrip_and_wheel_odom():
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float64MultiArray, String

    from nino_control.sac_residual_node import SACResidualNode

    rclpy.init(
        args=[
            "--ros-args",
            "-p",
            f"model_path:={DEFAULT_OUTPUT}",
            "-p",
            "status_rate_hz:=20.0",
        ]
    )
    try:
        node = SACResidualNode()
        harness = Node("sac_test_harness")

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        qos_rel = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        pub_motor = harness.create_publisher(JointState, "/motor_fb", qos_be)
        pub_imu = harness.create_publisher(Imu, "/imu/data", qos_be)
        pub_adrc = harness.create_publisher(Float64MultiArray, "/adrc_state", qos_be)
        pub_cmd = harness.create_publisher(Twist, "/cmd_vel", qos_rel)

        rx_actions: list[list[float]] = []
        rx_status: list[dict] = []
        harness.create_subscription(
            Float64MultiArray, "/rl_action", lambda m: rx_actions.append(list(m.data)), qos_be
        )
        harness.create_subscription(
            String, "/sac_residual_status", lambda m: rx_status.append(json.loads(m.data)), qos_rel
        )

        exec_ = SingleThreadedExecutor()
        exec_.add_node(node)
        exec_.add_node(harness)

        def publish_sensors(roll_deg=3.0, vx=0.6):
            js = JointState()
            js.name = ["left_wheel", "right_wheel"]
            js.position = [1.0, 1.0]
            js.velocity = [10.0, 10.0]
            js.effort = [0.5, 0.5]
            pub_motor.publish(js)

            q = _quat_from_rpy_deg(roll_deg, 0.0, 0.0)
            imu = Imu()
            imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = (
                float(q[0]),
                float(q[1]),
                float(q[2]),
                float(q[3]),
            )
            imu.angular_velocity.x = 0.5
            imu.linear_acceleration.z = 9.81
            pub_imu.publish(imu)

            adrc = Float64MultiArray()
            adrc.data = [0.5, 0.5, 0.0, 0.0, -0.2, 0.1, 0.0, 0.0, 0.25, 0.25]
            pub_adrc.publish(adrc)

            tw = Twist()
            tw.linear.x = vx
            pub_cmd.publish(tw)

        from time import monotonic, sleep

        def pump_until(predicate, *, roll_deg=3.0, vx=0.6, timeout_s=1.0):
            deadline = monotonic() + timeout_s
            last_pub = 0.0
            while monotonic() < deadline:
                now = monotonic()
                if now - last_pub >= 0.02:
                    publish_sensors(roll_deg=roll_deg, vx=vx)
                    last_pub = now
                exec_.spin_once(timeout_sec=0.01)
                if predicate():
                    return
                sleep(0.002)

        # Spin in Shadow Mode (dry_run=True) until /rl_action and /sac_residual_status arrive.
        pump_until(
            lambda: bool(rx_actions) and bool(rx_status) and rx_status[-1]["watchdog_ok"],
            roll_deg=3.0,
            vx=0.6,
        )
        assert rx_actions, "Expected /rl_action publications"
        assert rx_actions[-1] == [1.0, 0.0, 0.0, MODE_PURE_ADRC]
        assert rx_status, "Expected /sac_residual_status JSON publications"
        assert rx_status[-1]["dry_run"] is True
        assert rx_status[-1]["watchdog_ok"] is True

        # Switch live to active ADRC+SAC (dry_run=False).
        res = node.set_parameters([Parameter("dry_run", value=False)])
        assert all(r.successful for r in res)
        rx_actions.clear()
        pump_until(lambda: bool(rx_actions) and rx_actions[-1][3] == MODE_ADRC_SAC, roll_deg=3.0, vx=0.6)
        assert rx_actions and rx_actions[-1][3] == MODE_ADRC_SAC
        assert 0.65 <= rx_actions[-1][0] <= 1.0

        # Trigger >25 deg tilt -> E-stop (mode_cmd = 3.0).
        rx_actions.clear()
        pump_until(lambda: bool(rx_actions) and rx_actions[-1][3] == MODE_ESTOP, roll_deg=28.0, vx=0.6)
        assert rx_actions and rx_actions[-1] == [1.0, 0.0, 0.0, MODE_ESTOP]

        node._publish_neutral_shutdown()
        exec_.shutdown()
        harness.destroy_node()
        node.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
