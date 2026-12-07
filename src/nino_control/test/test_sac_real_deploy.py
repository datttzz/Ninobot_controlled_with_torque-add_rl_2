"""Unit tests for the pure-NumPy Raspberry Pi 5 + Laptop SAC v3 real-robot deployment stack."""

from __future__ import annotations

import ast
import importlib.util
import json
from math import cos, pi, radians, sin
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
ACTOR_NPZ = REPO_ROOT / "src" / "nino_control" / "config" / "opt1_100k_actor.npz"
YAML_CONFIG = REPO_ROOT / "src" / "nino_control" / "config" / "real_robot_sac.yaml"
LAUNCH_FILE = REPO_ROOT / "src" / "nino_control" / "launch" / "real_robot_adrc_sac.launch.py"
POLICY_PY = REPO_ROOT / "src" / "nino_control" / "nino_control" / "sac_policy.py"
NODE_PY = REPO_ROOT / "src" / "nino_control" / "nino_control" / "sac_residual_node.py"
CHECKPOINT_ZIP = (
    REPO_ROOT
    / "rl_training"
    / "runs"
    / "train_20261203_181748_612956"
    / "checkpoints"
    / "step_100000"
    / "model.zip"
)

if str(REPO_ROOT / "src" / "nino_control") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "nino_control"))
if str(REPO_ROOT / "rl_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "rl_training"))

from nino_control.sac_policy import (  # noqa: E402
    MODE_ADRC_SAC,
    MODE_ESTOP,
    MODE_PURE_ADRC,
    MODE_VELOCITY_PI,
    AsymmetricGate,
    CausalFirstOrderLPF,
    NumpySACActor,
    ObservationHistory,
    SACResidualController,
    SafetyConfig,
    SecondOrderButterworthLPF,
    build_opt1_frame_obs,
    compute_path_features,
    decode_speed_diff_residual,
    imu_features,
    process_imu_sample,
    rotate_imu_to_base,
)


def _quat_from_rpy_rad(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return unit quaternion [x, y, z, w] for ZYX Euler angles (roll, pitch, yaw)."""
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    cr, sr = cos(hr), sin(hr)
    cp, sp = cos(hp), sin(hp)
    cy, sy = cos(hy), sin(hy)
    q = np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)


def _make_active_inputs(
    *,
    roll_deg: float = 4.0,
    pitch_deg: float = 0.0,
    gyro_x: float = 0.35,
    cmd_v: float = 0.75,
    cmd_w: float = 0.0,
    wheel_l: float = 10.0,
    wheel_r: float = 10.0,
    now_s: float = 10.0,
) -> dict:
    """Create a realistic fresh sensor bundle with non-trivial roll/gyro to open the gate."""
    q = _quat_from_rpy_rad(radians(roll_deg), radians(pitch_deg), 0.0)
    # Specific force in body frame for a stationary tilted robot: R_body_world @ [0, 0, g].
    x, y, z, w = q
    g_body = 9.80665 * np.array(
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        dtype=np.float64,
    )
    accel = g_body + np.array([0.1, 0.4, 0.2], dtype=np.float64)
    gyro = np.array([gyro_x, 0.05, 0.02], dtype=np.float64)
    # 10-float /adrc_state: [tau_base_L, tau_base_R, tau_res_L, tau_res_R,
    #                        eso_z2_v, eso_z2_omega, vel_err_v, vel_err_omega,
    #                        base_sat_L, base_sat_R]
    adrc_state = [0.60, 0.55, 0.0, 0.0, -0.45, 0.30, 0.15, -0.05, 0.30, 0.275]
    return {
        "accel": accel,
        "gyro": gyro,
        "quat": q,
        "motor_fb": (wheel_l, wheel_r),
        "adrc_state": adrc_state,
        "cmd_vel": (cmd_v, cmd_w),
        "now_s": now_s,
    }


def test_no_forbidden_ml_imports_in_deploy_modules():
    """sac_policy.py and sac_residual_node.py must have ZERO torch/SB3/rl_training imports."""
    forbidden = {"torch", "stable_baselines3", "rl_training", "gymnasium", "gym"}
    for path in (POLICY_PY, NODE_PY):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), f"{path.name} imports forbidden modules: {imported & forbidden}"

    # Subprocess isolation check: block torch/SB3/rl_training via meta_path and load .npz.
    probe = (
        "import sys\n"
        "class Blocker:\n"
        "  def find_spec(self, name, path, target=None):\n"
        "    if name.split('.')[0] in {'torch','stable_baselines3','rl_training','gymnasium'}:\n"
        "      raise ImportError('Blocked: ' + name)\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'src' / 'nino_control')!r})\n"
        "import numpy as np\n"
        "from nino_control.sac_policy import NumpySACActor\n"
        f"actor = NumpySACActor.from_npz({str(ACTOR_NPZ)!r})\n"
        "out = actor.predict(np.zeros(actor.obs_dim, dtype=np.float32))\n"
        "assert out.shape == (2,) and np.all(np.isfinite(out))\n"
        "print('OK', out.tolist())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip().startswith("OK ")


def test_exported_npz_sb3_parity_and_latency():
    """Verify opt1_100k_actor.npz matches SB3 < 1e-6 over 100 random inputs & runs < 1 ms."""
    from stable_baselines3 import SAC

    assert ACTOR_NPZ.is_file(), f"Missing exported actor archive: {ACTOR_NPZ}"
    actor = NumpySACActor.from_npz(ACTOR_NPZ)
    meta = actor.metadata

    assert meta.obs_dim == 87
    assert meta.frame_dim == 29
    assert meta.action_dim == 2
    assert meta.history_steps == 3
    assert meta.action_mode == "speed_diff_gated"
    assert meta.min_speed_scale == pytest.approx(0.65)
    assert meta.diff_residual_limit == pytest.approx(0.25)
    assert meta.action_ema_alpha_speed == pytest.approx(0.35)
    assert meta.action_ema_alpha_diff == pytest.approx(0.75)
    assert meta.asymmetric_gate["norm"] == "l2"
    assert meta.asymmetric_gate["cross_track_scale_m"] == pytest.approx(0.04)
    assert meta.sensor_processing["cutoff_hz"] == pytest.approx(5.0)
    assert meta.sensor_processing["imu_period_s"] == pytest.approx(0.02)
    assert len(meta.frame_obs_names) == 29
    assert len(meta.checkpoint_sha256) == 64

    model = SAC.load(str(CHECKPOINT_ZIP), device="cpu")
    rng = np.random.default_rng(12345)
    obs_batch = rng.uniform(-0.5, 0.5, size=(100, 87)).astype(np.float32)

    max_diff = 0.0
    for i in range(obs_batch.shape[0]):
        sb3_act, _ = model.predict(obs_batch[i], deterministic=True)
        np_act = actor.predict(obs_batch[i])
        max_diff = max(max_diff, float(np.max(np.abs(sb3_act - np_act))))
    assert max_diff < 1e-6, f"SB3 parity failed: max_diff={max_diff:.3e}"

    # Measure single-step CPU inference latency across 500 evaluations.
    sample = obs_batch[0]
    _ = actor.predict(sample)  # warm up
    t0 = perf_counter()
    for i in range(500):
        _ = actor.predict(obs_batch[i % 100])
    avg_ms = (perf_counter() - t0) * 1000.0 / 500.0
    assert avg_ms < 1.0, f"Pure-NumPy inference too slow: {avg_ms:.3f} ms"


def test_1to1_parity_with_rl_training_features_and_ros_env():
    """Verify exact numerical parity between sac_policy.py and rl_training/features.py + ros_env.py."""
    import features as rl_features
    import ros_env

    # 1. AsymmetricGate parity (l2 with cross_track_scale_m and linf)
    for kwargs in (
        dict(
            norm="l2",
            roll_scale_deg=2.0,
            gyro_x_scale_rad_s=0.45,
            cross_track_scale_m=0.04,
            delta_dead=0.35,
            delta_full=1.0,
            decay=0.5,
        ),
        dict(
            norm="linf",
            roll_deadzone_deg=0.5,
            roll_scale_deg=1.5,
            gyro_x_deadzone_rad_s=0.15,
            gyro_x_scale_rad_s=0.35,
            cross_track_scale_m=0.05,
            decay=0.5,
        ),
    ):
        g_dep = AsymmetricGate(**kwargs)
        g_ref = rl_features.AsymmetricGate(**kwargs)
        for roll, gx, ct in [
            (0.0, 0.0, 0.0),
            (0.02, 0.20, 0.01),
            (0.06, 0.50, 0.03),
            (0.0, 0.0, 0.0),
            (-0.04, -0.30, -0.02),
        ]:
            v_dep = g_dep.peek(roll, gx, cross_track_m=ct)
            v_ref = g_ref.peek(roll, gx, cross_track_m=ct)
            assert v_dep == pytest.approx(v_ref, abs=1e-12)
            assert g_dep.commit(v_dep) == pytest.approx(g_ref.commit(v_ref), abs=1e-12)

    # 2. ObservationHistory parity
    h_dep = ObservationHistory(frame_dim=29, steps=3)
    h_ref = rl_features.ObservationHistory(frame_dim=29, steps=3)
    rng = np.random.default_rng(7)
    for _ in range(6):
        f = rng.normal(size=29).astype(np.float32)
        assert np.array_equal(h_dep.peek(f), h_ref.peek(f))
        assert np.array_equal(h_dep.commit(f), h_ref.commit(f))
    h_dep.reset()
    h_ref.reset()
    f0 = rng.normal(size=29).astype(np.float32)
    assert np.array_equal(h_dep.peek(f0), h_ref.peek(f0))

    # 3. decode_speed_diff_residual parity
    for a0 in (-1.0, -0.5, 0.0, 0.4, 1.0):
        for a1 in (-1.0, -0.25, 0.0, 0.75, 1.0):
            for g in (0.0, 0.35, 1.0):
                t_d, sc_d, df_d = decode_speed_diff_residual([a0, a1], g, 0.65, 0.25, 0.25)
                t_r, sc_r, df_r = rl_features.decode_speed_diff_residual(
                    [a0, a1], g, 0.65, 0.25, 0.25
                )
                assert np.allclose(t_d, t_r, atol=1e-12)
                assert sc_d == pytest.approx(sc_r, abs=1e-12)
                assert df_d == pytest.approx(df_r, abs=1e-12)

    # 4. imu_features parity
    for _ in range(30):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        acc = rng.normal(size=3) * 5.0 + np.array([0.0, 0.0, 9.81])
        a_d, r_d, p_d = imu_features(acc, q)
        a_r, r_r, p_r = rl_features.imu_features(acc, q)
        assert np.allclose(a_d, a_r, atol=1e-12)
        assert r_d == pytest.approx(r_r, abs=1e-12)
        assert p_d == pytest.approx(p_r, abs=1e-12)

    # 5. compute_path_features parity
    pts = [(0.0, 0.0), (4.0, 0.0), (8.0, 2.0), (11.0, 2.0)]
    for x, y, yaw in [(1.5, 0.08, 0.12), (5.0, 0.35, -0.4), (10.5, 1.9, 0.05)]:
        assert compute_path_features(x, y, yaw, pts) == pytest.approx(
            rl_features.path_features(x, y, yaw, pts), abs=1e-12
        )

    # 6. CausalFirstOrderLPF parity vs rl_training/features.py TimedSamples (5 Hz @ 50 Hz)
    lpf = CausalFirstOrderLPF(cutoff_hz=5.0, default_dt=0.02)
    ts = rl_features.TimedSamples(max_gap=0.05, cutoff_hz=5.0, expected_period=0.02)
    samples = rng.normal(size=(15, 3))
    ts.append(0.0, samples[0])
    ts.reset(0.0)
    out0 = lpf.update(samples[0], stamp_s=0.0)
    assert np.allclose(out0, ts.seed[3], atol=1e-12)
    for k in range(1, 15):
        t_k = k * 0.02
        ts.append(t_k, samples[k])
        ts.consume((k - 1) * 0.02, t_k)
        out_k = lpf.update(samples[k], stamp_s=t_k)
        assert np.allclose(out_k, ts.seed[3], atol=1e-12)

    # 7. SecondOrderButterworthLPF (5 Hz @ 50 Hz): DC unity gain + high-freq attenuation
    bw = SecondOrderButterworthLPF(cutoff_hz=5.0, sample_rate_hz=50.0)
    dc = np.array([1.2, -0.5, 0.8])
    for _ in range(10):
        assert np.allclose(bw.update(dc), dc, atol=1e-12)
    bw.reset()
    t_vec = np.arange(200) / 50.0
    low_sig = np.sin(2.0 * pi * 1.0 * t_vec)   # 1 Hz passband
    high_sig = np.sin(2.0 * pi * 20.0 * t_vec)  # 20 Hz stopband
    bw_lo = SecondOrderButterworthLPF(cutoff_hz=5.0, sample_rate_hz=50.0)
    bw_hi = SecondOrderButterworthLPF(cutoff_hz=5.0, sample_rate_hz=50.0)
    y_lo = np.array([bw_lo.update([v])[0] for v in low_sig])
    y_hi = np.array([bw_hi.update([v])[0] for v in high_sig])
    assert float(np.max(np.abs(y_lo[50:]))) > 0.95
    assert float(np.max(np.abs(y_hi[50:]))) < 0.10

    # 8. Exact 87-dim stacked observation parity against rl_training/ros_env.py
    from std_msgs.msg import String as RosString

    sys.path.insert(0, str(REPO_ROOT / "rl_training" / "tests"))
    from test_amcl_pipeline import fixture

    cfg = dict(
        action_mode="speed_diff_gated",
        residual_limit=0.25,
        include_remaining=False,
        include_eso_disturbance=False,
        include_body_eso_disturbance=True,
        include_body_vel_error=True,
        include_base_sat_ratio=True,
        history_steps=3,
    )
    env = fixture()
    env.cfg.update(cfg)
    env.asymmetric_gate = rl_features.AsymmetricGate(
        norm="l2",
        roll_scale_deg=2.0,
        gyro_x_scale_rad_s=0.45,
        cross_track_scale_m=0.04,
        delta_dead=0.35,
        delta_full=1.0,
        decay=0.5,
    )
    env.gate_override = None
    env.include_eso_disturbance = False
    env.include_body_eso_disturbance = True
    env.eso_body_linear_scale = 2.5
    env.eso_body_yaw_scale = 2.0
    env.include_body_vel_error = True
    env.include_base_sat_ratio = True
    env.base_torque_limit = 2.0
    env.obs_history = rl_features.ObservationHistory(frame_dim=29, steps=3)
    env.observation_space = NS(shape=(87,))

    data, received, reference, ref_hash, state = env.bridge.snapshot()
    data["odom"].twist.twist.linear.x = 0.62
    data["odom"].twist.twist.angular.z = -0.14
    data["cmd"].linear.x = 0.75
    data["cmd"].angular.z = 0.25
    data["base"].data = [-1.1, 0.9]
    data["residual"].data = [-0.08, 0.08]
    data["joints"].name = ["left_wheel_joint", "right_wheel_joint"]
    data["joints"].velocity = [9.5, 10.3]
    env.last_action = np.array([-0.25, 0.40], dtype=np.float32)
    status_payload = dict(
        stamp_s=1.0,
        wheel_velocity=[9.5, 10.3],
        wheel_target=[11.0, 11.0],
        saturated=[False, False],
        slew_limited=[False, False],
        control_cycles=100,
        slew_cycles=[0, 0],
        saturation_cycles=[0, 0],
        adrc_decoupled_enabled=True,
        adrc_body_disturbance_torque=[-0.85, 0.42],
    )
    data["control_status"] = RosString(data=json.dumps(status_payload))
    env.bridge.snapshot = lambda: (
        data,
        {k: received["odom"] for k in data},
        reference,
        ref_hash,
        state,
    )

    obs_env, info_env = env._observe()
    imu_msg = data["imu"]
    acc_env, roll_env, pitch_env = imu_features(
        [
            imu_msg.linear_acceleration.x,
            imu_msg.linear_acceleration.y,
            imu_msg.linear_acceleration.z,
        ],
        [
            imu_msg.orientation.x,
            imu_msg.orientation.y,
            imu_msg.orientation.z,
            imu_msg.orientation.w,
        ],
    )
    actor = NumpySACActor.from_npz(ACTOR_NPZ)
    gate_dep = AsymmetricGate(**actor.metadata.asymmetric_gate)
    gate_val = gate_dep.peek(roll_env, imu_msg.angular_velocity.x, cross_track_m=info_env["cross_track"])
    frame_dep = build_opt1_frame_obs(
        cross_track=info_env["cross_track"],
        heading_error=info_env["heading_error"],
        roll=roll_env,
        pitch=pitch_env,
        obs_acceleration=acc_env,
        gyro=[
            imu_msg.angular_velocity.x,
            imu_msg.angular_velocity.y,
            imu_msg.angular_velocity.z,
        ],
        v_meas=0.62,
        omega_meas=-0.14,
        cmd_linear_x=0.75,
        cmd_angular_z=0.25,
        wheel_vel_left=9.5,
        wheel_vel_right=10.3,
        tau_base_left=-1.1,
        tau_base_right=0.9,
        last_action=[-0.25, 0.40],
        tau_res_left=-0.08,
        tau_res_right=0.08,
        asymmetric_gate_val=gate_val,
        eso_dist_torque_linear=-0.85,
        eso_dist_torque_yaw=0.42,
        metadata=actor.metadata,
    )
    hist_dep = ObservationHistory(frame_dim=29, steps=3)
    obs_dep = np.clip(hist_dep.peek(frame_dep), -10.0, 10.0)
    assert obs_dep.shape == (87,)
    assert np.allclose(obs_dep, obs_env, atol=1e-6)


def test_imu_to_base_rpy_deg_mounting_rotation():
    """Verify static IMU-to-base rotation correctly transforms accel, gyro, and orientation."""
    # Case 1: IMU PCB mounted yawed +90 deg around Z relative to base_link (R_{base<-imu} = Rz(+90)),
    # while robot itself is rolled +10 deg in world (R_{world<-base} = Rx(+10)).
    # In base_link: specific force = Rx(-10) @ [0, 0, g] = [0, g*sin(10), g*cos(10)]
    # In imu_link:  a_imu = Rz(-90) @ a_base = [g*sin(10), 0, g*cos(10)]
    roll_rad = radians(10.0)
    g = 9.80665
    a_base_true = np.array([0.0, g * sin(roll_rad), g * cos(roll_rad)], dtype=np.float64)
    # Rz(-90): x' = y, y' = -x, z' = z
    a_imu = np.array([a_base_true[1], -a_base_true[0], a_base_true[2]], dtype=np.float64)
    # Pure roll rate +0.5 rad/s around base +X appears as -0.5 rad/s around imu +Y.
    gyro_imu = np.array([0.0, -0.5, 0.0], dtype=np.float64)
    # q_{world<-imu} = q(Rx(+10)) * q(Rz(+90))
    q_wb = _quat_from_rpy_rad(roll_rad, 0.0, 0.0)
    q_bi = _quat_from_rpy_rad(0.0, 0.0, radians(90.0))
    # Multiply q_wb * q_bi
    x1, y1, z1, w1 = q_wb
    x2, y2, z2, w2 = q_bi
    q_wi = np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )

    acc_b, gyro_b, quat_b = rotate_imu_to_base(a_imu, gyro_imu, q_wi, rpy_deg=(0.0, 0.0, 90.0))
    assert np.allclose(acc_b, a_base_true, atol=1e-10)
    assert np.allclose(gyro_b, [0.5, 0.0, 0.0], atol=1e-10)
    lin_acc, gyro_b2, roll_est, pitch_est = process_imu_sample(
        a_imu, gyro_imu, q_wi, rpy_deg=(0.0, 0.0, 90.0)
    )
    assert np.allclose(lin_acc, [0.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(gyro_b2, [0.5, 0.0, 0.0], atol=1e-10)
    assert roll_est == pytest.approx(roll_rad, abs=1e-10)
    assert pitch_est == pytest.approx(0.0, abs=1e-10)


def test_controller_shadow_mode_dry_run_and_residual_gain_scale():
    """Verify Shadow Mode (dry_run=True) and progressive residual_gain_scale in [0, 1]."""
    actor = NumpySACActor.from_npz(ACTOR_NPZ)
    inp = _make_active_inputs(roll_deg=5.0, gyro_x=0.45, cmd_v=0.75)

    # 1. Shadow Mode (dry_run=True): computes raw action, outputs neutral PURE_ADRC.
    ctrl_shadow = SACResidualController(
        actor, SafetyConfig(dry_run=True, residual_gain_scale=0.3, ctrl_mode=0)
    )
    ctrl_shadow.update_imu(inp["accel"], inp["gyro"], inp["quat"], stamp_s=1.0, received_monotonic_s=inp["now_s"])
    out_shadow = ctrl_shadow.step(
        now_s=inp["now_s"],
        motor_fb=inp["motor_fb"],
        motor_fb_stamp_s=inp["now_s"],
        adrc_state=inp["adrc_state"],
        adrc_state_stamp_s=inp["now_s"],
        cmd_vel=inp["cmd_vel"],
        cmd_vel_stamp_s=inp["now_s"],
    )
    assert out_shadow.dry_run is True
    assert out_shadow.watchdog_ok is True
    assert out_shadow.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_PURE_ADRC))
    assert out_shadow.applied_speed_scale == pytest.approx(1.0)
    assert out_shadow.applied_res == pytest.approx((0.0, 0.0))
    assert out_shadow.gate > 0.5
    assert out_shadow.inference_ms >= 0.0
    assert np.allclose(ctrl_shadow.last_action, [0.0, 0.0])

    # 2. Active mode: compare residual_gain_scale = 0.0, 0.3, 1.0 on identical inputs.
    results = {}
    for gain in (0.0, 0.3, 1.0):
        ctrl = SACResidualController(
            actor, SafetyConfig(dry_run=False, residual_gain_scale=gain, ctrl_mode=0)
        )
        ctrl.update_imu(inp["accel"], inp["gyro"], inp["quat"], stamp_s=1.0, received_monotonic_s=inp["now_s"])
        out = ctrl.step(
            now_s=inp["now_s"],
            motor_fb=inp["motor_fb"],
            motor_fb_stamp_s=inp["now_s"],
            adrc_state=inp["adrc_state"],
            adrc_state_stamp_s=inp["now_s"],
            cmd_vel=inp["cmd_vel"],
            cmd_vel_stamp_s=inp["now_s"],
        )
        assert out.watchdog_ok is True
        assert out.mode_cmd == MODE_ADRC_SAC
        assert out.rl_action[3] == MODE_ADRC_SAC
        assert out.applied_res[0] == pytest.approx(-out.applied_res[1], abs=1e-12)
        assert abs(out.applied_res[0]) <= actor.metadata.residual_limit + 1e-12
        results[gain] = out

    assert results[0.0].applied_res == pytest.approx((0.0, 0.0))
    assert results[0.3].applied_res[1] == pytest.approx(
        0.3 * results[1.0].applied_res[1], abs=1e-7
    )
    assert results[1.0].applied_res[1] == pytest.approx(results[1.0].raw_diff_nm, abs=1e-7)

    # Verify /motor_fb kinematics & /adrc_state[6:8] vel_err landed in exact obs slots.
    last_obs = ctrl.last_stacked_obs
    assert last_obs is not None and last_obs.shape == (87,)
    # Frame t0 is the last 29 elements of the 87-dim stacked vector.
    t0 = last_obs[-29:]
    # wheel_radius=0.060, wheel_l=wheel_r=10.0 -> v_meas=0.60, omega_meas=0.0
    assert t0[10] == pytest.approx(0.60 / 0.5, abs=1e-6)  # speed
    assert t0[11] == pytest.approx(0.0, abs=1e-6)         # yaw_rate
    assert t0[25] == pytest.approx(inp["adrc_state"][6] / 0.5, abs=1e-6)  # vel_err_linear
    assert t0[26] == pytest.approx(inp["adrc_state"][7] / 1.0, abs=1e-6)  # vel_err_yaw
    assert t0[27] == pytest.approx(inp["adrc_state"][8], abs=1e-6)        # base_sat_left
    assert t0[28] == pytest.approx(inp["adrc_state"][9], abs=1e-6)        # base_sat_right


def test_controller_stop_speed_threshold():
    """Below stop_speed_threshold (0.05), active controller outputs zero residual & speed_scale=1.0."""
    actor = NumpySACActor.from_npz(ACTOR_NPZ)
    ctrl = SACResidualController(
        actor,
        SafetyConfig(dry_run=False, residual_gain_scale=1.0, stop_speed_threshold=0.05),
    )
    inp = _make_active_inputs(roll_deg=5.0, gyro_x=0.45, cmd_v=0.02, cmd_w=0.01)
    ctrl.update_imu(inp["accel"], inp["gyro"], inp["quat"], stamp_s=1.0, received_monotonic_s=inp["now_s"])
    out = ctrl.step(
        now_s=inp["now_s"],
        motor_fb=inp["motor_fb"],
        motor_fb_stamp_s=inp["now_s"],
        adrc_state=inp["adrc_state"],
        adrc_state_stamp_s=inp["now_s"],
        cmd_vel=inp["cmd_vel"],
        cmd_vel_stamp_s=inp["now_s"],
    )
    assert out.watchdog_ok is True
    assert out.stop_deadband_active is True
    assert out.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_ADRC_SAC))
    assert np.allclose(ctrl.last_action, [0.0, 0.0])


def test_controller_sensor_timeout_fallback_and_history_reset():
    """Stale sensors (>0.15s) or NaNs must output neutral fallback and reset history/gate/EMA."""
    actor = NumpySACActor.from_npz(ACTOR_NPZ)
    ctrl = SACResidualController(
        actor,
        SafetyConfig(dry_run=False, residual_gain_scale=0.5, sensor_timeout_s=0.15),
    )
    # Run 3 healthy ticks to populate obs_history, asymmetric_gate, and last_action.
    for k in range(3):
        t = 10.0 + k * 0.05
        inp = _make_active_inputs(roll_deg=5.0, gyro_x=0.45, now_s=t)
        ctrl.update_imu(inp["accel"], inp["gyro"], inp["quat"], stamp_s=t, received_monotonic_s=t)
        out = ctrl.step(
            now_s=t,
            motor_fb=inp["motor_fb"],
            motor_fb_stamp_s=t,
            adrc_state=inp["adrc_state"],
            adrc_state_stamp_s=t,
            cmd_vel=inp["cmd_vel"],
            cmd_vel_stamp_s=t,
        )
        assert out.watchdog_ok is True
    assert len(ctrl.obs_history.buffer) == 3
    assert ctrl.asymmetric_gate.value > 0.0

    # Stale IMU (> 0.15s) -> neutral fallback + full state reset.
    stale_t = 10.10 + 0.20
    out_stale = ctrl.step(
        now_s=stale_t,
        motor_fb=inp["motor_fb"],
        motor_fb_stamp_s=stale_t,
        adrc_state=inp["adrc_state"],
        adrc_state_stamp_s=stale_t,
        cmd_vel=inp["cmd_vel"],
        cmd_vel_stamp_s=stale_t,
    )
    assert out_stale.watchdog_ok is False
    assert "imu_stale" in out_stale.watchdog_reason
    assert out_stale.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_PURE_ADRC))
    assert len(ctrl.obs_history.buffer) == 0
    assert ctrl.asymmetric_gate.value == 0.0
    assert np.allclose(ctrl.last_action, [0.0, 0.0])

    # NaN in /adrc_state -> watchdog trips cleanly.
    t_nan = 11.0
    ctrl.update_imu(inp["accel"], inp["gyro"], inp["quat"], stamp_s=t_nan, received_monotonic_s=t_nan)
    bad_adrc = list(inp["adrc_state"])
    bad_adrc[4] = float("nan")
    out_nan = ctrl.step(
        now_s=t_nan,
        motor_fb=inp["motor_fb"],
        motor_fb_stamp_s=t_nan,
        adrc_state=bad_adrc,
        adrc_state_stamp_s=t_nan,
        cmd_vel=inp["cmd_vel"],
        cmd_vel_stamp_s=t_nan,
    )
    assert out_nan.watchdog_ok is False
    assert "adrc_state_invalid" in out_nan.watchdog_reason
    assert out_nan.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_PURE_ADRC))


def test_controller_max_tilt_estop_and_modes_and_teleop_toggle():
    """Verify tilt > max_tilt_deg triggers ctrl_mode=3 ESTOP, plus mode & plan toggles."""
    actor = NumpySACActor.from_npz(ACTOR_NPZ)

    # 1. Roll > 25 deg triggers ESTOP (ctrl_mode=3.0).
    ctrl = SACResidualController(
        actor, SafetyConfig(dry_run=False, residual_gain_scale=1.0, max_tilt_deg=25.0)
    )
    inp_tilt = _make_active_inputs(roll_deg=27.5, pitch_deg=0.0, now_s=20.0)
    ctrl.update_imu(
        inp_tilt["accel"], inp_tilt["gyro"], inp_tilt["quat"], stamp_s=20.0, received_monotonic_s=20.0
    )
    out_estop = ctrl.step(
        now_s=20.0,
        motor_fb=inp_tilt["motor_fb"],
        motor_fb_stamp_s=20.0,
        adrc_state=inp_tilt["adrc_state"],
        adrc_state_stamp_s=20.0,
        cmd_vel=inp_tilt["cmd_vel"],
        cmd_vel_stamp_s=20.0,
    )
    assert out_estop.tilt_estop is True
    assert out_estop.watchdog_ok is False
    assert out_estop.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_ESTOP))

    # 2. Pitch < -25 deg also triggers ESTOP (ctrl_mode=3.0).
    inp_pitch = _make_active_inputs(roll_deg=0.0, pitch_deg=-28.0, now_s=20.05)
    ctrl.update_imu(
        inp_pitch["accel"], inp_pitch["gyro"], inp_pitch["quat"], stamp_s=20.05, received_monotonic_s=20.05
    )
    out_pitch = ctrl.step(
        now_s=20.05,
        motor_fb=inp_pitch["motor_fb"],
        motor_fb_stamp_s=20.05,
        adrc_state=inp_pitch["adrc_state"],
        adrc_state_stamp_s=20.05,
        cmd_vel=inp_pitch["cmd_vel"],
        cmd_vel_stamp_s=20.05,
    )
    assert out_pitch.tilt_estop is True
    assert out_pitch.rl_action[3] == MODE_ESTOP

    # 3. Operator ctrl_mode=2 (VELOCITY_PI) emits neutral [1.0, 0.0, 0.0, 2.0].
    ctrl_pi = SACResidualController(
        actor, SafetyConfig(dry_run=False, ctrl_mode=2)
    )
    inp_ok = _make_active_inputs(roll_deg=3.0, now_s=21.0)
    ctrl_pi.update_imu(inp_ok["accel"], inp_ok["gyro"], inp_ok["quat"], stamp_s=21.0, received_monotonic_s=21.0)
    out_pi = ctrl_pi.step(
        now_s=21.0,
        motor_fb=inp_ok["motor_fb"],
        motor_fb_stamp_s=21.0,
        adrc_state=inp_ok["adrc_state"],
        adrc_state_stamp_s=21.0,
        cmd_vel=inp_ok["cmd_vel"],
        cmd_vel_stamp_s=21.0,
    )
    assert out_pi.watchdog_ok is True
    assert out_pi.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_VELOCITY_PI))

    # 4. allow_teleop_without_plan=False requires active nav path.
    ctrl_nav = SACResidualController(
        actor, SafetyConfig(dry_run=False, allow_teleop_without_plan=False)
    )
    ctrl_nav.update_imu(inp_ok["accel"], inp_ok["gyro"], inp_ok["quat"], stamp_s=21.0, received_monotonic_s=21.0)
    out_no_plan = ctrl_nav.step(
        now_s=21.0,
        motor_fb=inp_ok["motor_fb"],
        motor_fb_stamp_s=21.0,
        adrc_state=inp_ok["adrc_state"],
        adrc_state_stamp_s=21.0,
        cmd_vel=inp_ok["cmd_vel"],
        cmd_vel_stamp_s=21.0,
        nav_path_active=False,
    )
    assert out_no_plan.watchdog_ok is False
    assert "nav_path_unavailable" in out_no_plan.watchdog_reason
    assert out_no_plan.rl_action == pytest.approx((1.0, 0.0, 0.0, MODE_PURE_ADRC))


def test_yaml_config_defaults_and_launch_file_contract():
    """Verify safe YAML defaults and CLI launch arguments in real_robot_adrc_sac.launch.py."""
    cfg = yaml.safe_load(YAML_CONFIG.read_text(encoding="utf-8"))
    params = cfg["sac_residual_node"]["ros__parameters"]
    assert params["wheel_radius"] == pytest.approx(0.060)
    assert params["wheel_separation"] == pytest.approx(0.345)
    assert params["dry_run"] is True
    assert params["residual_gain_scale"] == pytest.approx(0.3)
    assert params["ctrl_mode"] == 0
    assert params["allow_teleop_without_plan"] is True
    assert params["imu_to_base_rpy_deg"] == [0.0, 0.0, 0.0]
    assert params["sensor_timeout_s"] == pytest.approx(0.15)
    assert params["max_tilt_deg"] == pytest.approx(25.0)
    assert params["motor_fb_topic"] == "/motor_fb"
    assert params["imu_topic"] == "/imu/data"
    assert params["adrc_state_topic"] == "/adrc_state"
    assert params["rl_action_topic"] == "/rl_action"
    assert params["status_topic"] == "/sac_residual_status"

    spec = importlib.util.spec_from_file_location("real_robot_adrc_sac_launch", LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    declared = {
        entity.name
        for entity in ld.entities
        if hasattr(entity, "name") and isinstance(entity.name, str)
    }
    for required_arg in (
        "dry_run",
        "residual_gain_scale",
        "ctrl_mode",
        "imu_to_base_rpy_deg",
        "allow_teleop_without_plan",
        "sim_topic_mode",
    ):
        assert required_arg in declared, f"Missing launch argument: {required_arg}"
