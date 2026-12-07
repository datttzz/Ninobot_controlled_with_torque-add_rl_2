"""Unit tests for Stage 2 SAC v3: speed_diff_gated, reward v3, split EMA, and decoupled obs."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'rl_training'))

from features import (
    AsymmetricGate,
    ObservationHistory,
    calculate_reward,
    decode_speed_diff_residual,
)
import ros_env


def test_decode_speed_diff_residual_zero_init_and_gating():
    # Zero-init action [0, 0] -> exact nominal speed (1.0) and zero residual torque.
    torques, speed_scale, diff = decode_speed_diff_residual(
        [0.0, 0.0], gate=1.0, min_speed_scale=0.65, diff_limit=0.25, total_limit=0.25
    )
    assert speed_scale == pytest.approx(1.0)
    assert diff == pytest.approx(0.0)
    assert torques == pytest.approx([0.0, 0.0])

    # Positive a_speed never exceeds 1.0; closed gate blocks differential torque.
    torques, speed_scale, diff = decode_speed_diff_residual(
        [0.8, 1.0], gate=0.0, min_speed_scale=0.65, diff_limit=0.25, total_limit=0.25
    )
    assert speed_scale == pytest.approx(1.0)
    assert diff == pytest.approx(0.0)
    assert torques == pytest.approx([0.0, 0.0])

    # Full slow-down + full positive diff with open gate.
    torques, speed_scale, diff = decode_speed_diff_residual(
        [-1.0, 1.0], gate=1.0, min_speed_scale=0.65, diff_limit=0.25, total_limit=0.25
    )
    assert speed_scale == pytest.approx(0.65)
    assert diff == pytest.approx(0.25)
    assert torques == pytest.approx([-0.25, 0.25])

    # Intermediate values.
    torques, speed_scale, diff = decode_speed_diff_residual(
        [-0.5, -0.5], gate=0.5, min_speed_scale=0.65, diff_limit=0.25, total_limit=0.25
    )
    assert speed_scale == pytest.approx(0.825)
    assert diff == pytest.approx(-0.0625)
    assert torques == pytest.approx([0.0625, -0.0625])

    with pytest.raises(ValueError):
        decode_speed_diff_residual([0.0, 0.0], gate=0.0, min_speed_scale=0.0, diff_limit=0.25, total_limit=0.25)
    with pytest.raises(ValueError):
        decode_speed_diff_residual([0.0, 0.0], gate=0.0, min_speed_scale=1.2, diff_limit=0.25, total_limit=0.25)


def test_reward_v3_log1p_vibration_pbrs_speed_hold_and_clip_penalty():
    weights = dict(
        version='integrated_tracking_vibration_v3',
        progress=20.0,
        tracking=3.5,
        vibration=1.5,
        cross_track_ref_m=0.03,
        heading_ref_rad=0.25,
        ay_ref_m_s2=1.41715590352671,
        az_ref_m_s2=1.94973166346566,
        pbrs_ct=8.0,
        pbrs_gamma=0.99,
        speed_hold=6.0,
        clip_penalty=0.25,
        effort=0.02,
        smoothness=0.25,
        time=0.05,
        success=30.0,
        failure=-30.0,
    )
    dt = 0.05
    integrals = dict(
        covered_s=dt,
        pose_squared_s=[0.0009 * dt, 0.01 * dt],  # rms cross_track = 3 cm
        imu_squared_s=[0.0, (1.41715590352671 ** 2) * dt, (2.0 * 1.94973166346566) ** 2 * dt],
    )
    action = np.array([-0.5, 0.2], dtype=np.float32)
    prev_action = np.array([0.0, 0.0], dtype=np.float32)

    total, terms = calculate_reward(
        1.0, 1.0375, 0.02, 0.10, np.zeros(3), action, prev_action, dt, None, weights,
        integrals=integrals, previous_cross_track=0.05, gate=0.0, speed_scale=0.65, clip_norm=0.5,
    )
    assert total == pytest.approx(sum(terms.values()))
    # vib_norm = 1.0 + 4.0 = 5.0 -> -1.5 * log1p(5.0) * 0.05
    assert terms['vibration'] == pytest.approx(-1.5 * math.log1p(5.0) * dt)
    # Cross-track improved from 0.05 -> 0.02 -> positive PBRS shaping!
    assert terms['pbrs_ct'] == pytest.approx(8.0 * (0.99 * 0.05 - 0.02))
    assert terms['pbrs_ct'] > 0.0
    # Gate closed (0.0) & speed_scale=0.65 -> anti-crawling penalty active.
    assert terms['speed_hold'] == pytest.approx(-6.0 * (1.0 - 0.0) * ((1.0 - 0.65) ** 2) * dt)
    # Clip penalty active.
    assert terms['clip_penalty'] == pytest.approx(-0.25 * 0.5 * dt)

    # dt-invariance of vibration density: 2x longer dt with same mean-square acceleration doubles r_vib.
    integrals_2dt = dict(
        covered_s=2 * dt,
        pose_squared_s=[x * 2 for x in integrals['pose_squared_s']],
        imu_squared_s=[x * 2 for x in integrals['imu_squared_s']],
    )
    _, terms_2dt = calculate_reward(
        1.0, 1.0375, 0.02, 0.10, np.zeros(3), action, prev_action, 2 * dt, None, weights,
        integrals=integrals_2dt, previous_cross_track=0.05, gate=1.0, speed_scale=0.65, clip_norm=0.0,
    )
    assert terms_2dt['vibration'] == pytest.approx(2.0 * terms['vibration'])
    # When gate=1.0 (over obstacle), slowing down incurs ZERO speed_hold penalty.
    assert terms_2dt['speed_hold'] == pytest.approx(0.0)

    # No global symlog distortion: cross-track gradient is independent of huge vibration spikes!
    integrals_low_vib = dict(covered_s=dt, pose_squared_s=[0.0004 * dt, 0.0], imu_squared_s=[0.0, 0.0, 0.0])
    integrals_low_vib_b = dict(covered_s=dt, pose_squared_s=[0.0016 * dt, 0.0], imu_squared_s=[0.0, 0.0, 0.0])
    integrals_hi_vib = dict(covered_s=dt, pose_squared_s=[0.0004 * dt, 0.0], imu_squared_s=[0.0, 100.0 * dt, 500.0 * dt])
    integrals_hi_vib_b = dict(covered_s=dt, pose_squared_s=[0.0016 * dt, 0.0], imu_squared_s=[0.0, 100.0 * dt, 500.0 * dt])
    r_lo_a, _ = calculate_reward(0., 0., 0.02, 0., np.zeros(3), prev_action, prev_action, dt, None, weights, integrals=integrals_low_vib)
    r_lo_b, _ = calculate_reward(0., 0., 0.02, 0., np.zeros(3), prev_action, prev_action, dt, None, weights, integrals=integrals_low_vib_b)
    r_hi_a, _ = calculate_reward(0., 0., 0.02, 0., np.zeros(3), prev_action, prev_action, dt, None, weights, integrals=integrals_hi_vib)
    r_hi_b, _ = calculate_reward(0., 0., 0.02, 0., np.zeros(3), prev_action, prev_action, dt, None, weights, integrals=integrals_hi_vib_b)
    assert (r_lo_b - r_lo_a) == pytest.approx(r_hi_b - r_hi_a, rel=1e-12)


def test_ros_env_v3_observation_names_and_values_without_coordinate_leak():
    from test_amcl_pipeline import fixture

    cfg = dict(
        action_mode='speed_diff_gated',
        include_remaining=False,
        include_eso_disturbance=False,
        include_body_eso_disturbance=True,
        include_body_vel_error=True,
        include_base_sat_ratio=True,
        history_steps=3,
    )
    frame, stacked = ros_env.observation_names_for_config(cfg)
    assert 'remaining' not in frame
    assert len(frame) == 29
    assert len(stacked) == 87
    assert frame[-7:] == [
        'asymmetric_gate',
        'eso_body_v', 'eso_body_omega',
        'vel_err_linear', 'vel_err_yaw',
        'base_sat_left', 'base_sat_right',
    ]

    env = fixture()
    env.cfg.update(cfg)
    env.asymmetric_gate = AsymmetricGate(norm='l2', cross_track_scale_m=0.04, delta_dead=0.35)
    env.gate_override = 0.4
    env.include_eso_disturbance = False
    env.include_body_eso_disturbance = True
    env.eso_body_linear_scale = 2.5
    env.eso_body_yaw_scale = 2.0
    env.include_body_vel_error = True
    env.include_base_sat_ratio = True
    env.base_torque_limit = 2.0
    env.obs_history = ObservationHistory(frame_dim=29, steps=3)
    env.observation_space = NS(shape=(87,))

    # Populate /odom, /cmd_vel, /wheel_torque_base, and /wheel_control_status on fake bridge.
    from std_msgs.msg import String
    data, received, reference, ref_hash, state = env.bridge.snapshot()
    data['odom'].twist.twist.linear.x = 0.50
    data['odom'].twist.twist.angular.z = 0.15
    data['cmd'].linear.x = 0.75
    data['cmd'].angular.z = 0.40
    data['base'].data = [-1.5, 0.8]
    status_payload = dict(
        stamp_s=1.0,
        wheel_velocity=[8.0, 8.0],
        wheel_target=[12.0, 12.0],
        saturated=[False, False],
        slew_limited=[False, False],
        control_cycles=100,
        slew_cycles=[0, 0],
        saturation_cycles=[0, 0],
        adrc_decoupled_enabled=True,
        adrc_body_disturbance_torque=[-1.25, 0.50],
    )
    data['control_status'] = String(data=json.dumps(status_payload))
    env.bridge.snapshot = lambda: (data, {k: received['odom'] for k in data}, reference, ref_hash, state)

    obs, info = env._observe()
    assert obs.shape == (87,)
    # Inspect the last 7 features of the latest frame (t0).
    assert obs[-7] == pytest.approx(0.4, abs=1e-6)             # asymmetric_gate
    assert obs[-6] == pytest.approx(-1.25 / 2.5, abs=1e-6)     # eso_body_v
    assert obs[-5] == pytest.approx(0.50 / 2.0, abs=1e-6)      # eso_body_omega
    assert obs[-4] == pytest.approx((0.75 - 0.50) / 0.5, abs=1e-6)  # vel_err_linear
    assert obs[-3] == pytest.approx(0.40 - 0.15, abs=1e-6)     # vel_err_yaw
    assert obs[-2] == pytest.approx(1.5 / 2.0, abs=1e-6)       # base_sat_left
    assert obs[-1] == pytest.approx(0.8 / 2.0, abs=1e-6)       # base_sat_right
    assert info['eso_body_disturbance_torque'] == pytest.approx([-1.25, 0.50])


def test_ros_env_speed_diff_gated_step_split_ema_and_v3_reward(monkeypatch):
    from test_transition_timing import fake_step_env

    env, clock, commands, _ = fake_step_env(monkeypatch)
    speed_scales = []
    env.bridge.command_speed_scale = lambda sc: speed_scales.append(float(sc))
    orig_wait = env._wait
    def wait_v3(predicate, timeout=None, residual=None, speed_scale=None):
        if residual is None:
            assert predicate()
            return
        orig_wait(predicate, timeout=timeout, residual=residual)
    env._wait = wait_v3
    env.cfg.update(action_mode='speed_diff_gated', residual_limit=0.25, step_seconds=0.05, sensor_timeout=0.75)
    env.min_speed_scale = 0.65
    env.diff_limit = 0.25
    env.action_ema_alphas = np.array([0.35, 0.75], dtype=np.float32)
    env.asymmetric_gate = AsymmetricGate(norm='l2', cross_track_scale_m=0.04, delta_dead=0.35)
    env.asymmetric_gate.commit(1.0)
    env.previous_cross_track = 0.05
    env.sensor_processing = dict(cutoff_hz=5.0, imu_max_gap_s=0.03, pose_max_gap_s=0.06, imu_period_s=0.02)
    env.weights = dict(
        version='integrated_tracking_vibration_v3',
        progress=20.0, tracking=3.5, vibration=1.5,
        cross_track_ref_m=0.03, heading_ref_rad=0.25,
        ay_ref_m_s2=1.41715590352671, az_ref_m_s2=1.94973166346566,
        pbrs_ct=8.0, pbrs_gamma=0.99, speed_hold=6.0, clip_penalty=0.25,
        effort=0.02, smoothness=0.25, time=0.05, success=30.0, failure=-30.0,
    )
    env.bridge.reward_samples_ready = lambda end: True
    env.bridge.mission_max_cross_track = 0.05
    env.bridge.take_reward_samples = lambda start, end: (
        dict(covered_s=end - start, pose_squared_s=[0.0004 * (end - start), 0.0],
             imu_squared_s=[0.0, 0.5 * (end - start), 1.0 * (end - start)]),
        dict(imu=dict(), pose=dict(left_sample={}, samples=[])),
    )
    obs87 = np.zeros(87, dtype=np.float32)

    def observe_v3(residual=None, speed_scale=None):
        clock.sim += 0.05
        clock.wall += 0.04
        return obs87, dict(
            progress=0.1, cross_track=0.02, heading_error=0.0,
            acceleration=[0., 0., 0.], asymmetric_gate=1.0,
            saturated=[True, False], slew_limited=[False, False],
        )

    env._fresh_observation = observe_v3
    _, reward, _, _, info = env.step([-1.0, 1.0])

    # Split EMA from last_action=[0, 0]: effective = [-0.35, 0.75]
    assert info['action'] == pytest.approx([-0.35, 0.75], abs=1e-6)
    expected_scale = 1.0 - 0.35 * (1.0 - 0.65)
    expected_diff = 1.0 * 0.75 * 0.25
    assert speed_scales[0] == pytest.approx(expected_scale, abs=1e-6)
    assert commands[0] == pytest.approx([-expected_diff, expected_diff], abs=1e-6)
    assert info['commanded_speed_scale'] == pytest.approx(expected_scale, abs=1e-6)
    assert info['clip_norm'] == pytest.approx(0.5)
    assert 'pbrs_ct' in info['reward_terms']
    assert 'speed_hold' in info['reward_terms']
    assert 'clip_penalty' in info['reward_terms']
    assert info['reward_terms']['pbrs_ct'] == pytest.approx(8.0 * (0.99 * 0.05 - 0.02))
    assert env.previous_cross_track == pytest.approx(0.02)
    assert math.isfinite(reward)


def test_sac_ladrc_decoupled_v3_and_effort_drive_configs_preserve_fair_limits():
    sac_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3.yaml').read_text(encoding='utf-8')
    )
    adrc_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled.yaml').read_text(encoding='utf-8')
    )
    lqr_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml').read_text(encoding='utf-8')
    )

    adrc_p = adrc_cfg['effort_drive']['ros__parameters']
    lqr_p = lqr_cfg['effort_drive']['ros__parameters']
    # Strict fairness check: shared physical actuator limits match LQR identically.
    for key in ('max_velocity_control_torque', 'max_effort_rate', 'max_wheel_torque',
                'max_wheel_acceleration', 'max_wheel_speed', 'control_rate'):
        assert adrc_p[key] == lqr_p[key], f'Fairness mismatch on {key}'
    assert adrc_p['adrc_enabled'] is False
    assert adrc_p['adrc_decoupled_enabled'] is True
    assert adrc_p['adrc_omega_c_linear'] == pytest.approx(45.0)
    assert adrc_p['adrc_omega_o_linear'] == pytest.approx(135.0)
    assert adrc_p['adrc_omega_c_yaw'] == pytest.approx(115.0)
    assert adrc_p['adrc_omega_o_yaw'] == pytest.approx(345.0)

    env_cfg = sac_cfg['environment']
    assert env_cfg['effort_drive_config'] == 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled.yaml'
    assert env_cfg['step_seconds'] == pytest.approx(0.05)
    assert env_cfg['worlds'] == [
        'long_hall.sdf', 'long_hall_ramp_7cm.sdf', 'long_hall.sdf', 'long_hall_pothole_2cm.sdf'
    ]
    assert env_cfg['include_remaining'] is False
    assert env_cfg['action_mode'] == 'speed_diff_gated'
    assert env_cfg['min_speed_scale'] == pytest.approx(0.65)
    assert env_cfg['diff_residual_limit'] == pytest.approx(0.25)
    assert env_cfg['action_ema_alpha_speed'] == pytest.approx(0.35)
    assert env_cfg['action_ema_alpha_diff'] == pytest.approx(0.75)

    rew_cfg = sac_cfg['reward']
    assert rew_cfg['version'] == 'integrated_tracking_vibration_v3'
    assert rew_cfg['tracking'] == pytest.approx(3.5)
    assert rew_cfg['cross_track_ref_m'] == pytest.approx(0.03)
    assert rew_cfg['vibration'] == pytest.approx(1.5)
    assert rew_cfg['pbrs_ct'] == pytest.approx(8.0)
    assert rew_cfg['speed_hold'] == pytest.approx(6.0)
    assert rew_cfg['clip_penalty'] == pytest.approx(0.25)
    assert rew_cfg['smoothness'] == pytest.approx(0.25)

    sac_p = sac_cfg['sac']
    assert sac_p['zero_init_actor'] is True
    assert sac_p['zero_init_log_std'] == pytest.approx(-2.5)
    assert sac_p['reward_transform'] == 'none'

    frame, stacked = ros_env.observation_names_for_config(env_cfg)
    assert len(frame) == 29
    assert len(stacked) == 87


def test_finetune_wo180_config_and_custom_milestones(tmp_path):
    from train import AbsoluteMilestoneCallback

    ft_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3_ft_wo180.yaml').read_text(encoding='utf-8')
    )
    nyq_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml').read_text(encoding='utf-8')
    )
    lqr_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml').read_text(encoding='utf-8')
    )

    nyq_p = nyq_cfg['effort_drive']['ros__parameters']
    lqr_p = lqr_cfg['effort_drive']['ros__parameters']
    for key in ('max_velocity_control_torque', 'max_effort_rate', 'max_wheel_torque',
                'max_wheel_acceleration', 'max_wheel_speed', 'control_rate'):
        assert nyq_p[key] == lqr_p[key], f'Fairness mismatch on {key}'
    assert nyq_p['adrc_omega_o_yaw'] == pytest.approx(180.0)
    assert nyq_p['speed_scale_filter_tau'] == pytest.approx(0.0)
    assert nyq_p['speed_scale_release_low_speed'] == pytest.approx(0.15)
    assert nyq_p['speed_scale_release_high_speed'] == pytest.approx(0.35)

    assert ft_cfg['environment']['include_remaining'] is False
    assert ft_cfg['environment']['effort_drive_config'] == (
        'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml'
    )
    assert ft_cfg['sac']['learning_rate'] == pytest.approx(1e-4)
    assert ft_cfg['sac']['milestones'] == [15000, 30000]

    cb_default = AbsoluteMilestoneCallback(tmp_path)
    assert 50000 in cb_default.milestones and 100000 in cb_default.milestones
    cb_custom = AbsoluteMilestoneCallback(tmp_path, milestones=ft_cfg['sac']['milestones'])
    assert cb_custom.milestones == (15000, 30000)

    damped_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_damped.yaml').read_text(encoding='utf-8')
    )
    damped_p = damped_cfg['effort_drive']['ros__parameters']
    for key in ('max_velocity_control_torque', 'max_effort_rate', 'max_wheel_torque',
                'max_wheel_acceleration', 'max_wheel_speed', 'control_rate'):
        assert damped_p[key] == lqr_p[key], f'Fairness mismatch on {key}'
    assert damped_p['adrc_omega_c_yaw'] == pytest.approx(80.0)
    assert damped_p['adrc_omega_o_yaw'] == pytest.approx(160.0)
    assert damped_p['speed_scale_filter_tau'] == pytest.approx(0.0)

    ft_damped_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3_ft_wc80_wo160.yaml').read_text(encoding='utf-8')
    )
    assert ft_damped_cfg['environment']['include_remaining'] is False
    assert ft_damped_cfg['environment']['effort_drive_config'] == (
        'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_damped.yaml'
    )
    assert ft_damped_cfg['sac']['milestones'] == [15000, 30000]

    scratch_wo180_cfg = yaml.safe_load(
        (ROOT / 'rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3_wo180.yaml').read_text(encoding='utf-8')
    )
    assert scratch_wo180_cfg['environment']['include_remaining'] is False
    assert scratch_wo180_cfg['environment']['effort_drive_config'] == (
        'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml'
    )
    assert scratch_wo180_cfg['sac']['zero_init_actor'] is True
    assert scratch_wo180_cfg['sac']['learning_rate'] == pytest.approx(3e-4)
    assert scratch_wo180_cfg['sac']['milestones'] == [30000, 40000, 50000]


def test_pretrained_warmup_sac_saves_cleanly_with_unpicklable_env_lock(tmp_path):
    import threading
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import get_schedule_fn
    from train import PretrainedWarmupSAC, apply_zero_init_actor

    class LockedEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self._lock = threading.Lock()
            self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            self.actions_seen = []

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            with self._lock:
                self.actions_seen.append(np.asarray(action, dtype=np.float32).copy())
            return np.zeros(4, dtype=np.float32), 0.0, False, False, {}

    # Save a zero-init base policy (tight log_std=-6 so policy actions are ~0, unlike uniform random).
    env0 = LockedEnv()
    base = SAC('MlpPolicy', env0, device='cpu', learning_starts=10, buffer_size=64, batch_size=8)
    apply_zero_init_actor(base, log_std_bias=-6.0)
    init_zip = tmp_path / 'init_model.zip'
    base.save(str(init_zip))

    # Load via PretrainedWarmupSAC into an env holding an unpicklable threading.Lock.
    env1 = LockedEnv()
    lr = 1e-4
    ft = PretrainedWarmupSAC.load(
        str(init_zip),
        env=env1,
        device='cpu',
        force_reset=True,
        custom_objects={
            'learning_rate': lr,
            'lr_schedule': get_schedule_fn(lr),
            'learning_starts': 8,
            'batch_size': 8,
            'buffer_size': 64,
        },
    )
    ft.num_timesteps = 0
    ft._n_updates = 0
    assert '_sample_action' not in ft.__dict__

    # Warmup (6 < learning_starts=8): uses pretrained policy (~0), zero gradient updates.
    ft.learn(total_timesteps=6, reset_num_timesteps=True)
    assert ft._n_updates == 0
    assert len(env1.actions_seen) == 6
    assert max(float(np.max(np.abs(a))) for a in env1.actions_seen) < 0.1

    # Past learning_starts: performs updates and saves cleanly despite env._lock!
    ft.learn(total_timesteps=6, reset_num_timesteps=False)
    assert ft._n_updates > 0
    saved_zip = tmp_path / 'milestone_model.zip'
    ft.save(str(saved_zip))
    assert saved_zip.exists() and saved_zip.stat().st_size > 0

    # Reloads cleanly with vanilla SAC.load and produces identical deterministic actions.
    reloaded = SAC.load(str(saved_zip), device='cpu')
    obs = np.zeros(4, dtype=np.float32)
    a_ft, _ = ft.predict(obs, deterministic=True)
    a_re, _ = reloaded.predict(obs, deterministic=True)
    assert np.allclose(a_ft, a_re, atol=1e-6)
