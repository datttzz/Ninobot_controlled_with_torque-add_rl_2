"""Unit tests for SAC v2 upgrades: IMU+Error gate, symlog reward, zero-init actor, and LADRC-Opt config."""
import math
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import pytest
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'rl_training'))

from features import AsymmetricGate, symlog_reward
from ros_env import observation_names_for_config
from train import apply_zero_init_actor


def test_symlog_reward_properties():
    assert symlog_reward(0.0) == 0.0
    for x in (0.01, 0.5, 1.0, 5.0, 20.0, 266.0):
        pos = symlog_reward(x)
        neg = symlog_reward(-x)
        assert pos == pytest.approx(math.log1p(x))
        assert neg == pytest.approx(-pos)
    # Strict monotonicity and dynamic-range compression (20x raw -> ~4.4x symlog).
    assert symlog_reward(-20.0) < symlog_reward(-1.0) < symlog_reward(0.0) < symlog_reward(1.0)
    ratio = abs(symlog_reward(-20.0)) / abs(symlog_reward(1.0))
    assert 4.0 < ratio < 5.0


def test_imu_plus_error_l2_gate_behavior_and_backward_compat():
    # Backward-compatible IMU-only gate ignores cross_track_m when cross_track_scale_m is None.
    legacy = AsymmetricGate(norm='l2', roll_scale_deg=2.0, gyro_x_scale_rad_s=0.45,
                            delta_dead=0.25, delta_full=1.0, decay=0.5)
    assert legacy.peek(0.0, 0.0, cross_track_m=0.10) == 0.0

    # Physics-guided IMU + cross-track error L2 gate (sac_ladrc_opt.yaml values).
    gate = AsymmetricGate(norm='l2', roll_scale_deg=2.0, gyro_x_scale_rad_s=0.45,
                          cross_track_scale_m=0.04, delta_dead=0.35, delta_full=1.0, decay=0.5)
    # Flat steady-state within deadzone: |e_y| <= 0.35 * 0.04 = 1.4 cm -> strictly 0.
    assert gate.peek(0.0, 0.0, cross_track_m=0.010) == 0.0
    assert gate.peek(0.0, 0.0, cross_track_m=-0.014) == pytest.approx(0.0)
    # Symmetric ramp with |e_y| = 2.7 cm and roll=0 -> e_asym = 0.675 -> g = (0.675-0.35)/0.65 = 0.5.
    assert gate.peek(0.0, 0.0, cross_track_m=0.027) == pytest.approx(0.5, abs=1e-6)
    # |e_y| >= 4.0 cm saturates gate at 1.0.
    assert gate.peek(0.0, 0.0, cross_track_m=-0.045) == pytest.approx(1.0)
    # Roll disturbance opens gate immediately even at e_y=0.
    assert gate.peek(math.radians(2.0), 0.0, cross_track_m=0.0) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        AsymmetricGate(norm='l2', cross_track_scale_m=0.0)
    with pytest.raises(ValueError):
        AsymmetricGate(norm='l2', cross_track_scale_m=-0.02)


class _DummyBoxEnv(gym.Env):
    def __init__(self, obs_dim=75):
        super().__init__()
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        raw_reward = -10.0 if self._step == 1 else 2.0
        terminated = self._step >= 2
        return np.ones(self.observation_space.shape, dtype=np.float32) * 0.5, raw_reward, terminated, False, {}


def test_zero_init_actor_starts_at_exact_zero_residual_and_tight_std():
    env = _DummyBoxEnv(obs_dim=75)
    model = SAC('MlpPolicy', env, policy_kwargs={'net_arch': [32, 32]}, device='cpu', seed=7)
    apply_zero_init_actor(model, log_std_bias=-2.5)

    rng = np.random.default_rng(42)
    for _ in range(8):
        obs = rng.normal(size=(75,)).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        assert np.allclose(action, [0.0, 0.0], atol=1e-7)

    assert np.allclose(model.actor.log_std.weight.detach().numpy(), 0.0)
    assert np.allclose(model.actor.log_std.bias.detach().numpy(), -2.5)


def test_symlog_wrapper_keeps_monitor_raw_and_transforms_step_reward(tmp_path):
    base = _DummyBoxEnv(obs_dim=4)
    mon = Monitor(base, str(tmp_path / 'monitor.csv'))
    wrapped = gym.wrappers.TransformReward(mon, symlog_reward)

    wrapped.reset(seed=1)
    _, r1, term1, _, _ = wrapped.step(np.zeros(2, dtype=np.float32))
    assert not term1
    assert r1 == pytest.approx(symlog_reward(-10.0))

    _, r2, term2, _, info2 = wrapped.step(np.zeros(2, dtype=np.float32))
    assert term2
    assert r2 == pytest.approx(symlog_reward(2.0))
    # Monitor inside TransformReward preserves exact raw episode reward (-10 + 2 = -8.0).
    assert info2['episode']['r'] == pytest.approx(-8.0)


def test_sac_ladrc_opt_configs_are_valid_and_consistent():
    sac_path = ROOT / 'rl_training/config/multi_terrain_075ms/sac_ladrc_opt.yaml'
    adrc_path = ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_opt.yaml'
    assert sac_path.is_file()
    assert adrc_path.is_file()

    sac_cfg = yaml.safe_load(sac_path.read_text(encoding='utf-8'))
    adrc_cfg = yaml.safe_load(adrc_path.read_text(encoding='utf-8'))

    params = adrc_cfg['effort_drive']['ros__parameters']
    assert params['adrc_enabled'] is True
    assert params['adrc_b0'] == pytest.approx(112.0)
    assert params['adrc_omega_c'] == pytest.approx(84.0)
    assert params['adrc_omega_o'] == pytest.approx(252.0)
    assert params['adrc_disturbance_limit'] == pytest.approx(1.5)

    env_cfg = sac_cfg['environment']
    assert env_cfg['effort_drive_config'] == 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_opt.yaml'
    assert env_cfg['action_ema_alpha'] == pytest.approx(0.30)
    assert env_cfg['common_residual_limit'] == pytest.approx(0.16)
    assert env_cfg['diff_residual_limit'] == pytest.approx(0.10)
    assert env_cfg['asymmetric_gate']['cross_track_scale_m'] == pytest.approx(0.04)
    assert env_cfg['asymmetric_gate']['delta_dead'] == pytest.approx(0.35)
    assert sac_cfg['reward']['smoothness'] == pytest.approx(0.35)
    assert sac_cfg['sac']['zero_init_actor'] is True
    assert sac_cfg['sac']['zero_init_log_std'] == pytest.approx(-2.5)
    assert sac_cfg['sac']['reward_transform'] == 'symlog'

    frame, stacked = observation_names_for_config(env_cfg)
    assert len(frame) == 25
    assert len(stacked) == 75
