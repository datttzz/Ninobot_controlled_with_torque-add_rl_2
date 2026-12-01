"""Unit tests for Method A: Soft Asymmetric Gate, (common, diff) decoding, and multi-world rotation."""
from math import radians
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import AsymmetricGate, decode_gated_residual
import ros_env


def test_asymmetric_gate_closed_on_flat_and_symmetric_ramps_and_open_on_roll():
    gate = AsymmetricGate(roll_deadzone_deg=0.5, roll_scale_deg=1.5,
                          gyro_x_deadzone_rad_s=0.15, gyro_x_scale_rad_s=0.35,
                          decay=0.5)
    # Within deadzone (flat ground or symmetric ramp): gate stays strictly 0.
    assert gate.peek(radians(0.0), 0.0) == 0.0
    assert gate.peek(radians(0.42), 0.10) == 0.0
    assert gate.value == 0.0

    # Single-wheel pothole / angled cable: roll = 2.0 deg -> raw = (2.0-0.5)/1.5 = 1.0.
    val = gate.peek(radians(2.0), 0.0)
    assert val == pytest.approx(1.0)
    # peek() must be idempotent and not mutate state until commit().
    assert gate.value == 0.0
    assert gate.peek(radians(0.0), 0.0) == 0.0

    gate.commit(val)
    assert gate.value == pytest.approx(1.0)
    # Exponential decay after impact clears.
    next_val = gate.peek(0.0, 0.0)
    assert next_val == pytest.approx(0.5)
    gate.commit(next_val)
    assert gate.peek(0.0, 0.0) == pytest.approx(0.25)

    gate.reset()
    assert gate.value == 0.0


def test_decode_gated_residual_blocks_diff_when_gate_closed_and_bounds_total():
    # Gate closed -> strictly equal torque to both wheels regardless of a_diff.
    torques, common, diff = decode_gated_residual([0.5, 1.0], gate=0.0,
                                                  common_limit=0.3, diff_limit=0.15, total_limit=0.3)
    assert common == pytest.approx(0.15)
    assert diff == pytest.approx(0.0)
    assert torques == pytest.approx([0.15, 0.15])

    # Gate fully open -> differential torque active and total bounded to +/-0.30.
    torques, common, diff = decode_gated_residual([0.8, 1.0], gate=1.0,
                                                  common_limit=0.3, diff_limit=0.15, total_limit=0.3)
    assert common == pytest.approx(0.24)
    assert diff == pytest.approx(0.15)
    assert torques == pytest.approx([0.09, 0.30])


def test_gated_env_observation_and_step_apply_consistent_gate(monkeypatch):
    from test_transition_timing import fake_step_env
    env, clock, commands, _ = fake_step_env(monkeypatch)
    env.cfg.update(action_mode='common_diff_gated')
    env.common_limit = 0.3
    env.diff_limit = 0.15
    env.asymmetric_gate = AsymmetricGate(roll_deadzone_deg=0.5, roll_scale_deg=1.5,
                                         gyro_x_deadzone_rad_s=0.15, gyro_x_scale_rad_s=0.35,
                                         decay=0.5)
    obs24 = np.zeros(24, dtype=np.float32)

    # Step 1: gate is 0.0 -> differential action must be blocked; step returns gate=1.0 for next obs.
    def observe_open(residual=None):
        clock.sim += 0.02
        clock.wall += 0.04
        return obs24, dict(progress=0.1, cross_track=0.0, heading_error=0.0,
                           acceleration=[0., 0., 0.], asymmetric_gate=1.0)

    env._fresh_observation = observe_open
    _, _, _, _, info1 = env.step([0.5, 1.0])
    assert commands[0] == pytest.approx([0.15, 0.15])
    assert info1['asymmetric_gate_applied'] == 0.0
    assert info1['commanded_diff_nm'] == 0.0
    assert env.asymmetric_gate.value == 1.0

    # Step 2: gate committed to 1.0 -> differential action is now applied.
    _, _, _, _, info2 = env.step([0.5, 1.0])
    assert commands[1] == pytest.approx([0.0, 0.30])
    assert info2['asymmetric_gate_applied'] == 1.0
    assert info2['commanded_diff_nm'] == pytest.approx(0.15)


def test_multi_world_round_robin_preserves_world_on_startup_retry():
    from startup import StartupFault
    env = object.__new__(ros_env.NinoResidualEnv)
    env.cfg = {'startup_attempts': 3}
    env.worlds = ['long_hall.sdf', 'long_hall_ramp_7cm.sdf', 'long_hall_pothole_2cm.sdf']
    env.episode_slot = -1
    env.current_world = env.worlds[0]
    env._np_random = None
    seen = []
    flaky = [True]

    def reset_once():
        seen.append(env.current_world)
        if flaky[0]:
            flaky[0] = False
            raise StartupFault('transient failure')
        return np.zeros(24, dtype=np.float32), {'world': env.current_world}

    env._reset_once = reset_once
    env._report_startup_retry = lambda *args: None

    w0 = env.reset(seed=1)[1]['world']
    w1 = env.reset(seed=2)[1]['world']
    w2 = env.reset(seed=3)[1]['world']
    w3 = env.reset(seed=4)[1]['world']
    assert [w0, w1, w2, w3] == [
        'long_hall.sdf', 'long_hall_ramp_7cm.sdf', 'long_hall_pothole_2cm.sdf', 'long_hall.sdf'
    ]
    # Retry on episode 1 must stay on long_hall.sdf, not skip ahead.
    assert seen[:2] == ['long_hall.sdf', 'long_hall.sdf']


def test_observation_history_idempotent_peek_and_rolling_commit():
    from features import ObservationHistory
    hist = ObservationHistory(frame_dim=2, steps=3)
    f0 = np.array([1.0, 2.0], dtype=np.float32)
    # Initial peek repeats f0 without mutating buffer.
    assert np.allclose(hist.peek(f0), [1, 2, 1, 2, 1, 2])
    assert len(hist.buffer) == 0
    hist.commit(f0)
    assert len(hist.buffer) == 3

    f1 = np.array([3.0, 4.0], dtype=np.float32)
    # Multiple peeks (e.g. observation retries) must not shift history.
    assert np.allclose(hist.peek(f1), [1, 2, 1, 2, 3, 4])
    assert np.allclose(hist.peek(f1), [1, 2, 1, 2, 3, 4])
    hist.commit(f1)

    f2 = np.array([5.0, 6.0], dtype=np.float32)
    assert np.allclose(hist.peek(f2), [1, 2, 3, 4, 5, 6])
    hist.commit(f2)

    f3 = np.array([7.0, 8.0], dtype=np.float32)
    assert np.allclose(hist.peek(f3), [3, 4, 5, 6, 7, 8])

    hist.reset()
    assert len(hist.buffer) == 0


def test_observation_names_for_position_invariant_and_history_configs():
    frame, stacked = ros_env.observation_names_for_config({})
    assert len(frame) == len(stacked) == 23 and 'remaining' in frame

    frame, stacked = ros_env.observation_names_for_config(
        dict(action_mode='common_diff_gated', include_remaining=False, history_steps=3))
    assert len(frame) == 23
    assert 'remaining' not in frame and frame[-1] == 'asymmetric_gate'
    assert len(stacked) == 69 and stacked[0] == 't-2:cross_track' and stacked[-1] == 't0:asymmetric_gate'

    frame_d, stacked_d = ros_env.observation_names_for_config(
        dict(action_mode='direct', include_remaining=False, history_steps=3))
    assert len(frame_d) == 22 and len(stacked_d) == 66


def test_observe_respects_include_remaining_false_history_and_gate_override():
    from test_amcl_pipeline import fixture
    from features import ObservationHistory
    env = fixture()
    env.cfg.update(include_remaining=False, action_mode='common_diff_gated')
    env.asymmetric_gate = AsymmetricGate()
    env.gate_override = 0.0
    env.obs_history = ObservationHistory(frame_dim=23, steps=3)
    env.observation_space = NS(shape=(69,))
    obs, info = env._observe()
    assert obs.shape == (69,)
    assert info['asymmetric_gate'] == 0.0
    env.gate_override = 1.0
    obs_open, info_open = env._observe()
    assert info_open['asymmetric_gate'] == 1.0
    assert obs_open[-1] == pytest.approx(1.0)


def test_l2_euclidean_asymmetric_gate_matches_smooth_energy_formula():
    import math
    gate = AsymmetricGate(norm='l2', roll_scale_deg=2.0, gyro_x_scale_rad_s=0.45,
                          delta_dead=0.25, delta_full=1.0, decay=0.5)
    # Inside deadzone (e_asym <= 0.25) -> strictly 0.0
    assert gate.peek(math.radians(0.3), 0.05) == 0.0
    # Combined roll + gyro_x at e_asym = sqrt(0.5^2 + 0.5^2) = 0.7071 -> (0.7071 - 0.25)/0.75
    val = gate.peek(math.radians(1.0), 0.225)
    expected = (math.hypot(0.5, 0.5) - 0.25) / 0.75
    assert val == pytest.approx(expected, abs=1e-6)
    gate.commit(val)
    # Decay tail holds 0.5 * prev when disturbance disappears
    assert gate.peek(0.0, 0.0) == pytest.approx(0.5 * expected, abs=1e-6)


def test_eso_obs_names_and_action_ema_smoothing(monkeypatch):
    from test_transition_timing import fake_step_env
    frame, stacked = ros_env.observation_names_for_config(
        dict(action_mode='common_diff_gated', include_remaining=False,
             include_eso_disturbance=True, history_steps=3))
    assert len(frame) == 25 and frame[-2:] == ['eso_dist_left', 'eso_dist_right']
    assert len(stacked) == 75

    env, clock, commands, _ = fake_step_env(monkeypatch)
    env.cfg.update(action_mode='common_diff_gated')
    env.common_limit = 0.3
    env.diff_limit = 0.15
    env.asymmetric_gate = AsymmetricGate()
    env.action_ema_alpha = 0.5
    env.asymmetric_gate.commit(0.0)
    obs24 = np.zeros(24, dtype=np.float32)

    def observe_closed(residual=None):
        clock.sim += 0.02
        clock.wall += 0.04
        return obs24, dict(progress=0.1, cross_track=0.0, heading_error=0.0,
                           acceleration=[0., 0., 0.], asymmetric_gate=0.0)

    env._fresh_observation = observe_closed
    # Raw action [1.0, 0.0] with alpha=0.5 from last_action=[0, 0] -> filtered [0.5, 0.0]
    _, _, _, _, info1 = env.step([1.0, 0.0])
    assert info1['raw_action'] == pytest.approx([1.0, 0.0])
    assert info1['action'] == pytest.approx([0.5, 0.0])
    assert commands[0] == pytest.approx([0.15, 0.15])
    # Next step raw [-1.0, 0.0] -> filtered 0.5*0.5 + 0.5*(-1.0) = -0.25 (no full reversal spike!)
    _, _, _, _, info2 = env.step([-1.0, 0.0])
    assert info2['action'] == pytest.approx([-0.25, 0.0])
    assert commands[1] == pytest.approx([-0.075, -0.075])
