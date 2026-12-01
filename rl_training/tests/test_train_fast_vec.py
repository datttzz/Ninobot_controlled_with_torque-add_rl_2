import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_all_models as tam
import train_fast_vec as tfv


def test_rotate_worlds_distributes_all_three_terrains():
    cfg = {'environment': {'world': 'long_hall.sdf', 'worlds': ['a.sdf', 'b.sdf', 'c.sdf']}}
    r0 = tfv.rotate_worlds(cfg, 0)['environment']
    r1 = tfv.rotate_worlds(cfg, 1)['environment']
    r2 = tfv.rotate_worlds(cfg, 2)['environment']
    assert r0['worlds'] == ['a.sdf', 'b.sdf', 'c.sdf'] and r0['world'] == 'a.sdf'
    assert r1['worlds'] == ['b.sdf', 'c.sdf', 'a.sdf'] and r1['world'] == 'b.sdf'
    assert r2['worlds'] == ['c.sdf', 'a.sdf', 'b.sdf'] and r2['world'] == 'c.sdf'
    # Original must stay untouched.
    assert cfg['environment']['worlds'] == ['a.sdf', 'b.sdf', 'c.sdf']


def test_compute_worker_cpu_sets_assigns_nonempty_disjoint_sets():
    sets = tfv.compute_worker_cpu_sets(6)
    assert len(sets) == 6
    assert all(len(s) >= 1 for s in sets)
    flat = [c for s in sets for c in s]
    assert len(flat) == len(set(flat))


def test_migrate_replay_buffer_1env_to_6env_preserves_exact_transitions():
    obs_space = gym.spaces.Box(-10.0, 10.0, (75,), dtype=np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    src = ReplayBuffer(200, obs_space, act_space, device='cpu', n_envs=1)
    for i in range(20):
        o = np.full((1, 75), float(i), dtype=np.float32)
        no = np.full((1, 75), float(i + 1), dtype=np.float32)
        a = np.array([[i * 0.01, -i * 0.01]], dtype=np.float32)
        r = np.array([float(i)], dtype=np.float32)
        d = np.array([float(i == 17)], dtype=np.float32)
        src.add(o, no, a, r, d, [{'TimeLimit.truncated': (i == 17)}])

    dst = ReplayBuffer(200, obs_space, act_space, device='cpu', n_envs=6)
    copied = tfv.migrate_replay_buffer_n_envs(src, dst)
    assert copied == 18  # (20 // 6) * 6 real transitions
    assert dst.pos == 3
    assert dst.size() * dst.n_envs == 18
    # Verify exact chronological rewards preserved across the 3x6 grid.
    expected = np.arange(18, dtype=np.float32).reshape(3, 6)
    np.testing.assert_allclose(dst.rewards[:3], expected)
    assert bool(dst.dones[2, 5]) is True
    assert bool(dst.timeouts[2, 5]) is True


def test_train_all_models_dry_run_with_n_envs_6(capsys):
    assert tam.main(['--dry-run', '--models', 'multi_ladrc_sac', '--n-envs', '6', '--steps', '100000']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['total_jobs'] == 1
    cmd = plan['jobs'][0]['command']
    assert Path(cmd[2]).name == 'train_fast_vec.py'
    assert '--n-envs' in cmd and cmd[cmd.index('--n-envs') + 1] == '6'
    assert '--world' not in cmd
