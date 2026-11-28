#!/usr/bin/env python3
"""Diagnostic residual ablation runner on a fixed SAC checkpoint.

Tests controlled transformations of the deterministic SAC action:
- scale50: 0.5 * [a_L, a_R]  (tests whether scaling residual reduces ramp vibration)
- common_only: [avg, avg]    (removes differential R-L torque to isolate steering interference)
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ros_env import NinoResidualEnv, OBSERVATIONS
from runtime import resolve_device


def transform_action(raw_action, mode):
    action = np.asarray(raw_action, dtype=np.float32)
    if mode == 'full':
        return action
    if mode == 'scale50':
        return (0.5 * action).astype(np.float32)
    if mode == 'common_only':
        avg = float(0.5 * (action[0] + action[1]))
        return np.array([avg, avg], dtype=np.float32)
    if mode == 'diff_only':
        diff = float(0.5 * (action[1] - action[0]))
        return np.array([-diff, diff], dtype=np.float32)
    raise ValueError(f'Unknown ablation mode: {mode}')


def run_mode(mode, config, map_path, model_path, out_dir, episodes, seed, device, device_info):
    run_dir = out_dir / mode
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    metadata = dict(
        mode='evaluate_ablation',
        ablation_mode=mode,
        seed=seed,
        episodes=episodes,
        map=str(Path(map_path).resolve()),
        world=config['environment'].get('world', 'long_hall.sdf'),
        observations=OBSERVATIONS,
        action_order=['left', 'right'],
        action_scale_nm=config['environment']['residual_limit'],
        model=str(Path(model_path).resolve()),
        deterministic=True,
        device=device,
        device_info=device_info,
    )
    (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'=== Mode: {mode} | Run: {run_dir} ===', flush=True)

    env = Monitor(
        NinoResidualEnv(config, map_path, run_dir, residual_enabled=True),
        str(run_dir / 'monitor.csv'),
    )
    try:
        model = SAC.load(str(model_path), env=env, device=device)
        results = []
        for episode in range(episodes):
            ep_seed = seed + episode
            observation, info = env.reset(seed=ep_seed)
            total_reward, steps = 0.0, 0
            while True:
                raw_action = model.predict(observation, deterministic=True)[0]
                action = transform_action(raw_action, mode)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1
                if terminated or truncated:
                    break
            row = dict(
                episode=episode,
                seed=ep_seed,
                ablation_mode=mode,
                reward=total_reward,
                steps=steps,
                outcome=info['outcome'],
                path_sha256=info['path_sha256'],
                planning_requests=info['planning_requests'],
            )
            row.update({
                key: info[key]
                for key in (
                    'nav2_succeeded', 'amcl_task_pass', 'mission_pass',
                    'amcl_goal_xy_m', 'amcl_goal_yaw_rad',
                    'mission_max_cross_track_m', 'reward_version',
                )
                if key in info
            })
            results.append(row)
            (run_dir / 'result.json').write_text(json.dumps(results, indent=2))
            print(json.dumps(row), flush=True)
        return run_dir, results
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--modes', nargs='+', choices=['scale50', 'common_only', 'diff_only', 'full'],
                        default=['scale50', 'common_only'])
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', choices=['cuda', 'cpu', 'auto'], default='cpu')
    parser.add_argument('--headless', action='store_true', default=True)
    parser.add_argument('--out-dir', help='Optional explicit output directory')
    args = parser.parse_args()

    device, device_info = resolve_device(args.device)
    config = yaml.safe_load(Path(args.config).read_text())
    if args.headless:
        config['environment']['headless'] = True

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        out_dir = ROOT / 'runs' / ('diag_ablation_50k_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Output directory: {out_dir}', flush=True)
    torch.set_num_threads(1)

    manifest = {}
    for mode in args.modes:
        run_dir, results = run_mode(
            mode=mode,
            config=config,
            map_path=args.map,
            model_path=args.model,
            out_dir=out_dir,
            episodes=args.episodes,
            seed=args.seed,
            device=device,
            device_info=device_info,
        )
        manifest[mode] = dict(run_dir=str(run_dir), episodes=len(results))
        (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Completed all ablation modes:', json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
