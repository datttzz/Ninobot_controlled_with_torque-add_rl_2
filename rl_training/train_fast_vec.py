#!/usr/bin/env python3
"""High-throughput vectorized SAC trainer using SubprocVecEnv for multi-core workstations.

Runs N isolated Gazebo + Nav2 instances in parallel (each with its own ROS_DOMAIN_ID,
GZ_PARTITION, staggered world rotation, and NUMA-local CPU affinity) feeding a single
shared SAC model and replay buffer on GPU with preserved 1:1 UTD ratio
(gradient_steps == n_envs).

Zero changes to robot URDF, SDF worlds, controller parameters, observations (75D),
asymmetric gate, action EMA, or reward function. Produces standard SB3 SAC .zip
checkpoints 100% compatible with train.py --mode evaluate and eval_multi_terrain_ours.py.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import zipfile

import numpy as np
import yaml

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from plotting_compat import prepare_matplotlib_namespace
prepare_matplotlib_namespace()

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from episode_outcome import InfrastructureFault
from ros_env import (
    NinoResidualEnv,
    TRANSITION_TIMING_FIELDS,
    observation_names_for_config,
)
from runtime import resolve_device, verify_model_device


MILESTONES = (50000, 70000, 100000, 125000, 150000)


def compute_worker_cpu_sets(n_envs: int, total_cpus: int | None = None) -> list[list[int]]:
    """Partition physical CPUs per worker keeping each worker inside a single NUMA node."""
    # Try reading NUMA node physical core lists from sysfs first.
    numa_nodes: list[list[int]] = []
    node_root = Path('/sys/devices/system/node')
    if node_root.is_dir():
        for node_dir in sorted(node_root.glob('node[0-9]*'), key=lambda p: int(p.name[4:])):
            cpulist_file = node_dir / 'cpulist'
            if not cpulist_file.is_file():
                continue
            cpus: list[int] = []
            for part in cpulist_file.read_text().strip().split(','):
                if '-' in part:
                    lo, hi = (int(x) for x in part.split('-', 1))
                    cpus.extend(range(lo, hi + 1))
                elif part:
                    cpus.append(int(part))
            if cpus:
                numa_nodes.append(cpus)

    if not numa_nodes:
        n_cpus = total_cpus or (os.cpu_count() or 1)
        numa_nodes = [list(range(n_cpus))]

    # Split workers across NUMA nodes evenly.
    worker_sets: list[list[int]] = []
    num_nodes = len(numa_nodes)
    counts_per_node = [n_envs // num_nodes + (1 if i < n_envs % num_nodes else 0) for i in range(num_nodes)]
    for node_idx, count in enumerate(counts_per_node):
        if count == 0:
            continue
        node_cpus = numa_nodes[node_idx]
        # Prefer first half (physical cores before SMT siblings when contiguous).
        chunk = max(1, len(node_cpus) // count)
        for slot in range(count):
            start = slot * chunk
            end = len(node_cpus) if slot == count - 1 else min(len(node_cpus), start + chunk)
            assigned = node_cpus[start:end] or node_cpus[:1]
            worker_sets.append(assigned)
    return worker_sets[:n_envs]


def rotate_worlds(config: dict, rank: int) -> dict:
    """Rotate environment.worlds by rank so parallel workers cover all terrains evenly."""
    cfg = deepcopy(config)
    worlds = cfg.get('environment', {}).get('worlds')
    if isinstance(worlds, list) and len(worlds) > 1:
        shift = rank % len(worlds)
        cfg['environment']['worlds'] = worlds[shift:] + worlds[:shift]
        cfg['environment']['world'] = cfg['environment']['worlds'][0]
    return cfg


def migrate_replay_buffer_n_envs(source: ReplayBuffer, target: ReplayBuffer) -> int:
    """Copy real transitions from a replay buffer with different n_envs into target.

    Preserves exact transition tuples without synthesizing fake transitions.
    Drops at most (total % target.n_envs) trailing transitions so each slot in
    the vectorized ring buffer holds genuine transitions.
    """
    src_size = source.size()
    if src_size == 0:
        return 0
    # Flatten chronological transitions from source ring buffer.
    if source.full:
        idx = np.concatenate([
            np.arange(source.pos, source.buffer_size),
            np.arange(0, source.pos),
        ])
    else:
        idx = np.arange(0, source.pos)

    obs = source.observations[idx].reshape(-1, *source.obs_shape)
    next_obs = source.next_observations[idx].reshape(-1, *source.obs_shape)
    actions = source.actions[idx].reshape(-1, source.action_dim)
    rewards = source.rewards[idx].reshape(-1)
    dones = source.dones[idx].reshape(-1)
    timeouts = source.timeouts[idx].reshape(-1) if source.handle_timeout_termination else None

    total = len(rewards)
    n_envs = target.n_envs
    usable = (total // n_envs) * n_envs
    if usable == 0:
        return 0
    # Keep the most recent usable transitions if source exceeds target capacity.
    max_cap = target.buffer_size * n_envs
    start = max(0, usable - max_cap)
    copied = 0
    for offset in range(start, usable, n_envs):
        sl = slice(offset, offset + n_envs)
        infos = [
            {'TimeLimit.truncated': bool(timeouts[offset + i])} if timeouts is not None else {}
            for i in range(n_envs)
        ]
        target.add(obs[sl], next_obs[sl], actions[sl], rewards[sl], dones[sl], infos)
        copied += n_envs
    return copied


def _make_worker_env(
    rank: int,
    config: dict,
    map_path: str,
    run_dir: str,
    base_domain_id: int,
    run_tag: str,
    cpu_set: list[int] | None,
    stagger_s: float,
    seed: int,
):
    """Top-level picklable factory for SubprocVecEnv(start_method='spawn')."""
    def _init():
        os.environ['ROS_DOMAIN_ID'] = str(base_domain_id + rank)
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        os.environ['GZ_IP'] = '127.0.0.1'
        os.environ['GZ_PARTITION'] = f'nino_vec_{run_tag}_w{rank}_{os.getpid()}'
        if cpu_set:
            try:
                os.sched_setaffinity(0, set(cpu_set))
            except OSError:
                pass
        if stagger_s > 0 and rank > 0:
            time.sleep(rank * stagger_s)
        worker_dir = Path(run_dir) / f'worker_{rank}'
        worker_dir.mkdir(parents=True, exist_ok=True)
        worker_cfg = rotate_worlds(config, rank)
        env = NinoResidualEnv(worker_cfg, map_path, worker_dir, residual_enabled=True)
        return Monitor(env, str(worker_dir / 'monitor.csv'))

    return _init


class VecTimingCallback(BaseCallback):
    """Log step count, gradient updates, and timing rows for laya_monitor_suite."""
    def __init__(self, path: Path, milestones: tuple[int, ...]):
        super().__init__()
        self.path = Path(path)
        self.milestones = milestones
        self.stream = None
        self.start_updates = 0

    def _on_training_start(self):
        self.start_updates = int(self.model._n_updates)
        self.stream = self.path.open('a', buffering=1, encoding='utf-8')

    def _on_step(self) -> bool:
        observed = int(self.model._n_updates)
        for index, info in enumerate(self.locals.get('infos', [])):
            row = dict(
                num_timesteps=int(self.num_timesteps),
                env_index=index,
                gradient_updates_completed_observed=observed,
                gradient_updates_at_training_start=self.start_updates,
                update_observation_stage='after_vec_env_step',
            )
            for key in (
                *TRANSITION_TIMING_FIELDS,
                'timing_episode_index',
                'timing_episode_step',
                'transition_timing_valid',
                'transition_timing_status',
                'outside_step_wall_origin',
            ):
                if key in info:
                    row[key] = info[key]
            self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        return True

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def _on_training_end(self):
        self.close()


def save_milestone_bundle(run: Path, model: SAC, milestone_label: int) -> Path:
    directory = run / 'checkpoints' / f'step_{milestone_label}'
    directory.mkdir(parents=True, exist_ok=False)
    model.save(str(directory / 'model'))
    model.save_replay_buffer(str(directory / 'replay_buffer.pkl'))
    for name in ('config.yaml', 'metadata.json'):
        shutil.copyfile(run / name, directory / name)
    evidence = dict(
        milestone_target=milestone_label,
        num_timesteps=int(model.num_timesteps),
        gradient_updates=int(model._n_updates),
        replay_pos=int(model.replay_buffer.pos),
        replay_full=bool(model.replay_buffer.full),
        replay_n_envs=int(model.replay_buffer.n_envs),
        save_stage='after_completed_vec_learn_and_workers_closed',
        model_sha256=hashlib.sha256((directory / 'model.zip').read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256((directory / 'replay_buffer.pkl').read_bytes()).hexdigest(),
    )
    (directory / 'checkpoint.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    for name in ('model.zip', 'replay_buffer.pkl'):
        (directory / name).chmod(0o444)
    return directory


def load_or_create_model(
    args: argparse.Namespace,
    config: dict,
    vec_env: SubprocVecEnv,
    device: str,
) -> SAC:
    parameters = deepcopy(config['sac'])
    net_arch = parameters.pop('net_arch')
    zero_init_actor = bool(parameters.pop('zero_init_actor', False))
    zero_init_log_std = float(parameters.pop('zero_init_log_std', -2.5))
    parameters.pop('reward_transform', None)
    # Preserve exact 1:1 Update-To-Data (UTD) ratio across n_envs.
    parameters['train_freq'] = (1, 'step')
    parameters['gradient_steps'] = args.n_envs

    if args.resume:
        source = Path(args.resume).resolve().parent
        if source.name == 'checkpoints':
            source = source.parent
        saved_config = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf-8'))
        saved_config['environment']['headless'] = True
        if saved_config != config:
            raise ValueError('Resume config differs from saved config; use the original --config')

        model = SAC.load(
            args.resume,
            env=vec_env,
            device=device,
            force_reset=True,
            custom_objects={
                'train_freq': (1, 'step'),
                'gradient_steps': args.n_envs,
            },
        )
        # Load replay buffer into a temporary holder so we can cleanly migrate
        # from 1-env (or different n_envs) into the current n_envs buffer.
        target_buffer = model.replay_buffer
        tmp_model = SAC.load(args.resume, device='cpu')
        tmp_model.load_replay_buffer(args.replay_buffer)
        src_buffer = tmp_model.replay_buffer
        if src_buffer.n_envs == target_buffer.n_envs and src_buffer.buffer_size == target_buffer.buffer_size:
            model.load_replay_buffer(args.replay_buffer)
            print(f'Replay buffer loaded directly (n_envs={src_buffer.n_envs}, size={src_buffer.size()})', flush=True)
        else:
            copied = migrate_replay_buffer_n_envs(src_buffer, target_buffer)
            print(
                f'Replay buffer migrated cleanly: {src_buffer.n_envs}-env ({src_buffer.size()} transitions) '
                f'-> {target_buffer.n_envs}-env ({copied} real transitions copied)',
                flush=True,
            )
        del tmp_model, src_buffer
        return model

    model = SAC(
        'MlpPolicy',
        vec_env,
        policy_kwargs={'net_arch': net_arch},
        device=device,
        seed=args.seed,
        verbose=1,
        **parameters,
    )
    if zero_init_actor:
        from train import apply_zero_init_actor
        apply_zero_init_actor(model, log_std_bias=zero_init_log_std)
    return model


def build_vec_env(
    args: argparse.Namespace,
    config: dict,
    run_dir: Path,
    run_tag: str,
    cpu_sets: list[list[int]] | None,
) -> SubprocVecEnv:
    fns = [
        _make_worker_env(
            rank=rank,
            config=config,
            map_path=str(Path(args.map).resolve()),
            run_dir=str(run_dir),
            base_domain_id=args.base_domain_id,
            run_tag=run_tag,
            cpu_set=cpu_sets[rank] if cpu_sets else None,
            stagger_s=args.stagger_seconds,
            seed=args.seed,
        )
        for rank in range(args.n_envs)
    ]
    return SubprocVecEnv(fns, start_method='spawn')


def run_once(args: argparse.Namespace) -> Path:
    device, device_info = resolve_device(args.device)
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    config['environment']['headless'] = True
    if args.mode == 'smoke':
        config['sac'].update(learning_starts=8, batch_size=8, buffer_size=1000, net_arch=[32, 32])
        config['environment']['max_episode_seconds'] = 2.0
        if args.steps == 100000:
            args.steps = 32

    run_tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run = (args.output_root.expanduser().resolve() if args.output_root else (RL_DIR / 'runs')) / f'vec{args.n_envs}_{args.mode}_{run_tag}'
    run.mkdir(parents=True)
    (run / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    cpu_sets = compute_worker_cpu_sets(args.n_envs) if args.pin_numa else None
    action_mode = config['environment'].get('action_mode', 'direct')
    frame_obs_names, obs_names = observation_names_for_config(config['environment'])
    action_order = (
        ['speed', 'diff'] if action_mode == 'speed_diff_gated'
        else ['common', 'diff'] if action_mode == 'common_diff_gated'
        else ['left', 'right']
    )

    metadata = dict(
        trainer='train_fast_vec.py',
        mode=args.mode,
        n_envs=args.n_envs,
        base_domain_id=args.base_domain_id,
        worker_cpu_sets=cpu_sets,
        seed=args.seed,
        map=str(Path(args.map).resolve()),
        world=config['environment'].get('world', 'long_hall.sdf'),
        worlds=config['environment'].get('worlds'),
        action_mode=action_mode,
        include_remaining=config['environment'].get('include_remaining', True),
        include_eso_disturbance=config['environment'].get('include_eso_disturbance', False),
        use_filtered_imu_obs=config['environment'].get('use_filtered_imu_obs', False),
        action_ema_alpha=float(config['environment'].get('action_ema_alpha', 1.0)),
        history_steps=int(config['environment'].get('history_steps', 1)),
        frame_observations=frame_obs_names,
        observations=obs_names,
        action_order=action_order,
        action_scale_nm=config['environment']['residual_limit'],
        transition_mode='paused_physics_steps_v1' if config['environment'].get('synchronous_steps') else 'free_running_legacy',
        reward_version=config.get('reward', {}).get('version', 'legacy_v1'),
        sensor_processing=config.get('sensor_processing'),
        resume_model=str(Path(args.resume).resolve()) if args.resume else None,
        resume_replay=str(Path(args.replay_buffer).resolve()) if args.replay_buffer else None,
        target_timesteps=args.steps,
        utd_ratio='1:1 (train_freq=1, gradient_steps=n_envs)',
        device=device,
        device_info=device_info,
        torch=torch.__version__,
    )
    (run / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Run: {run}', flush=True)
    print(f'Device: {device} — {device_info} | n_envs={args.n_envs} | domains={args.base_domain_id}..{args.base_domain_id + args.n_envs - 1}', flush=True)
    if cpu_sets:
        print(f'CPU pinning: {[(i, f"{s[0]}-{s[-1]}") for i, s in enumerate(cpu_sets)]}', flush=True)

    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 1) // max(1, args.n_envs * 2))))
    vec_env: SubprocVecEnv | None = None
    model: SAC | None = None
    timing_cb: VecTimingCallback | None = None

    def handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt()

    prev_term = signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        vec_env = build_vec_env(args, config, run, run_tag, cpu_sets)
        model = load_or_create_model(args, config, vec_env, device)
        evidence = verify_model_device(model, device)
        (run / 'device_verification.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
        print(
            f'SB3 verified: actor={evidence["actor_device"]}, critic={evidence["critic_device"]}, '
            f'forward={evidence["actor_forward_device"]}',
            flush=True,
        )
        completed = int(model.num_timesteps)
        if args.steps < completed:
            raise ValueError(f'Target {args.steps} is below restored timesteps {completed}')
        print(f'Target: {args.steps}; restored: {completed}; remaining: {args.steps - completed}', flush=True)

        integrated = config.get('reward', {}).get('version') in (
            'integrated_tracking_vibration_v2',
            'integrated_tracking_vibration_v3',
        )
        targets = sorted({
            args.steps,
            *(m for m in MILESTONES if integrated and completed < m <= args.steps),
        })

        for leg_idx, target in enumerate(targets):
            remaining = target - int(model.num_timesteps)
            if remaining <= 0:
                continue
            if vec_env is None:
                vec_env = build_vec_env(args, config, run, f'{run_tag}_leg{leg_idx}', cpu_sets)
                model.set_env(vec_env)
                model._last_obs = None
            timing_cb = VecTimingCallback(run / 'sac_step_timing.jsonl', MILESTONES)
            try:
                model.learn(
                    total_timesteps=remaining,
                    callback=[timing_cb],
                    log_interval=1,
                    reset_num_timesteps=not bool(model.num_timesteps),
                )
            finally:
                timing_cb.close()
                timing_cb = None

            if integrated and target in MILESTONES:
                vec_env.close()
                vec_env = None
                bundle = save_milestone_bundle(run, model, target)
                print(f'Milestone saved: {bundle} (actual steps={model.num_timesteps})', flush=True)

        if vec_env is not None:
            vec_env.close()
            vec_env = None

        if args.mode == 'smoke' and model._n_updates == 0:
            raise RuntimeError('Smoke test did not perform any SAC gradient updates')

        final_bundle = run / 'checkpoints' / f'step_{args.steps}'
        if integrated and (final_bundle / 'checkpoint.json').exists():
            for name in ('model.zip', 'replay_buffer.pkl'):
                (run / name).symlink_to(Path('checkpoints') / final_bundle.name / name)
        else:
            model.save(str(run / 'model'))
            model.save_replay_buffer(str(run / 'replay_buffer.pkl'))

        (run / 'device_verification.json').write_text(json.dumps(verify_model_device(model, device), indent=2), encoding='utf-8')
        result = dict(
            timesteps=int(model.num_timesteps),
            gradient_updates=int(model._n_updates),
            n_envs=args.n_envs,
            smoke_only=args.mode == 'smoke',
            policy_validated=False,
        )
        (run / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)
        return run
    except KeyboardInterrupt:
        if vec_env is not None:
            try:
                vec_env.close()
            except Exception:
                pass
            vec_env = None
        if model is not None:
            model.save(str(run / 'interrupted_model'))
            if model.replay_buffer is not None:
                model.save_replay_buffer(str(run / 'interrupted_replay.pkl'))
            print(f'Interrupted cleanly at {model.num_timesteps} steps; snapshot saved in {run}', flush=True)
        raise
    except Exception as exc:
        is_infra = isinstance(exc, InfrastructureFault) or 'InfrastructureFault' in str(exc) or 'ROS timeout' in str(exc) or 'acknowledgement timeout' in str(exc)
        snapshot = 'infrastructure_fault' if is_infra else 'exception'
        if vec_env is not None:
            try:
                vec_env.close()
            except Exception:
                pass
            vec_env = None
        if model is not None:
            model.save(str(run / f'{snapshot}_model'))
            if model.replay_buffer is not None:
                model.save_replay_buffer(str(run / f'{snapshot}_replay.pkl'))
        (run / f'{snapshot}.json').write_text(
            json.dumps({'reason': str(exc), 'type': type(exc).__name__}, indent=2),
            encoding='utf-8',
        )
        print(f'Run stopped ({snapshot}): {exc}; snapshot saved in {run}', flush=True)
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        if timing_cb is not None:
            timing_cb.close()
        if vec_env is not None:
            try:
                vec_env.close()
            except Exception:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('train', 'smoke'), default='train')
    parser.add_argument('--config', default=str(RL_DIR / 'config/multi_terrain_075ms/sac_ladrc.yaml'))
    parser.add_argument('--map', default=str(ROOT / 'maps/hall_01.yaml'))
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--n-envs', type=int, default=6, help='Number of parallel Gazebo workers (default: 6)')
    parser.add_argument('--base-domain-id', type=int, default=78, help='Starting ROS_DOMAIN_ID (default: 78)')
    parser.add_argument('--stagger-seconds', type=float, default=1.0, help='Startup stagger between workers (default: 1.0s)')
    parser.add_argument('--device', choices=('cuda', 'cpu', 'auto'), default='cuda')
    parser.add_argument('--resume', help='Existing SAC .zip checkpoint to resume (1-env or N-env)')
    parser.add_argument('--replay-buffer', help='Matching replay_buffer.pkl paired with --resume')
    parser.add_argument('--output-root', type=Path, help='Parent dir for vec runs (default: rl_training/runs)')
    parser.add_argument('--no-pin-numa', dest='pin_numa', action='store_false', help='Disable NUMA CPU pinning')
    parser.set_defaults(pin_numa=True)
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.n_envs <= 0:
        parser.error('--steps and --n-envs must be positive')
    if args.base_domain_id < 0 or args.base_domain_id + args.n_envs - 1 > 101:
        parser.error('ROS_DOMAIN_ID slots must remain within [0, 101]')
    if bool(args.resume) != bool(args.replay_buffer):
        parser.error('--resume and --replay-buffer must be used together')
    for val in (args.resume, args.replay_buffer):
        if val and not Path(val).is_file():
            parser.error(f'File not found: {val}')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_once(args)
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
