#!/usr/bin/env python3
"""SAC training, zero-residual baseline, and deterministic policy evaluation."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import hashlib
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
from plotting_compat import prepare_matplotlib_namespace
prepare_matplotlib_namespace()
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
import torch
import yaml

from features import symlog_reward
from ros_env import (NinoResidualEnv, OBSERVATIONS, OBSERVATIONS_GATED,
                     TRANSITION_TIMING_FIELDS, observation_names_for_config)
from runtime import resolve_device, verify_model_device
from episode_outcome import InfrastructureFault


class PretrainedWarmupSAC(SAC):
    """SAC subclass that executes the loaded policy instead of uniform random actions during warmup.

    Implemented as a class method (never stored in ``self.__dict__``) so ``model.save()``
    never attempts to cloudpickle bound references to ``self.env`` (which holds thread locks).
    Saved ``.zip`` files reload transparently with vanilla ``SAC.load()``.
    """

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0, action_noise=action_noise, n_envs=n_envs)


def apply_zero_init_actor(model, log_std_bias: float = -2.5) -> None:
    """Zero-initialize SAC actor output heads so residual torque starts at ~0."""
    with torch.no_grad():
        if hasattr(model.actor, 'mu'):
            model.actor.mu.weight.zero_()
            if model.actor.mu.bias is not None:
                model.actor.mu.bias.zero_()
        if hasattr(model.actor, 'log_std'):
            model.actor.log_std.weight.zero_()
            if model.actor.log_std.bias is not None:
                model.actor.log_std.bias.fill_(float(log_std_bias))


class SACTimingCallback(BaseCallback):
    """Ghi số update đã quan sát; không predict/learn hoặc CUDA synchronize."""
    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.stream = None

    def _on_training_start(self):
        self.start_updates = int(self.model._n_updates)
        self.stream = self.path.open('x', buffering=1)

    def _on_step(self):
        observed = int(self.model._n_updates)
        for index, info in enumerate(self.locals.get('infos', [])):
            row = dict(num_timesteps=int(self.num_timesteps), env_index=index,
                gradient_updates_completed_observed=observed,
                gradient_updates_at_training_start=self.start_updates,
                update_observation_stage='after_env_step_before_following_SAC_update',
                callback_may_precede_next_update=True)
            for key in (*TRANSITION_TIMING_FIELDS, 'timing_episode_index', 'timing_episode_step',
                        'transition_timing_valid', 'transition_timing_status',
                        'outside_step_wall_origin'):
                if key in info:
                    row[key] = info[key]
            self.stream.write(json.dumps(row, allow_nan=False)+'\n')
        return True

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def _on_training_end(self):
        self.close()


class AbsoluteMilestoneCallback(BaseCallback):
    """Mốc dựa num_timesteps thật; lưu sau learn/gradient cuối, đã đóng Gazebo."""
    milestones = (50000, 70000, 100000, 125000, 150000)

    def __init__(self, run, milestones=None):
        super().__init__()
        self.run = Path(run)
        if milestones is not None:
            self.milestones = tuple(sorted({int(m) for m in milestones if int(m) > 0}))

    def _on_step(self):
        return True

    def save_completed(self, model):
        steps = int(model.num_timesteps)
        if steps not in self.milestones:
            return
        directory = self.run/'checkpoints'/f'step_{steps}'
        directory.mkdir(parents=True, exist_ok=False)
        model.save(str(directory/'model'))
        model.save_replay_buffer(str(directory/'replay_buffer.pkl'))
        for name in ('config.yaml','metadata.json'):
            shutil.copyfile(self.run/name,directory/name)
        evidence = dict(num_timesteps=steps, gradient_updates=int(model._n_updates),
            replay_pos=int(model.replay_buffer.pos),replay_full=bool(model.replay_buffer.full),
            save_stage='after_completed_learn_and_owned_session_close',
            model_sha256=hashlib.sha256((directory/'model.zip').read_bytes()).hexdigest(),
            replay_sha256=hashlib.sha256((directory/'replay_buffer.pkl').read_bytes()).hexdigest())
        (directory/'checkpoint.json').write_text(json.dumps(evidence,indent=2))
        for name in ('model.zip','replay_buffer.pkl'):
            (directory/name).chmod(0o444)


BUILTIN_WORLDS = (
    'long_hall.sdf',
    'long_hall_ramp_7cm.sdf',
    'long_hall_pothole_2cm.sdf',
)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'smoke', 'baseline', 'evaluate'], default='baseline')
    parser.add_argument('--map', required=True)
    parser.add_argument('--world',
                        help='Gazebo world filename (built-in) or path to an existing .sdf file '
                             '(internal name long_hall); overrides environment.world')
    parser.add_argument('--urdf-file',
                        help='Optional URDF/xacro file path override for simulation')
    parser.add_argument('--config', default=str(root/'config/sac.yaml'))
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--model', help='SAC .zip for evaluation')
    parser.add_argument('--init-model',
                        help='Optional pretrained SAC .zip for warm-start fine-tuning (fresh replay, new LR/config)')
    parser.add_argument('--resume', help='SAC .zip to resume training; --steps is the total target')
    parser.add_argument('--replay-buffer', help='Replay .pkl paired with --resume')
    parser.add_argument('--checkpoint-every', type=int, default=100000)
    parser.add_argument('--goal-x', type=float)
    parser.add_argument('--max-episode-seconds', type=float)
    parser.add_argument('--gate-override', type=float,
                        help='Evaluation-only fixed gate in [0, 1] (e.g. 0.0 common-only, 1.0 always-open)')
    parser.add_argument('--effort-drive-config',
                        help='Optional override for environment.effort_drive_config (e.g. PID or ADRC baseline YAML)')
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--gui', action='store_true', help='Open the Gazebo graphical client')
    display.add_argument('--headless', action='store_true', help='Run Gazebo without the graphical client')
    parser.add_argument('--device', choices=['cuda', 'cpu', 'auto'], default='cuda',
                        help='Training/inference device; cuda fails clearly if unusable')
    args = parser.parse_args()
    if args.steps <= 0 or args.episodes <= 0:
        parser.error('steps and episodes must be positive')
    if args.mode == 'evaluate' and not args.model:
        parser.error('--model is required for evaluation')
    if args.checkpoint_every <= 0:
        parser.error('--checkpoint-every must be positive')
    if bool(args.resume) != bool(args.replay_buffer):
        parser.error('--resume and --replay-buffer must be used together')
    if args.resume and args.mode not in ('train', 'smoke'):
        parser.error('--resume is only for train/smoke')
    if args.init_model and args.resume:
        parser.error('--init-model and --resume are mutually exclusive')
    if args.init_model and args.mode not in ('train', 'smoke'):
        parser.error('--init-model is only for train/smoke')
    if args.gate_override is not None:
        if args.mode != 'evaluate':
            parser.error('--gate-override is only supported in evaluate mode')
        if not 0.0 <= args.gate_override <= 1.0:
            parser.error('--gate-override must be in [0, 1]')
    for value in (args.resume, args.replay_buffer, args.init_model, args.urdf_file):
        if value and not Path(value).is_file():
            parser.error(f'File not found: {value}')
    resolved_world = None
    if args.world is not None:
        if args.world in BUILTIN_WORLDS:
            resolved_world = args.world
        else:
            world_path = Path(args.world)
            if world_path.suffix == '.sdf' and world_path.is_file():
                resolved_world = str(world_path.resolve())
            else:
                parser.error(
                    f'Invalid --world {args.world!r}: expected one of {", ".join(BUILTIN_WORLDS)} '
                    'or an existing .sdf file path'
                )
    device, device_info = resolve_device('cpu' if args.mode == 'baseline' else args.device)
    config = yaml.safe_load(Path(args.config).read_text())
    if resolved_world is not None:
        config['environment']['world'] = resolved_world
        config['environment'].pop('worlds', None)
    if args.urdf_file is not None:
        config['environment']['urdf_file'] = str(Path(args.urdf_file).resolve())
    if args.goal_x is not None:
        config['environment']['goal_x'] = args.goal_x
    if args.max_episode_seconds is not None:
        config['environment']['max_episode_seconds'] = args.max_episode_seconds
    if args.gate_override is not None:
        config['environment']['gate_override'] = args.gate_override
    if args.effort_drive_config is not None:
        config['environment']['effort_drive_config'] = args.effort_drive_config
    if args.gui or args.headless:
        config['environment']['headless'] = args.headless
    if args.mode == 'smoke':
        # Exercise actual replay/gradient updates quickly, without claiming learning.
        config['sac'].update(learning_starts=8, batch_size=8, buffer_size=1000, net_arch=[32, 32])
        config['environment']['max_episode_seconds'] = 2.0
        if args.steps == 10000:
            args.steps = 32
    run = root/'runs'/(args.mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    (run/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    action_mode = config['environment'].get('action_mode', 'direct')
    frame_obs_names, obs_names = observation_names_for_config(config['environment'])
    action_order = (
        ['speed', 'diff'] if action_mode == 'speed_diff_gated'
        else ['common', 'diff'] if action_mode == 'common_diff_gated'
        else ['left', 'right']
    )
    integrated_reward = config.get('reward', {}).get('version') in (
        'integrated_tracking_vibration_v2',
        'integrated_tracking_vibration_v3',
    )
    metadata = dict(mode=args.mode, seed=args.seed, map=str(Path(args.map).resolve()),
                    world=config['environment'].get('world', 'long_hall.sdf'),
                    worlds=config['environment'].get('worlds'),
                    urdf_file=config['environment'].get('urdf_file'),
                    action_mode=action_mode,
                    gate_override=config['environment'].get('gate_override'),
                    include_remaining=config['environment'].get('include_remaining', True),
                    include_eso_disturbance=config['environment'].get('include_eso_disturbance', False),
                    include_body_eso_disturbance=config['environment'].get('include_body_eso_disturbance', False),
                    include_body_vel_error=config['environment'].get('include_body_vel_error', False),
                    include_base_sat_ratio=config['environment'].get('include_base_sat_ratio', False),
                    use_filtered_imu_obs=config['environment'].get('use_filtered_imu_obs', False),
                    action_ema_alpha=float(config['environment'].get('action_ema_alpha', 1.0)),
                    history_steps=int(config['environment'].get('history_steps', 1)),
                    frame_observations=frame_obs_names,
                    observations=obs_names, action_order=action_order,
                    action_scale_nm=config['environment']['residual_limit'],
                    model=str(Path(args.model).resolve()) if args.model else None,
                    deterministic=args.mode == 'evaluate',
                    transition_mode=('paused_physics_steps_v1'
                        if config['environment'].get('synchronous_steps') else 'free_running_legacy'),
                    reward_version=config.get('reward',{}).get('version','legacy_v1'),
                    reward_transform=config.get('sac',{}).get('reward_transform'),
                    zero_init_actor=bool(config.get('sac',{}).get('zero_init_actor', False)),
                    sensor_processing=config.get('sensor_processing'),
                    resume_model=str(Path(args.resume).resolve()) if args.resume else None,
                    resume_replay=str(Path(args.replay_buffer).resolve()) if args.replay_buffer else None,
                    init_model=str(Path(args.init_model).resolve()) if args.init_model else None,
                    target_timesteps=args.steps, checkpoint_every=args.checkpoint_every,
                    checkpoint_mode=('absolute_50000_70000_100000_125000_150000_after_session_close'
                        if integrated_reward
                        else 'periodic_legacy'),
                    device=device, device_info=device_info, torch=torch.__version__, policy_validated=False)
    (run/'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'Run: {run}', flush=True)
    print(f'Device: {device} — {device_info}', flush=True)
    torch.set_num_threads(1)
    env = Monitor(NinoResidualEnv(config, args.map, run,
                                 residual_enabled=args.mode != 'baseline'), str(run/'monitor.csv'))
    reward_transform = config.get('sac', {}).get('reward_transform')
    if isinstance(reward_transform, str) and reward_transform.strip().lower() in ('', 'none'):
        reward_transform = None
    if args.mode in ('train', 'smoke') and reward_transform:
        if reward_transform == 'symlog':
            env = gym.wrappers.TransformReward(env, symlog_reward)
        else:
            raise ValueError(f'Unknown reward_transform: {reward_transform}')
    model = None
    try:
        if args.mode in ('train', 'smoke'):
            parameters = deepcopy(config['sac'])
            net_arch = parameters.pop('net_arch')
            zero_init_actor = bool(parameters.pop('zero_init_actor', False))
            zero_init_log_std = float(parameters.pop('zero_init_log_std', -2.5))
            parameters.pop('reward_transform', None)
            custom_milestones = parameters.pop('milestones', None)
            if args.resume:
                source = Path(args.resume).resolve().parent
                if source.name == 'checkpoints':
                    source = source.parent
                saved_config = yaml.safe_load((source/'config.yaml').read_text())
                if args.gui or args.headless:
                    # An explicit display override changes only the Gazebo client.
                    saved_config['environment']['headless'] = args.headless
                if saved_config != config:
                    raise ValueError('Resume config differs from saved config; use the original --config')
                if (source/'checkpoint.json').exists():
                    evidence = json.loads((source/'checkpoint.json').read_text())
                    for filename,key in ((args.resume,'model_sha256'),(args.replay_buffer,'replay_sha256')):
                        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != evidence[key]:
                            raise ValueError('Resume model/replay does not match checkpoint manifest')
                model = SAC.load(args.resume, env=env, device=device, force_reset=True)
                model.load_replay_buffer(args.replay_buffer)
            elif args.init_model:
                lr = float(parameters['learning_rate'])
                custom_objects = {
                    'learning_rate': lr,
                    'lr_schedule': get_schedule_fn(lr),
                    'learning_starts': int(parameters['learning_starts']),
                    'batch_size': int(parameters['batch_size']),
                    'buffer_size': int(parameters['buffer_size']),
                    'gamma': float(parameters['gamma']),
                    'tau': float(parameters['tau']),
                }
                model = PretrainedWarmupSAC.load(
                    args.init_model,
                    env=env,
                    device=device,
                    force_reset=True,
                    custom_objects=custom_objects,
                )
                model.num_timesteps = 0
                model._n_updates = 0
                for optimizer in (
                    model.actor.optimizer,
                    model.critic.optimizer,
                    getattr(model, 'ent_coef_optimizer', None),
                ):
                    if optimizer is not None:
                        for group in optimizer.param_groups:
                            group['lr'] = lr
                ent_val = (
                    float(torch.exp(model.log_ent_coef).item())
                    if getattr(model, 'log_ent_coef', None) is not None
                    else float('nan')
                )
                print(
                    f'Warm-start fine-tune initialized from {args.init_model} '
                    f'(lr={lr}, learning_starts={model.learning_starts}, ent_coef={ent_val:.5f})',
                    flush=True,
                )
            else:
                model = SAC('MlpPolicy', env, policy_kwargs={'net_arch': net_arch},
                            device=device, seed=args.seed, verbose=1, **parameters)
                if zero_init_actor:
                    apply_zero_init_actor(model, log_std_bias=zero_init_log_std)
                    print(f'Actor zero-initialized (mu=0, log_std={zero_init_log_std})', flush=True)
            remaining = remaining_steps(args.steps, model.num_timesteps)
            evidence = verify_model_device(model, device)
            (run/'device_verification.json').write_text(json.dumps(evidence, indent=2))
            print(f'SB3 verified: actor={evidence["actor_device"]}, critic={evidence["critic_device"]}, '
                  f'forward={evidence["actor_forward_device"]}', flush=True)
            print(f'Target: {args.steps}; restored: {model.num_timesteps}; remaining: {remaining}', flush=True)
            callback = CheckpointCallback(save_freq=args.checkpoint_every, save_path=str(run/'checkpoints'),
                                          name_prefix='sac', save_replay_buffer=True)
            timing_callback = SACTimingCallback(run/'sac_step_timing.jsonl')
            milestones = AbsoluteMilestoneCallback(run, milestones=custom_milestones)
            try:
                # Không phụ thuộc n_calls sau resume. Các chặng kết thúc đúng mốc
                # để serialize model/replay khi không còn Gazebo/lease hoạt động.
                integrated = config.get('reward',{}).get('version') in (
                    'integrated_tracking_vibration_v2', 'integrated_tracking_vibration_v3')
                targets = sorted({args.steps, *(n for n in milestones.milestones
                    if integrated and model.num_timesteps < n <= args.steps)})
                for target in targets:
                    remaining = target-int(model.num_timesteps)
                    if not remaining:
                        continue
                    if model.num_timesteps:
                        model._last_obs = None  # Chặng trước đã đóng session; reset thật.
                    timing_callback = SACTimingCallback(run/('sac_step_timing.jsonl'
                        if not (run/'sac_step_timing.jsonl').exists() else f'sac_step_timing_to_{target}.jsonl'))
                    callbacks = [timing_callback,milestones] if integrated else [callback,timing_callback]
                    model.learn(total_timesteps=remaining, callback=callbacks,
                                log_interval=1,reset_num_timesteps=not bool(model.num_timesteps))
                    if integrated:
                        env.unwrapped._cleanup()  # Giữ context cho chặng sau, dừng owned Nav2/Gazebo.
                        milestones.save_completed(model)
            finally:
                timing_callback.close()
            if args.mode == 'smoke' and model._n_updates == 0:
                raise RuntimeError('Smoke test did not perform any SAC gradient updates; increase --steps')
            bundle=run/'checkpoints'/f'step_{int(model.num_timesteps)}'
            if integrated and (bundle/'checkpoint.json').exists():
                # Chỉ một bản bytes. Bundle mới bất biến; link root phục vụ CLI cũ.
                for name in ('model.zip','replay_buffer.pkl'):
                    (run/name).symlink_to(Path('checkpoints')/bundle.name/name)
            else:
                model.save(str(run/'model'))
                model.save_replay_buffer(str(run/'replay_buffer.pkl'))
            (run/'device_verification.json').write_text(json.dumps(verify_model_device(model, device), indent=2))
            result = dict(timesteps=model.num_timesteps, gradient_updates=model._n_updates,
                          smoke_only=args.mode == 'smoke', policy_validated=False)
            (run/'result.json').write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
        else:
            if args.mode == 'evaluate':
                model = SAC.load(args.model, env=env, device=device)
            results = []
            for episode in range(args.episodes):
                observation, info = env.reset(seed=args.seed+episode)
                total_reward, steps = 0.0, 0
                while True:
                    action = np.zeros(2, dtype=np.float32) if model is None else model.predict(
                        observation, deterministic=True)[0]
                    observation, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    steps += 1
                    if terminated or truncated:
                        break
                results.append(dict(episode=episode, reward=total_reward, steps=steps,
                                    outcome=info['outcome'], path_sha256=info['path_sha256'],
                                    planning_requests=info['planning_requests']))
                results[-1].update({key:info[key] for key in (
                    'world','nav2_succeeded','amcl_task_pass','mission_pass','amcl_goal_xy_m',
                    'amcl_goal_yaw_rad','mission_max_cross_track_m','reward_version') if key in info})
                (run/'result.json').write_text(json.dumps(results, indent=2))
                print(json.dumps(results[-1]), flush=True)
            (run/'result.json').write_text(json.dumps(results, indent=2))
    except Exception as exc:
        snapshot = 'infrastructure_fault' if isinstance(exc, InfrastructureFault) else 'exception'
        if model is not None:
            try:
                model.save(str(run/(snapshot+'_model')))
            except Exception as save_exc:
                print(f'Warning: failed to save {snapshot}_model: {save_exc}', flush=True)
            if model.replay_buffer is not None:
                try:
                    model.save_replay_buffer(str(run/(snapshot+'_replay.pkl')))
                except Exception as replay_exc:
                    print(f'Warning: failed to save {snapshot}_replay: {replay_exc}', flush=True)
        (run/(snapshot+'.json')).write_text(json.dumps({'reason': str(exc), 'type': type(exc).__name__}, indent=2))
        print('Run stopped for an exception; no fake failure reward was added. '
              'Available model/replay saved for inspection.', flush=True)
        raise
    except KeyboardInterrupt:
        if model is not None:
            model.save(str(run/'interrupted_model'))
            if model.replay_buffer is not None:
                model.save_replay_buffer(str(run/'interrupted_replay.pkl'))
        print('Interrupted; residual cleared and owned sessions stopped.', flush=True)
    finally:
        env.close()


def remaining_steps(target, completed):
    if target < completed:
        raise ValueError(f'Target {target} is below restored timesteps {completed}')
    return target-completed


if __name__ == '__main__':
    main()
