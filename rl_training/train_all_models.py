#!/usr/bin/env python3
"""Train all RL (SAC) models present in the Nino Robotics codebase.

Filters the repository down to the 8 trainable SAC configurations
(5 multi-terrain 0.75 m/s models + 3 legacy single-terrain models) while
documenting the 8 classical non-RL baselines (PI, PID, LQR, SMC, LADRC,
LADRC-BS, LADRC-Opt, LADRC-Decoupled) that do not require RL training.

Supports:
- Sequential execution by default (--max-parallel 1) or parallel workstation
  execution (--max-parallel N) with isolated ROS_DOMAIN_ID and GZ_PARTITION
  per concurrent slot.
- Atomic manifest.json, status.json, and summary.csv tracking.
- Automatic resume (--resume-dir) from completed runs, milestone bundles
  (checkpoints/step_N), periodic checkpoints, or fault/interrupt snapshots.
- Optional bounded auto-resume retries on transient infrastructure faults.
- Full pre-flight validation via --dry-run (no ROS/Gazebo required).
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
RL_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = RL_DIR / 'train.py'
TRAIN_FAST_VEC_SCRIPT = RL_DIR / 'train_fast_vec.py'


@dataclass(frozen=True)
class ModelSpec:
    key: str
    group: str
    label: str
    config: str
    map_path: str
    base_controller: str
    description: str


# Filtered registry of all trainable RL (SAC) models currently in the codebase.
MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key='multi_ladrc_decoupled_sac_v3',
        group='multi_terrain_075ms',
        label='Decoupled Body LADRC + Speed/Diff-Gated SAC v3 (0.75 m/s, 20 Hz, 3 maps)',
        config='rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3.yaml',
        map_path='maps/hall_01.yaml',
        base_controller='DecoupledBodyADRC (effort_drive_adrc_decoupled.yaml: wc_v=45, wc_w=115)',
        description='Proposed v3: decoupled (v,Omega) LADRC+FF + 20Hz speed_diff_gated + split EMA (0.35/0.75) + log1p vib + PBRS + speed_hold + clip_penalty',
    ),
    ModelSpec(
        key='multi_ladrc_opt_sac',
        group='multi_terrain_075ms',
        label='LADRC-Opt + Physics-Guided SAC v2 (0.75 m/s, 3 maps)',
        config='rl_training/config/multi_terrain_075ms/sac_ladrc_opt.yaml',
        map_path='maps/hall_01.yaml',
        base_controller='LADRC-Opt (effort_drive_adrc_opt.yaml: b0=112, wc=84, wo=252)',
        description='Proposed v2: optimized LADRC/LESO + IMU+Error L2 gate + zero-init actor + symlog reward + EMA 0.30 + smoothness=0.35',
    ),
    ModelSpec(
        key='multi_ladrc_sac',
        group='multi_terrain_075ms',
        label='LADRC/LESO + IMU-Gated SAC (0.75 m/s, 3 maps)',
        config='rl_training/config/multi_terrain_075ms/sac_ladrc.yaml',
        map_path='maps/hall_01.yaml',
        base_controller='LADRC-BS (effort_drive_adrc_bs.yaml)',
        description='Proposed method: bandwidth-separated LADRC/LESO + 75D obs (ESO d_hat + 5Hz IMU, history=3) + EMA 0.45 + common_diff_gated',
    ),
    ModelSpec(
        key='multi_pi_sac_gated',
        group='multi_terrain_075ms',
        label='PI + IMU-Gated SAC Method A (0.75 m/s, 3 maps)',
        config='rl_training/config/multi_terrain_075ms/sac.yaml',
        map_path='maps/hall_01.yaml',
        base_controller='PI 0.75 m/s (effort_drive.yaml)',
        description='Method A: PI + 69D obs (history=3, no remaining) + common_diff_gated + smoothness=0.12',
    ),
    ModelSpec(
        key='multi_pi_sac_direct',
        group='multi_terrain_075ms',
        label='PI + Direct (L,R) SAC Ablation #2 (0.75 m/s, 3 maps)',
        config='rl_training/config/multi_terrain_075ms/sac_direct.yaml',
        map_path='maps/hall_01.yaml',
        base_controller='PI 0.75 m/s (effort_drive.yaml)',
        description='Fair ablation baseline: PI + 66D obs (history=3, no remaining) + direct (L, R) residual',
    ),
    ModelSpec(
        key='single_hall_sac',
        group='single_terrain',
        label='PI + Direct SAC (Single: long_hall)',
        config='rl_training/config/sac.yaml',
        map_path='maps/hall_01.yaml',
        base_controller='PI default (src/nino_control/config/effort_drive.yaml)',
        description='Single-terrain long_hall.sdf, 23D obs, direct (L, R) residual',
    ),
    ModelSpec(
        key='single_ramp_1ms_sac',
        group='single_terrain',
        label='PI + Direct SAC (Single: ramp_7cm 1 m/s)',
        config='rl_training/config/ramp_1ms/sac.yaml',
        map_path='maps/hall_ramp_7cm.yaml',
        base_controller='PI 1.0 m/s (ramp_1ms/effort_drive.yaml)',
        description='Single-terrain long_hall_ramp_7cm.sdf at 1.0 m/s, 23D obs, direct residual',
    ),
    ModelSpec(
        key='single_pothole_1ms_sac',
        group='single_terrain',
        label='PI + Direct SAC (Single: pothole_2cm 1 m/s)',
        config='rl_training/config/pothole_1ms/sac.yaml',
        map_path='maps/hall_pothole_2cm.yaml',
        base_controller='PI 1.0 m/s (ramp_1ms/effort_drive.yaml)',
        description='Single-terrain long_hall_pothole_2cm.sdf at 1.0 m/s, 23D obs, direct residual',
    ),
)

MODEL_BY_KEY: dict[str, ModelSpec] = {m.key: m for m in MODELS}

SUITES: dict[str, tuple[str, ...]] = {
    'all': tuple(m.key for m in MODELS),
    'multi': tuple(m.key for m in MODELS if m.group == 'multi_terrain_075ms'),
    'single': tuple(m.key for m in MODELS if m.group == 'single_terrain'),
}

# Classical controllers present in rl_training/config/multi_terrain_075ms/ that do NOT need RL training.
CLASSICAL_NON_RL_CONTROLLERS: tuple[dict[str, str], ...] = (
    {'name': 'PI', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive.yaml'},
    {'name': 'PID', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml'},
    {'name': 'LQR / LQI', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml'},
    {'name': 'SMC (ISMC)', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml'},
    {'name': 'LADRC / ESO', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml'},
    {'name': 'LADRC-BS (LESO)', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_bs.yaml'},
    {'name': 'LADRC-Opt (LESO)', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_opt.yaml'},
    {'name': 'LADRC-Decoupled (Body v,Omega)', 'config': 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled.yaml'},
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def default_python(root: Path = ROOT) -> str:
    venv_py = root / 'rl_training/.venv/bin/python'
    return str(venv_py) if venv_py.is_file() else sys.executable


def read_zip_timesteps(model_zip: Path) -> int:
    with zipfile.ZipFile(model_zip) as archive:
        data = json.loads(archive.read('data'))
    steps = data.get('num_timesteps')
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f'Invalid num_timesteps in {model_zip}: {steps!r}')
    return steps


def find_latest_model_pair(run_dir: Path) -> tuple[Path, Path, int] | None:
    """Return the highest-timestep paired (model.zip, replay.pkl, steps) in a train.py run dir."""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        return None
    candidates: list[tuple[int, int, Path, Path]] = []

    direct_pairs = (
        (4, 'model.zip', 'replay_buffer.pkl'),
        (3, 'infrastructure_fault_model.zip', 'infrastructure_fault_replay.pkl'),
        (2, 'exception_model.zip', 'exception_replay.pkl'),
        (1, 'interrupted_model.zip', 'interrupted_replay.pkl'),
    )
    for priority, model_name, replay_name in direct_pairs:
        model = run_dir / model_name
        replay = run_dir / replay_name
        if model.is_file() and replay.is_file():
            try:
                steps = read_zip_timesteps(model)
                candidates.append((steps, priority, model, replay))
            except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, ValueError, OSError):
                continue

    ckpt_root = run_dir / 'checkpoints'
    if ckpt_root.is_dir():
        for step_dir in ckpt_root.glob('step_*'):
            model = step_dir / 'model.zip'
            replay = step_dir / 'replay_buffer.pkl'
            if model.is_file() and replay.is_file():
                try:
                    steps = read_zip_timesteps(model)
                    candidates.append((steps, 3, model, replay))
                except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, ValueError, OSError):
                    continue
        for model in ckpt_root.glob('sac_*_steps.zip'):
            replay = model.with_name(
                model.name.replace('sac_', 'sac_replay_buffer_').replace('.zip', '.pkl')
            )
            if replay.is_file():
                try:
                    steps = read_zip_timesteps(model)
                    candidates.append((steps, 2, model, replay))
                except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, ValueError, OSError):
                    continue

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    steps, _, model, replay = candidates[0]
    return model, replay, steps


def resolve_resume_config(model_zip: Path, fallback_config: Path) -> Path:
    """Locate the config.yaml that train.py expects alongside a checkpoint."""
    source = model_zip.resolve().parent
    if source.name == 'checkpoints':
        source = source.parent
    candidate = source / 'config.yaml'
    return candidate if candidate.is_file() else fallback_config


def validate_model_spec(spec: ModelSpec, root: Path = ROOT) -> dict:
    config_path = (root / spec.config).resolve()
    map_path = (root / spec.map_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f'[{spec.key}] Missing config: {config_path}')
    if not map_path.is_file():
        raise FileNotFoundError(f'[{spec.key}] Missing map: {map_path}')
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict) or 'environment' not in cfg or 'sac' not in cfg:
        raise ValueError(f'[{spec.key}] Invalid SAC config structure: {config_path}')
    env_cfg = cfg['environment']
    for ref_key in ('nav2_params_file', 'effort_drive_config', 'reference_path_file'):
        val = env_cfg.get(ref_key)
        if val:
            ref_path = Path(val) if Path(val).is_absolute() else (root / val)
            if not ref_path.is_file():
                raise FileNotFoundError(f'[{spec.key}] Missing {ref_key}: {ref_path}')
    worlds = env_cfg.get('worlds') or [env_cfg.get('world', 'long_hall.sdf')]
    for world_name in worlds:
        world_path = root / 'src/nino_description/worlds' / world_name
        if not world_path.is_file():
            raise FileNotFoundError(f'[{spec.key}] Missing Gazebo world: {world_path}')
    return {
        'config_path': str(config_path),
        'config_sha256': sha256_file(config_path),
        'map_path': str(map_path),
        'worlds': list(worlds),
        'action_mode': env_cfg.get('action_mode', 'direct'),
        'history_steps': int(env_cfg.get('history_steps', 1)),
        'include_eso_disturbance': bool(env_cfg.get('include_eso_disturbance', False)),
        'reward_version': cfg.get('reward', {}).get('version', 'legacy_v1'),
    }


def select_models(suite: str, explicit_models: list[str] | None) -> list[ModelSpec]:
    if explicit_models:
        seen: list[str] = []
        for key in explicit_models:
            if key not in MODEL_BY_KEY:
                raise ValueError(f'Unknown model key: {key}. Valid: {", ".join(MODEL_BY_KEY)}')
            if key not in seen:
                seen.append(key)
        return [MODEL_BY_KEY[k] for k in seen]
    return [MODEL_BY_KEY[k] for k in SUITES[suite]]


def build_jobs(
    specs: list[ModelSpec],
    seeds: list[int],
    steps: int,
    mode: str,
    root: Path = ROOT,
) -> list[dict]:
    jobs: list[dict] = []
    for spec in specs:
        validated = validate_model_spec(spec, root=root)
        for seed in seeds:
            job_id = f'{spec.key}_seed{seed}'
            jobs.append({
                'job_id': job_id,
                'model_key': spec.key,
                'group': spec.group,
                'label': spec.label,
                'base_controller': spec.base_controller,
                'seed': int(seed),
                'mode': mode,
                'target_steps': int(steps),
                'config': validated['config_path'],
                'config_sha256': validated['config_sha256'],
                'map': validated['map_path'],
                'worlds': validated['worlds'],
                'action_mode': validated['action_mode'],
                'history_steps': validated['history_steps'],
                'include_eso_disturbance': validated['include_eso_disturbance'],
                'reward_version': validated['reward_version'],
            })
    return jobs


def build_train_command(
    job: dict,
    python_exe: str,
    device: str,
    checkpoint_every: int,
    resume_pair: tuple[Path, Path, int] | None = None,
    train_script: Path = TRAIN_SCRIPT,
    n_envs: int = 1,
    base_domain_id: int = 78,
) -> list[str]:
    config_path = Path(job['config'])
    if resume_pair is not None:
        model_zip, replay_pkl, _ = resume_pair
        config_path = resolve_resume_config(model_zip, config_path)
    if n_envs > 1:
        cmd = [
            python_exe,
            '-u',
            str(TRAIN_FAST_VEC_SCRIPT),
            '--mode', job['mode'],
            '--map', str(job['map']),
            '--config', str(config_path),
            '--steps', str(job['target_steps']),
            '--seed', str(job['seed']),
            '--n-envs', str(n_envs),
            '--base-domain-id', str(base_domain_id),
            '--device', device,
        ]
    else:
        cmd = [
            python_exe,
            '-u',
            str(train_script),
            '--mode', job['mode'],
            '--map', str(job['map']),
            '--config', str(config_path),
            '--steps', str(job['target_steps']),
            '--seed', str(job['seed']),
            '--checkpoint-every', str(checkpoint_every),
            '--device', device,
            '--headless',
        ]
    if resume_pair is not None:
        model_zip, replay_pkl, _ = resume_pair
        cmd += ['--resume', str(model_zip), '--replay-buffer', str(replay_pkl)]
    return cmd


def build_worker_env(base_env: dict[str, str], domain_id: int, gz_partition: str) -> dict[str, str]:
    env = dict(base_env)
    env['ROS_DOMAIN_ID'] = str(domain_id)
    env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    env['GZ_IP'] = '127.0.0.1'
    env['GZ_PARTITION'] = gz_partition
    env['PYTHONUNBUFFERED'] = '1'
    return env


def best_resume_from_history(run_dirs: list[str]) -> tuple[Path, Path, int] | None:
    best: tuple[Path, Path, int] | None = None
    for raw in run_dirs:
        found = find_latest_model_pair(Path(raw))
        if found is None:
            continue
        if best is None or found[2] >= best[2]:
            best = found
    return best


def write_summary_csv(output_dir: Path, status: dict) -> None:
    rows = []
    for job_id, entry in status['jobs'].items():
        rows.append({
            'job_id': job_id,
            'model_key': entry['model_key'],
            'group': entry['group'],
            'seed': entry['seed'],
            'state': entry['state'],
            'completed_steps': entry.get('completed_steps', 0),
            'target_steps': entry['target_steps'],
            'attempts': entry.get('attempts', 0),
            'domain_id': entry.get('domain_id', ''),
            'latest_run': entry.get('latest_run', ''),
            'latest_model': entry.get('latest_model', ''),
            'elapsed_s': entry.get('elapsed_s', ''),
            'reason': entry.get('reason', ''),
        })
    csv_path = output_dir / 'summary.csv'
    tmp = csv_path.with_suffix('.csv.tmp')
    fieldnames = [
        'job_id', 'model_key', 'group', 'seed', 'state', 'completed_steps',
        'target_steps', 'attempts', 'domain_id', 'latest_run', 'latest_model',
        'elapsed_s', 'reason',
    ]
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(csv_path)


def print_model_catalog() -> None:
    print('=== 6 RL (SAC) MODELS AVAILABLE FOR TRAINING ===')
    for idx, m in enumerate(MODELS, 1):
        print(f'{idx}. {m.key:<22} [{m.group}]')
        print(f'   Label     : {m.label}')
        print(f'   Config    : {m.config}')
        print(f'   Map       : {m.map_path}')
        print(f'   Base ctrl : {m.base_controller}')
        print(f'   Details   : {m.description}')
    print('\n=== 6 CLASSICAL CONTROLLERS (NO RL TRAINING NEEDED, EXCLUDED) ===')
    for item in CLASSICAL_NON_RL_CONTROLLERS:
        print(f" - {item['name']:<16} -> {item['config']}")


def check_ros_environment(root: Path = ROOT) -> None:
    if os.environ.get('ROS_DISTRO') != 'jazzy':
        raise RuntimeError(
            'ROS 2 Jazzy is not sourced in this shell. Run:\n'
            f'  cd {root}\n'
            '  source /opt/ros/jazzy/setup.bash\n'
            '  source install/setup.bash\n'
            '  source rl_training/.venv/bin/activate'
        )
    install_setup = root / 'install/setup.bash'
    if not install_setup.is_file():
        raise RuntimeError(
            f'Workspace is not built yet ({install_setup} not found). Run:\n'
            f'  cd {root}\n'
            '  source /opt/ros/jazzy/setup.bash\n'
            '  /usr/bin/colcon build --base-paths src --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3\n'
            '  source install/setup.bash'
        )
    ament_prefix = os.environ.get('AMENT_PREFIX_PATH', '')
    if str(root / 'install') not in ament_prefix:
        raise RuntimeError(
            f'Workspace install/setup.bash is not sourced. Run: source {install_setup}'
        )


class SuiteOrchestrator:
    def __init__(
        self,
        output_dir: Path,
        manifest: dict,
        status: dict,
        *,
        python_exe: str,
        device: str,
        checkpoint_every: int,
        max_parallel: int,
        base_domain_id: int,
        auto_resume_retries: int,
        continue_on_error: bool,
        use_resource_guard: bool,
        n_envs: int = 1,
        root: Path = ROOT,
        train_script: Path = TRAIN_SCRIPT,
    ):
        self.output_dir = output_dir
        self.logs_dir = output_dir / 'logs'
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        self.status = status
        self.python_exe = python_exe
        self.device = device
        self.checkpoint_every = checkpoint_every
        self.max_parallel = max_parallel
        self.base_domain_id = base_domain_id
        self.auto_resume_retries = auto_resume_retries
        self.continue_on_error = continue_on_error
        self.use_resource_guard = use_resource_guard
        self.n_envs = n_envs
        self.root = root
        self.train_script = train_script

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.active_procs: dict[str, subprocess.Popen] = {}
        self.slot_pool: queue.Queue[int] = queue.Queue()
        for slot in range(max_parallel):
            self.slot_pool.put(slot)

        self.guard = None
        if use_resource_guard:
            sys.path.insert(0, str(RL_DIR))
            from experiment_guard import ResourceGuard
            self.guard = ResourceGuard(output_dir)

    def _persist_locked(self) -> None:
        self.status['updated_utc'] = utc_now()
        save_json_atomic(self.output_dir / 'status.json', self.status)
        write_summary_csv(self.output_dir, self.status)

    def request_stop(self) -> None:
        self.stop_event.set()

    def _signal_active_workers(self) -> None:
        with self.lock:
            procs = list(self.active_procs.items())
        for job_id, proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                print(f'  -> sent SIGINT to {job_id} (pid={proc.pid})', flush=True)

    def _run_single_job(self, job: dict) -> str:
        job_id = job['job_id']
        slot = self.slot_pool.get()
        domain_id = self.base_domain_id + slot * self.n_envs
        started_monotonic = time.monotonic()
        session_retries = 0
        try:
            while not self.stop_event.is_set():
                with self.lock:
                    entry = self.status['jobs'][job_id]
                    run_dirs = list(entry.get('run_dirs', []))
                    resume_pair = best_resume_from_history(run_dirs)
                    if resume_pair is not None and resume_pair[2] >= job['target_steps']:
                        entry.update(
                            state='COMPLETE',
                            completed_steps=resume_pair[2],
                            latest_model=str(resume_pair[0]),
                            latest_replay=str(resume_pair[1]),
                            reason='',
                        )
                        self._persist_locked()
                        return 'COMPLETE'

                    if self.guard is not None:
                        self.guard.check(force=True)

                    attempt = int(entry.get('attempts', 0)) + 1
                    entry['attempts'] = attempt
                    entry['state'] = 'RUNNING'
                    entry['domain_id'] = domain_id
                    gz_partition = f'nino_train_{job_id}_s{slot}_a{attempt}_{os.getpid()}'
                    entry['gz_partition'] = gz_partition
                    entry['started_utc'] = entry.get('started_utc') or utc_now()
                    log_path = self.logs_dir / f'{job_id}_attempt{attempt}.log'
                    entry['log'] = str(log_path)

                    use_resume = resume_pair if (resume_pair is not None and resume_pair[2] > 0) else None
                    cmd = build_train_command(
                        job,
                        python_exe=self.python_exe,
                        device=self.device,
                        checkpoint_every=self.checkpoint_every,
                        resume_pair=use_resume,
                        train_script=self.train_script,
                        n_envs=self.n_envs,
                        base_domain_id=domain_id,
                    )
                    entry['last_command'] = cmd
                    if use_resume is not None:
                        entry['completed_steps'] = use_resume[2]
                        entry['latest_model'] = str(use_resume[0])
                        entry['latest_replay'] = str(use_resume[1])
                    self._persist_locked()

                resumed_msg = f' (resuming from {use_resume[2]} steps)' if use_resume is not None else ' (fresh)'
                print(
                    f'>>> [{job_id}] start attempt {attempt}{resumed_msg} | '
                    f'domain={domain_id} | log={log_path.name}',
                    flush=True,
                )

                env = build_worker_env(os.environ, domain_id=domain_id, gz_partition=gz_partition)
                detected_run: str | None = None
                exit_code = -1
                with log_path.open('w', encoding='utf-8') as log_stream:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=self.root,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                    with self.lock:
                        self.active_procs[job_id] = proc
                    try:
                        assert proc.stdout is not None
                        for line in proc.stdout:
                            log_stream.write(line)
                            log_stream.flush()
                            if line.startswith('Run: '):
                                detected_run = line.split('Run: ', 1)[1].strip()
                                with self.lock:
                                    e = self.status['jobs'][job_id]
                                    e['latest_run'] = detected_run
                                    if detected_run not in e['run_dirs']:
                                        e['run_dirs'].append(detected_run)
                                    self._persist_locked()
                        exit_code = proc.wait()
                    finally:
                        if proc.stdout is not None:
                            proc.stdout.close()
                        with self.lock:
                            self.active_procs.pop(job_id, None)

                with self.lock:
                    entry = self.status['jobs'][job_id]
                    entry['elapsed_s'] = round(time.monotonic() - started_monotonic, 1)
                    pair = best_resume_from_history(entry['run_dirs'])
                    if pair is not None:
                        entry['completed_steps'] = pair[2]
                        entry['latest_model'] = str(pair[0])
                        entry['latest_replay'] = str(pair[1])

                    if exit_code == 0:
                        actual_steps = pair[2] if pair is not None else job['target_steps']
                        if job['mode'] == 'train' and actual_steps < job['target_steps']:
                            entry.update(
                                state='FAILED',
                                reason=f'train.py exited 0 with {actual_steps}/{job["target_steps"]} steps',
                            )
                            self._persist_locked()
                            print(f'!!! [{job_id}] FAILED: {entry["reason"]}', flush=True)
                            return 'FAILED'
                        entry.update(state='COMPLETE', completed_steps=actual_steps, reason='')
                        self._persist_locked()
                        print(
                            f'<<< [{job_id}] COMPLETE ({actual_steps} steps, {entry["elapsed_s"]}s)',
                            flush=True,
                        )
                        return 'COMPLETE'

                    if self.stop_event.is_set() or exit_code in (130, -signal.SIGINT, -signal.SIGTERM):
                        entry.update(state='INTERRUPTED', reason=f'Interrupted (exit_code={exit_code})')
                        self._persist_locked()
                        print(f'--- [{job_id}] INTERRUPTED at {entry.get("completed_steps", 0)} steps', flush=True)
                        return 'INTERRUPTED'

                    infra_fault = (
                        detected_run is not None
                        and (Path(detected_run) / 'infrastructure_fault.json').is_file()
                    )
                    if infra_fault and session_retries < self.auto_resume_retries:
                        session_retries += 1
                        entry.update(
                            state='RETRYING',
                            reason=f'Infrastructure fault on attempt {attempt}; auto-resuming',
                        )
                        self._persist_locked()
                        print(
                            f'!!! [{job_id}] infrastructure_fault on attempt {attempt}, '
                            f'auto-resuming ({session_retries}/{self.auto_resume_retries})...',
                            flush=True,
                        )
                    else:
                        entry.update(
                            state='FAILED',
                            reason=f'train.py exited {exit_code}; see {log_path}',
                        )
                        self._persist_locked()
                        print(f'!!! [{job_id}] FAILED (exit {exit_code}); see {log_path}', flush=True)
                        return 'FAILED'

                time.sleep(3.0)

            with self.lock:
                entry = self.status['jobs'][job_id]
                if entry['state'] not in ('COMPLETE', 'FAILED'):
                    entry['state'] = 'INTERRUPTED'
                    entry['reason'] = 'Stopped before launch'
                    self._persist_locked()
            return 'INTERRUPTED'
        except Exception as exc:
            with self.lock:
                entry = self.status['jobs'][job_id]
                entry['state'] = 'FAILED'
                entry['reason'] = f'{type(exc).__name__}: {exc}'
                entry['elapsed_s'] = round(time.monotonic() - started_monotonic, 1)
                self._persist_locked()
            print(f'!!! [{job_id}] EXCEPTION: {exc}', flush=True)
            return 'FAILED'
        finally:
            self.slot_pool.put(slot)

    def run(self, jobs: list[dict]) -> int:
        pending_jobs: list[dict] = []
        with self.lock:
            for job in jobs:
                entry = self.status['jobs'][job['job_id']]
                pair = best_resume_from_history(entry.get('run_dirs', []))
                if pair is not None and pair[2] >= job['target_steps']:
                    entry.update(
                        state='COMPLETE',
                        completed_steps=pair[2],
                        latest_model=str(pair[0]),
                        latest_replay=str(pair[1]),
                        reason='',
                    )
                    print(f'=== [{job["job_id"]}] Already COMPLETE ({pair[2]} steps), skipping ===', flush=True)
                else:
                    if pair is not None:
                        entry['completed_steps'] = pair[2]
                        entry['latest_model'] = str(pair[0])
                        entry['latest_replay'] = str(pair[1])
                    if entry.get('state') != 'COMPLETE':
                        entry['state'] = 'PENDING'
                    pending_jobs.append(job)
            self.status['state'] = 'RUNNING' if pending_jobs else 'COMPLETE'
            self._persist_locked()

        if not pending_jobs:
            print('All requested jobs are already COMPLETE.', flush=True)
            return 0

        if self.guard is not None:
            self.guard.check(force=True)

        any_failed = False
        job_iter = iter(pending_jobs)
        in_flight: dict = {}

        with ThreadPoolExecutor(max_workers=self.max_parallel) as pool:
            def submit_next() -> bool:
                if self.stop_event.is_set():
                    return False
                if any_failed and not self.continue_on_error:
                    return False
                try:
                    next_job = next(job_iter)
                except StopIteration:
                    return False
                fut = pool.submit(self._run_single_job, next_job)
                in_flight[fut] = next_job['job_id']
                return True

            while len(in_flight) < self.max_parallel and submit_next():
                pass

            signaled_stop = False
            while in_flight:
                if self.stop_event.is_set() and not signaled_stop:
                    signaled_stop = True
                    print('\n[train_all_models] Stop requested — forwarding SIGINT to active workers...', flush=True)
                    self._signal_active_workers()
                done, _ = wait(in_flight.keys(), timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.pop(fut)
                    outcome = fut.result()
                    if outcome == 'FAILED':
                        any_failed = True
                        if not self.continue_on_error:
                            self.request_stop()
                    elif outcome == 'INTERRUPTED':
                        self.stop_event.set()
                while len(in_flight) < self.max_parallel and submit_next():
                    pass

        with self.lock:
            requested_ids = [j['job_id'] for j in jobs]
            requested_states = [self.status['jobs'][jid]['state'] for jid in requested_ids]
            all_states = [e['state'] for e in self.status['jobs'].values()]
            if all(s == 'COMPLETE' for s in requested_states):
                self.status['state'] = 'COMPLETE' if all(s == 'COMPLETE' for s in all_states) else 'PARTIAL_COMPLETE'
                code = 0
            elif self.stop_event.is_set() and not any_failed:
                self.status['state'] = 'INTERRUPTED'
                code = 130
            else:
                self.status['state'] = 'FAILED'
                code = 2
            self._persist_locked()

        print(f'\n=== Suite finished: {self.status["state"]} | status: {self.output_dir / "status.json"} ===', flush=True)
        return code


def init_suite_state(args: argparse.Namespace, jobs: list[dict], python_exe: str) -> tuple[Path, dict, dict]:
    if args.resume_dir:
        output_dir = Path(args.resume_dir).expanduser().resolve()
        manifest_path = output_dir / 'manifest.json'
        status_path = output_dir / 'status.json'
        if not manifest_path.is_file() or not status_path.is_file():
            raise FileNotFoundError(f'--resume-dir requires manifest.json and status.json in {output_dir}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        status = json.loads(status_path.read_text(encoding='utf-8'))
        existing_jobs = status.get('jobs', {})
        for job in jobs:
            if job['job_id'] not in existing_jobs:
                existing_jobs[job['job_id']] = {
                    'job_id': job['job_id'],
                    'model_key': job['model_key'],
                    'group': job['group'],
                    'seed': job['seed'],
                    'target_steps': job['target_steps'],
                    'state': 'PENDING',
                    'completed_steps': 0,
                    'attempts': 0,
                    'run_dirs': [],
                }
            else:
                existing_jobs[job['job_id']]['target_steps'] = job['target_steps']
        status['pid'] = os.getpid()
        status['max_parallel'] = args.max_parallel
        status['device'] = args.device
        return output_dir, manifest, status

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = (ROOT / 'rl_training/runs' / f'train_all_{args.suite}_{stamp}').resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        'created_utc': utc_now(),
        'suite': args.suite,
        'mode': args.mode,
        'steps': args.steps,
        'seeds': list(args.seeds),
        'device': args.device,
        'max_parallel': args.max_parallel,
        'base_domain_id': args.base_domain_id,
        'checkpoint_every': args.checkpoint_every,
        'auto_resume_retries': args.auto_resume_retries,
        'python': python_exe,
        'jobs': jobs,
        'excluded_classical_controllers': list(CLASSICAL_NON_RL_CONTROLLERS),
    }
    status = {
        'pid': os.getpid(),
        'state': 'STARTING',
        'created_utc': utc_now(),
        'updated_utc': utc_now(),
        'output_dir': str(output_dir),
        'device': args.device,
        'max_parallel': args.max_parallel,
        'jobs': {
            job['job_id']: {
                'job_id': job['job_id'],
                'model_key': job['model_key'],
                'group': job['group'],
                'seed': job['seed'],
                'target_steps': job['target_steps'],
                'state': 'PENDING',
                'completed_steps': 0,
                'attempts': 0,
                'run_dirs': [],
            }
            for job in jobs
        },
    }
    save_json_atomic(output_dir / 'manifest.json', manifest)
    save_json_atomic(output_dir / 'status.json', status)
    write_summary_csv(output_dir, status)
    return output_dir, manifest, status


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train all RL (SAC) models in the Nino Robotics codebase (sequential or parallel).'
    )
    parser.add_argument(
        '--suite',
        choices=tuple(SUITES.keys()),
        default='all',
        help='Model group: all (6 RL models, default), multi (3 multi-terrain 0.75 m/s), single (3 single-terrain)',
    )
    parser.add_argument(
        '--models',
        nargs='+',
        choices=tuple(MODEL_BY_KEY.keys()),
        help='Explicit subset of model keys (overrides --suite)',
    )
    parser.add_argument(
        '--list-models',
        action='store_true',
        help='Print all 6 trainable RL models and the 6 excluded classical baselines, then exit',
    )
    parser.add_argument(
        '--mode',
        choices=('train', 'smoke'),
        default='train',
        help='Training mode forwarded to train.py (use smoke for fast 32-step workstation verification)',
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=100000,
        help='Target total timesteps per (model, seed) job (default: 100000)',
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[1],
        help='Random seeds to train for each model (default: 1)',
    )
    parser.add_argument(
        '--checkpoint-every',
        type=int,
        default=50000,
        help='Periodic checkpoint frequency passed to train.py (default: 50000; v2 reward also saves 50k/70k/100k/125k/150k milestones)',
    )
    parser.add_argument(
        '--device',
        choices=('cuda', 'cpu', 'auto'),
        default='cuda',
        help='PyTorch device passed to train.py (default: cuda)',
    )
    parser.add_argument(
        '--max-parallel',
        type=int,
        default=1,
        help='Number of concurrent training jobs (default: 1 = sequential; >1 isolates ROS_DOMAIN_ID and GZ_PARTITION)',
    )
    parser.add_argument(
        '--n-envs',
        type=int,
        default=1,
        help='Parallel Gazebo workers per model via train_fast_vec.py (default: 1 = train.py; e.g. 4 or 6 for 4x-6x speedup)',
    )
    parser.add_argument(
        '--base-domain-id',
        type=int,
        default=78,
        help='Starting ROS_DOMAIN_ID for worker slots (default: 78; slots use base .. base+max_parallel-1)',
    )
    parser.add_argument(
        '--auto-resume-retries',
        type=int,
        default=0,
        help='Max automatic resume retries after an infrastructure_fault.json (default: 0)',
    )
    parser.add_argument(
        '--stop-on-error',
        action='store_true',
        help='Stop remaining models immediately if any job fails (default: continue training remaining models)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        help='New directory for manifest.json, status.json, summary.csv, and logs/',
    )
    parser.add_argument(
        '--resume-dir',
        type=Path,
        help='Existing train_all output directory to resume incomplete/interrupted/failed jobs',
    )
    parser.add_argument(
        '--python',
        help='Python executable for train.py (default: rl_training/.venv/bin/python if present, else current Python)',
    )
    parser.add_argument(
        '--no-resource-guard',
        action='store_true',
        help='Disable RAM/disk/temperature pre-launch ResourceGuard checks',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate all configs/maps/worlds and print the exact execution plan without launching ROS/Gazebo',
    )
    args = parser.parse_args(argv)
    if args.list_models:
        return args
    if args.steps <= 0:
        parser.error('--steps must be positive')
    if args.checkpoint_every <= 0:
        parser.error('--checkpoint-every must be positive')
    if args.max_parallel <= 0 or args.n_envs <= 0:
        parser.error('--max-parallel and --n-envs must be >= 1')
    if args.base_domain_id < 0 or args.base_domain_id + args.max_parallel * args.n_envs - 1 > 101:
        parser.error('ROS_DOMAIN_ID slots must remain within [0, 101]')
    if args.auto_resume_retries < 0:
        parser.error('--auto-resume-retries must be >= 0')
    if args.output_dir and args.resume_dir:
        parser.error('Use either --output-dir or --resume-dir, not both')
    if any(s < 0 for s in args.seeds):
        parser.error('--seeds must be non-negative integers')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_models:
        print_model_catalog()
        return 0

    specs = select_models(args.suite, args.models)
    jobs = build_jobs(specs, seeds=args.seeds, steps=args.steps, mode=args.mode, root=ROOT)
    python_exe = args.python or default_python(ROOT)

    if args.dry_run:
        plan = {
            'dry_run': True,
            'suite': args.suite,
            'mode': args.mode,
            'device': args.device,
            'max_parallel': args.max_parallel,
            'base_domain_id': args.base_domain_id,
            'python': python_exe,
            'total_jobs': len(jobs),
            'jobs': [
                {
                    **job,
                    'slot_domain_id_example': args.base_domain_id + (idx % args.max_parallel) * args.n_envs,
                    'command': build_train_command(
                        job,
                        python_exe=python_exe,
                        device=args.device,
                        checkpoint_every=args.checkpoint_every,
                        n_envs=args.n_envs,
                        base_domain_id=args.base_domain_id + (idx % args.max_parallel) * args.n_envs,
                    ),
                }
                for idx, job in enumerate(jobs)
            ],
            'excluded_classical_controllers': list(CLASSICAL_NON_RL_CONTROLLERS),
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    check_ros_environment(ROOT)
    output_dir, manifest, status = init_suite_state(args, jobs, python_exe)
    print(f'Output dir : {output_dir}', flush=True)
    print(f'Jobs       : {len(jobs)} ({", ".join(j["job_id"] for j in jobs)})', flush=True)
    print(f'Parallel   : {args.max_parallel} (ROS_DOMAIN_ID {args.base_domain_id}..{args.base_domain_id + args.max_parallel - 1})', flush=True)

    orchestrator = SuiteOrchestrator(
        output_dir,
        manifest,
        status,
        python_exe=python_exe,
        device=args.device,
        checkpoint_every=args.checkpoint_every,
        max_parallel=args.max_parallel,
        base_domain_id=args.base_domain_id,
        auto_resume_retries=args.auto_resume_retries,
        continue_on_error=not args.stop_on_error,
        use_resource_guard=not args.no_resource_guard,
        n_envs=args.n_envs,
    )

    def handle_signal(_signum, _frame):
        orchestrator.request_stop()

    prev_int = signal.signal(signal.SIGINT, handle_signal)
    prev_term = signal.signal(signal.SIGTERM, handle_signal)
    try:
        return orchestrator.run(jobs)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


if __name__ == '__main__':
    raise SystemExit(main())
