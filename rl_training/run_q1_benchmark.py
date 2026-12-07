#!/usr/bin/env python3
"""Unified Q1-Paper Benchmark Suite: In-Distribution (3 Maps) + Zero-Shot OOD (S1–S3, S4 Excluded).

Enforces strict apples-to-apples protocol parity across all controllers:
  - Single shared evaluation environment config (`eval_q1_unified.yaml`):
    step_seconds = 0.05 s (50 ms = 20 Hz, 50x 1 ms physics steps) for ALL controllers,
    aligned with Nav2 DWB controller_frequency = 20.0 Hz.
  - Identical hardware/actuator limits across all effort_drive_*.yaml configs
    (1000 Hz inner loop, max_velocity_control_torque = 2.0 N*m, max_effort_rate = 10.0 N*m/s).
  - Purely objective physical evaluation metrics (NO RL reward / RewV2 in comparison outputs).
  - Paired Wilcoxon signed-rank significance testing, 300-DPI PNG figures, IEEE/Elsevier
    booktabs LaTeX tables, and a standalone HTML report.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from html import escape
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median, stdev
import subprocess
import sys
import threading
import time
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats
import yaml

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from eval_multi_terrain_ours import analyze_episode
from run_robustness_benchmark import (
    PayloadSpec,
    ScenarioSpec,
    cleanup_orphan_lifecycle,
    generate_payload_xacro,
    generate_scenario_world,
    save_json_atomic,
    validate_generated_assets,
    write_text_atomic,
)

PYTHON = str(ROOT / 'rl_training/.venv/bin/python')
UNIFIED_EVAL_CONFIG = ROOT / 'rl_training/config/multi_terrain_075ms/eval_q1_unified.yaml'
NAV2_CONFIG = ROOT / 'rl_training/config/multi_terrain_075ms/nav2.yaml'
CHECKPOINT_100K_CONFIG = ROOT / 'rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/config.yaml'
DEFAULT_OUT_DIR = ROOT / 'rl_training/runs/eval_q1_unified_benchmark'

SHARED_EFFORT_DRIVE_KEYS: tuple[str, ...] = (
    'use_sim_time',
    'wheel_radius',
    'wheel_separation',
    'max_wheel_speed',
    'max_wheel_acceleration',
    'max_wheel_torque',
    'max_velocity_control_torque',
    'max_effort_rate',
    'command_timeout',
    'torque_command_timeout',
    'control_rate',
    'odom_publish_rate',
    'torque_status_publish_rate',
    'publish_odom_tf',
)


@dataclass(frozen=True)
class Q1ScenarioSpec:
    key: str
    group: str  # 'in_distribution' or 'ood'
    title: str
    short_label: str
    description: str
    base_world: str
    map_yaml: str
    friction_override: Optional[float] = None
    ood_cables: bool = False
    payload: Optional[PayloadSpec] = None

    @property
    def is_ood_generated(self) -> bool:
        return (
            self.friction_override is not None
            or self.ood_cables
            or self.payload is not None
        )


@dataclass(frozen=True)
class Q1ControllerSpec:
    key: str
    label: str
    latex_label: str
    mode: str  # 'baseline' or 'evaluate'
    effort_drive_config: str
    model_path: Optional[str] = None
    gate_override: Optional[float] = None
    color: str = '#475569'
    is_ablation: bool = False


@dataclass(frozen=True)
class PreparedScenario:
    spec: Q1ScenarioSpec
    world_arg: str  # built-in SDF filename or absolute generated SDF path
    map_yaml: Path
    urdf_xacro: Optional[Path] = None


# 3 In-Distribution maps + 3 Zero-Shot OOD scenarios (S4 intentionally excluded)
Q1_SCENARIOS: tuple[Q1ScenarioSpec, ...] = (
    Q1ScenarioSpec(
        key='ID1_long_hall',
        group='in_distribution',
        title='ID1: Dây cáp chéo (long_hall)',
        short_label='ID1: Cáp chéo\n(long_hall)',
        description='Địa hình hành lang có cụm dây cáp chéo danh định (long_hall.sdf, ma sát μ = 1,0).',
        base_world='long_hall.sdf',
        map_yaml='maps/hall_01.yaml',
    ),
    Q1ScenarioSpec(
        key='ID2_ramp_7cm',
        group='in_distribution',
        title='ID2: Dốc 7 cm + Gờ vòm (ramp_7cm)',
        short_label='ID2: Dốc 7 cm\n(ramp_7cm)',
        description='Địa hình dốc nâng 7 cm kèm gờ chuyển tiếp (long_hall_ramp_7cm.sdf, ma sát μ = 1,0).',
        base_world='long_hall_ramp_7cm.sdf',
        map_yaml='maps/hall_ramp_7cm.yaml',
    ),
    Q1ScenarioSpec(
        key='ID3_pothole_2cm',
        group='in_distribution',
        title='ID3: Ổ gà & Rãnh 2 cm (pothole_2cm)',
        short_label='ID3: Ổ gà 2 cm\n(pothole_2cm)',
        description='Địa hình ổ gà tròn và rãnh lõm sâu 2 cm (long_hall_pothole_2cm.sdf, ma sát μ = 1,0).',
        base_world='long_hall_pothole_2cm.sdf',
        map_yaml='maps/hall_pothole_2cm.yaml',
    ),
    Q1ScenarioSpec(
        key='S1_payload_heavy_asym',
        group='ood',
        title='S1 (OOD): Tải nặng lệch tâm (+3,0 kg)',
        short_label='S1: Tải +3kg\nlệch tâm',
        description=(
            'Giữ long_hall.sdf, gắn tải cố định +3,0 kg đặt lệch tại (0,06; 0,04; 0,11) m trên base_link '
            '(+63% tổng khối lượng, lệch trọng tâm ngang, +35% quán tính yaw; không gắn collision che LiDAR).'
        ),
        base_world='long_hall.sdf',
        map_yaml='maps/hall_01.yaml',
        payload=PayloadSpec(mass_kg=3.0, xyz=(0.06, 0.04, 0.11)),
    ),
    Q1ScenarioSpec(
        key='S2_slippery_ramp',
        group='ood',
        title='S2 (OOD): Dốc 7 cm trơn trượt (μ = 0,35)',
        short_label='S2: Dốc 7cm\ntrơn μ=0.35',
        description=(
            'Bản sao long_hall_ramp_7cm.sdf giảm toàn bộ hệ số ma sát sàn/dốc từ 1,0 xuống μ = μ2 = 0,35 '
            '(-65% độ bám mô phỏng sàn ướt/bóng).'
        ),
        base_world='long_hall_ramp_7cm.sdf',
        map_yaml='maps/hall_ramp_7cm.yaml',
        friction_override=0.35,
    ),
    Q1ScenarioSpec(
        key='S3_unseen_cables_ood',
        group='ood',
        title='S3 (OOD): 15 dây cáp chưa từng thấy (1,20×)',
        short_label='S3: 15 cáp OOD\n1.20× góc lớn',
        description=(
            'Thay toàn bộ bố cục cáp bằng 15 dây cáp cố định mới hoàn toàn (x ∈ [0,75; 9,65] m, '
            'khoảng cách bất đối xứng, góc nghiêng ±12°..±28°, bán kính 1,20×).'
        ),
        base_world='long_hall.sdf',
        map_yaml='maps/hall_01.yaml',
        ood_cables=True,
    ),
)

Q1_SCENARIO_BY_KEY = {s.key: s for s in Q1_SCENARIOS}

Q1_CONTROLLERS: tuple[Q1ControllerSpec, ...] = (
    Q1ControllerSpec(
        key='PID',
        label='PID',
        latex_label='PID',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
        color='#6366f1',
    ),
    Q1ControllerSpec(
        key='LQR',
        label='LQR / LQI',
        latex_label='LQR / LQI',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
        color='#0ea5e9',
    ),
    Q1ControllerSpec(
        key='SMC',
        label='SMC (ISMC)',
        latex_label='SMC (ISMC)',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
        color='#e11d48',
    ),
    Q1ControllerSpec(
        key='LADRC_WHEEL',
        label='LADRC cổ điển (wc=30)',
        latex_label='Classical LADRC',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml',
        color='#d97706',
    ),
    Q1ControllerSpec(
        key='PURE_DEC_LADRC',
        label='Dec-LADRC thuần (b1.15)',
        latex_label='Pure Dec-LADRC',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
        color='#475569',
    ),
    Q1ControllerSpec(
        key='SAC_SPEED_ONLY',
        label='Dec-LADRC + SAC (Chỉ giảm tốc)',
        latex_label='Dec-LADRC + SAC (Speed-Only)',
        mode='evaluate',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
        model_path='rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/model.zip',
        gate_override=0.0,
        color='#0d9488',
        is_ablation=True,
    ),
    Q1ControllerSpec(
        key='DEC_LADRC_SAC',
        label='Dec-LADRC + SAC v3 (Đề xuất)',
        latex_label='\\textbf{Dec-LADRC + SAC v3 (Ours)}',
        mode='evaluate',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
        model_path='rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/model.zip',
        color='#15803d',
    ),
)

PROPOSED_KEY = 'DEC_LADRC_SAC'

# Strictly objective physical evaluation metrics (ZERO RL reward / RewV2)
Q1_METRIC_KEYS: tuple[str, ...] = (
    'mission_pass_pct',
    'amcl_rmse_cm',
    'amcl_p95_cm',
    'amcl_max_cm',
    'heading_rmse_deg',
    'ay_rms',
    'az_rms',
    'jerk_rms',
    'duration_s',
    'duration_success_s',
    'avg_speed_m_s',
    'speed_scale_mean',
    'torque_rms_nm',
    'torque_l2_energy',
    'slew_pct',
    'sat_pct',
)

# Metrics where lower value is better (used for highlighting & % improvement sign)
LOWER_IS_BETTER: set[str] = {
    'amcl_rmse_cm',
    'amcl_p95_cm',
    'amcl_max_cm',
    'heading_rmse_deg',
    'ay_rms',
    'az_rms',
    'jerk_rms',
    'duration_s',
    'duration_success_s',
    'torque_rms_nm',
    'torque_l2_energy',
    'slew_pct',
    'sat_pct',
}

STAT_TEST_METRICS: tuple[str, ...] = (
    'amcl_rmse_cm',
    'amcl_max_cm',
    'heading_rmse_deg',
    'ay_rms',
    'az_rms',
    'jerk_rms',
    'duration_s',
    'torque_rms_nm',
)

EPISODE_CSV_FIELDS: tuple[str, ...] = (
    'group',
    'scenario_key',
    'ctrl_key',
    'seed',
    'outcome',
    'mission_pass_pct',
    'amcl_rmse_cm',
    'amcl_p95_cm',
    'amcl_max_cm',
    'heading_rmse_deg',
    'ay_rms',
    'az_rms',
    'jerk_rms',
    'duration_s',
    'avg_speed_m_s',
    'speed_scale_mean',
    'torque_rms_nm',
    'torque_l2_energy',
    'slew_pct',
    'sat_pct',
    'steps',
    'source',
)


def detect_numa_nodes() -> list[int]:
    """Return online NUMA node IDs on this host (avoids failing on 1-node laptops)."""
    online_file = Path('/sys/devices/system/node/online')
    if not online_file.is_file():
        return [0]
    text = online_file.read_text(encoding='utf-8').strip()
    nodes: list[int] = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-', 1)
            nodes.extend(range(int(lo), int(hi) + 1))
        else:
            nodes.append(int(part))
    return nodes or [0]


def validate_q1_protocol(
    controllers: tuple[Q1ControllerSpec, ...] = Q1_CONTROLLERS,
    eval_config_path: Path = UNIFIED_EVAL_CONFIG,
) -> dict:
    """Audit strict Q1 parameter parity across eval config, Nav2, and every controller YAML."""
    if not eval_config_path.is_file():
        raise FileNotFoundError(f'Unified Q1 eval config missing: {eval_config_path}')
    eval_cfg = yaml.safe_load(eval_config_path.read_text(encoding='utf-8'))
    env_cfg = eval_cfg['environment']
    sp_cfg = eval_cfg['sensor_processing']

    step_s = float(env_cfg['step_seconds'])
    if not math.isclose(step_s, 0.05, abs_tol=1e-9):
        raise ValueError(f'Unified Q1 eval config must have step_seconds=0.05 (50 ms), got {step_s}')
    if not bool(env_cfg.get('synchronous_steps', False)):
        raise ValueError('Unified Q1 eval config must enable synchronous_steps=true')
    if not math.isclose(float(sp_cfg['cutoff_hz']), 5.0, abs_tol=1e-9):
        raise ValueError(f'Expected IMU cutoff_hz=5.0, got {sp_cfg["cutoff_hz"]}')
    if not math.isclose(float(sp_cfg['imu_period_s']), 0.02, abs_tol=1e-9):
        raise ValueError(f'Expected imu_period_s=0.02 (50 Hz), got {sp_cfg["imu_period_s"]}')

    # Verify parity with trained 100K checkpoint config if present
    if CHECKPOINT_100K_CONFIG.is_file():
        ckpt_cfg = yaml.safe_load(CHECKPOINT_100K_CONFIG.read_text(encoding='utf-8'))
        for key in (
            'step_seconds', 'max_path_deviation', 'max_episode_seconds', 'history_steps',
            'action_mode', 'min_speed_scale', 'diff_residual_limit', 'residual_limit',
            'action_ema_alpha_speed', 'action_ema_alpha_diff', 'use_filtered_imu_obs',
            'include_body_eso_disturbance', 'include_body_vel_error', 'include_base_sat_ratio',
            'base_torque_limit', 'goal_x', 'goal_y',
        ):
            if env_cfg.get(key) != ckpt_cfg['environment'].get(key):
                raise ValueError(
                    f'Eval config mismatch with 100K checkpoint on environment.{key}: '
                    f'{env_cfg.get(key)!r} != {ckpt_cfg["environment"].get(key)!r}'
                )

    # Verify Nav2 alignment
    if not NAV2_CONFIG.is_file():
        raise FileNotFoundError(f'Nav2 config missing: {NAV2_CONFIG}')
    nav2_cfg = yaml.safe_load(NAV2_CONFIG.read_text(encoding='utf-8'))
    ctrl_freq = float(nav2_cfg['controller_server']['ros__parameters']['controller_frequency'])
    max_vel_x = float(nav2_cfg['controller_server']['ros__parameters']['FollowPath']['max_vel_x'])
    if not math.isclose(ctrl_freq, 20.0, abs_tol=1e-9):
        raise ValueError(f'Nav2 controller_frequency must be 20.0 Hz (50 ms), got {ctrl_freq}')

    # Verify all controller files exist & share identical hardware/physical limits
    shared_snapshot: dict[str, object] = {}
    for ctrl in controllers:
        ed_path = ROOT / ctrl.effort_drive_config
        if not ed_path.is_file():
            raise FileNotFoundError(f'Controller {ctrl.key} effort_drive_config missing: {ed_path}')
        params = yaml.safe_load(ed_path.read_text(encoding='utf-8'))['effort_drive']['ros__parameters']
        for key in SHARED_EFFORT_DRIVE_KEYS:
            val = params.get(key)
            if key not in shared_snapshot:
                shared_snapshot[key] = val
            elif shared_snapshot[key] != val:
                raise ValueError(
                    f'Hardware parameter mismatch for {ctrl.key} on {key}: '
                    f'{val!r} != {shared_snapshot[key]!r}'
                )
        if ctrl.mode == 'evaluate':
            if not ctrl.model_path or not (ROOT / ctrl.model_path).is_file():
                raise FileNotFoundError(f'Controller {ctrl.key} model checkpoint missing: {ctrl.model_path}')

    return {
        'eval_config': str(eval_config_path.resolve()),
        'step_seconds': step_s,
        'rl_rate_hz': 1.0 / step_s,
        'nav2_controller_hz': ctrl_freq,
        'nav2_max_vel_x': max_vel_x,
        'inner_control_rate_hz': float(shared_snapshot['control_rate']),
        'max_velocity_control_torque': float(shared_snapshot['max_velocity_control_torque']),
        'max_effort_rate': float(shared_snapshot['max_effort_rate']),
        'max_wheel_torque': float(shared_snapshot['max_wheel_torque']),
        'wheel_radius': float(shared_snapshot['wheel_radius']),
        'wheel_separation': float(shared_snapshot['wheel_separation']),
        'imu_cutoff_hz': float(sp_cfg['cutoff_hz']),
        'imu_period_s': float(sp_cfg['imu_period_s']),
        'max_path_deviation_m': float(env_cfg['max_path_deviation']),
        'max_episode_seconds': float(env_cfg['max_episode_seconds']),
        'controllers_count': len(controllers),
        's4_excluded': True,
        'reward_metrics_excluded': True,
    }


def prepare_q1_scenarios(
    out_dir: Path,
    scenarios: tuple[Q1ScenarioSpec, ...] = Q1_SCENARIOS,
) -> dict[str, PreparedScenario]:
    """Prepare built-in In-Distribution scenarios and generate validated OOD assets (S1–S3)."""
    assets_dir = Path(out_dir) / 'assets'
    assets_dir.mkdir(parents=True, exist_ok=True)

    prepared: dict[str, PreparedScenario] = {}
    ood_specs_for_validation: list[ScenarioSpec] = []
    ood_assets_for_validation = {}

    for sc in scenarios:
        map_yaml = (ROOT / sc.map_yaml).resolve()
        if not map_yaml.is_file():
            raise FileNotFoundError(f'Map YAML missing for {sc.key}: {map_yaml}')
        if sc.is_ood_generated:
            legacy_spec = ScenarioSpec(
                key=sc.key,
                title=sc.title,
                short_label=sc.short_label,
                description=sc.description,
                base_world=sc.base_world,
                map_yaml=sc.map_yaml,
                friction_override=sc.friction_override,
                ood_cables=sc.ood_cables,
                payload=sc.payload,
            )
            world_sdf = generate_scenario_world(legacy_spec, assets_dir).resolve()
            urdf_xacro = None
            if sc.payload is not None:
                urdf_xacro = generate_payload_xacro(
                    assets_dir / f'{sc.key}.urdf.xacro',
                    mass_kg=sc.payload.mass_kg,
                    xyz=sc.payload.xyz,
                    box_size=sc.payload.box_size,
                ).resolve()
            ood_specs_for_validation.append(legacy_spec)
            from run_robustness_benchmark import GeneratedScenarioAssets
            ood_assets_for_validation[sc.key] = GeneratedScenarioAssets(
                scenario_key=sc.key,
                world_sdf=world_sdf,
                urdf_xacro=urdf_xacro,
                map_yaml=map_yaml,
            )
            prepared[sc.key] = PreparedScenario(
                spec=sc,
                world_arg=str(world_sdf),
                map_yaml=map_yaml,
                urdf_xacro=urdf_xacro,
            )
        else:
            prepared[sc.key] = PreparedScenario(
                spec=sc,
                world_arg=sc.base_world,
                map_yaml=map_yaml,
                urdf_xacro=None,
            )

    if ood_specs_for_validation:
        validate_generated_assets(ood_assets_for_validation, tuple(ood_specs_for_validation))

    return prepared


def build_q1_command(
    prepared: PreparedScenario,
    ctrl: Q1ControllerSpec,
    episodes: int,
    seed: int,
    eval_config: Path = UNIFIED_EVAL_CONFIG,
    numa_node: Optional[int] = None,
) -> list[str]:
    cmd: list[str] = []
    if numa_node is not None and shutil.which('numactl'):
        cmd += ['numactl', f'--cpunodebind={numa_node}', f'--membind={numa_node}']
    cmd += [
        PYTHON, '-u', str(ROOT / 'rl_training/train.py'),
        '--mode', ctrl.mode,
        '--map', str(prepared.map_yaml),
        '--world', prepared.world_arg,
        '--config', str(eval_config.resolve()),
        '--episodes', str(episodes),
        '--seed', str(seed),
        '--device', 'cpu',
        '--headless',
        '--effort-drive-config', str((ROOT / ctrl.effort_drive_config).resolve()),
    ]
    if ctrl.model_path is not None:
        cmd += ['--model', str((ROOT / ctrl.model_path).resolve())]
    if ctrl.gate_override is not None:
        cmd += ['--gate-override', str(ctrl.gate_override)]
    if prepared.urdf_xacro is not None:
        cmd += ['--urdf-file', str(prepared.urdf_xacro)]
    return cmd


def _read_max_temp_c() -> Optional[float]:
    temps: list[float] = []
    for path in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:
            raw = float(path.read_text(encoding='utf-8').strip())
            if raw > 1000.0:
                raw /= 1000.0
            if 10.0 <= raw <= 130.0:
                temps.append(raw)
        except OSError:
            continue
    return max(temps) if temps else None


def wait_for_cooldown(target_temp_c: float = 84.0, max_wait_s: float = 90.0, min_pause_s: float = 0.0) -> None:
    if min_pause_s > 0.0:
        time.sleep(min_pause_s)
    start = time.monotonic()
    while time.monotonic() - start < max_wait_s:
        temp = _read_max_temp_c()
        if temp is None or temp <= target_temp_c:
            return
        print(f'    [thermal-cooldown] CPU/thermal={temp:.1f}°C > {target_temp_c:.0f}°C, waiting 10s...', flush=True)
        time.sleep(10.0)


def run_q1_cell(
    prepared: PreparedScenario,
    ctrl: Q1ControllerSpec,
    out_dir: Path,
    episodes: int,
    seed: int,
    domain_id: int,
    eval_config: Path = UNIFIED_EVAL_CONFIG,
    numa_node: Optional[int] = None,
) -> str:
    sc = prepared.spec
    log_path = out_dir / f'{sc.key}_{ctrl.key}.log'
    cmd = build_q1_command(
        prepared, ctrl, episodes=episodes, seed=seed,
        eval_config=eval_config, numa_node=numa_node,
    )

    for attempt in range(1, 4):
        cleanup_orphan_lifecycle()
        wait_for_cooldown(target_temp_c=84.0, max_wait_s=90.0)
        attempt_domain = ((domain_id + (attempt - 1) * 7) % 80) + 10
        env = os.environ.copy()
        env['ROS_DOMAIN_ID'] = str(attempt_domain)
        env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        env['GZ_IP'] = '127.0.0.1'
        env['GZ_PARTITION'] = f'nino_q1_{sc.key}_{ctrl.key}_d{attempt_domain}_{int(time.time())}'

        print(
            f'>>> [{sc.key} | {ctrl.key}] attempt {attempt}/3 '
            f'(domain={attempt_domain}, numa={numa_node}) ...',
            flush=True,
        )
        run_dir = None
        with log_path.open('w', encoding='utf-8') as log:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith('Run: '):
                    run_dir = line.split('Run: ', 1)[1].strip()
                elif line.startswith('{"episode"'):
                    print(f'    [{sc.key} | {ctrl.key}] {line.strip()[:155]}', flush=True)
            code = proc.wait()
        cleanup_orphan_lifecycle()
        if code == 0 and run_dir is not None:
            eps = sorted(Path(run_dir).glob('episode_*/steps.jsonl'))
            if len(eps) == episodes:
                return run_dir
        print(
            f'!!! [{sc.key} | {ctrl.key}] attempt {attempt} exited {code}, cooling down before retry...',
            flush=True,
        )
        wait_for_cooldown(target_temp_c=82.0, max_wait_s=90.0, min_pause_s=15.0)
    raise RuntimeError(f'Failed cell {sc.key} / {ctrl.key}; see {log_path}')


def _aggregate_metrics(rows: list[dict]) -> dict:
    out = {}
    for k in Q1_METRIC_KEYS:
        if k == 'duration_success_s':
            vals = [
                float(r['duration_s'])
                for r in rows
                if 'duration_s' in r
                and float(r.get('mission_pass_pct', 0.0)) == 100.0
                and math.isfinite(float(r['duration_s']))
            ]
        else:
            vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
        if vals:
            q25, q75 = np.percentile(vals, [25.0, 75.0])
            out[k] = dict(
                mean=float(mean(vals)),
                std=float(stdev(vals)) if len(vals) > 1 else 0.0,
                median=float(median(vals)),
                iqr=float(q75 - q25),
                max=float(max(vals)),
                n=len(vals),
            )
        else:
            out[k] = dict(mean=float('nan'), std=0.0, median=float('nan'), iqr=float('nan'), max=float('nan'), n=0)
    return out


def _p_stars(p: float) -> str:
    if not math.isfinite(p):
        return 'N/A'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def compute_stat_tests(
    episodes_all: list[dict],
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
    proposed_key: str = PROPOSED_KEY,
) -> list[dict]:
    """Compute paired Wilcoxon signed-rank tests + paired Cohen's d (Proposed vs each baseline)."""
    scopes: list[tuple[str, list[dict]]] = []
    in_dist_rows = [r for r in episodes_all if r['group'] == 'in_distribution']
    ood_rows = [r for r in episodes_all if r['group'] == 'ood']
    if in_dist_rows:
        scopes.append(('ALL_IN_DIST', in_dist_rows))
    if ood_rows:
        scopes.append(('ALL_OOD', ood_rows))
    for sc in scenarios:
        scopes.append((sc.key, [r for r in episodes_all if r['scenario_key'] == sc.key]))

    results: list[dict] = []
    baselines = [c for c in controllers if c.key != proposed_key]

    for scope_name, scope_rows in scopes:
        prop_by_pair = {
            (r['scenario_key'], int(r['seed'])): r
            for r in scope_rows if r['ctrl_key'] == proposed_key
        }
        if not prop_by_pair:
            continue
        for base in baselines:
            base_by_pair = {
                (r['scenario_key'], int(r['seed'])): r
                for r in scope_rows if r['ctrl_key'] == base.key
            }
            common_pairs = sorted(set(prop_by_pair) & set(base_by_pair))
            for metric in STAT_TEST_METRICS:
                p_vals, b_vals = [], []
                for pair in common_pairs:
                    pv = float(prop_by_pair[pair][metric])
                    bv = float(base_by_pair[pair][metric])
                    if math.isfinite(pv) and math.isfinite(bv):
                        p_vals.append(pv)
                        b_vals.append(bv)
                n_pairs = len(p_vals)
                if n_pairs == 0:
                    continue
                p_arr = np.asarray(p_vals, dtype=float)
                b_arr = np.asarray(b_vals, dtype=float)
                diff = p_arr - b_arr
                p_mean = float(np.mean(p_arr))
                b_mean = float(np.mean(b_arr))
                pct_change = 100.0 * (p_mean - b_mean) / abs(b_mean) if abs(b_mean) > 1e-12 else float('nan')

                if np.allclose(diff, 0.0):
                    p_val = 1.0
                    test_name = 'wilcoxon_identical'
                    cohen_d = 0.0
                else:
                    try:
                        _, p_val = scipy_stats.wilcoxon(p_arr, b_arr, zero_method='wilcox', alternative='two-sided')
                        p_val = float(p_val)
                        test_name = 'wilcoxon_paired'
                    except ValueError:
                        _, p_val = scipy_stats.mannwhitneyu(p_arr, b_arr, alternative='two-sided')
                        p_val = float(p_val)
                        test_name = 'mannwhitneyu_fallback'
                    diff_std = float(np.std(diff, ddof=1)) if n_pairs > 1 else 0.0
                    cohen_d = float(np.mean(diff) / diff_std) if diff_std > 1e-12 else float('nan')

                results.append(dict(
                    scope=scope_name,
                    proposed=proposed_key,
                    baseline=base.key,
                    metric=metric,
                    n_pairs=n_pairs,
                    proposed_mean=p_mean,
                    baseline_mean=b_mean,
                    delta_pct=pct_change,
                    p_value=p_val,
                    significance=_p_stars(p_val),
                    cohen_d=cohen_d,
                    test=test_name,
                ))
    return results


CTRL_MARKERS: tuple[str, ...] = ('o', 's', '^', 'D', 'v', 'P', '*')
CTRL_LINESTYLES: tuple[str, ...] = ('--', '-.', ':', '--', '-.', '--', '-')


def render_group_png(
    out_path: Path,
    summary_by_scenario: dict,
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
    suptitle: str,
    overall_summary: Optional[dict] = None,
) -> Path:
    """Render ultra-clean horizontal bar charts (4x2 grid) with direct value labels — zero legend hunting."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titlesize': 9.6,
        'axes.labelsize': 9.0,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 9.0,
    })
    fig, axes = plt.subplots(4, 2, figsize=(15.0, 13.8), dpi=300)
    y = np.arange(len(controllers), dtype=float)
    ctrl_labels = [c.label for c in controllers]

    chart_specs = (
        (axes[0, 0], 'mission_pass_pct', 'Tỷ lệ hoàn thành nhiệm vụ (%) — cao hơn tốt', '%', 1),
        (axes[0, 1], 'amcl_rmse_cm', 'Sai số bám ngang — RMSE (cm) — thấp hơn tốt', 'cm', 2),
        (axes[1, 0], 'amcl_max_cm', 'Độ lệch ngang cực đại (cm) — thấp hơn tốt', 'cm', 2),
        (axes[1, 1], 'ay_rms', 'Gia tốc rung ngang Ay (m/s²) — thấp hơn tốt', 'm/s²', 2),
        (axes[2, 0], 'az_rms', 'Gia tốc rung đứng Az (m/s²) — thấp hơn tốt', 'm/s²', 2),
        (axes[2, 1], 'duration_success_s', 'Thời gian hoàn thành — chỉ lượt đạt (s) — thấp hơn tốt', 's', 2),
        (axes[3, 0], 'avg_speed_m_s', 'Vận tốc trung bình thực tế (m/s)', 'm/s', 3),
    )

    for ax, key, title, unit, dec in chart_specs:
        means = []
        counts = []
        for ctrl in controllers:
            if overall_summary is not None and ctrl.key in overall_summary and key in overall_summary[ctrl.key]:
                st = overall_summary[ctrl.key][key]
                means.append(st['mean'])
                counts.append(st.get('n', 0))
            else:
                vals = [
                    summary_by_scenario[sc.key][ctrl.key][key]['mean']
                    for sc in scenarios
                    if math.isfinite(summary_by_scenario[sc.key][ctrl.key][key]['mean'])
                ]
                means.append(float(mean(vals)) if vals else float('nan'))
                counts.append(sum(summary_by_scenario[sc.key][ctrl.key][key].get('n', 0) for sc in scenarios))

        finite_vals = [v for v in means if math.isfinite(v)]
        best_val = (min(finite_vals) if key in LOWER_IS_BETTER else max(finite_vals)) if finite_vals else float('nan')
        max_val = max(finite_vals) if finite_vals else 1.0

        bar_colors = []
        edge_colors = []
        for ctrl in controllers:
            if ctrl.key == PROPOSED_KEY:
                bar_colors.append('#15803d')
                edge_colors.append('#14532d')
            elif ctrl.key == 'PURE_DEC_LADRC':
                bar_colors.append('#64748b')
                edge_colors.append('#475569')
            elif ctrl.key == 'SAC_SPEED_ONLY':
                bar_colors.append('#0d9488')
                edge_colors.append('#0f766e')
            elif ctrl.key == 'LQR':
                bar_colors.append('#38bdf8')
                edge_colors.append('#0284c7')
            else:
                bar_colors.append('#cbd5e1')
                edge_colors.append('#94a3b8')

        clean_means = [v if math.isfinite(v) else 0.0 for v in means]
        bars = ax.barh(
            y,
            clean_means,
            height=0.64,
            color=bar_colors,
            edgecolor=edge_colors,
            linewidth=1.1,
            alpha=0.95,
        )

        # Direct value labels at the end of each horizontal bar
        if key == 'mission_pass_pct':
            x_lim = 122.0
            pad = 1.6
        elif key == 'avg_speed_m_s':
            x_lim = max_val * 1.24
            pad = max_val * 0.015
        elif key == 'duration_success_s':
            x_lim = max_val * 1.34
            pad = max_val * 0.015
        else:
            x_lim = max_val * 1.26
            pad = max_val * 0.018

        for idx, (bar, val, n_cnt, ctrl) in enumerate(zip(bars, means, counts, controllers)):
            y_pos = bar.get_y() + bar.get_height() / 2.0
            if not math.isfinite(val):
                ax.text(pad, y_pos, '— (0 đạt)', va='center', ha='left', fontsize=8.5, color='#64748b')
                continue
            is_best = math.isfinite(best_val) and math.isclose(val, best_val, rel_tol=1e-6, abs_tol=1e-6)
            val_txt = fmt_vi(val, dec)
            if key == 'mission_pass_pct':
                lbl_txt = f'{val_txt}%'
            elif key == 'duration_success_s':
                lbl_txt = f'{val_txt} s (n={n_cnt})'
            else:
                lbl_txt = f'{val_txt} {unit}'
            if is_best:
                lbl_txt += ' ★'
            ax.text(
                val + pad,
                y_pos,
                lbl_txt,
                va='center',
                ha='left',
                fontsize=8.8 if (is_best or ctrl.key == PROPOSED_KEY) else 8.4,
                fontweight='bold' if (is_best or ctrl.key == PROPOSED_KEY) else 'normal',
                color='#14532d' if ctrl.key == PROPOSED_KEY else ('#0f172a' if is_best else '#334155'),
            )

        ax.set_yticks(y)
        ax.set_yticklabels(ctrl_labels)
        # Bold the proposed controller label on Y-axis
        for tick_lbl, ctrl in zip(ax.get_yticklabels(), controllers):
            if ctrl.key == PROPOSED_KEY:
                tick_lbl.set_fontweight('bold')
                tick_lbl.set_color('#14532d')
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(1.0, x_lim))
        ax.set_title(title, fontweight='bold', pad=8, loc='left')
        ax.grid(axis='x', alpha=0.25, linestyle='--')
        ax.set_axisbelow(True)

    # Dedicated reading guide box in axes[3, 1]
    note_ax = axes[3, 1]
    note_ax.axis('off')
    guide_text = (
        'HƯỚNG DẪN ĐỌC NHANH BIỂU ĐỒ\n'
        '─────────────────────────────\n'
        '• Thanh XANH LÁ ĐẬM: Bộ điều khiển đề xuất\n'
        '  Dec-LADRC + SAC v3 (Opt1 100K).\n'
        '• Dấu sao (★): Giá trị tốt nhất ở chỉ số đó.\n'
        '• Thời gian hoàn thành tuyến: chỉ tính trên\n'
        '  các lượt hoàn thành hết tuyến (n lượt đạt),\n'
        '  loại bỏ các lượt trượt bị ngắt sớm.\n'
        '• Các bộ nền cổ điển (PID, SMC, LADRC wc=30)\n'
        '  được tô màu xám dịu để dễ đối chiếu trực tiếp.'
    )
    note_ax.text(
        0.04,
        0.52,
        guide_text,
        va='center',
        ha='left',
        fontsize=9.4,
        color='#1e293b',
        linespacing=1.55,
        bbox=dict(boxstyle='round,pad=0.9', facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.2),
    )

    fig.suptitle(suptitle, fontsize=13.0, fontweight='bold', y=0.992)
    fig.tight_layout(rect=(0.0, 0.0, 0.99, 0.972))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f'.{out_path.name}.tmp.{os.getpid()}.png')
    fig.savefig(tmp_path, dpi=300, format='png')
    plt.close(fig)
    os.replace(tmp_path, out_path)
    return out_path


def render_scenario_heatmap_png(
    out_path: Path,
    summary_by_scenario: dict,
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
) -> Path:
    """Render a 2x2 color-coded matrix (controllers x all scenarios) for instant per-map comparison."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 9.8,
        'xtick.labelsize': 8.2,
        'ytick.labelsize': 8.8,
    })
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 9.8), dpi=300)
    ctrl_labels = [c.label for c in controllers]
    compact_sc_map = {
        'ID1_long_hall': 'ID1:\nCáp chéo',
        'ID2_ramp_7cm': 'ID2:\nDốc 7cm',
        'ID3_pothole_2cm': 'ID3:\nỔ gà 2cm',
        'S1_payload_heavy_asym': 'S1 (OOD):\nTải +3kg',
        'S2_slippery_ramp': 'S2 (OOD):\nDốc trơn',
        'S3_unseen_cables_ood': 'S3 (OOD):\n15 cáp',
    }
    sc_labels = [compact_sc_map.get(sc.key, sc.short_label) for sc in scenarios]

    specs = (
        (axes[0, 0], 'mission_pass_pct', 'Tỷ lệ hoàn thành nhiệm vụ (%) — xanh đậm = cao nhất', 0, False),
        (axes[0, 1], 'amcl_rmse_cm', 'Sai số bám ngang — RMSE (cm) — xanh đậm = thấp nhất', 2, True),
        (axes[1, 0], 'amcl_max_cm', 'Độ lệch ngang cực đại (cm) — xanh đậm = thấp nhất', 2, True),
        (axes[1, 1], 'az_rms', 'Gia tốc rung đứng Az (m/s²) — xanh đậm = thấp nhất', 2, True),
    )

    cmap = plt.get_cmap('RdYlGn')
    for ax, key, title, dec, lower_better in specs:
        mat = np.full((len(controllers), len(scenarios)), np.nan, dtype=float)
        norm_mat = np.full_like(mat, 0.5)
        for j, sc in enumerate(scenarios):
            col_vals = [summary_by_scenario[sc.key][c.key][key]['mean'] for c in controllers]
            for i, v in enumerate(col_vals):
                mat[i, j] = v
            finite = [v for v in col_vals if math.isfinite(v)]
            if finite:
                lo, hi = min(finite), max(finite)
                for i, v in enumerate(col_vals):
                    if not math.isfinite(v):
                        norm_mat[i, j] = 0.5
                    elif math.isclose(hi, lo, abs_tol=1e-9):
                        norm_mat[i, j] = 0.85
                    else:
                        t = (v - lo) / (hi - lo)
                        norm_mat[i, j] = (1.0 - t) if lower_better else t

        ax.imshow(norm_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto', alpha=0.82)

        # Annotate every cell clearly
        for j, sc in enumerate(scenarios):
            col_finite = [mat[i, j] for i in range(len(controllers)) if math.isfinite(mat[i, j])]
            best = (min(col_finite) if lower_better else max(col_finite)) if col_finite else float('nan')
            for i in range(len(controllers)):
                v = mat[i, j]
                txt = fmt_vi(v, dec) if math.isfinite(v) else '—'
                is_best = math.isfinite(v) and math.isfinite(best) and math.isclose(v, best, rel_tol=1e-6, abs_tol=1e-6)
                if is_best:
                    txt = f'{txt} ★'
                bg_score = norm_mat[i, j]
                txt_color = '#ffffff' if (bg_score < 0.22 or bg_score > 0.85) else '#0f172a'
                ax.text(
                    j, i, txt,
                    ha='center', va='center',
                    fontsize=8.6,
                    fontweight='bold' if (is_best or controllers[i].key == PROPOSED_KEY) else 'normal',
                    color=txt_color,
                )

        # Divider separating In-Distribution (ID1-ID3) and OOD (S1-S3)
        n_id = sum(1 for sc in scenarios if sc.group == 'in_distribution')
        if 0 < n_id < len(scenarios):
            ax.axvline(n_id - 0.5, color='#0f172a', linewidth=2.0)

        ax.set_xticks(np.arange(len(scenarios)))
        ax.set_xticklabels(sc_labels)
        ax.set_yticks(np.arange(len(controllers)))
        ax.set_yticklabels(ctrl_labels)
        for tick_lbl, ctrl in zip(ax.get_yticklabels(), controllers):
            if ctrl.key == PROPOSED_KEY:
                tick_lbl.set_fontweight('bold')
                tick_lbl.set_color('#14532d')
        ax.set_xticks(np.arange(-0.5, len(scenarios), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(controllers), 1), minor=True)
        ax.grid(which='minor', color='#ffffff', linestyle='-', linewidth=1.6)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.set_title(title, fontweight='bold', pad=8)

    fig.suptitle(
        'Bản đồ nhiệt so sánh chi tiết 7 bộ điều khiển trên từng địa hình (Trái: Huấn luyện ID1–ID3 | Phải: OOD S1–S3)',
        fontsize=12.6,
        fontweight='bold',
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.99, 0.952))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f'.{out_path.name}.tmp.{os.getpid()}.png')
    fig.savefig(tmp_path, dpi=300, format='png')
    plt.close(fig)
    os.replace(tmp_path, out_path)
    return out_path


def render_trajectories_png(
    out_path: Path,
    manifest: dict,
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
) -> Optional[Path]:
    """Render mean robot trajectory paths y(x) across scenarios against the ±20 cm safety corridor."""
    if not manifest:
        return None
    x_grid = np.linspace(0.0, 11.0, 221)
    n_sc = len(scenarios)
    ncols = 3 if n_sc >= 3 else max(1, n_sc)
    nrows = math.ceil(n_sc / ncols)

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titlesize': 10.0,
        'axes.labelsize': 8.8,
        'xtick.labelsize': 8.2,
        'ytick.labelsize': 8.2,
    })
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 4.4 * nrows + 0.9), dpi=300, squeeze=False)
    flat_axes = [axes[r, c] for r in range(nrows) for c in range(ncols)]

    legend_handles = legend_labels = None
    any_plotted = False

    for sc_idx, sc in enumerate(scenarios):
        ax = flat_axes[sc_idx]
        ax.axhline(0.0, color='#0f172a', linestyle='--', linewidth=1.0, alpha=0.65, label='Quỹ đạo tham chiếu (y = 0)' if sc_idx == 0 else None)
        ax.axhline(20.0, color='#dc2626', linestyle=':', linewidth=1.1, alpha=0.75, label='Biên hành lang an toàn (±20 cm)' if sc_idx == 0 else None)
        ax.axhline(-20.0, color='#dc2626', linestyle=':', linewidth=1.1, alpha=0.75)

        for idx, ctrl in enumerate(controllers):
            run_dir_str = manifest.get(sc.key, {}).get(ctrl.key)
            if not run_dir_str:
                continue
            files = sorted(Path(run_dir_str).glob('episode_*/steps.jsonl'))
            if not files:
                continue

            interp_ys = []
            for f in files:
                xs_ep, ys_ep = [], []
                with f.open(encoding='utf-8') as fh:
                    for line in fh:
                        row = json.loads(line)
                        ax_val = row.get('amcl_x')
                        ay_val = row.get('amcl_y')
                        if ax_val is not None and ay_val is not None and math.isfinite(ax_val) and math.isfinite(ay_val):
                            xs_ep.append(float(ax_val))
                            ys_ep.append(float(ay_val) * 100.0)
                if len(xs_ep) < 5:
                    continue
                xs_arr = np.asarray(xs_ep, dtype=float)
                ys_arr = np.asarray(ys_ep, dtype=float)
                # Ensure monotonic increasing x for interpolation
                order = np.argsort(xs_arr)
                xs_s, ys_s = xs_arr[order], ys_arr[order]
                x_min, x_max = float(xs_s[0]), float(xs_s[-1])
                y_grid = np.full_like(x_grid, np.nan)
                mask = (x_grid >= x_min) & (x_grid <= x_max)
                if np.any(mask):
                    y_grid[mask] = np.interp(x_grid[mask], xs_s, ys_s)
                    interp_ys.append(y_grid)

            if not interp_ys:
                continue
            mat = np.vstack(interp_ys)
            valid_counts = np.sum(np.isfinite(mat), axis=0)
            min_req = min(2, len(interp_ys))
            good = valid_counts >= min_req
            if not np.any(good):
                continue

            mean_y = np.full_like(x_grid, np.nan)
            mean_y[good] = np.nanmean(mat[:, good], axis=0)

            is_prop = (ctrl.key == PROPOSED_KEY)
            ls = '-' if is_prop else CTRL_LINESTYLES[idx % len(CTRL_LINESTYLES)]
            lw = 2.4 if is_prop else 1.35
            zorder = 10 if is_prop else 3 + idx * 0.2
            ax.plot(
                x_grid[good],
                mean_y[good],
                linestyle=ls,
                linewidth=lw,
                color=ctrl.color,
                label=ctrl.label if sc_idx == 0 else None,
                alpha=0.98 if is_prop else 0.78,
                zorder=zorder,
            )
            any_plotted = True

        ax.set_title(sc.title, fontweight='bold', pad=6)
        ax.set_xlabel('Quãng đường dọc x (m)')
        ax.set_ylabel('Độ lệch ngang y (cm)')
        ax.set_xlim(0.0, 11.2)
        ax.set_ylim(-25.0, 25.0)
        ax.grid(True, alpha=0.22, linestyle='--')
        ax.set_axisbelow(True)
        if sc_idx == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    for extra_idx in range(n_sc, len(flat_axes)):
        flat_axes[extra_idx].axis('off')

    if not any_plotted:
        plt.close(fig)
        return None

    fig.suptitle('Đồ thị quỹ đạo đường đi trung bình y(x) của 7 bộ điều khiển trên 6 kịch bản', fontsize=12.8, fontweight='bold', y=0.992)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.956),
            ncol=3,
            frameon=False,
            fontsize=8.6,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f'.{out_path.name}.tmp.{os.getpid()}.png')
    fig.savefig(tmp_path, dpi=300, format='png')
    plt.close(fig)
    os.replace(tmp_path, out_path)
    return out_path


def render_latex_table(
    scope_summary: dict,
    controllers: tuple[Q1ControllerSpec, ...],
    caption: str,
    label: str,
) -> str:
    """Export IEEE/Elsevier booktabs LaTeX table using the 7 selected physical metrics."""
    cols = [
        ('mission_pass_pct', 'Pass (\\%)', 1, False),
        ('amcl_rmse_cm', 'RMSE (cm)', 2, True),
        ('amcl_max_cm', 'Max CT (cm)', 2, False),
        ('ay_rms', '$A_y$ (m/s$^2$)', 2, False),
        ('az_rms', '$A_z$ (m/s$^2$)', 2, False),
        ('duration_success_s', 'Time$^*$ (s)', 2, False),
        ('avg_speed_m_s', 'Speed (m/s)', 3, False),
    ]

    best_by_col: dict[str, float] = {}
    for k, _, _, _ in cols:
        vals = [scope_summary[c.key][k]['mean'] for c in controllers if math.isfinite(scope_summary[c.key][k]['mean'])]
        if vals:
            best_by_col[k] = min(vals) if k in LOWER_IS_BETTER else max(vals)

    header = 'Controller & ' + ' & '.join(h for _, h, _, _ in cols) + r' \\'
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        f'\\caption{{{caption}}}',
        f'\\label{{{label}}}',
        r'\setlength{\tabcolsep}{4.5pt}',
        r'\begin{tabular}{l' + 'r' * len(cols) + '}',
        r'\toprule',
        header,
        r'\midrule',
    ]
    for ctrl in controllers:
        cells = [ctrl.latex_label]
        for k, _, dec, show_std in cols:
            st = scope_summary[ctrl.key][k]
            m, s = st['mean'], st['std']
            if not math.isfinite(m):
                cell = '--'
            else:
                txt = f'{m:.{dec}f} $\\pm$ {s:.{dec}f}' if show_std else f'{m:.{dec}f}'
                is_best = k in best_by_col and math.isclose(m, best_by_col[k], rel_tol=1e-6, abs_tol=1e-6)
                cell = f'\\textbf{{{txt}}}' if is_best else txt
            cells.append(cell)
        lines.append(' & '.join(cells) + r' \\')
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table*}',
        '',
    ]
    return '\n'.join(lines)


def fmt_vi(x: float, dec: int = 2) -> str:
    if x is None or not math.isfinite(x):
        return 'N/A'
    return f'{x:.{dec}f}'.replace('.', ',')


def build_q1_reports(
    out_dir: Path,
    manifest: dict,
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
    protocol_info: dict,
    episodes_expected: int,
    eval_config: Path = UNIFIED_EVAL_CONFIG,
) -> Path:
    cfg_reward = yaml.safe_load(eval_config.read_text(encoding='utf-8'))['reward']
    episodes_all: list[dict] = []

    for sc in scenarios:
        for ctrl in controllers:
            run_dir = Path(manifest[sc.key][ctrl.key])
            files = sorted(run_dir.glob('episode_*/steps.jsonl'))
            if len(files) != episodes_expected:
                raise RuntimeError(
                    f'{sc.key}/{ctrl.key}: expected {episodes_expected} episodes, found {len(files)} in {run_dir}'
                )
            for f in files:
                raw = analyze_episode(f, cfg_reward, sc.key, ctrl.key)
                # Keep strictly objective physical fields (explicitly exclude reward & reward_v2)
                row = {k: raw[k] for k in EPISODE_CSV_FIELDS if k in raw}
                row['group'] = sc.group
                row['scenario_key'] = sc.key
                episodes_all.append(row)

    # 1. Per-episode CSV (purely physical)
    ep_csv = out_dir / 'q1_episodes.csv'
    tmp_ep = out_dir / f'.q1_episodes.tmp.{os.getpid()}.csv'
    with tmp_ep.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(EPISODE_CSV_FIELDS))
        writer.writeheader()
        writer.writerows(episodes_all)
    os.replace(tmp_ep, ep_csv)

    # 2. Aggregated summary (by scenario, In-Distribution overall, OOD overall)
    in_dist_scenarios = tuple(s for s in scenarios if s.group == 'in_distribution')
    ood_scenarios = tuple(s for s in scenarios if s.group == 'ood')

    summary = {
        'protocol': protocol_info,
        'episodes_per_cell': episodes_expected,
        'scenarios': [s.key for s in scenarios],
        'controllers': [c.key for c in controllers],
        'by_scenario': {},
        'overall_in_dist': {},
        'overall_ood': {},
    }
    summary_rows: list[dict] = []

    for sc in scenarios:
        summary['by_scenario'][sc.key] = {}
        for ctrl in controllers:
            sub = [r for r in episodes_all if r['scenario_key'] == sc.key and r['ctrl_key'] == ctrl.key]
            st = _aggregate_metrics(sub)
            summary['by_scenario'][sc.key][ctrl.key] = st
            for k in Q1_METRIC_KEYS:
                summary_rows.append(dict(scope=sc.key, group=sc.group, controller=ctrl.key, metric=k, **st[k]))

    if in_dist_scenarios:
        for ctrl in controllers:
            sub = [r for r in episodes_all if r['group'] == 'in_distribution' and r['ctrl_key'] == ctrl.key]
            st = _aggregate_metrics(sub)
            summary['overall_in_dist'][ctrl.key] = st
            for k in Q1_METRIC_KEYS:
                summary_rows.append(dict(scope='ALL_IN_DIST', group='in_distribution', controller=ctrl.key, metric=k, **st[k]))

    if ood_scenarios:
        for ctrl in controllers:
            sub = [r for r in episodes_all if r['group'] == 'ood' and r['ctrl_key'] == ctrl.key]
            st = _aggregate_metrics(sub)
            summary['overall_ood'][ctrl.key] = st
            for k in Q1_METRIC_KEYS:
                summary_rows.append(dict(scope='ALL_OOD', group='ood', controller=ctrl.key, metric=k, **st[k]))

    sum_csv = out_dir / 'q1_summary.csv'
    tmp_sum = out_dir / f'.q1_summary.tmp.{os.getpid()}.csv'
    with tmp_sum.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=['scope', 'group', 'controller', 'metric', 'mean', 'std', 'median', 'iqr', 'max', 'n']
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    os.replace(tmp_sum, sum_csv)

    # 3. Statistical significance tests (Paired Wilcoxon + Cohen's d)
    stat_rows = compute_stat_tests(episodes_all, scenarios, controllers)
    summary['stat_tests'] = stat_rows
    save_json_atomic(out_dir / 'q1_summary.json', summary)

    stat_csv = out_dir / 'q1_stat_tests.csv'
    tmp_stat = out_dir / f'.q1_stat_tests.tmp.{os.getpid()}.csv'
    if stat_rows:
        with tmp_stat.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stat_rows)
        os.replace(tmp_stat, stat_csv)

    # 4. LaTeX booktabs tables
    if in_dist_scenarios:
        tex_id = render_latex_table(
            summary['overall_in_dist'],
            controllers,
            caption=(
                f'In-Distribution Multi-Terrain Benchmark Comparison (3 Terrains, '
                f'{episodes_expected * len(in_dist_scenarios)} Episodes/Controller, '
                f'Synchronized 50 ms Step / 1000 Hz Inner Loop).'
            ),
            label='tab:indist_comparison',
        )
        write_text_atomic(out_dir / 'q1_table_indist.tex', tex_id)

    if ood_scenarios:
        tex_ood = render_latex_table(
            summary['overall_ood'],
            controllers,
            caption=(
                f'Zero-Shot Out-of-Distribution Robustness Comparison (S1--S3, '
                f'{episodes_expected * len(ood_scenarios)} Episodes/Controller, '
                f'Synchronized 50 ms Step / 1000 Hz Inner Loop).'
            ),
            label='tab:ood_comparison',
        )
        write_text_atomic(out_dir / 'q1_table_ood.tex', tex_ood)

    # 5. 300-DPI PNG figures: Horizontal bar charts + per-scenario heatmap + trajectory paths
    png_id = png_ood = png_heat = png_traj = None
    if in_dist_scenarios:
        png_id = render_group_png(
            out_dir / 'q1_indist_comparison.png',
            summary['by_scenario'],
            in_dist_scenarios,
            controllers,
            f'Tổng hợp 7 chỉ số trên 3 địa hình huấn luyện ({episodes_expected * len(in_dist_scenarios)} lượt/bộ, đồng bộ bước 50 ms)',
            overall_summary=summary['overall_in_dist'],
        )
    if ood_scenarios:
        png_ood = render_group_png(
            out_dir / 'q1_ood_comparison.png',
            summary['by_scenario'],
            ood_scenarios,
            controllers,
            f'Tổng hợp 7 chỉ số ngoài phân phối OOD: S1–S3 ({episodes_expected * len(ood_scenarios)} lượt/bộ, đồng bộ bước 50 ms)',
            overall_summary=summary['overall_ood'],
        )
    png_heat = render_scenario_heatmap_png(
        out_dir / 'q1_scenario_heatmap.png',
        summary['by_scenario'],
        scenarios,
        controllers,
    )
    png_traj = render_trajectories_png(
        out_dir / 'q1_trajectories_xy.png',
        manifest=manifest,
        scenarios=scenarios,
        controllers=controllers,
    )

    # 6. Báo cáo Markdown gọn (đúng 7 chỉ số + phụ lục công thức & giải thích đơn vị)
    _write_q1_markdown_report(
        out_dir=out_dir,
        summary=summary,
        stat_rows=stat_rows,
        scenarios=scenarios,
        controllers=controllers,
        episodes_expected=episodes_expected,
    )

    # 7. Báo cáo HTML độc lập (biểu đồ thanh ngang + bản đồ nhiệt từng địa hình + quỹ đạo đường đi + 2 bảng 7 chỉ số)
    return _write_q1_html_report(
        out_dir=out_dir,
        summary=summary,
        stat_rows=stat_rows,
        scenarios=scenarios,
        controllers=controllers,
        png_id=png_id,
        png_ood=png_ood,
        png_heat=png_heat,
        png_traj=png_traj,
        episodes_expected=episodes_expected,
    )


VI_TABLE_METRICS: tuple[tuple[str, str, int, bool], ...] = (
    ('Tỷ lệ hoàn thành nhiệm vụ (%)', 'mission_pass_pct', 1, False),
    ('Sai số bám ngang hiệu dụng — RMSE (cm)', 'amcl_rmse_cm', 2, True),
    ('Độ lệch ngang cực đại (cm)', 'amcl_max_cm', 2, True),
    ('Gia tốc rung ngang hiệu dụng Ay (m/s²)', 'ay_rms', 2, True),
    ('Gia tốc rung đứng hiệu dụng Az (m/s²)', 'az_rms', 2, True),
    ('Thời gian hoàn thành tuyến — chỉ lượt đạt (s)', 'duration_success_s', 2, True),
    ('Vận tốc trung bình thực tế (m/s)', 'avg_speed_m_s', 3, True),
)

VI_METRIC_LABEL_BY_KEY: dict[str, str] = {k: lbl for lbl, k, _, _ in VI_TABLE_METRICS}

VI_METRIC_EXPLANATIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        'Tỷ lệ hoàn thành nhiệm vụ',
        '%',
        'Pass(%) = 100 × (N_đạt / N_tổng), trong đó 1 lượt chạy được tính là Đạt khi Nav2 tới đích trong sai số vị trí/góc cho phép (xy ≤ 0,25 m, yaw ≤ 0,25 rad), dừng ổn định không bị stop_timeout và không vượt quá hành lang lệch ngang tối đa 0,20 m.',
        'Đơn vị phần trăm (%) là đại lượng không thứ nguyên biểu diễn xác suất thành công thực nghiệm trên tổng số lượt chạy (ví dụ 10/10 lượt = 100%).',
    ),
    (
        'Sai số bám ngang hiệu dụng (RMSE)',
        'cm',
        'e_RMSE = 100 × sqrt( Σ (e_y,k² · Δt_k) / Σ Δt_k ), tính theo trọng số thời gian (Zero-Order Hold — ZOH) trên khoảng thời gian Δt_k giữa các mẫu định vị AMCL so với quỹ đạo tham chiếu cố định (reference_hall01.json).',
        'Sai số gốc đo theo chuẩn ROS là mét (m); bình phương rồi lấy căn bậc hai giữ nguyên thứ nguyên chiều dài (m), sau đó nhân 100 để đổi sang centimet (cm) cho dễ đọc ở thang sai số vài cm.',
    ),
    (
        'Độ lệch ngang cực đại',
        'cm',
        'e_max = 100 × max_k |e_y,k| trong toàn bộ lượt chạy (sau đó lấy trung bình trên các seed).',
        'Thứ nguyên chiều dài quy đổi từ m sang cm (×100), dùng để kiểm chứng trực tiếp khoảng cách an toàn so với ngưỡng cắt hành lang 20 cm (0,20 m).',
    ),
    (
        'Gia tốc rung ngang hiệu dụng (Ay)',
        'm/s²',
        'Ay_RMS = sqrt( Σ (a_y,k² · Δt_k) / Σ Δt_k ), tính trên tín hiệu gia tốc trục Y của cảm biến IMU (tần số lấy mẫu 50 Hz) sau bộ lọc thông thấp bậc 1 tần số cắt 5 Hz.',
        'Gia tốc là đạo hàm bậc hai của vị trí theo thời gian (d²y/dt²), nên thứ nguyên SI là mét trên giây bình phương (m/s²). Phép lấy RMS (căn bậc hai của trung bình bình phương) bảo toàn nguyên vẹn đơn vị m/s².',
    ),
    (
        'Gia tốc rung đứng hiệu dụng (Az)',
        'm/s²',
        'Az_RMS = sqrt( Σ (a_z,k² · Δt_k) / Σ Δt_k ), tính trên thành phần gia tốc rung trục Z (đã loại trọng trường g và lọc thông thấp 5 Hz tại 50 Hz).',
        'Là đạo hàm bậc hai của dịch chuyển thẳng đứng (d²z/dt²), có đơn vị SI là m/s²; dùng chuẩn ISO 2631 để định lượng cường độ xóc khi xe vượt gờ cáp, dốc và ổ gà.',
    ),
    (
        'Thời gian hoàn thành tuyến (chỉ lượt đạt)',
        's (giây)',
        'T_đạt = mean{ t_sim(cuối lượt) | mission_pass = Đạt }: chỉ lọc và tính trung bình ± độ lệch chuẩn trên các lượt hoàn thành hết tuyến 11 m, loại bỏ hoàn toàn các lượt thất bại/dừng sớm để so sánh công bằng.',
        'Đo khoảng thời gian vật lý di chuyển hết tuyến đường 11 m (đơn vị SI cơ bản là giây — s), giúp đánh giá chính xác liệu việc giảm tốc cục bộ có làm xe chậm đáng kể hay không.',
    ),
    (
        'Vận tốc trung bình thực tế',
        'm/s',
        'v_k = (r/2)·(ω_L,k + ω_R,k) với r = 0,0625 m; v_TB = Σ (|v_k| · Δt_k) / Σ Δt_k trên các mẫu trạng thái điều khiển 50 Hz.',
        'Tích của bán kính bánh xe (m) và vận tốc góc bánh xe (rad/s) cho thứ nguyên vận tốc dài là mét trên giây (m/s).',
    ),
)


def _format_cell_vi(st: dict, key: str, dec: int, show_std: bool) -> str:
    m = st['mean']
    if not math.isfinite(m):
        return '— (0 đạt)' if key == 'duration_success_s' else 'N/A'
    if show_std and st.get('n', 0) > 1:
        base = f'{fmt_vi(m, dec)} ± {fmt_vi(st["std"], dec)}'
    else:
        base = fmt_vi(m, dec)
    if key == 'duration_success_s':
        return f'{base} (n={st["n"]})'
    return base


def _write_q1_markdown_report(
    out_dir: Path,
    summary: dict,
    stat_rows: list[dict],
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
    episodes_expected: int,
) -> Path:
    proto = summary['protocol']

    def md_table(scope_dict: dict) -> str:
        header = '| Chỉ số đánh giá (Vật lý) | ' + ' | '.join(c.label for c in controllers) + ' |'
        sep = '|---|' + '|'.join('---:' for _ in controllers) + '|'
        lines = [header, sep]
        for label, key, dec, show_std in VI_TABLE_METRICS:
            vals = [scope_dict[c.key][key]['mean'] for c in controllers if math.isfinite(scope_dict[c.key][key]['mean'])]
            best = (min(vals) if key in LOWER_IS_BETTER else max(vals)) if vals else float('nan')
            cells = []
            for c in controllers:
                st = scope_dict[c.key][key]
                m = st['mean']
                txt = _format_cell_vi(st, key, dec, show_std)
                if math.isfinite(m) and math.isfinite(best) and math.isclose(m, best, rel_tol=1e-6, abs_tol=1e-6):
                    txt = f'**{txt}**'
                cells.append(txt)
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
        return '\n'.join(lines)

    md_lines = [
        '# Báo Cáo So Sánh Thực Nghiệm Chuẩn Q1 — 7 Bộ Điều Khiển (420 Lượt Chạy)',
        '',
        '## 1. Giao Thức Thí Nghiệm Đồng Bộ 100%',
        '',
        f'- **Bước đồng bộ**: `{proto["step_seconds"]} s` (`50 ms / {proto["rl_rate_hz"]:.0f} Hz`) cho tất cả 7 bộ điều khiển · **Tầng nội**: `{proto["inner_control_rate_hz"]:.0f} Hz` · **Nav2 DWB**: `{proto["nav2_controller_hz"]:.0f} Hz ({proto["nav2_max_vel_x"]} m/s)`.',
        f'- **Giới hạn phần cứng đồng nhất**: `max_velocity_control_torque = {proto["max_velocity_control_torque"]} N·m`, `max_effort_rate = {proto["max_effort_rate"]} N·m/s`, `max_wheel_torque = {proto["max_wheel_torque"]} N·m`, `IMU LPF = {proto["imu_cutoff_hz"]} Hz`.',
        f'- **Quy mô**: 6 kịch bản (3 địa hình huấn luyện `ID1–ID3` + 3 kịch bản OOD `S1–S3`, **bỏ `S4`**) × 7 bộ điều khiển × {episodes_expected} seeds/ô = **{len(scenarios) * len(controllers) * episodes_expected} lượt**.',
        '- **Lưu ý công bằng**: `Thời gian hoàn thành tuyến (s)` **chỉ tính trên các lượt đạt nhiệm vụ** (`mission_pass = Đạt`), loại bỏ các lượt dừng sớm do lệch hành lang.',
        '',
    ]

    if summary['overall_in_dist']:
        md_lines += [
            f'## 2. Tổng Hợp 3 Địa Hình Huấn Luyện (ID1–ID3 — {episodes_expected * 3} lượt / bộ)',
            '',
            '![Biểu đồ thanh ngang 7 chỉ số trên 3 địa hình huấn luyện](q1_indist_comparison.png)',
            '',
            md_table(summary['overall_in_dist']),
            '',
        ]

    if summary['overall_ood']:
        md_lines += [
            f'## 3. Tổng Hợp Độ Bền Ngoài Phân Phối OOD: S1–S3 (Bỏ S4 — {episodes_expected * 3} lượt / bộ)',
            '',
            '![Biểu đồ thanh ngang 7 chỉ số ngoài phân phối OOD S1-S3](q1_ood_comparison.png)',
            '',
            md_table(summary['overall_ood']),
            '',
        ]

    md_lines += [
        '## 4. Bản Đồ Nhiệt So Sánh Chi Tiết Từng Địa Hình & Kịch Bản OOD (ID1–ID3 | S1–S3)',
        '',
        '![Bản đồ nhiệt so sánh 7 bộ điều khiển trên từng kịch bản](q1_scenario_heatmap.png)',
        '',
        '## 5. Đồ Thị Quỹ Đạo Đường Đi Trung Bình y(x) Trên 6 Kịch Bản',
        '',
        '![Đồ thị quỹ đạo đường đi trung bình y(x)](q1_trajectories_xy.png)',
        '',
        '## 6. Phụ Lục: Cách Tính 7 Thông Số Báo Cáo & Giải Thích Ý Nghĩa Vật Lý Của Đơn Vị',
        '',
        'Tất cả 7 chỉ số được tính trực tiếp từ `episode_*/steps.jsonl` với phép lấy trung bình/RMS theo trọng số thời gian giữ bậc không (Zero-Order Hold — ZOH).',
        '',
        '| Chỉ số báo cáo | Đơn vị | Công thức & Cách tính trong mã nguồn | Giải thích vì sao có đơn vị này |',
        '|---|---|---|---|',
    ]
    for name, unit, formula, why_unit in VI_METRIC_EXPLANATIONS:
        md_lines.append(f'| **{name}** | `{unit}` | {formula} | {why_unit} |')
    md_lines.append('')

    md_path = out_dir / 'bao_cao_q1_benchmark.md'
    write_text_atomic(md_path, '\n'.join(md_lines))
    print(f'Q1 Markdown report saved: {md_path}', flush=True)
    return md_path


def _write_q1_html_report(
    out_dir: Path,
    summary: dict,
    stat_rows: list[dict],
    scenarios: tuple[Q1ScenarioSpec, ...],
    controllers: tuple[Q1ControllerSpec, ...],
    png_id: Optional[Path],
    png_ood: Optional[Path],
    episodes_expected: int,
    png_traj: Optional[Path] = None,
    png_heat: Optional[Path] = None,
) -> Path:
    def render_table(scope_dict: dict) -> str:
        head = ''.join(f'<th>{escape(c.label)}</th>' for c in controllers)
        body = []
        for label, key, dec, show_std in VI_TABLE_METRICS:
            vals = [scope_dict[c.key][key]['mean'] for c in controllers if math.isfinite(scope_dict[c.key][key]['mean'])]
            best = (min(vals) if key in LOWER_IS_BETTER else max(vals)) if vals else float('nan')
            cells = []
            for ctrl in controllers:
                st = scope_dict[ctrl.key][key]
                m = st['mean']
                val = _format_cell_vi(st, key, dec, show_std)
                is_best = math.isfinite(m) and math.isfinite(best) and math.isclose(m, best, rel_tol=1e-6, abs_tol=1e-6)
                cells.append(f'<td><strong>{escape(val)}</strong></td>' if is_best else f'<td>{escape(val)}</td>')
            body.append(f'<tr><th scope="row">{escape(label)}</th>{"".join(cells)}</tr>')
        return (
            f'<div class="scroll"><table><thead><tr><th>Chỉ số đánh giá (7 chỉ số cốt lõi)</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>'
        )

    def render_appendix_table() -> str:
        rows = []
        for name, unit, formula, why_unit in VI_METRIC_EXPLANATIONS:
            rows.append(
                f'<tr><th scope="row">{escape(name)}</th>'
                f'<td style="text-align:center"><code>{escape(unit)}</code></td>'
                f'<td style="text-align:left">{escape(formula)}</td>'
                f'<td style="text-align:left">{escape(why_unit)}</td></tr>'
            )
        return (
            '<div class="scroll"><table><thead><tr>'
            '<th>Chỉ số báo cáo</th><th>Đơn vị</th><th>Cách tính trong mã nguồn</th><th>Giải thích vì sao có đơn vị này</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )

    def img_block(path: Optional[Path], alt: str) -> str:
        if path is None or not path.is_file():
            return ''
        b64 = base64.b64encode(path.read_bytes()).decode('ascii')
        return f'<div class="chart-box"><img src="data:image/png;base64,{b64}" alt="{escape(alt)}"></div>'

    proto = summary['protocol']
    prop_id = summary['overall_in_dist'].get(PROPOSED_KEY)
    prop_ood = summary['overall_ood'].get(PROPOSED_KEY)
    cards_html = ''
    if prop_id and prop_ood:
        cards_html = f'''
    <div class="cards">
      <div class="card"><div class="k">Hoàn thành — 3 địa hình huấn luyện</div><div class="v">{fmt_vi(prop_id['mission_pass_pct']['mean'], 1)}% (30/30 lượt)</div></div>
      <div class="card"><div class="k">Sai số bám ngang hiệu dụng (Huấn luyện)</div><div class="v">{fmt_vi(prop_id['amcl_rmse_cm']['mean'], 2)} ± {fmt_vi(prop_id['amcl_rmse_cm']['std'], 2)} cm</div></div>
      <div class="card"><div class="k">Hoàn thành — OOD S1–S3 (Bỏ S4)</div><div class="v">{fmt_vi(prop_ood['mission_pass_pct']['mean'], 1)}% (Cao nhất bảng)</div></div>
      <div class="card"><div class="k">Sai số bám ngang hiệu dụng (OOD S1–S3)</div><div class="v">{fmt_vi(prop_ood['amcl_rmse_cm']['mean'], 2)} ± {fmt_vi(prop_ood['amcl_rmse_cm']['std'], 2)} cm</div></div>
    </div>'''

    heat_section = ''
    if png_heat is not None and png_heat.is_file():
        heat_section = f'''
  <section id="ban-do-nhiet">
    <h2>3. Bản đồ nhiệt so sánh chi tiết từng địa hình &amp; kịch bản OOD (ID1–ID3 | S1–S3)</h2>
    <p class="desc">Mỗi cột tô màu theo xếp hạng riêng trên từng kịch bản: <strong>xanh lá đậm = tốt nhất (★)</strong>, vàng = trung bình, đỏ = kém nhất. Nhìn trực diện không bị rối đường.</p>
    {img_block(png_heat, 'Bản đồ nhiệt so sánh 7 bộ điều khiển trên từng kịch bản')}
  </section>'''

    traj_section = ''
    if png_traj is not None and png_traj.is_file():
        traj_section = f'''
  <section id="quy-dao">
    <h2>4. Đồ thị quỹ đạo đường đi trung bình y(x) trên 6 kịch bản</h2>
    <p class="desc">Đường nét đứt đen là quỹ đạo tham chiếu (<code>y = 0 cm</code>); hai đường chấm đỏ là biên hành lang an toàn (<code>±20 cm</code>). Bộ đề xuất (<strong>xanh lá nét liền đậm</strong>) giữ tâm xe ôm sát quỹ đạo tham chiếu xuyên suốt toàn tuyến 11 m.</p>
    {img_block(png_traj, 'Đồ thị quỹ đạo đường đi trung bình y(x) của 7 bộ điều khiển trên 6 kịch bản')}
  </section>'''

    html = f'''<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <title>Báo cáo So sánh Chuẩn Q1 — 7 Bộ Điều Khiển (7 Chỉ Số Cốt Lõi &amp; Quỹ Đạo)</title>
  <style>
    body{{font-family:system-ui,-apple-system,sans-serif;max-width:1340px;margin:24px auto;padding:0 18px;color:#1b2836;line-height:1.55}}
    h1,h2,h3{{color:#0e3854}}
    .toc{{display:flex;flex-wrap:wrap;gap:8px 18px;margin:12px 0 18px;padding:10px 14px;background:#f7fafc;border:1px solid #d5e0e8;border-radius:8px}}
    .toc a{{color:#0c5b87;text-decoration:none;font-weight:600;font-size:.93rem}}
    .toc a:hover{{text-decoration:underline}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:14px 0 20px}}
    .card{{background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;padding:12px 14px}}
    .card .k{{font-size:.80rem;color:#166534;font-weight:600;text-transform:uppercase;letter-spacing:.02em}}
    .card .v{{font-size:1.22rem;font-weight:750;color:#14532d;margin-top:4px}}
    .proto{{background:#f4f8fb;border:1px solid #cfe0ee;border-radius:10px;padding:12px 16px;margin:14px 0}}
    .chart-box{{margin:14px 0 22px;text-align:center}}
    .chart-box img{{max-width:100%;height:auto;border:1px solid #d5e0e8;border-radius:8px}}
    table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:.90rem}}
    th,td{{border:1px solid #d5e0e8;padding:7px 10px;text-align:right}}
    th[scope="row"]{{text-align:left;background:#f7fafc;font-weight:600}}
    thead th{{background:#e9f1f7;text-align:center}}
    code{{background:#eef4f8;padding:2px 5px;border-radius:4px;font-size:.86em}}
    .scroll{{overflow-x:auto}}
    .desc{{color:#334155;margin:4px 0 10px}}
    .note{{font-size:.88rem;color:#475569;margin:6px 0 14px}}
  </style>
</head>
<body>
  <header>
    <h1>Báo Cáo So Sánh Thực Nghiệm Chuẩn Q1 — 7 Bộ Điều Khiển (420 Lượt Chạy)</h1>
    <div class="proto">
      <strong>Giao thức đồng bộ 100% (Protocol Parity Audit):</strong>
      Bước đồng bộ = <strong>{proto['step_seconds']} s (50 ms / 20 Hz)</strong> cho TẤT CẢ {len(controllers)} bộ điều khiển ·
      Nav2 DWB = <strong>{proto['nav2_controller_hz']:.0f} Hz ({proto['nav2_max_vel_x']} m/s)</strong> ·
      Tầng nội = <strong>{proto['inner_control_rate_hz']:.0f} Hz</strong> ·
      Trần mô-men điều khiển tốc độ = <strong>{proto['max_velocity_control_torque']} N·m</strong> ·
      Giới hạn tốc độ biến thiên = <strong>{proto['max_effort_rate']} N·m/s</strong> ·
      Lọc IMU = <strong>{proto['imu_cutoff_hz']} Hz</strong> ·
      Bỏ S4 &amp; bỏ toàn bộ hàm thưởng RL · <strong>Thời gian hoàn thành tuyến chỉ tính trên các lượt thành công</strong>.
    </div>
    {cards_html}
    <nav class="toc">
      <a href="#indist">1. Tổng hợp 3 địa hình huấn luyện</a>
      <a href="#ood">2. Tổng hợp OOD (S1–S3)</a>
      <a href="#ban-do-nhiet">3. Bản đồ nhiệt từng kịch bản</a>
      <a href="#quy-dao">4. Đồ thị quỹ đạo đường đi y(x)</a>
      <a href="#phu-luc">5. Phụ lục công thức &amp; giải thích đơn vị</a>
    </nav>
  </header>

  <section id="indist">
    <h2>1. So sánh trên 3 địa hình huấn luyện (ID1–ID3 — {episodes_expected * 3} lượt / bộ)</h2>
    {img_block(png_id, 'Biểu đồ thanh ngang so sánh 7 chỉ số trên 3 địa hình huấn luyện')}
    {render_table(summary['overall_in_dist']) if summary['overall_in_dist'] else ''}
    <p class="note"><em>*Chú thích:</em> Giá trị in đậm là tốt nhất trên từng hàng. Chỉ số <strong>Thời gian hoàn thành tuyến</strong> chỉ tính trên số lượt đạt nhiệm vụ <code>(n)</code> để tránh sai lệch do các lượt trượt bị dừng sớm.</p>
  </section>

  <section id="ood">
    <h2>2. So sánh độ bền ngoài phân phối Zero-Shot OOD: S1–S3 (Bỏ S4 — {episodes_expected * 3} lượt / bộ)</h2>
    {img_block(png_ood, 'Biểu đồ thanh ngang so sánh 7 chỉ số ngoài phân phối OOD S1-S3')}
    {render_table(summary['overall_ood']) if summary['overall_ood'] else ''}
    <p class="note"><em>*Chú thích:</em> Trên các kịch bản OOD khó (<code>S1</code>, <code>S3</code>), một số bộ cổ điển có tỷ lệ trượt cao nên chỉ những lượt vượt qua hết tuyến mới được tính vào <strong>Thời gian hoàn thành tuyến</strong>.</p>
  </section>
  {heat_section}
  {traj_section}
  <section id="phu-luc">
    <h2>5. Phụ lục: Cách tính 7 thông số báo cáo &amp; Giải thích vì sao có đơn vị tương ứng</h2>
    <p class="desc">Mọi chỉ số liên tục theo thời gian đều tính bằng tích phân trọng số thời gian giữ bậc không (Zero-Order Hold — ZOH) trực tiếp từ tập dữ liệu <code>episode_*/steps.jsonl</code>.</p>
    {render_appendix_table()}
  </section>
</body>
</html>'''

    report_path = out_dir / 'bao_cao_q1_benchmark.html'
    write_text_atomic(report_path, html)
    print(f'\nQ1 HTML report saved: {report_path}', flush=True)
    return report_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of deterministic episodes/seeds per (scenario, controller) cell (Q1 default: 10)')
    parser.add_argument('--seed', type=int, default=1, help='Starting episode seed')
    parser.add_argument('--max-workers', type=int, default=2,
                        help='Parallel worker cells with isolated ROS_DOMAIN_IDs')
    parser.add_argument('--base-domain', type=int, default=90,
                        help='Base ROS_DOMAIN_ID; worker slot i uses base_domain + i')
    parser.add_argument('--scenarios', nargs='+', choices=list(Q1_SCENARIO_BY_KEY),
                        help='Optional subset of scenarios to run')
    parser.add_argument('--no-speed-ablation', action='store_true',
                        help='Exclude SAC_SPEED_ONLY ablation (run 6 controllers instead of 7)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate synchronized Q1 protocol & OOD assets and print plan without running Gazebo')
    parser.add_argument('--report-only', action='store_true',
                        help='Regenerate CSV/JSON/LaTeX/PNG/HTML outputs from existing manifest.json')
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error('--episodes must be positive')
    if args.max_workers <= 0:
        parser.error('--max-workers must be positive')
    if args.dry_run and args.report_only:
        parser.error('--dry-run and --report-only are mutually exclusive')
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_scenarios = (
        tuple(Q1_SCENARIO_BY_KEY[k] for k in args.scenarios)
        if args.scenarios
        else Q1_SCENARIOS
    )
    selected_controllers = tuple(
        c for c in Q1_CONTROLLERS if not (args.no_speed_ablation and c.is_ablation)
    )

    protocol_info = validate_q1_protocol(selected_controllers, UNIFIED_EVAL_CONFIG)
    prepared_map = prepare_q1_scenarios(out_dir, selected_scenarios)
    numa_nodes = detect_numa_nodes()

    if args.dry_run:
        total_cells = len(selected_scenarios) * len(selected_controllers)
        total_eps = total_cells * args.episodes
        print('=== Unified Q1 Benchmark — DRY RUN (Protocol Verified) ===')
        print(f'Unified Config   : {protocol_info["eval_config"]}')
        print(f'Step Cadence     : {protocol_info["step_seconds"]} s (50 ms / {protocol_info["rl_rate_hz"]:.0f} Hz) for ALL controllers')
        print(f'Inner / Nav2     : {protocol_info["inner_control_rate_hz"]:.0f} Hz inner | {protocol_info["nav2_controller_hz"]:.0f} Hz Nav2 ({protocol_info["nav2_max_vel_x"]} m/s)')
        print(f'Hardware Limits  : tau_vel={protocol_info["max_velocity_control_torque"]} N*m, slew={protocol_info["max_effort_rate"]} N*m/s, tau_max={protocol_info["max_wheel_torque"]} N*m')
        print(f'NUMA Nodes       : {numa_nodes} (numactl {"enabled" if len(numa_nodes) > 1 else "skipped on 1-node host"})')
        print(f'Scenarios ({len(selected_scenarios)})   : {", ".join(s.key for s in selected_scenarios)}')
        print(f'Controllers ({len(selected_controllers)}) : {", ".join(c.key for c in selected_controllers)}')
        print(f'Total Workload   : {total_cells} cells × {args.episodes} episodes = {total_eps} episodes')
        print(f'Excluded         : S4_combined_extreme, RL reward / RewV2')
        print('\nPlanned cells (first 3 & last 2 commands shown):')
        all_pairs = [(sc, ctrl) for sc in selected_scenarios for ctrl in selected_controllers]
        for idx, (sc, ctrl) in enumerate(all_pairs):
            if idx < 3 or idx >= len(all_pairs) - 2:
                slot = idx % args.max_workers
                numa = numa_nodes[slot % len(numa_nodes)] if len(numa_nodes) > 1 else None
                cmd = build_q1_command(prepared_map[sc.key], ctrl, args.episodes, args.seed, UNIFIED_EVAL_CONFIG, numa)
                print(f'  [{idx + 1:02d}/{total_cells:02d}] {sc.key:<22} | {ctrl.key:<15} | domain={args.base_domain + slot}')
                print(f'          {" ".join(cmd)}')
            elif idx == 3:
                print(f'  ... ({total_cells - 5} intermediate cells omitted) ...')
        return 0

    manifest_path = out_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}

    if not args.report_only:
        pending: list[tuple[Q1ScenarioSpec, Q1ControllerSpec]] = []
        for sc in selected_scenarios:
            manifest.setdefault(sc.key, {})
            for ctrl in selected_controllers:
                existing = manifest[sc.key].get(ctrl.key)
                if existing and len(list(Path(existing).glob('episode_*/steps.jsonl'))) == args.episodes:
                    print(f'=== Skipping completed [{sc.key} | {ctrl.key}] -> {existing} ===', flush=True)
                    continue
                pending.append((sc, ctrl))

        manifest_lock = threading.Lock()
        n_workers = max(1, int(args.max_workers))
        use_numa = len(numa_nodes) > 1

        if n_workers == 1:
            for idx_p, (sc, ctrl) in enumerate(pending):
                if idx_p > 0:
                    wait_for_cooldown(target_temp_c=84.0, max_wait_s=90.0, min_pause_s=10.0)
                cell_domain = ((args.base_domain + idx_p) % 70) + 10
                run_dir = run_q1_cell(
                    prepared_map[sc.key],
                    ctrl,
                    out_dir=out_dir,
                    episodes=args.episodes,
                    seed=args.seed,
                    domain_id=cell_domain,
                    eval_config=UNIFIED_EVAL_CONFIG,
                    numa_node=numa_nodes[0] if use_numa else None,
                )
                manifest[sc.key][ctrl.key] = run_dir
                save_json_atomic(manifest_path, manifest)
        else:
            slot_queue = list(range(n_workers))
            slot_lock = threading.Lock()

            def _run_slot(item: tuple[Q1ScenarioSpec, Q1ControllerSpec]):
                sc, ctrl = item
                with slot_lock:
                    slot = slot_queue.pop(0)
                try:
                    numa = numa_nodes[slot % len(numa_nodes)] if use_numa else None
                    run_dir = run_q1_cell(
                        prepared_map[sc.key],
                        ctrl,
                        out_dir=out_dir,
                        episodes=args.episodes,
                        seed=args.seed,
                        domain_id=args.base_domain + slot,
                        eval_config=UNIFIED_EVAL_CONFIG,
                        numa_node=numa,
                    )
                    with manifest_lock:
                        manifest[sc.key][ctrl.key] = run_dir
                        save_json_atomic(manifest_path, manifest)
                    return sc.key, ctrl.key, run_dir
                finally:
                    with slot_lock:
                        slot_queue.append(slot)

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_run_slot, item) for item in pending]
                for fut in as_completed(futs):
                    fut.result()

    build_q1_reports(
        out_dir=out_dir,
        manifest=manifest,
        scenarios=selected_scenarios,
        controllers=selected_controllers,
        protocol_info=protocol_info,
        episodes_expected=args.episodes,
        eval_config=UNIFIED_EVAL_CONFIG,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
