#!/usr/bin/env python3
"""Zero-shot Out-of-Distribution (OOD) robustness benchmark for Nino Robotics.

Generates self-contained OOD world SDFs and payload URDF/xacros under
`<out_dir>/assets/` without modifying `src/` or existing configs, evaluates 5
controllers zero-shot across 4 stress scenarios, and exports CSV, JSON, 300-DPI
PNG comparison plots, and a standalone Vietnamese HTML report.
"""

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
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from eval_multi_terrain_ours import CONFIG as DEFAULT_TRAIN_CONFIG, analyze_episode

PYTHON = str(ROOT / 'rl_training/.venv/bin/python')
WORLDS_SRC_DIR = ROOT / 'src/nino_description/worlds'
NINO_XACRO = (ROOT / 'src/nino_description/urdf/nino.urdf.xacro').resolve()
MESHES_INSTALL_DIR = (ROOT / 'install/nino_description/share/nino_description/meshes').resolve()
MESHES_SRC_DIR = (ROOT / 'src/nino_description/meshes').resolve()
DEFAULT_OUT_DIR = ROOT / 'rl_training/runs/eval_robustness_ood'

EXPECTED_WORLD_NAME = 'long_hall'
ORPHAN_PPIDS = (1, 2949)
ORPHAN_MIN_ETIMES_S = 90


@dataclass(frozen=True)
class PayloadSpec:
    mass_kg: float
    xyz: tuple[float, float, float]
    box_size: tuple[float, float, float] = (0.22, 0.22, 0.08)


@dataclass(frozen=True)
class ScenarioSpec:
    key: str
    title: str
    short_label: str
    description: str
    base_world: str
    map_yaml: str
    friction_override: Optional[float] = None
    ood_cables: bool = False
    payload: Optional[PayloadSpec] = None


@dataclass(frozen=True)
class ControllerSpec:
    key: str
    label: str
    mode: str
    effort_drive_config: str
    model_path: Optional[str] = None
    train_config: Optional[str] = None
    color: str = '#475569'


@dataclass(frozen=True)
class GeneratedScenarioAssets:
    scenario_key: str
    world_sdf: Path
    urdf_xacro: Optional[Path]
    map_yaml: Path


# Fixed deterministic unseen layout: 15 cables from 0.75 m to 9.65 m with
# irregular spacing, reversed/larger yaw angles (±12°..±28°), and 1.20x radii.
OOD_CABLE_SPECS: tuple[tuple[float, float, float, bool], ...] = (
    # (x_m, radius_m, yaw_deg, is_orange)
    (0.75, round(0.005000 * 1.20, 6), -16.0, False),
    (1.30, round(0.008750 * 1.20, 6),  22.0, True),
    (1.88, round(0.006250 * 1.20, 6), -26.0, False),
    (2.42, round(0.012500 * 1.20, 6),  14.0, True),
    (3.05, round(0.007500 * 1.20, 6), -28.0, False),
    (3.68, round(0.011250 * 1.20, 6),  20.0, True),
    (4.35, round(0.005625 * 1.20, 6), -18.0, False),
    (5.12, round(0.013750 * 1.20, 6),  25.0, True),
    (5.95, round(0.009375 * 1.20, 6), -24.0, True),
    (6.68, round(0.006875 * 1.20, 6),  15.0, False),
    (7.15, round(0.011875 * 1.20, 6), -27.0, True),
    (7.72, round(0.008125 * 1.20, 6),  21.0, False),
    (8.38, round(0.013125 * 1.20, 6), -13.0, True),
    (9.02, round(0.010000 * 1.20, 6),  26.0, True),
    (9.65, round(0.009375 * 1.20, 6), -19.0, False),
)

SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        key='S1_payload_heavy_asym',
        title='S1: Tải nặng lệch tâm (+3,0 kg)',
        short_label='S1: Tải +3kg\nlệch tâm',
        description=(
            'Địa hình dây cáp danh định (long_hall.sdf) kèm tải trọng cố định +3,0 kg '
            'đặt lệch tại (0,06; 0,04; 0,11) m (~+63% tổng khối lượng, lệch trọng tâm ngang, +35% quán tính yaw).'
        ),
        base_world='long_hall.sdf',
        map_yaml='maps/hall_01.yaml',
        payload=PayloadSpec(mass_kg=3.0, xyz=(0.06, 0.04, 0.11)),
    ),
    ScenarioSpec(
        key='S2_slippery_ramp',
        title='S2: Dốc 7 cm trơn trượt (μ = 0,35)',
        short_label='S2: Dốc 7cm\ntrơn μ=0.35',
        description=(
            'Bản sao long_hall_ramp_7cm.sdf với toàn bộ hệ số ma sát sàn/dốc μ = μ2 = 0,35 '
            '(giảm 65% độ bám mô phỏng sàn ướt/bóng), URDF danh định.'
        ),
        base_world='long_hall_ramp_7cm.sdf',
        map_yaml='maps/hall_ramp_7cm.yaml',
        friction_override=0.35,
    ),
    ScenarioSpec(
        key='S3_unseen_cables_ood',
        title='S3: Dây cáp OOD chưa từng thấy (15 dây, 1,20x)',
        short_label='S3: Cáp OOD\n15 dây 1.2x',
        description=(
            'Bản sao long_hall.sdf thay toàn bộ bằng bố cục 15 dây cáp cố định chưa từng gặp: '
            'vị trí x từ 0,75 m đến 9,65 m khoảng cách bất đối xứng, góc nghiêng đảo chiều lớn hơn (±12°..±28°), bán kính 1,20x.'
        ),
        base_world='long_hall.sdf',
        map_yaml='maps/hall_01.yaml',
        ood_cables=True,
    ),
    ScenarioSpec(
        key='S4_combined_extreme',
        title='S4: Tổ hợp cực hạn (Cáp OOD + μ = 0,45 + Tải 2,5 kg)',
        short_label='S4: Tổ hợp\nOOD cực hạn',
        description=(
            'Kết hợp bố cục 15 dây cáp OOD từ S3, giảm ma sát toàn bộ sàn và cáp xuống μ = μ2 = 0,45, '
            'đồng thời gắn thêm tải lệch +2,5 kg tại (0,05; -0,035; 0,11) m.'
        ),
        base_world='long_hall.sdf',
        map_yaml='maps/hall_01.yaml',
        friction_override=0.45,
        ood_cables=True,
        payload=PayloadSpec(mass_kg=2.5, xyz=(0.05, -0.035, 0.11)),
    ),
)

SCENARIO_BY_KEY = {s.key: s for s in SCENARIOS}

CONTROLLERS: tuple[ControllerSpec, ...] = (
    ControllerSpec(
        key='PID',
        label='PID',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_pid.yaml',
        color='#6366f1',
    ),
    ControllerSpec(
        key='LQR',
        label='LQR / LQI',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_lqr.yaml',
        color='#0ea5e9',
    ),
    ControllerSpec(
        key='SMC',
        label='SMC (ISMC)',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_smc.yaml',
        color='#e11d48',
    ),
    ControllerSpec(
        key='PURE_B115',
        label='Pure LADRC (b1.15)',
        mode='baseline',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
        color='#475569',
    ),
    ControllerSpec(
        key='OPT1_100K',
        label='Opt1 LADRC+SAC 100K',
        mode='evaluate',
        effort_drive_config='rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml',
        model_path='rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/model.zip',
        train_config='rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/config.yaml',
        color='#15803d',
    ),
)

METRIC_KEYS = (
    'mission_pass_pct', 'nav_success_pct', 'reward', 'reward_v2', 'amcl_rmse_cm', 'amcl_p95_cm',
    'amcl_max_cm', 'heading_rmse_deg', 'ay_rms', 'ay_peak', 'az_rms', 'az_peak', 'jerk_rms',
    'vib_ay_loss', 'vib_az_loss', 'roll_rate_rms', 'pitch_rate_rms', 'duration_s',
    'avg_speed_m_s', 'speed_scale_mean', 'res_common_rms_nm', 'res_diff_rms_nm', 'final_diff_rms_nm',
    'slew_pct', 'sat_pct', 'gate_mean', 'gate_open_pct', 'action_sign_flips',
    'reward_progress', 'reward_cross_track', 'reward_heading', 'reward_vibration',
    'reward_effort', 'reward_smoothness', 'reward_time', 'reward_terminal',
)


def write_text_atomic(path: Path, content: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}.{threading.get_ident()}')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def save_json_atomic(path: Path, payload: dict) -> Path:
    return write_text_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False))


def generate_payload_xacro(
    out_path: Path,
    mass_kg: float,
    xyz: tuple[float, float, float],
    box_size: tuple[float, float, float] = (0.22, 0.22, 0.08),
) -> Path:
    """Create a self-contained wrapper xacro attaching an inertial+visual payload box to base_link.

    Intentionally omits `<collision>` so the payload never occludes the 2D LiDAR at z=0.18 m.
    """
    if mass_kg <= 0.0:
        raise ValueError(f'mass_kg must be positive, got {mass_kg}')
    lx, ly, lz = (float(box_size[0]), float(box_size[1]), float(box_size[2]))
    if min(lx, ly, lz) <= 0.0:
        raise ValueError(f'box_size dimensions must be positive, got {box_size}')
    px, py, pz = (float(xyz[0]), float(xyz[1]), float(xyz[2]))

    ixx = mass_kg / 12.0 * (ly ** 2 + lz ** 2)
    iyy = mass_kg / 12.0 * (lx ** 2 + lz ** 2)
    izz = mass_kg / 12.0 * (lx ** 2 + ly ** 2)

    xml_text = (
        '<?xml version="1.0"?>\n'
        '<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="nino">\n'
        f'  <xacro:include filename="{NINO_XACRO}"/>\n\n'
        '  <link name="ood_payload_link">\n'
        '    <inertial>\n'
        '      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
        f'      <mass value="{mass_kg:.6f}"/>\n'
        '      <inertia\n'
        f'        ixx="{ixx:.8f}" ixy="0" ixz="0"\n'
        f'        iyy="{iyy:.8f}" iyz="0"\n'
        f'        izz="{izz:.8f}"/>\n'
        '    </inertial>\n'
        '    <visual>\n'
        '      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
        '      <geometry>\n'
        f'        <box size="{lx:.6f} {ly:.6f} {lz:.6f}"/>\n'
        '      </geometry>\n'
        '      <material name="ood_payload_amber">\n'
        '        <color rgba="0.85 0.45 0.08 1.0"/>\n'
        '      </material>\n'
        '    </visual>\n'
        '  </link>\n\n'
        '  <joint name="ood_payload_joint" type="fixed">\n'
        '    <parent link="base_link"/>\n'
        '    <child link="ood_payload_link"/>\n'
        f'    <origin xyz="{px:.6f} {py:.6f} {pz:.6f}" rpy="0 0 0"/>\n'
        '  </joint>\n'
        '</robot>\n'
    )
    return write_text_atomic(Path(out_path), xml_text)


def _append_cable_elements(link_el: ET.Element, mu: float) -> None:
    for idx, (x_m, radius_m, yaw_deg, is_orange) in enumerate(OOD_CABLE_SPECS, start=1):
        yaw_rad = math.radians(yaw_deg)
        length_m = 4.0 / math.cos(yaw_rad)
        pose_text = f'{x_m:.4f} 0 {radius_m:.6f} 1.57079632679 0 {yaw_rad:.9f}'

        col = ET.SubElement(link_el, 'collision', name=f'cable_{idx:02d}_collision')
        ET.SubElement(col, 'pose').text = pose_text
        geom_c = ET.SubElement(col, 'geometry')
        cyl_c = ET.SubElement(geom_c, 'cylinder')
        ET.SubElement(cyl_c, 'radius').text = f'{radius_m:.6f}'
        ET.SubElement(cyl_c, 'length').text = f'{length_m:.6f}'
        surface = ET.SubElement(col, 'surface')
        friction = ET.SubElement(surface, 'friction')
        ode = ET.SubElement(friction, 'ode')
        ET.SubElement(ode, 'mu').text = f'{mu:.4g}'
        ET.SubElement(ode, 'mu2').text = f'{mu:.4g}'

        vis = ET.SubElement(link_el, 'visual', name=f'cable_{idx:02d}_visual')
        ET.SubElement(vis, 'pose').text = pose_text
        geom_v = ET.SubElement(vis, 'geometry')
        cyl_v = ET.SubElement(geom_v, 'cylinder')
        ET.SubElement(cyl_v, 'radius').text = f'{radius_m:.6f}'
        ET.SubElement(cyl_v, 'length').text = f'{length_m:.6f}'
        mat = ET.SubElement(vis, 'material')
        if is_orange:
            ET.SubElement(mat, 'ambient').text = '0.42 0.15 0.02 1'
            ET.SubElement(mat, 'diffuse').text = '0.92 0.32 0.04 1'
        else:
            ET.SubElement(mat, 'ambient').text = '0.04 0.04 0.04 1'
            ET.SubElement(mat, 'diffuse').text = '0.08 0.08 0.08 1'


def generate_scenario_world(scenario: ScenarioSpec, assets_dir: Path) -> Path:
    src_sdf = WORLDS_SRC_DIR / scenario.base_world
    if not src_sdf.is_file():
        raise FileNotFoundError(f'Source world SDF not found: {src_sdf}')

    tree = ET.parse(src_sdf)
    root = tree.getroot()
    world_el = root.find('world')
    if world_el is None or world_el.attrib.get('name') != EXPECTED_WORLD_NAME:
        raise ValueError(f'Expected <world name="{EXPECTED_WORLD_NAME}"> in {src_sdf}')

    for uri_el in root.iter('uri'):
        text = (uri_el.text or '').strip()
        if text.startswith('../meshes/'):
            rel_mesh = text[len('../meshes/'):]
            candidate = (MESHES_INSTALL_DIR / rel_mesh).resolve()
            abs_mesh = candidate if candidate.is_file() else (MESHES_SRC_DIR / rel_mesh).resolve()
            uri_el.text = f'file://{abs_mesh}'

    if scenario.ood_cables:
        cables_link = None
        for model_el in world_el.findall('model'):
            if model_el.attrib.get('name') == 'cable_bumps':
                cables_link = model_el.find("link[@name='cables']")
                break
        if cables_link is None:
            raise ValueError(f'Expected <model name="cable_bumps"><link name="cables"> in {src_sdf}')
        cables_link.clear()
        cables_link.attrib['name'] = 'cables'
        cable_mu = scenario.friction_override if scenario.friction_override is not None else 0.9
        _append_cable_elements(cables_link, mu=cable_mu)

    if scenario.friction_override is not None:
        mu_text = f'{scenario.friction_override:.4g}'
        for tag in ('mu', 'mu2'):
            for el in root.iter(tag):
                el.text = mu_text

    ET.indent(tree, space='  ')
    out_sdf = Path(assets_dir) / f'{scenario.key}.sdf'
    xml_bytes = ET.tostring(root, encoding='unicode', xml_declaration=True)
    return write_text_atomic(out_sdf, xml_bytes + '\n')


def validate_generated_assets(
    assets: dict[str, GeneratedScenarioAssets],
    scenarios: tuple[ScenarioSpec, ...],
) -> None:
    for sc in scenarios:
        bundle = assets[sc.key]
        if not bundle.map_yaml.is_file():
            raise FileNotFoundError(f'Map file missing for {sc.key}: {bundle.map_yaml}')
        if not bundle.world_sdf.is_file():
            raise FileNotFoundError(f'World SDF missing for {sc.key}: {bundle.world_sdf}')
        tree = ET.parse(bundle.world_sdf)
        root = tree.getroot()
        world_el = root.find('world')
        if world_el is None or world_el.attrib.get('name') != EXPECTED_WORLD_NAME:
            raise ValueError(f'{bundle.world_sdf} must keep <world name="{EXPECTED_WORLD_NAME}">')
        for uri_el in root.iter('uri'):
            uri = (uri_el.text or '').strip()
            if uri.startswith('../'):
                raise ValueError(f'Unresolved relative mesh URI {uri!r} in {bundle.world_sdf}')
            if uri.startswith('file://'):
                mesh_path = Path(uri[len('file://'):])
                if not mesh_path.is_file():
                    raise FileNotFoundError(f'Mesh URI target missing on disk: {mesh_path}')
        if sc.payload is not None:
            if bundle.urdf_xacro is None or not bundle.urdf_xacro.is_file():
                raise FileNotFoundError(f'Payload xacro missing for {sc.key}')
            ET.parse(bundle.urdf_xacro)


def validate_controllers(controllers: tuple[ControllerSpec, ...] = CONTROLLERS) -> None:
    if not DEFAULT_TRAIN_CONFIG.is_file():
        raise FileNotFoundError(f'Default training config not found: {DEFAULT_TRAIN_CONFIG}')
    for ctrl in controllers:
        ed_path = ROOT / ctrl.effort_drive_config
        if not ed_path.is_file():
            raise FileNotFoundError(f'Controller {ctrl.key} effort_drive_config missing: {ed_path}')
        if ctrl.mode == 'evaluate':
            if not ctrl.model_path or not (ROOT / ctrl.model_path).is_file():
                raise FileNotFoundError(f'Controller {ctrl.key} model checkpoint missing: {ctrl.model_path}')
            if ctrl.train_config and not (ROOT / ctrl.train_config).is_file():
                raise FileNotFoundError(f'Controller {ctrl.key} train_config missing: {ctrl.train_config}')


def prepare_all_assets(
    out_dir: Path,
    scenarios: tuple[ScenarioSpec, ...] = SCENARIOS,
) -> dict[str, GeneratedScenarioAssets]:
    assets_dir = Path(out_dir) / 'assets'
    assets_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, GeneratedScenarioAssets] = {}
    for sc in scenarios:
        world_sdf = generate_scenario_world(sc, assets_dir)
        urdf_xacro = None
        if sc.payload is not None:
            urdf_xacro = generate_payload_xacro(
                assets_dir / f'{sc.key}.urdf.xacro',
                mass_kg=sc.payload.mass_kg,
                xyz=sc.payload.xyz,
                box_size=sc.payload.box_size,
            )
        result[sc.key] = GeneratedScenarioAssets(
            scenario_key=sc.key,
            world_sdf=world_sdf.resolve(),
            urdf_xacro=urdf_xacro.resolve() if urdf_xacro is not None else None,
            map_yaml=(ROOT / sc.map_yaml).resolve(),
        )
    validate_generated_assets(result, scenarios)
    return result


def cleanup_orphan_lifecycle() -> list[int]:
    killed: list[int] = []
    try:
        out = subprocess.check_output(['ps', '-eo', 'pid,ppid,etimes,comm,args'], text=True)
        for line in out.splitlines()[1:]:
            parts = line.split(None, 4)
            if len(parts) < 5:
                continue
            pid, ppid, etimes, comm, args = int(parts[0]), int(parts[1]), int(parts[2]), parts[3], parts[4]
            if ppid in ORPHAN_PPIDS and etimes > ORPHAN_MIN_ETIMES_S and (
                'lifecycle_manag' in comm
                or 'nino_navigation/lib/nino_navigation/episode_manager' in args
            ):
                try:
                    os.kill(pid, 9)
                    killed.append(pid)
                except OSError:
                    pass
    except Exception:
        pass
    return killed


def build_train_command(
    assets: GeneratedScenarioAssets,
    ctrl: ControllerSpec,
    episodes: int,
    seed: int,
    numa_node: Optional[int] = None,
) -> list[str]:
    cfg_path = str((ROOT / ctrl.train_config).resolve()) if ctrl.train_config else str(DEFAULT_TRAIN_CONFIG.resolve())
    cmd: list[str] = []
    if numa_node is not None and shutil.which('numactl'):
        cmd += ['numactl', f'--cpunodebind={numa_node}', f'--membind={numa_node}']
    cmd += [
        PYTHON, '-u', str(ROOT / 'rl_training/train.py'),
        '--mode', ctrl.mode,
        '--map', str(assets.map_yaml),
        '--world', str(assets.world_sdf),
        '--config', cfg_path,
        '--episodes', str(episodes),
        '--seed', str(seed),
        '--device', 'cpu',
        '--headless',
        '--effort-drive-config', str((ROOT / ctrl.effort_drive_config).resolve()),
    ]
    if ctrl.model_path is not None:
        cmd += ['--model', str((ROOT / ctrl.model_path).resolve())]
    if assets.urdf_xacro is not None:
        cmd += ['--urdf-file', str(assets.urdf_xacro)]
    return cmd


def run_cell(
    scenario: ScenarioSpec,
    assets: GeneratedScenarioAssets,
    ctrl: ControllerSpec,
    out_dir: Path,
    episodes: int,
    seed: int,
    domain_id: int,
    numa_node: Optional[int] = None,
) -> str:
    log_path = out_dir / f'{scenario.key}_{ctrl.key}.log'
    cmd = build_train_command(assets, ctrl, episodes=episodes, seed=seed, numa_node=numa_node)

    for attempt in range(1, 4):
        cleanup_orphan_lifecycle()
        env = os.environ.copy()
        env['ROS_DOMAIN_ID'] = str(domain_id)
        env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        env['GZ_IP'] = '127.0.0.1'
        env['GZ_PARTITION'] = f'nino_ood_{scenario.key}_{ctrl.key}_d{domain_id}_{int(time.time())}'

        print(
            f'>>> [{scenario.key} | {ctrl.key}] attempt {attempt}/3 '
            f'(domain={domain_id}, numa={numa_node}) ...',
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
                    print(f'    [{scenario.key} | {ctrl.key}] {line.strip()[:160]}', flush=True)
            code = proc.wait()
        cleanup_orphan_lifecycle()
        if code == 0 and run_dir is not None:
            eps = sorted(Path(run_dir).glob('episode_*/steps.jsonl'))
            if len(eps) == episodes:
                return run_dir
        print(
            f'!!! [{scenario.key} | {ctrl.key}] attempt {attempt} exited {code}, retrying after 5s...',
            flush=True,
        )
        time.sleep(5)
    raise RuntimeError(f'Failed cell {scenario.key} / {ctrl.key}; see {log_path}')


def fmt_vi(x, decimals: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'N/A'
    return f'{x:.{decimals}f}'.replace('.', ',')


def _aggregate_metrics(rows: list[dict]) -> dict:
    out = {}
    for k in METRIC_KEYS:
        vals = [r[k] for r in rows if math.isfinite(r[k])]
        out[k] = dict(
            mean=mean(vals) if vals else float('nan'),
            std=stdev(vals) if len(vals) > 1 else 0.0,
            median=median(vals) if vals else float('nan'),
            max=max(vals) if vals else float('nan'),
            n=len(vals),
        )
    return out


def render_comparison_png(
    out_path: Path,
    summary: dict,
    scenarios: tuple[ScenarioSpec, ...],
    controllers: tuple[ControllerSpec, ...],
) -> Path:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titlesize': 11,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.8,
        'ytick.labelsize': 8.5,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.1), dpi=300)
    x = np.arange(len(scenarios))
    n_ctrl = len(controllers)
    group_width = 0.80
    bar_w = group_width / n_ctrl
    short_labels = [sc.short_label for sc in scenarios]

    chart_specs = (
        (axes[0, 0], 'mission_pass_pct', 'Mission Pass Rate (%)', '%', 0, False),
        (axes[0, 1], 'amcl_rmse_cm', 'AMCL Cross-Track RMSE (cm) — lower is better', 'cm', 2, True),
        (axes[1, 0], 'az_rms', 'Vertical Acceleration Az RMS (m/s²) — lower is better', 'm/s²', 2, True),
        (axes[1, 1], 'jerk_rms', 'Vertical Jerk RMS (m/s³) — lower is better', 'm/s³', 1, True),
    )

    legend_handles = None
    legend_labels = None
    for ax, key, title, ylabel, dec, show_err in chart_specs:
        max_top = 0.0
        bars_per_ctrl = []
        for idx, ctrl in enumerate(controllers):
            means = [summary['by_scenario'][sc.key][ctrl.key][key]['mean'] for sc in scenarios]
            stds = [summary['by_scenario'][sc.key][ctrl.key][key]['std'] for sc in scenarios]
            clean_means = [m if math.isfinite(m) else 0.0 for m in means]
            clean_stds = [s if math.isfinite(s) else 0.0 for s in stds]
            err = clean_stds if show_err else None
            offsets = x + (idx - 0.5 * (n_ctrl - 1)) * bar_w
            bars = ax.bar(
                offsets,
                clean_means,
                width=bar_w * 0.92,
                yerr=err,
                capsize=2.2,
                error_kw={'elinewidth': 0.9, 'alpha': 0.75},
                label=ctrl.label,
                color=ctrl.color,
                alpha=0.92,
            )
            bars_per_ctrl.append((bars, means, clean_stds if show_err else [0.0] * len(means)))
            for m, s in zip(clean_means, clean_stds if show_err else [0.0] * len(means)):
                max_top = max(max_top, m + s)

        if key == 'mission_pass_pct':
            ymax = 128.0
            pad = 2.5
        else:
            ymax = max(max_top * 1.32, 1.0)
            pad = ymax * 0.02

        for bars, means, errs in bars_per_ctrl:
            for bar, raw_m, err_v in zip(bars, means, errs):
                if not math.isfinite(raw_m):
                    continue
                label_txt = f'{raw_m:.{dec}f}'
                y_pos = raw_m + err_v + pad
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    label_txt,
                    ha='center',
                    va='bottom',
                    fontsize=7.0,
                    rotation=90,
                    color='#1e293b',
                )

        ax.set_title(title, pad=8, fontweight='semibold')
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, ymax)
        ax.grid(axis='y', alpha=0.25, linestyle='--')
        ax.set_axisbelow(True)
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    fig.suptitle(
        'Zero-Shot OOD Robustness Benchmark — 5 Controllers × 4 Stress Scenarios',
        fontsize=13.5,
        fontweight='bold',
        y=0.98,
    )
    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.942),
            ncol=len(controllers),
            frameon=True,
            facecolor='#f8fafc',
            edgecolor='#cbd5e1',
            fontsize=9.2,
        )
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.075, top=0.855, wspace=0.16, hspace=0.30)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_reports(
    out_dir: Path,
    manifest: dict,
    scenarios: tuple[ScenarioSpec, ...],
    controllers: tuple[ControllerSpec, ...] = CONTROLLERS,
    episodes_expected: int = 5,
) -> dict:
    cfg_reward = yaml.safe_load(DEFAULT_TRAIN_CONFIG.read_text(encoding='utf-8'))['reward']
    episodes_all: list[dict] = []

    for sc in scenarios:
        for ctrl in controllers:
            run_dir_str = manifest.get(sc.key, {}).get(ctrl.key)
            if not run_dir_str:
                raise RuntimeError(f'Missing completed run in manifest for {sc.key}/{ctrl.key}')
            run_dir = Path(run_dir_str)
            files = sorted(run_dir.glob('episode_*/steps.jsonl'))
            if len(files) != episodes_expected:
                raise RuntimeError(
                    f'{sc.key}/{ctrl.key}: expected {episodes_expected} episodes, found {len(files)} in {run_dir}'
                )
            for fpath in files:
                ep = analyze_episode(fpath, cfg_reward, sc.key, ctrl.key)
                ep['scenario_key'] = sc.key
                episodes_all.append(ep)

    ep_csv = out_dir / 'robustness_episodes.csv'
    with ep_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes_all[0].keys()))
        writer.writeheader()
        writer.writerows(episodes_all)

    summary = {'by_scenario': {}, 'overall': {}, 'scenarios': [s.key for s in scenarios]}
    summary_rows: list[dict] = []

    for sc in scenarios:
        summary['by_scenario'][sc.key] = {}
        for ctrl in controllers:
            sub = [r for r in episodes_all if r['scenario_key'] == sc.key and r['ctrl_key'] == ctrl.key]
            st = _aggregate_metrics(sub)
            summary['by_scenario'][sc.key][ctrl.key] = st
            for k in METRIC_KEYS:
                summary_rows.append(dict(scope=sc.key, group=ctrl.key, metric=k, **st[k]))

    for ctrl in controllers:
        sub = [r for r in episodes_all if r['ctrl_key'] == ctrl.key]
        st = _aggregate_metrics(sub)
        summary['overall'][ctrl.key] = st
        for k in METRIC_KEYS:
            summary_rows.append(dict(scope='ALL_OOD_SCENARIOS', group=ctrl.key, metric=k, **st[k]))

    sum_csv = out_dir / 'robustness_summary.csv'
    with sum_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['scope', 'group', 'metric', 'mean', 'std', 'median', 'max', 'n'])
        writer.writeheader()
        writer.writerows(summary_rows)

    save_json_atomic(out_dir / 'robustness_summary.json', summary)

    png_path = render_comparison_png(
        out_dir / 'robustness_comparison.png',
        summary=summary,
        scenarios=scenarios,
        controllers=controllers,
    )

    _write_vietnamese_html_report(
        out_dir=out_dir,
        summary=summary,
        episodes_all=episodes_all,
        scenarios=scenarios,
        controllers=controllers,
        png_path=png_path,
        episodes_expected=episodes_expected,
    )

    _print_terminal_summary(summary, scenarios, controllers, episodes_expected)
    return summary


def _print_terminal_summary(
    summary: dict,
    scenarios: tuple[ScenarioSpec, ...],
    controllers: tuple[ControllerSpec, ...],
    episodes_expected: int,
) -> None:
    print(f'\n==================== ZERO-SHOT OOD SUMMARY (mean across {episodes_expected} seeds) ====================')
    header = (
        f"{'Controller':<24} {'Pass%':>6} {'RewV2':>8} {'RMSE cm':>8} {'Max cm':>8} "
        f"{'Ay RMS':>7} {'Az RMS':>7} {'Jerk':>7} {'Slew%':>6}"
    )
    for sc in scenarios:
        print(f'\n--- {sc.title} ---')
        print(header)
        for ctrl in controllers:
            s = summary['by_scenario'][sc.key][ctrl.key]
            print(
                f"{ctrl.label:<24} {s['mission_pass_pct']['mean']:6.1f} {s['reward_v2']['mean']:8.2f} "
                f"{s['amcl_rmse_cm']['mean']:8.2f} {s['amcl_max_cm']['mean']:8.2f} "
                f"{s['ay_rms']['mean']:7.2f} {s['az_rms']['mean']:7.2f} "
                f"{s['jerk_rms']['mean']:7.1f} {s['slew_pct']['mean']:6.1f}"
            )
    print(f'\n--- OVERALL OOD ({len(scenarios) * episodes_expected} episodes / controller) ---')
    print(header)
    for ctrl in controllers:
        s = summary['overall'][ctrl.key]
        print(
            f"{ctrl.label:<24} {s['mission_pass_pct']['mean']:6.1f} {s['reward_v2']['mean']:8.2f} "
            f"{s['amcl_rmse_cm']['mean']:8.2f} {s['amcl_max_cm']['mean']:8.2f} "
            f"{s['ay_rms']['mean']:7.2f} {s['az_rms']['mean']:7.2f} "
            f"{s['jerk_rms']['mean']:7.1f} {s['slew_pct']['mean']:6.1f}"
        )


def _write_vietnamese_html_report(
    out_dir: Path,
    summary: dict,
    episodes_all: list[dict],
    scenarios: tuple[ScenarioSpec, ...],
    controllers: tuple[ControllerSpec, ...],
    png_path: Path,
    episodes_expected: int,
) -> Path:
    table_metrics = (
        ('Tỷ lệ đạt nhiệm vụ (%)', 'mission_pass_pct', 1, False),
        ('Tỷ lệ Nav2 thành công (%)', 'nav_success_pct', 1, False),
        ('Reward chuẩn v2', 'reward_v2', 2, True),
        ('RMSE lệch ngang AMCL (cm)', 'amcl_rmse_cm', 2, True),
        ('P95 lệch ngang AMCL (cm)', 'amcl_p95_cm', 2, True),
        ('Max lệch ngang TB (cm)', 'amcl_max_cm', 2, True),
        ('RMSE lệch hướng (°)', 'heading_rmse_deg', 2, True),
        ('RMS gia tốc ngang Ay (m/s²)', 'ay_rms', 2, True),
        ('RMS gia tốc đứng Az (m/s²)', 'az_rms', 2, True),
        ('RMS Jerk đứng (m/s³)', 'jerk_rms', 1, True),
        ('Thời gian hoàn thành (s)', 'duration_s', 2, True),
        ('Tốc độ trung bình (m/s)', 'avg_speed_m_s', 3, True),
        ('Hệ số tốc độ speed_scale TB', 'speed_scale_mean', 3, True),
        ('Chạm slew limit (%)', 'slew_pct', 2, True),
        ('Chạm bão hòa (%)', 'sat_pct', 2, True),
    )

    def render_table(scope_dict: dict) -> str:
        rows_h = []
        for label, key, dec, show_std in table_metrics:
            cells = []
            for ctrl in controllers:
                m = scope_dict[ctrl.key][key]
                val = f'{fmt_vi(m["mean"], dec)} ± {fmt_vi(m["std"], dec)}' if show_std else fmt_vi(m['mean'], dec)
                cells.append(f'<td>{val}</td>')
            rows_h.append(f'<tr><th scope="row">{escape(label)}</th>' + ''.join(cells) + '</tr>')
        head = ''.join(f'<th>{escape(ctrl.label)}</th>' for ctrl in controllers)
        return (
            '<div class="scroll"><table>'
            f'<thead><tr><th>Chỉ số</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows_h)}</tbody>'
            '</table></div>'
        )

    best_pass = max(controllers, key=lambda c: summary['overall'][c.key]['mission_pass_pct']['mean'])
    best_rmse = min(
        controllers,
        key=lambda c: summary['overall'][c.key]['amcl_rmse_cm']['mean']
        if math.isfinite(summary['overall'][c.key]['amcl_rmse_cm']['mean']) else float('inf'),
    )
    best_az = min(
        controllers,
        key=lambda c: summary['overall'][c.key]['az_rms']['mean']
        if math.isfinite(summary['overall'][c.key]['az_rms']['mean']) else float('inf'),
    )
    best_jerk = min(
        controllers,
        key=lambda c: summary['overall'][c.key]['jerk_rms']['mean']
        if math.isfinite(summary['overall'][c.key]['jerk_rms']['mean']) else float('inf'),
    )

    png_b64 = base64.b64encode(png_path.read_bytes()).decode('ascii')

    scenario_desc_rows = ''.join(
        f'<tr><th scope="row">{escape(sc.key)}</th><td>{escape(sc.title)}</td><td>{escape(sc.description)}</td></tr>'
        for sc in scenarios
    )

    toc_links = ''.join(f'<a href="#sc-{escape(sc.key)}">{escape(sc.title)}</a>' for sc in scenarios)

    scenario_sections = []
    for sc in scenarios:
        ep_rows = []
        for r in (e for e in episodes_all if e['scenario_key'] == sc.key):
            cl = next(c.label for c in controllers if c.key == r['ctrl_key'])
            ep_rows.append(
                f'<tr><th scope="row">{escape(cl)}</th><td>{r["seed"]}</td><td>{escape(r["outcome"])}</td>'
                f'<td>{"Đạt" if r["mission_pass_pct"] == 100 else "Không đạt"}</td>'
                f'<td>{fmt_vi(r["reward_v2"], 2)}</td><td>{fmt_vi(r["amcl_rmse_cm"], 2)}</td>'
                f'<td>{fmt_vi(r["amcl_max_cm"], 2)}</td><td>{fmt_vi(r["az_rms"], 2)}</td>'
                f'<td>{fmt_vi(r["jerk_rms"], 1)}</td></tr>'
            )
        scenario_sections.append(f'''
<section id="sc-{escape(sc.key)}">
  <h2>{escape(sc.title)} ({episodes_expected} lượt / bộ điều khiển)</h2>
  <p class="desc">{escape(sc.description)}</p>
  {render_table(summary['by_scenario'][sc.key])}
  <details>
    <summary>Chi tiết {len(ep_rows)} lượt chạy — {escape(sc.key)}</summary>
    <div class="scroll"><table>
      <thead><tr>
        <th>Bộ điều khiển</th><th>Seed</th><th>Nav2</th><th>Nhiệm vụ</th>
        <th>Reward v2</th><th>AMCL RMSE (cm)</th><th>AMCL Max (cm)</th>
        <th>Az RMS (m/s²)</th><th>Jerk RMS (m/s³)</th>
      </tr></thead>
      <tbody>{''.join(ep_rows)}</tbody>
    </table></div>
  </details>
</section>''')

    total_eps = len(episodes_all)
    html = f'''<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <title>Báo cáo Đánh giá Độ bền Zero-Shot OOD — Nino Robotics</title>
  <style>
    body{{font-family:system-ui,-apple-system,sans-serif;max-width:1260px;margin:24px auto;padding:0 18px;color:#1b2836;line-height:1.55}}
    h1,h2{{color:#0e3854}}
    .toc{{display:flex;flex-wrap:wrap;gap:10px 18px;margin:12px 0 20px}}
    .toc a{{color:#0c5b87;text-decoration:none;font-weight:600}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:16px 0 22px}}
    .card{{background:#f4f8fb;border:1px solid #d5e3ee;border-radius:10px;padding:12px 14px}}
    .card .k{{font-size:.82rem;color:#486075;text-transform:uppercase;letter-spacing:.03em}}
    .card .v{{font-size:1.15rem;font-weight:700;color:#0e3854;margin-top:4px}}
    .desc{{color:#334155;margin:4px 0 12px}}
    .chart-box{{margin:14px 0 20px;text-align:center}}
    .chart-box img{{max-width:100%;height:auto;border:1px solid #d5e0e8;border-radius:8px}}
    table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:.91rem}}
    th,td{{border:1px solid #d5e0e8;padding:6px 10px;text-align:right}}
    th[scope="row"]{{text-align:left;background:#f7fafc;font-weight:600}}
    thead th{{background:#e9f1f7;text-align:center}}
    details{{border:1px solid #dce6ed;border-radius:8px;padding:10px 12px;margin:12px 0}}
    summary{{font-weight:650;cursor:pointer}}
    .scroll{{overflow-x:auto}}
  </style>
</head>
<body>
  <header>
    <h1>Báo cáo Đánh giá Độ bền Zero-Shot OOD — Nino Robotics</h1>
    <p>So sánh <strong>{len(controllers)} bộ điều khiển</strong> (PID, LQR/LQI, SMC, Pure LADRC b1.15, Opt1 LADRC+SAC 100K) trên <strong>{len(scenarios)} kịch bản OOD</strong> chưa từng huấn luyện ({episodes_expected} lượt/ô, tổng <strong>{total_eps} lượt</strong>, deterministic, không thay đổi tham số mô hình).</p>
    <nav class="toc">
      <a href="#tom-tat">Tóm tắt điều hành</a>
      <a href="#bieu-do">Biểu đồ 2×2</a>
      <a href="#tong-hop">Bảng tổng hợp OOD</a>
      {toc_links}
    </nav>
  </header>

  <section id="tom-tat">
    <h2>Tóm tắt điều hành (Executive Summary)</h2>
    <div class="cards">
      <div class="card"><div class="k">Pass% OOD cao nhất</div><div class="v">{escape(best_pass.label)} ({fmt_vi(summary['overall'][best_pass.key]['mission_pass_pct']['mean'], 1)}%)</div></div>
      <div class="card"><div class="k">AMCL RMSE thấp nhất</div><div class="v">{escape(best_rmse.label)} ({fmt_vi(summary['overall'][best_rmse.key]['amcl_rmse_cm']['mean'], 2)} cm)</div></div>
      <div class="card"><div class="k">Az RMS thấp nhất</div><div class="v">{escape(best_az.label)} ({fmt_vi(summary['overall'][best_az.key]['az_rms']['mean'], 2)} m/s²)</div></div>
      <div class="card"><div class="k">Jerk RMS thấp nhất</div><div class="v">{escape(best_jerk.label)} ({fmt_vi(summary['overall'][best_jerk.key]['jerk_rms']['mean'], 1)} m/s³)</div></div>
    </div>
    <div class="scroll"><table>
      <thead><tr><th>Mã kịch bản</th><th>Tên kịch bản</th><th>Mô tả nhiễu loạn vật lý OOD</th></tr></thead>
      <tbody>{scenario_desc_rows}</tbody>
    </table></div>
  </section>

  <section id="bieu-do">
    <h2>Biểu đồ so sánh 5 bộ điều khiển trên các kịch bản OOD</h2>
    <div class="chart-box">
      <img src="data:image/png;base64,{png_b64}" alt="Biểu đồ so sánh Zero-Shot OOD 2x2">
    </div>
  </section>

  <section id="tong-hop">
    <h2>Tổng hợp chung trên tất cả kịch bản OOD ({len(scenarios) * episodes_expected} lượt / bộ điều khiển)</h2>
    {render_table(summary['overall'])}
    <p>File dữ liệu xuất kèm: <a href="robustness_summary.csv">robustness_summary.csv</a> · <a href="robustness_summary.json">robustness_summary.json</a> · <a href="robustness_episodes.csv">robustness_episodes.csv</a> · <a href="robustness_comparison.png">robustness_comparison.png</a></p>
  </section>

  {''.join(scenario_sections)}
</body>
</html>'''

    report_path = out_dir / 'bao_cao_robustness_ood.html'
    write_text_atomic(report_path, html)
    print(f'\nHTML report saved: {report_path}', flush=True)
    return report_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR),
                        help='Output directory for generated assets, logs, manifest, and reports')
    parser.add_argument('--episodes', type=int, default=5,
                        help='Number of deterministic episodes per (scenario, controller) cell')
    parser.add_argument('--seed', type=int, default=1, help='Starting episode seed')
    parser.add_argument('--max-workers', type=int, default=2,
                        help='Parallel worker cells with isolated ROS_DOMAIN_ID and NUMA binding')
    parser.add_argument('--base-domain', type=int, default=88,
                        help='Base ROS_DOMAIN_ID; worker slot i uses base_domain + i')
    parser.add_argument('--scenarios', nargs='+', choices=list(SCENARIO_BY_KEY),
                        help='Optional subset of scenario keys to run')
    parser.add_argument('--dry-run', action='store_true',
                        help='Generate and validate all OOD assets and print execution plan without running Gazebo')
    parser.add_argument('--report-only', action='store_true',
                        help='Regenerate CSV/JSON/PNG/HTML deliverables from existing manifest.json')
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error('--episodes must be positive')
    if args.max_workers <= 0:
        parser.error('--max-workers must be positive')
    if args.dry_run and args.report_only:
        parser.error('--dry-run and --report-only are mutually exclusive')
    return args


def print_dry_run_plan(
    out_dir: Path,
    scenarios: tuple[ScenarioSpec, ...],
    assets_map: dict[str, GeneratedScenarioAssets],
    controllers: tuple[ControllerSpec, ...],
    args: argparse.Namespace,
) -> None:
    total_cells = len(scenarios) * len(controllers)
    total_eps = total_cells * args.episodes
    print('=== Zero-Shot OOD Robustness Benchmark — DRY RUN ===')
    print(f'Output directory : {out_dir}')
    print(f'Scenarios ({len(scenarios)})   : {", ".join(s.key for s in scenarios)}')
    print(f'Controllers ({len(controllers)}) : {", ".join(c.key for c in controllers)}')
    print(f'Cells / Episodes : {total_cells} cells × {args.episodes} episodes = {total_eps} total episodes')
    print(f'Parallelism      : max_workers={args.max_workers}, base_domain={args.base_domain}, seed={args.seed}')
    print('\nGenerated & validated assets:')
    for sc in scenarios:
        bundle = assets_map[sc.key]
        urdf_str = str(bundle.urdf_xacro) if bundle.urdf_xacro else '(nominal nino.urdf.xacro)'
        print(f'  - {sc.key}:')
        print(f'      world : {bundle.world_sdf}')
        print(f'      urdf  : {urdf_str}')
        print(f'      map   : {bundle.map_yaml}')
    print('\nPlanned cells:')
    idx = 0
    for sc in scenarios:
        bundle = assets_map[sc.key]
        for ctrl in controllers:
            slot = idx % args.max_workers
            cmd = build_train_command(bundle, ctrl, episodes=args.episodes, seed=args.seed, numa_node=(slot % 2))
            print(f'  [{idx + 1:02d}/{total_cells:02d}] {sc.key:<22} | {ctrl.key:<10} | domain={args.base_domain + slot} | mode={ctrl.mode}')
            print(f'          cmd: {" ".join(cmd)}')
            idx += 1


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_scenarios = (
        tuple(SCENARIO_BY_KEY[k] for k in args.scenarios)
        if args.scenarios
        else SCENARIOS
    )

    validate_controllers(CONTROLLERS)
    assets_map = prepare_all_assets(out_dir, selected_scenarios)

    if args.dry_run:
        print_dry_run_plan(out_dir, selected_scenarios, assets_map, CONTROLLERS, args)
        return 0

    manifest_path = out_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}

    if not args.report_only:
        pending: list[tuple[ScenarioSpec, ControllerSpec]] = []
        for sc in selected_scenarios:
            manifest.setdefault(sc.key, {})
            for ctrl in CONTROLLERS:
                existing = manifest[sc.key].get(ctrl.key)
                if existing and len(list(Path(existing).glob('episode_*/steps.jsonl'))) == args.episodes:
                    print(f'=== Skipping completed [{sc.key} | {ctrl.key}] -> {existing} ===', flush=True)
                    continue
                pending.append((sc, ctrl))

        manifest_lock = threading.Lock()
        n_workers = max(1, int(args.max_workers))
        if n_workers == 1:
            for sc, ctrl in pending:
                run_dir = run_cell(
                    sc,
                    assets_map[sc.key],
                    ctrl,
                    out_dir=out_dir,
                    episodes=args.episodes,
                    seed=args.seed,
                    domain_id=args.base_domain,
                    numa_node=0,
                )
                manifest[sc.key][ctrl.key] = run_dir
                save_json_atomic(manifest_path, manifest)
        else:
            slot_queue = list(range(n_workers))
            slot_lock = threading.Lock()

            def _run_with_slot(item: tuple[ScenarioSpec, ControllerSpec]):
                sc, ctrl = item
                with slot_lock:
                    slot = slot_queue.pop(0)
                try:
                    run_dir = run_cell(
                        sc,
                        assets_map[sc.key],
                        ctrl,
                        out_dir=out_dir,
                        episodes=args.episodes,
                        seed=args.seed,
                        domain_id=args.base_domain + slot,
                        numa_node=(slot % 2),
                    )
                    with manifest_lock:
                        manifest[sc.key][ctrl.key] = run_dir
                        save_json_atomic(manifest_path, manifest)
                    return sc.key, ctrl.key, run_dir
                finally:
                    with slot_lock:
                        slot_queue.append(slot)

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_run_with_slot, item) for item in pending]
                for fut in as_completed(futs):
                    fut.result()

    build_reports(
        out_dir=out_dir,
        manifest=manifest,
        scenarios=selected_scenarios,
        controllers=CONTROLLERS,
        episodes_expected=args.episodes,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
