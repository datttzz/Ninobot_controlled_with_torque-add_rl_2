"""Tests for Zero-Shot OOD Robustness Benchmark asset generation, CLI, and passthroughs."""

import math
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'rl_training'))

import run_robustness_benchmark as bench


def _run_xacro(xacro_path: Path) -> ET.Element:
    xacro_bin = shutil.which('xacro')
    assert xacro_bin is not None, 'xacro CLI must be available in PATH (source /opt/ros/jazzy/setup.bash)'
    proc = subprocess.run(
        [xacro_bin, str(xacro_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f'xacro failed for {xacro_path}:\n{proc.stderr}'
    return ET.fromstring(proc.stdout)


def test_generated_payload_xacros_compile_with_xacro_and_have_no_collision(tmp_path):
    assets = bench.prepare_all_assets(tmp_path, bench.SCENARIOS)

    expected = {
        'S1_payload_heavy_asym': (3.0, (0.06, 0.04, 0.11)),
        'S4_combined_extreme': (2.5, (0.05, -0.035, 0.11)),
    }
    for sc_key, (mass_kg, xyz) in expected.items():
        xacro_file = assets[sc_key].urdf_xacro
        assert xacro_file is not None and xacro_file.is_file()

        robot = _run_xacro(xacro_file)
        assert robot.tag == 'robot'

        links = {el.attrib['name']: el for el in robot.findall('link')}
        assert 'base_link' in links
        assert 'ood_payload_link' in links

        payload_link = links['ood_payload_link']
        assert payload_link.find('collision') is None, 'ood_payload_link must have NO <collision>'
        assert payload_link.find('visual') is not None

        inertial = payload_link.find('inertial')
        assert inertial is not None
        mass_val = float(inertial.find('mass').attrib['value'])
        assert mass_val == pytest.approx(mass_kg, rel=1e-6)

        lx, ly, lz = 0.22, 0.22, 0.08
        inertia = inertial.find('inertia')
        assert float(inertia.attrib['ixx']) == pytest.approx(mass_kg / 12.0 * (ly ** 2 + lz ** 2), rel=1e-5)
        assert float(inertia.attrib['iyy']) == pytest.approx(mass_kg / 12.0 * (lx ** 2 + lz ** 2), rel=1e-5)
        assert float(inertia.attrib['izz']) == pytest.approx(mass_kg / 12.0 * (lx ** 2 + ly ** 2), rel=1e-5)

        joints = {el.attrib['name']: el for el in robot.findall('joint')}
        joint = joints['ood_payload_joint']
        assert joint.attrib['type'] == 'fixed'
        assert joint.find('parent').attrib['link'] == 'base_link'
        assert joint.find('child').attrib['link'] == 'ood_payload_link'
        origin_xyz = [float(v) for v in joint.find('origin').attrib['xyz'].split()]
        assert origin_xyz == pytest.approx(list(xyz), abs=1e-6)

    assert assets['S2_slippery_ramp'].urdf_xacro is None
    assert assets['S3_unseen_cables_ood'].urdf_xacro is None


def test_generated_world_sdfs_valid_xml_uris_friction_and_unseen_cables(tmp_path):
    assets = bench.prepare_all_assets(tmp_path, bench.SCENARIOS)
    assert len(assets) == 4

    for sc in bench.SCENARIOS:
        sdf_path = assets[sc.key].world_sdf
        assert sdf_path.is_file()
        root = ET.parse(sdf_path).getroot()
        world_el = root.find('world')
        assert world_el is not None and world_el.attrib.get('name') == 'long_hall'

        uris = [(el.text or '').strip() for el in root.iter('uri')]
        for uri in uris:
            assert not uri.startswith('../'), f'Unresolved relative URI in {sc.key}: {uri}'
            if uri.startswith('file://'):
                target = Path(uri[len('file://'):])
                assert target.is_file(), f'Missing mesh target for {sc.key}: {target}'

    s2_root = ET.parse(assets['S2_slippery_ramp'].world_sdf).getroot()
    s2_uris = [(el.text or '').strip() for el in s2_root.iter('uri')]
    assert len(s2_uris) == 6
    s2_mus = [float(el.text) for tag in ('mu', 'mu2') for el in s2_root.iter(tag)]
    assert len(s2_mus) == 8
    assert all(m == pytest.approx(0.35, abs=1e-9) for m in s2_mus)

    s4_root = ET.parse(assets['S4_combined_extreme'].world_sdf).getroot()
    s4_mus = [float(el.text) for tag in ('mu', 'mu2') for el in s4_root.iter(tag)]
    assert len(s4_mus) == (1 + 15) * 2
    assert all(m == pytest.approx(0.45, abs=1e-9) for m in s4_mus)

    nominal_root = ET.parse(ROOT / 'src/nino_description/worlds/long_hall.sdf').getroot()
    nominal_poses = [
        el.findtext('pose').strip()
        for el in nominal_root.findall(".//model[@name='cable_bumps']/link[@name='cables']/collision")
    ]

    s3_root = ET.parse(assets['S3_unseen_cables_ood'].world_sdf).getroot()
    s3_cols = s3_root.findall(".//model[@name='cable_bumps']/link[@name='cables']/collision")
    assert len(s3_cols) == 15
    s3_poses = []
    xs = []
    for col in s3_cols:
        pose_vals = [float(v) for v in col.findtext('pose').split()]
        radius = float(col.findtext('geometry/cylinder/radius'))
        length = float(col.findtext('geometry/cylinder/length'))
        x_pos, y_pos, z_pos, _, _, yaw_rad = pose_vals
        assert y_pos == pytest.approx(0.0)
        assert z_pos == pytest.approx(radius, abs=1e-6)
        assert 12.0 - 1e-6 <= abs(math.degrees(yaw_rad)) <= 28.0 + 1e-6
        assert length == pytest.approx(4.0 / math.cos(yaw_rad), rel=1e-5)
        xs.append(x_pos)
        s3_poses.append(col.findtext('pose').strip())

    assert xs[0] == pytest.approx(0.75)
    assert xs[-1] == pytest.approx(9.65)
    assert xs == sorted(xs)
    assert set(s3_poses).isdisjoint(set(nominal_poses))


def test_controllers_exist_and_dry_run_cli_succeeds(tmp_path):
    bench.validate_controllers(bench.CONTROLLERS)
    assert len(bench.CONTROLLERS) == 5

    out_dir = tmp_path / 'ood_dryrun'
    proc = subprocess.run(
        [sys.executable, str(ROOT / 'rl_training/run_robustness_benchmark.py'),
         '--dry-run', '--out-dir', str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f'dry-run failed:\n{proc.stdout}\n{proc.stderr}'
    assert 'DRY RUN' in proc.stdout
    assert '20 cells' in proc.stdout
    for sc in bench.SCENARIOS:
        assert (out_dir / 'assets' / f'{sc.key}.sdf').is_file()
    assert (out_dir / 'assets' / 'S1_payload_heavy_asym.urdf.xacro').is_file()
    assert (out_dir / 'assets' / 'S4_combined_extreme.urdf.xacro').is_file()


def test_train_cli_world_and_urdf_validation_and_sim_launch_passthrough(tmp_path):
    proc_bad_world = subprocess.run(
        [sys.executable, str(ROOT / 'rl_training/train.py'),
         '--map', str(ROOT / 'maps/hall_01.yaml'),
         '--world', str(tmp_path / 'does_not_exist.sdf')],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_world.returncode == 2
    assert 'Invalid --world' in proc_bad_world.stderr

    proc_bad_urdf = subprocess.run(
        [sys.executable, str(ROOT / 'rl_training/train.py'),
         '--map', str(ROOT / 'maps/hall_01.yaml'),
         '--urdf-file', str(tmp_path / 'missing.urdf.xacro')],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_urdf.returncode == 2
    assert 'File not found' in proc_bad_urdf.stderr

    launch_text = (ROOT / 'src/nino_description/launch/sim.launch.py').read_text(encoding='utf-8')
    assert 'DeclareLaunchArgument(\n            "urdf_file"' in launch_text
    assert 'LaunchConfiguration("urdf_file")' in launch_text


def test_comparison_png_and_vietnamese_html_report_render_cleanly(tmp_path):
    dummy_summary = {'by_scenario': {}, 'overall': {}, 'scenarios': [s.key for s in bench.SCENARIOS]}
    dummy_episodes = []
    for s_idx, sc in enumerate(bench.SCENARIOS):
        dummy_summary['by_scenario'][sc.key] = {}
        for c_idx, ctrl in enumerate(bench.CONTROLLERS):
            cell = {}
            for m in bench.METRIC_KEYS:
                val = 100.0 - 10.0 * s_idx if m in ('mission_pass_pct', 'nav_success_pct') else (1.5 + 0.4 * c_idx + 0.2 * s_idx)
                cell[m] = dict(mean=val, std=0.15, median=val, max=val + 0.2, n=5)
            dummy_summary['by_scenario'][sc.key][ctrl.key] = cell
            dummy_episodes.append(dict(
                scenario_key=sc.key,
                ctrl_key=ctrl.key,
                seed=1,
                outcome='succeeded',
                mission_pass_pct=cell['mission_pass_pct']['mean'],
                reward_v2=cell['reward_v2']['mean'],
                amcl_rmse_cm=cell['amcl_rmse_cm']['mean'],
                amcl_max_cm=cell['amcl_max_cm']['mean'],
                az_rms=cell['az_rms']['mean'],
                jerk_rms=cell['jerk_rms']['mean'],
            ))
    for ctrl in bench.CONTROLLERS:
        dummy_summary['overall'][ctrl.key] = dummy_summary['by_scenario']['S1_payload_heavy_asym'][ctrl.key]

    png_path = bench.render_comparison_png(
        tmp_path / 'robustness_comparison.png',
        summary=dummy_summary,
        scenarios=bench.SCENARIOS,
        controllers=bench.CONTROLLERS,
    )
    assert png_path.is_file() and png_path.stat().st_size > 10_000

    html_path = bench._write_vietnamese_html_report(
        out_dir=tmp_path,
        summary=dummy_summary,
        episodes_all=dummy_episodes,
        scenarios=bench.SCENARIOS,
        controllers=bench.CONTROLLERS,
        png_path=png_path,
        episodes_expected=5,
    )
    html_text = html_path.read_text(encoding='utf-8')
    assert 'data:image/png;base64,' in html_text
    assert 'Tóm tắt điều hành' in html_text
    for sc in bench.SCENARIOS:
        assert sc.key in html_text
