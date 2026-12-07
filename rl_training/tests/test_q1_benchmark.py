"""Unit tests for the synchronized Q1-paper benchmark suite (3 ID maps + S1–S3 OOD, no S4, no RewV2)."""

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'rl_training'))

import eval_multi_terrain_ours as eval_mt
import run_q1_benchmark as q1


def test_q1_protocol_parity_and_50ms_sync():
    proto = q1.validate_q1_protocol(q1.Q1_CONTROLLERS, q1.UNIFIED_EVAL_CONFIG)
    assert proto['step_seconds'] == pytest.approx(0.05, abs=1e-9)
    assert proto['rl_rate_hz'] == pytest.approx(20.0, abs=1e-9)
    assert proto['nav2_controller_hz'] == pytest.approx(20.0, abs=1e-9)
    assert proto['inner_control_rate_hz'] == pytest.approx(1000.0, abs=1e-9)
    assert proto['max_velocity_control_torque'] == pytest.approx(2.0, abs=1e-9)
    assert proto['max_effort_rate'] == pytest.approx(10.0, abs=1e-9)
    assert proto['s4_excluded'] is True
    assert proto['reward_metrics_excluded'] is True


def test_q1_scenarios_exclude_s4_and_metrics_exclude_reward():
    keys = [s.key for s in q1.Q1_SCENARIOS]
    assert keys == [
        'ID1_long_hall',
        'ID2_ramp_7cm',
        'ID3_pothole_2cm',
        'S1_payload_heavy_asym',
        'S2_slippery_ramp',
        'S3_unseen_cables_ood',
    ]
    assert not any('S4' in k for k in keys)

    for forbidden in ('reward', 'reward_v2', 'RewV2', 'vib_ay_loss', 'vib_az_loss'):
        assert forbidden not in q1.Q1_METRIC_KEYS
        assert forbidden not in q1.EPISODE_CSV_FIELDS


def test_analyze_episode_computes_physical_torque_rms_and_energy(tmp_path):
    # Synthetic 2-step episode with known constant torques: tau_L=1.0, tau_R=-1.0 over dt=0.05 s × 2
    steps_file = tmp_path / 'steps.jsonl'
    rows = []
    for idx in range(2):
        t0 = idx * 0.05
        t1 = (idx + 1) * 0.05
        rows.append({
            'seed_label': 1,
            'outcome': 'SUCCEEDED',
            'nav2_succeeded': True,
            'mission_pass': True,
            'simulation_time': t1,
            'amcl_goal_xy_m': 0.12,
            'commanded_residual': [0.0, 0.0],
            'asymmetric_gate_applied': 0.0,
            'commanded_speed_scale': 1.0,
            'reward_version': 'integrated_tracking_vibration_v3',
            'reward_terms': {'progress': 1.0, 'terminal': 0.0},
            'reward_integrals': {'covered_s': 0.05, 'pose_squared_s': [0.0, 0.0], 'imu_squared_s': [0.0, 0.0, 0.0]},
            'sensor_windows': {
                'pose': {
                    'start_sim_s': t0,
                    'end_sim_s': t1,
                    'left_sample': {'stamp_s': t0, 'values': [0.02, 0.01]},
                    'samples': [],
                },
                'imu': {
                    'start_sim_s': t0,
                    'end_sim_s': t1,
                    'left_sample': {'stamp_s': t0, 'filtered': [0.0, 0.5, 1.0], 'gyro': [0.1, 0.2, 0.0]},
                    'samples': [{'stamp_s': t0 + 0.02, 'filtered': [0.0, 0.5, 1.2], 'gyro': [0.1, 0.2, 0.0]}],
                },
            },
            'control_timing_samples': [
                {
                    'stamp_s': t0 + 0.02,
                    'residual_accepted_before_slew': [0.0, 0.0],
                    'final_torque_command': [1.0, -1.0],
                    'wheel_velocity': [10.0, 10.0],
                    'slew_limited': [False, False],
                    'saturated': [False, False],
                },
                {
                    'stamp_s': t0 + 0.04,
                    'residual_accepted_before_slew': [0.0, 0.0],
                    'final_torque_command': [1.0, -1.0],
                    'wheel_velocity': [10.0, 10.0],
                    'slew_limited': [False, False],
                    'saturated': [False, False],
                },
            ],
        })
    steps_file.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    cfg_reward = {'tracking': 1.0, 'vibration': 1.0, 'cross_track_ref_m': 0.05, 'heading_ref_rad': 0.25,
                  'ay_ref_m_s2': 1.4, 'az_ref_m_s2': 1.9, 'effort': 0.02, 'smoothness': 0.1, 'time': 0.05}
    res = eval_mt.analyze_episode(steps_file, cfg_reward, 'ID1_long_hall', 'PID')
    assert res['torque_rms_nm'] == pytest.approx(1.0, rel=1e-6)
    # 4 samples with dt = 0.02, 0.02, 0.03, 0.02 -> total dt = 0.09, (1^2 + (-1)^2) * 0.09 = 0.18
    assert res['torque_l2_energy'] == pytest.approx(0.18, rel=1e-6)


def test_q1_dry_run_cli_validates_all_assets_and_commands(tmp_path):
    out_dir = tmp_path / 'q1_dry'
    proc = subprocess.run(
        [
            q1.PYTHON,
            str(ROOT / 'rl_training/run_q1_benchmark.py'),
            '--dry-run',
            '--episodes', '10',
            '--out-dir', str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f'dry-run failed:\n{proc.stdout}\n{proc.stderr}'
    assert 'Protocol Verified' in proc.stdout
    assert '0.05 s (50 ms / 20 Hz) for ALL controllers' in proc.stdout
    assert '42 cells × 10 episodes = 420 episodes' in proc.stdout
    assert 'S4_combined_extreme' in proc.stdout and 'Excluded' in proc.stdout
    assert (out_dir / 'assets' / 'S1_payload_heavy_asym.sdf').is_file()
    assert (out_dir / 'assets' / 'S1_payload_heavy_asym.urdf.xacro').is_file()
    assert (out_dir / 'assets' / 'S2_slippery_ramp.sdf').is_file()
    assert (out_dir / 'assets' / 'S3_unseen_cables_ood.sdf').is_file()
    assert not (out_dir / 'assets' / 'S4_combined_extreme.sdf').exists()


def test_q1_stat_tests_latex_png_and_html_report_render_cleanly(tmp_path):
    episodes_all = []
    for s_idx, sc in enumerate(q1.Q1_SCENARIOS):
        for c_idx, ctrl in enumerate(q1.Q1_CONTROLLERS):
            for seed in range(1, 11):
                # Proposed controller systematically better than baselines
                bonus = -0.8 if ctrl.key == q1.PROPOSED_KEY else 0.15 * c_idx
                episodes_all.append({
                    'group': sc.group,
                    'scenario_key': sc.key,
                    'ctrl_key': ctrl.key,
                    'seed': seed,
                    'outcome': 'SUCCEEDED',
                    'mission_pass_pct': 100.0 if ctrl.key == q1.PROPOSED_KEY else 90.0,
                    'amcl_rmse_cm': max(0.5, 3.0 + bonus + 0.05 * seed + 0.2 * s_idx),
                    'amcl_p95_cm': max(1.0, 5.0 + bonus + 0.05 * seed),
                    'amcl_max_cm': max(1.5, 7.0 + bonus + 0.08 * seed),
                    'heading_rmse_deg': max(0.5, 2.5 + 0.5 * bonus + 0.03 * seed),
                    'ay_rms': max(0.3, 2.0 + 0.3 * bonus + 0.02 * seed),
                    'az_rms': max(0.5, 3.2 + 0.5 * bonus + 0.04 * seed),
                    'jerk_rms': max(20.0, 140.0 + 18.0 * bonus + 1.5 * seed),
                    'duration_s': 18.5 + 0.1 * seed + (0.2 if ctrl.key == q1.PROPOSED_KEY else 0.0),
                    'avg_speed_m_s': 0.62,
                    'speed_scale_mean': 0.97 if ctrl.mode == 'evaluate' else 1.0,
                    'torque_rms_nm': max(0.2, 0.85 + 0.05 * bonus + 0.01 * seed),
                    'torque_l2_energy': 25.0 + 0.5 * seed,
                    'slew_pct': 48.0 + c_idx,
                    'sat_pct': 10.0 + 0.5 * c_idx,
                    'steps': 370,
                    'source': 'synthetic',
                })

    stat_rows = q1.compute_stat_tests(episodes_all, q1.Q1_SCENARIOS, q1.Q1_CONTROLLERS)
    assert len(stat_rows) > 0
    indist_lqr_rmse = [
        r for r in stat_rows
        if r['scope'] == 'ALL_IN_DIST' and r['baseline'] == 'LQR' and r['metric'] == 'amcl_rmse_cm'
    ]
    assert len(indist_lqr_rmse) == 1
    assert indist_lqr_rmse[0]['n_pairs'] == 30
    assert indist_lqr_rmse[0]['p_value'] < 0.001
    assert indist_lqr_rmse[0]['significance'] == '***'

    summary = {
        'protocol': q1.validate_q1_protocol(q1.Q1_CONTROLLERS, q1.UNIFIED_EVAL_CONFIG),
        'by_scenario': {},
        'overall_in_dist': {},
        'overall_ood': {},
    }
    for sc in q1.Q1_SCENARIOS:
        summary['by_scenario'][sc.key] = {
            c.key: q1._aggregate_metrics([r for r in episodes_all if r['scenario_key'] == sc.key and r['ctrl_key'] == c.key])
            for c in q1.Q1_CONTROLLERS
        }
    for c in q1.Q1_CONTROLLERS:
        summary['overall_in_dist'][c.key] = q1._aggregate_metrics(
            [r for r in episodes_all if r['group'] == 'in_distribution' and r['ctrl_key'] == c.key]
        )
        summary['overall_ood'][c.key] = q1._aggregate_metrics(
            [r for r in episodes_all if r['group'] == 'ood' and r['ctrl_key'] == c.key]
        )

    tex = q1.render_latex_table(summary['overall_in_dist'], q1.Q1_CONTROLLERS, 'Test Caption', 'tab:test')
    assert r'\toprule' in tex and r'\bottomrule' in tex
    assert 'RewV2' not in tex and 'reward' not in tex.lower()

    png_id = q1.render_group_png(
        tmp_path / 'id.png',
        summary['by_scenario'],
        tuple(s for s in q1.Q1_SCENARIOS if s.group == 'in_distribution'),
        q1.Q1_CONTROLLERS,
        'Synthetic In-Dist',
    )
    png_ood = q1.render_group_png(
        tmp_path / 'ood.png',
        summary['by_scenario'],
        tuple(s for s in q1.Q1_SCENARIOS if s.group == 'ood'),
        q1.Q1_CONTROLLERS,
        'Synthetic OOD',
    )
    assert png_id.is_file() and png_id.stat().st_size > 10_000
    assert png_ood.is_file() and png_ood.stat().st_size > 10_000

    md_path = q1._write_q1_markdown_report(
        out_dir=tmp_path,
        summary=summary,
        stat_rows=stat_rows,
        scenarios=q1.Q1_SCENARIOS,
        controllers=q1.Q1_CONTROLLERS,
        episodes_expected=10,
    )
    md_text = md_path.read_text(encoding='utf-8')
    assert 'Tỷ lệ hoàn thành nhiệm vụ (%)' in md_text
    assert 'Thời gian hoàn thành tuyến — chỉ lượt đạt (s)' in md_text
    assert 'Giải thích vì sao có đơn vị này' in md_text
    assert 'S4_combined_extreme' not in md_text
    assert 'reward_v2' not in md_text

    html_path = q1._write_q1_html_report(
        out_dir=tmp_path,
        summary=summary,
        stat_rows=stat_rows,
        scenarios=q1.Q1_SCENARIOS,
        controllers=q1.Q1_CONTROLLERS,
        png_id=png_id,
        png_ood=png_ood,
        episodes_expected=10,
    )
    html_text = html_path.read_text(encoding='utf-8')
    assert 'Protocol Parity Audit' in html_text
    assert 'Tỷ lệ hoàn thành nhiệm vụ (%)' in html_text
    assert 'Thời gian hoàn thành tuyến — chỉ lượt đạt (s)' in html_text
    assert 'Giải thích vì sao có đơn vị tương ứng' in html_text
    assert 'S4_combined_extreme' not in html_text
    assert 'reward_v2' not in html_text


def test_duration_success_only_filters_failed_episodes():
    rows = [
        {'mission_pass_pct': 100.0, 'duration_s': 20.0},
        {'mission_pass_pct': 0.0, 'duration_s': 8.0},
        {'mission_pass_pct': 100.0, 'duration_s': 22.0},
    ]
    st = q1._aggregate_metrics(rows)
    assert st['duration_success_s']['mean'] == pytest.approx(21.0, abs=1e-9)
    assert st['duration_success_s']['n'] == 2

    all_fail = [{'mission_pass_pct': 0.0, 'duration_s': 9.0}]
    st_fail = q1._aggregate_metrics(all_fail)
    assert math.isnan(st_fail['duration_success_s']['mean'])
    assert st_fail['duration_success_s']['n'] == 0
