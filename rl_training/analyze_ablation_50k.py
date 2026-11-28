#!/usr/bin/env python3
"""Compare 4 diagnostic conditions on seeds 1-5:
  1. PI (0% SAC)
  2. PI + SAC 50% (scale 0.5)
  3. PI + SAC Common-only (R = L = mean)
  4. PI + SAC 100% (original 50K checkpoint)

Computes global metrics, per-meter vibration loss, per-segment tracking/torque
metrics (especially 2-3 m, 7-8 m ramps and 5-7 m flat zone), and exports both
a structured JSON summary and a standalone HTML report with SVG plots.
"""

from collections import Counter
from html import escape
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / 'rl_training/config/ramp_1ms/sac.yaml').read_text())['reward']

GROUPS = [
    ('PI (0%)', ROOT / 'rl_training/runs/baseline_20261128_111655_457939'),
    ('SAC 50%', ROOT / 'rl_training/runs/diag_ablation_50k_ramp/scale50'),
    ('SAC Common', ROOT / 'rl_training/runs/diag_ablation_50k_ramp/common_only'),
    ('SAC 100%', ROOT / 'rl_training/runs/evaluate_20261128_112107_365998'),
]

SECTIONS = [(0., 2.), (2., 4.), (4., 5.), (5., 7.), (7., 9.), (9., 11.01)]
RADIUS, TRACK = 0.0625, 0.34273666


def weighted_rms(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(values) == 0 or weights.sum() <= 0:
        return float('nan')
    return float(np.sqrt(np.average(values ** 2, weights=weights)))


def analyze_episode(steps_path: Path):
    rows = [json.loads(line) for line in steps_path.open()]
    seed = int(rows[0].get('seed_label', 0))
    last = rows[-1]

    # Collect pose ZOH samples
    pose_t, pose_e, pose_h, pose_prog, pose_w = [], [], [], [], []
    pose_map = {}
    for row in rows:
        w = row['sensor_windows']['pose']
        samples = [w['left_sample'], *w['samples']]
        start, end = w['start_sim_s'], w['end_sim_s']
        for i, s in enumerate(samples):
            t0 = max(s['stamp_s'], start)
            t1 = min(samples[i + 1]['stamp_s'], end) if i + 1 < len(samples) else end
            dt = max(0.0, t1 - t0)
            if dt > 0:
                pose_t.append(0.5 * (t0 + t1))
                pose_e.append(s['values'][0])
                pose_h.append(s['values'][1])
                pose_prog.append(s['progress'])
                pose_w.append(dt)
            pose_map[s['stamp_s']] = s['progress']

    pt_sorted = sorted(pose_map)
    pp_sorted = [pose_map[t] for t in pt_sorted]

    # Collect IMU ZOH samples & per-meter vibration loss
    imu_ay, imu_az, imu_w, imu_prog = [], [], [], []
    zones = [Counter() for _ in range(11)]
    for row in rows:
        w = row['sensor_windows']['imu']
        samples = [w['left_sample'], *w['samples']]
        start, end = w['start_sim_s'], w['end_sim_s']
        for i, s in enumerate(samples):
            t0 = max(s['stamp_s'], start)
            t1 = min(samples[i + 1]['stamp_s'], end) if i + 1 < len(samples) else end
            dt = max(0.0, t1 - t0)
            if dt <= 0:
                continue
            mid = 0.5 * (t0 + t1)
            pos = float(np.interp(mid, pt_sorted, pp_sorted))
            ay, az = s['filtered'][1], s['filtered'][2]
            imu_ay.append(ay)
            imu_az.append(az)
            imu_w.append(dt)
            imu_prog.append(pos)
            loss_ay = 0.5 * CFG['vibration'] * dt * (ay / CFG['ay_ref_m_s2']) ** 2
            loss_az = 0.5 * CFG['vibration'] * dt * (az / CFG['az_ref_m_s2']) ** 2
            m = min(max(int(pos), 0), 10)
            zones[m].update(dict(ay=loss_ay, az=loss_az, dur=dt))

    # Control timing samples (50 Hz)
    ctrl_map = {}
    for row in rows:
        for s in row.get('control_timing_samples', []):
            ctrl_map[s['stamp_s']] = s
    ct = sorted(ctrl_map)
    cp = np.interp(ct, pt_sorted, pp_sorted)
    cw = np.diff(ct, prepend=ct[0])
    if len(cw) > 1:
        cw[0] = cw[1]

    res_l = np.array([ctrl_map[t]['residual_accepted_before_slew'][0] for t in ct])
    res_r = np.array([ctrl_map[t]['residual_accepted_before_slew'][1] for t in ct])
    base_l = np.array([ctrl_map[t]['base_torque_command'][0] for t in ct])
    base_r = np.array([ctrl_map[t]['base_torque_command'][1] for t in ct])
    fin_l = np.array([ctrl_map[t]['final_torque_command'][0] for t in ct])
    fin_r = np.array([ctrl_map[t]['final_torque_command'][1] for t in ct])

    res_diff = res_r - res_l
    res_common = 0.5 * (res_r + res_l)
    base_diff = base_r - base_l
    fin_diff = fin_r - fin_l

    yaw_actual = np.degrees(RADIUS / TRACK * np.array([ctrl_map[t]['wheel_velocity'][1] - ctrl_map[t]['wheel_velocity'][0] for t in ct]))
    yaw_target = np.degrees(RADIUS / TRACK * np.array([ctrl_map[t]['wheel_target'][1] - ctrl_map[t]['wheel_target'][0] for t in ct]))
    speed = RADIUS * 0.5 * np.array([ctrl_map[t]['wheel_velocity'][0] + ctrl_map[t]['wheel_velocity'][1] for t in ct])
    slew_any = np.array([any(ctrl_map[t]['slew_limited']) for t in ct], dtype=float)

    # Action chatter statistics from step-level commanded_residual
    cmd_res = np.array([r['commanded_residual'] for r in rows], dtype=float)
    d_res = np.diff(cmd_res, axis=0) if len(cmd_res) > 1 else np.zeros((1, 2))
    sign_flips = int(np.sum((cmd_res[1:, :] * cmd_res[:-1, :]) < -1e-6))

    # Reward breakdown
    rt = Counter()
    for r in rows:
        for k, v in r['reward_terms'].items():
            rt[k] += float(v)
    total_reward = sum(rt.values())
    vib_ay_loss = sum(z['ay'] for z in zones)
    vib_az_loss = sum(z['az'] for z in zones)
    assert math.isclose(-rt['vibration'], vib_ay_loss + vib_az_loss, rel_tol=1e-6)

    # Per-section metrics
    pose_e_arr = np.array(pose_e)
    pose_h_arr = np.array(pose_h)
    pose_p_arr = np.array(pose_prog)
    pose_w_arr = np.array(pose_w)
    imu_ay_arr = np.array(imu_ay)
    imu_az_arr = np.array(imu_az)
    imu_p_arr = np.array(imu_prog)
    imu_w_arr = np.array(imu_w)

    sec_stats = {}
    for lo, hi in SECTIONS:
        pm = (pose_p_arr >= lo) & (pose_p_arr < hi)
        cm = (cp >= lo) & (cp < hi)
        im = (imu_p_arr >= lo) & (imu_p_arr < hi)
        sec_stats[f'{lo:g}-{round(hi):g}'] = dict(
            cross_cm=100.0 * weighted_rms(pose_e_arr[pm], pose_w_arr[pm]),
            heading_deg=math.degrees(weighted_rms(pose_h_arr[pm], pose_w_arr[pm])),
            ay_rms=weighted_rms(imu_ay_arr[im], imu_w_arr[im]),
            az_rms=weighted_rms(imu_az_arr[im], imu_w_arr[im]),
            ay_peak=float(np.max(np.abs(imu_ay_arr[im]))) if np.any(im) else 0.0,
            az_peak=float(np.max(np.abs(imu_az_arr[im]))) if np.any(im) else 0.0,
            res_diff_nm=weighted_rms(res_diff[cm], cw[cm]),
            res_common_nm=weighted_rms(res_common[cm], cw[cm]),
            base_diff_nm=weighted_rms(base_diff[cm], cw[cm]),
            final_diff_nm=weighted_rms(fin_diff[cm], cw[cm]),
            yaw_err_deg_s=weighted_rms((yaw_actual - yaw_target)[cm], cw[cm]),
            speed_m_s=float(np.average(np.abs(speed[cm]), weights=cw[cm])) if np.any(cm) else float('nan'),
        )

    return dict(
        seed=seed,
        source=str(steps_path),
        outcome=last['outcome'],
        mission_pass=bool(last.get('mission_pass', False)),
        steps=len(rows),
        duration_s=float(last['simulation_time']),
        reward=total_reward,
        reward_vibration=rt['vibration'],
        vib_ay_loss=vib_ay_loss,
        vib_az_loss=vib_az_loss,
        reward_cross_track=rt['cross_track'],
        reward_heading=rt['heading'],
        reward_effort=rt['effort'],
        reward_smoothness=rt['smoothness'],
        amcl_rmse_cm=100.0 * weighted_rms(pose_e_arr, pose_w_arr),
        amcl_max_cm=100.0 * float(np.max(np.abs(pose_e_arr))),
        heading_rmse_deg=math.degrees(weighted_rms(pose_h_arr, pose_w_arr)),
        ay_rms=weighted_rms(imu_ay_arr, imu_w_arr),
        ay_peak=float(np.max(np.abs(imu_ay_arr))),
        az_rms=weighted_rms(imu_az_arr, imu_w_arr),
        az_peak=float(np.max(np.abs(imu_az_arr))),
        res_rms_nm=float(np.sqrt(0.5 * (weighted_rms(res_l, cw) ** 2 + weighted_rms(res_r, cw) ** 2))),
        res_common_rms_nm=weighted_rms(res_common, cw),
        res_diff_rms_nm=weighted_rms(res_diff, cw),
        final_diff_rms_nm=weighted_rms(fin_diff, cw),
        slew_pct=100.0 * float(np.average(slew_any, weights=cw)),
        action_delta_rms_nm=float(np.sqrt(np.mean(d_res ** 2))),
        action_sign_flips=sign_flips,
        zones=[dict(ay=z['ay'], az=z['az'], total=z['ay'] + z['az']) for z in zones],
        sections=sec_stats,
    )


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return 'N/A'
    return f'{x:.{d}f}'.replace('.', ',')


def main():
    out_dir = ROOT / 'rl_training/runs/diag_ablation_50k_ramp'
    all_groups = {}
    for name, folder in GROUPS:
        files = sorted(folder.glob('episode_*/steps.jsonl'))
        assert len(files) >= 5, f'{name}: expected >=5 episodes in {folder}, found {len(files)}'
        eps = [analyze_episode(f) for f in files[:5]]
        all_groups[name] = eps

    # Save structured JSON
    summary = {}
    keys = [
        'reward', 'reward_vibration', 'vib_ay_loss', 'vib_az_loss',
        'reward_cross_track', 'amcl_rmse_cm', 'amcl_max_cm', 'heading_rmse_deg',
        'ay_rms', 'ay_peak', 'az_rms', 'az_peak', 'duration_s',
        'res_rms_nm', 'res_common_rms_nm', 'res_diff_rms_nm', 'final_diff_rms_nm',
        'slew_pct', 'action_delta_rms_nm', 'action_sign_flips',
    ]
    for name, eps in all_groups.items():
        summary[name] = {
            'n': len(eps),
            'mission_pass_pct': 100.0 * mean(1.0 if e['mission_pass'] else 0.0 for e in eps),
            'metrics': {
                k: dict(
                    mean=mean(e[k] for e in eps),
                    std=stdev(e[k] for e in eps) if len(eps) > 1 else 0.0,
                    max=max(e[k] for e in eps),
                    per_seed=[e[k] for e in eps],
                )
                for k in keys
            },
            'zones': [
                dict(
                    meter=f'{m}-{m+1}',
                    ay=mean(e['zones'][m]['ay'] for e in eps),
                    az=mean(e['zones'][m]['az'] for e in eps),
                    total=mean(e['zones'][m]['total'] for e in eps),
                )
                for m in range(11)
            ],
            'sections': {
                sec: {
                    sk: mean(e['sections'][sec][sk] for e in eps)
                    for sk in eps[0]['sections'][sec]
                }
                for sec in eps[0]['sections']
            },
        }
    (out_dir / 'ablation_summary.json').write_text(json.dumps(summary, indent=2))

    # Print concise terminal table
    print('\n=== GLOBAL SUMMARY (mean ± std across 5 seeds) ===')
    header = f"{'Metric':<26}" + ''.join(f"{name:>18}" for name, _ in GROUPS)
    print(header)
    print('-' * len(header))
    for k in ('reward', 'vib_ay_loss', 'vib_az_loss', 'amcl_rmse_cm', 'amcl_max_cm',
              'ay_rms', 'ay_peak', 'az_rms', 'az_peak', 'res_common_rms_nm',
              'res_diff_rms_nm', 'final_diff_rms_nm', 'slew_pct', 'action_sign_flips'):
        row = f'{k:<26}'
        for name, _ in GROUPS:
            m = summary[name]['metrics'][k]
            row += f"{m['mean']:>9.3f}±{m['std']:<7.2f}"
        print(row)

    print('\n=== RAMP ZONES VIBRATION LOSS (mean points/ep) ===')
    for idx, label in ((2, '2-3m (Ramp 1)'), (3, '3-4m (Post-R1)'), (7, '7-8m (Ramp 2)'), (8, '8-9m (Post-R2)')):
        print(f'{label:<16}', end='')
        for name, _ in GROUPS:
            z = summary[name]['zones'][idx]
            print(f" | {name}: tot={z['total']:.2f} (Ay={z['ay']:.2f}, Az={z['az']:.2f})", end='')
        print()

    print('\n=== FLAT ZONE 5-7 m (Between Ramps) ===')
    for sk in ('cross_cm', 'heading_deg', 'res_diff_nm', 'base_diff_nm', 'final_diff_nm', 'yaw_err_deg_s', 'speed_m_s'):
        print(f'{sk:<18}', end='')
        for name, _ in GROUPS:
            print(f" | {name}: {summary[name]['sections']['5-7'][sk]:.3f}", end='')
        print()

    # Build SVG plots
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'PI (0%)': '#0c5b87', 'SAC 50%': '#2e8b57', 'SAC Common': '#7a49a5', 'SAC 100%': '#b5451b'}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout='constrained')
    x = np.arange(11)
    width = 0.2
    for idx, (name, _) in enumerate(GROUPS):
        vals = [summary[name]['zones'][m]['total'] for m in range(11)]
        axes[0].bar(x + (idx - 1.5) * width, vals, width=width, label=name, color=colors[name])
    axes[0].set(title='Phạt rung IMU (Ay + Az) theo từng mét', xticks=x,
                xticklabels=[f'{i}-{i+1}' for i in x], xlabel='Tiến độ AMCL (m)', ylabel='Điểm phạt / lượt')
    axes[0].grid(axis='y', alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)

    sec_labels = list(summary['PI (0%)']['sections'].keys())
    sx = np.arange(len(sec_labels))
    for name, _ in GROUPS:
        vals = [summary[name]['sections'][s]['cross_cm'] for s in sec_labels]
        axes[1].plot(sx, vals, '-o', markersize=4.5, linewidth=2, label=name, color=colors[name])
    axes[1].axvspan(2.65, 3.35, color='#eaf2f8', zorder=-1)
    axes[1].set(title='RMSE lệch ngang (cm) theo đoạn đường', xticks=sx,
                xticklabels=sec_labels, xlabel='Đoạn tiến độ AMCL (m)', ylabel='RMSE ngang (cm)')
    axes[1].grid(axis='y', alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8)

    buf = StringIO()
    fig.savefig(buf, format='svg')
    plt.close(fig)
    svg_chart = '<svg role="img" aria-label="Ablation charts"' + buf.getvalue().split('<svg', 1)[1]

    # Build HTML report
    rows_html = []
    display_metrics = [
        ('Tỷ lệ đạt nhiệm vụ (%)', None, 1),
        ('Reward tổng (điểm)', 'reward', 2),
        ('Phạt rung Ay (điểm)', 'vib_ay_loss', 2),
        ('Phạt rung Az (điểm)', 'vib_az_loss', 2),
        ('RMSE lệch ngang (cm)', 'amcl_rmse_cm', 2),
        ('Max lệch ngang TB 5 lượt (cm)', 'amcl_max_cm', 2),
        ('RMS Ay (m/s²)', 'ay_rms', 2),
        ('Đỉnh |Ay| TB 5 lượt (m/s²)', 'ay_peak', 2),
        ('RMS Az (m/s²)', 'az_rms', 2),
        ('Đỉnh |Az| TB 5 lượt (m/s²)', 'az_peak', 2),
        ('RMS bù chung (L+R)/2 (N·m)', 'res_common_rms_nm', 3),
        ('RMS bù vi sai R−L (N·m)', 'res_diff_rms_nm', 3),
        ('RMS chênh mô-men cuối R−L (N·m)', 'final_diff_rms_nm', 3),
        ('Chạm slew limit (%)', 'slew_pct', 2),
        ('Số lần đảo dấu action / lượt', 'action_sign_flips', 1),
    ]
    for label, key, dec in display_metrics:
        cells = []
        for name, _ in GROUPS:
            if key is None:
                cells.append(f"<td>{fmt(summary[name]['mission_pass_pct'], dec)}%</td>")
            else:
                m = summary[name]['metrics'][key]
                cells.append(f"<td>{fmt(m['mean'], dec)} ± {fmt(m['std'], dec)}</td>")
        rows_html.append(f'<tr><th scope="row">{escape(label)}</th>' + ''.join(cells) + '</tr>')

    flat_rows = []
    for label, sk, dec in [
        ('RMSE lệch ngang đoạn 5–7 m (cm)', 'cross_cm', 2),
        ('RMSE lệch hướng đoạn 5–7 m (°)', 'heading_deg', 2),
        ('RMS bù vi sai SAC R−L (N·m)', 'res_diff_nm', 3),
        ('RMS chênh PI nền R−L (N·m)', 'base_diff_nm', 3),
        ('RMS chênh mô-men cuối R−L (N·m)', 'final_diff_nm', 3),
        ('RMS sai số yaw rate encoder (°/s)', 'yaw_err_deg_s', 2),
        ('Tốc độ dọc TB (m/s)', 'speed_m_s', 3),
    ]:
        cells = ''.join(f"<td>{fmt(summary[name]['sections']['5-7'][sk], dec)}</td>" for name, _ in GROUPS)
        flat_rows.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')

    html = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<title>Báo cáo Ablation Chẩn đoán · PI vs SAC 50K (50% &amp; Common-only)</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1b2836;line-height:1.5}}
h1,h2{{color:#0e3854}}
table{{border-collapse:collapse;width:100%;margin:14px 0;font-size:.94rem}}
th,td{{border:1px solid #d5e0e8;padding:7px 10px;text-align:right}}
th[scope="row"]{{text-align:left;background:#f7fafc;font-weight:600}}
thead th{{background:#e9f1f7;text-align:center}}
.scroll{{overflow-x:auto}}
</style></head><body>
<h1>Chẩn đoán nguyên nhân PI + SAC 50K kém hơn PI (5 lượt / nhóm)</h1>
<p>Cố định cùng checkpoint 50K (<code>train_20261128_110011_577908/checkpoints/step_50000/model.zip</code>),
cùng map <code>hall_ramp_7cm.yaml</code> và cùng seed 1–5.</p>
<h2>1. Tổng hợp toàn tuyến (TB ± ĐLC qua 5 lượt)</h2>
<div class="scroll"><table><thead><tr><th>Chỉ số</th>''' + ''.join(f'<th>{escape(n)}</th>' for n, _ in GROUPS) + f'''</tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></div>
<h2>2. Biểu đồ theo tiến độ (Rung từng mét &amp; RMSE ngang từng đoạn)</h2>
{svg_chart}
<h2>3. So sánh chi tiết đoạn bằng 5–7 m (giữa hai dốc)</h2>
<div class="scroll"><table><thead><tr><th>Chỉ số tại 5–7 m</th>''' + ''.join(f'<th>{escape(n)}</th>' for n, _ in GROUPS) + f'''</tr></thead>
<tbody>{''.join(flat_rows)}</tbody></table></div>
</body></html>'''

    report_path = out_dir / 'bao_cao_ablation_50k.html'
    report_path.write_text(html, encoding='utf-8')
    print(f'\nReport written to: {report_path}')


if __name__ == '__main__':
    main()
