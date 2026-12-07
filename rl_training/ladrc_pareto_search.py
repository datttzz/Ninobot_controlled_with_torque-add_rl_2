#!/usr/bin/env python3
"""Three-tier academic LADRC yaw-channel tuning & multi-objective Pareto search.

Tier 1 (<1 s, pure Python):
    Exact discrete-time Current-Estimator 1st-order LADRC frequency-domain robustness
    screening (Ts = 1 ms, 500 Hz encoder avg ZOH lag tau_d = 1.0 ms) under nominal and
    +-25% yaw-inertia uncertainty: computes lambda_o, M_s, Phase Margin (PM), and peak
    noise-to-torque gain ||C*S||_inf. Rejects candidates with M_s_worst > 2.2 or PM_worst < 40 deg.

Tier 2 (long_hall.sdf, 3 deterministic episodes/candidate, Pure DecoupledBodyADRC):
    Evaluates all Tier-1 survivors (including b0-damping 1.15x/1.25x for k_ESO in [2.4, 2.5]
    and automatically for the top-2 nominal Stage-2 winners) and extracts the non-dominated
    3D Pareto front minimizing (amcl_rmse_cm, az_rms, slew_pct) subject to Pass% == 100%.

Tier 3 (all 3 maps: long_hall, ramp_7cm, pothole_2cm; 5 episodes/map):
    Validates Top 3 Pareto candidates in BOTH modes:
      1) Pure DecoupledBodyADRC (0% residual) vs LQR, SMC, PID, LADRC
      2) DecoupledBodyADRC + SAC v3 (step_50000 with low-speed braking release)

Outputs to rl_training/runs/ladrc_pareto_search_<timestamp>/:
    - frequency_analysis.csv
    - stage2_long_hall_screen.csv
    - stage3_top3_3maps.csv
    - pareto_rmse_vs_az_slew.png
    - summary.json / manifest.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'rl_training'))
import eval_multi_terrain_ours as ev

# Physical constants of Ninobot (strictly unchanged)
TS_CONTROL = 0.001  # 1000 Hz effort_drive
TAU_ENCODER_AVG = 0.001  # 0.5 * (1 / 500 Hz joint_state_broadcaster) ZOH average lag
WHEEL_RADIUS = 0.0625
WHEEL_SEPARATION = 0.34273666
I_YAW_NOM = 0.120
B0_YAW_NOM = WHEEL_SEPARATION / (2.0 * WHEEL_RADIUS * I_YAW_NOM)  # 22.84911067 rad/(s^2 * N.m)

SAC_V3_CHECKPOINT = 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/model.zip'
SAC_V3_TRAIN_CFG = 'rl_training/runs/train_20261202_030051_330872/checkpoints/step_50000/config.yaml'
BASE_EFFORT_CFG = ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_nyquist.yaml'
BASE_BASELINE_REF = ROOT / 'rl_training/runs/eval_ladrc_decoupled_v3_ft_wo180_3maps/summary.json'

NOMINAL_CANDIDATES = [
    # Group 1: Low-ratio strong anti-peaking
    ('wc115_wo180', 'low_ratio', 115.0, 180.0, 1.00),
    ('wc115_wo210', 'low_ratio', 115.0, 210.0, 1.00),
    ('wc105_wo180', 'low_ratio', 105.0, 180.0, 1.00),
    ('wc105_wo210', 'low_ratio', 105.0, 210.0, 1.00),
    # Group 2: Well-damped academic k_ESO in [2.0, 2.5]
    ('wc90_wo180', 'academic_k2_25', 90.0, 180.0, 1.00),
    ('wc90_wo225', 'academic_k2_25', 90.0, 225.0, 1.00),
    ('wc95_wo200', 'academic_k2_25', 95.0, 200.0, 1.00),
    ('wc100_wo200', 'academic_k2_25', 100.0, 200.0, 1.00),
    ('wc100_wo240', 'academic_k2_25', 100.0, 240.0, 1.00),
    # Group 3: Existing high-bandwidth reference
    ('wc115_wo345', 'reference', 115.0, 345.0, 1.00),
]

INITIAL_B0_DAMPING_BASE = [
    ('wc90_wo225', 90.0, 225.0),
    ('wc100_wo240', 100.0, 240.0),
]
B0_SCALES = (1.15, 1.25)

MAPS_3 = [
    ('long_hall', 'maps/hall_01.yaml', 'long_hall.sdf'),
    ('ramp_7cm', 'maps/hall_ramp_7cm.yaml', 'long_hall_ramp_7cm.sdf'),
    ('pothole_2cm', 'maps/hall_pothole_2cm.yaml', 'long_hall_pothole_2cm.sdf'),
]


def discrete_ladrc_frequency_metrics(
    wc: float,
    wo: float,
    b0: float,
    b_true: float,
    ts: float = TS_CONTROL,
    tau_delay: float = TAU_ENCODER_AVG,
) -> dict:
    """Compute exact discrete-time Current-Estimator LADRC frequency metrics.

    Matches DecoupledBodyADRC.update() in src/nino_control/nino_control/adrc.py:
        lam = exp(-wo * Ts), l1 = 1 - lam^2, l2 = (1 - lam)^2 / Ts
        z1_hat[k] = (1 - l1)*z1_pred + l1*y[k]
        z2_hat[k] = z2_pred + l2*(y[k] - z1_pred)
        u[k]      = -(wc*z1_hat[k] + z2_hat[k]) / b0  (for r = 0 loop gain)
    """
    lam = math.exp(-wo * ts)
    l1 = 1.0 - lam * lam
    l2 = ((1.0 - lam) ** 2) / ts

    # Exact 2x2 discrete state space of C(z) = -U(z) / Y(z)
    a11 = (1.0 - wc * ts) * (1.0 - l1)
    a21 = -l2
    a22 = 1.0
    b_vec0 = (1.0 - wc * ts) * l1
    b_vec1 = l2
    c_vec0 = (wc * (1.0 - l1) - l2) / b0
    c_vec1 = 1.0 / b0
    d_scalar = (wc * l1 + l2) / b0

    w = np.geomspace(0.1, (math.pi / ts) * 0.999, 6000)
    z = np.exp(1j * w * ts)
    det = (z - a11) * (z - a22)
    x1 = (z - a22) * b_vec0 / det
    x2 = (a21 * b_vec0 + (z - a11) * b_vec1) / det
    cz = c_vec0 * x1 + c_vec1 * x2 + d_scalar

    # ZOH plant Gp(z) = b_true * Ts / (z - 1) with transport delay exp(-j*w*tau_delay)
    gp = (b_true * ts / (z - 1.0)) * np.exp(-1j * w * tau_delay)
    lz = cz * gp
    sz = 1.0 / (1.0 + lz)
    tz = lz * sz
    h_noise_u = -cz * sz

    ms = float(np.max(np.abs(sz)))
    mt = float(np.max(np.abs(tz)))
    h_noise_inf = float(np.max(np.abs(h_noise_u)))

    mag = np.abs(lz)
    crossings = np.where((mag[:-1] - 1.0) * (mag[1:] - 1.0) <= 0.0)[0]
    pms = []
    w_gc = float('nan')
    for idx in crossings:
        denom = mag[idx + 1] - mag[idx]
        frac = (1.0 - mag[idx]) / denom if abs(denom) > 1e-18 else 0.0
        frac = max(0.0, min(1.0, float(frac)))
        l_cross = lz[idx] + frac * (lz[idx + 1] - lz[idx])
        pm = 180.0 + math.degrees(math.atan2(l_cross.imag, l_cross.real))
        while pm > 180.0:
            pm -= 360.0
        while pm < -180.0:
            pm += 360.0
        pms.append(pm)
        if math.isnan(w_gc):
            w_gc = float(w[idx] + frac * (w[idx + 1] - w[idx]))
    pm_deg = min(pms) if pms else float('nan')
    return dict(
        lambda_o=lam,
        ms=ms,
        mt=mt,
        pm_deg=pm_deg,
        h_noise_u_inf=h_noise_inf,
        w_gc_rad_s=w_gc,
    )


def evaluate_tier1_candidate(
    name: str,
    group: str,
    wc: float,
    wo: float,
    b0_scale: float,
    ms_max: float = 2.2,
    pm_min: float = 40.0,
) -> dict:
    b0 = b0_scale * B0_YAW_NOM
    i_eff = I_YAW_NOM / b0_scale

    # Primary check with physical 500 Hz encoder avg ZOH lag (tau_d = 1.0 ms)
    nom = discrete_ladrc_frequency_metrics(wc, wo, b0, B0_YAW_NOM, tau_delay=TAU_ENCODER_AVG)
    # +-25% inertia perturbation: I_true in [0.75*I_nom, 1.25*I_nom] -> b_true in [b_nom/1.25, b_nom/0.75]
    heavy = discrete_ladrc_frequency_metrics(wc, wo, b0, B0_YAW_NOM / 1.25, tau_delay=TAU_ENCODER_AVG)
    light = discrete_ladrc_frequency_metrics(wc, wo, b0, B0_YAW_NOM / 0.75, tau_delay=TAU_ENCODER_AVG)
    # Also record ideal 0-delay 1000 Hz discrete metrics for paper reference
    ideal = discrete_ladrc_frequency_metrics(wc, wo, b0, B0_YAW_NOM, tau_delay=0.0)

    ms_worst = max(nom['ms'], heavy['ms'], light['ms'])
    pm_worst = min(nom['pm_deg'], heavy['pm_deg'], light['pm_deg'])
    h_noise_worst = max(nom['h_noise_u_inf'], heavy['h_noise_u_inf'], light['h_noise_u_inf'])
    passed = bool(ms_worst <= ms_max and pm_worst >= pm_min)

    return dict(
        candidate=name,
        group=group,
        wc_yaw=wc,
        wo_yaw=wo,
        wo_wc=round(wo / wc, 3),
        b0_scale=b0_scale,
        adrc_yaw_inertia_eff=round(i_eff, 6),
        b0_yaw=round(b0, 3),
        lambda_o=round(nom['lambda_o'], 5),
        ms_ideal_0ms=round(ideal['ms'], 4),
        pm_ideal_0ms_deg=round(ideal['pm_deg'], 2),
        ms_nom_1ms=round(nom['ms'], 4),
        pm_nom_1ms_deg=round(nom['pm_deg'], 2),
        ms_worst_25pct_I=round(ms_worst, 4),
        pm_worst_25pct_I_deg=round(pm_worst, 2),
        h_noise_u_inf_nom=round(nom['h_noise_u_inf'], 3),
        h_noise_u_inf_worst=round(h_noise_worst, 3),
        mt_nom_1ms=round(nom['mt'], 4),
        w_gc_rad_s=round(nom['w_gc_rad_s'], 2),
        tier1_pass=passed,
        reject_reason=(
            ''
            if passed
            else ';'.join(
                r for r in (
                    f'Ms_worst={ms_worst:.3f}>{ms_max}' if ms_worst > ms_max else '',
                    f'PM_worst={pm_worst:.1f}<{pm_min}' if pm_worst < pm_min else '',
                ) if r
            )
        ),
    )


def compute_pareto_front(rows: list[dict], objectives=('amcl_rmse_cm', 'az_rms', 'slew_pct')) -> set[str]:
    """Return names of non-dominated candidates minimizing `objectives` with pass_pct == 100.0."""
    eligible = [r for r in rows if float(r['pass_pct']) >= 99.99]
    front = set()
    for a in eligible:
        dominated = False
        for b in eligible:
            if b['candidate'] == a['candidate']:
                continue
            if (
                all(float(b[k]) <= float(a[k]) + 1e-12 for k in objectives)
                and any(float(b[k]) < float(a[k]) - 1e-12 for k in objectives)
            ):
                dominated = True
                break
        if not dominated:
            front.add(a['candidate'])
    return front


def rank_pareto_top_k(rows: list[dict], front: set[str], k: int = 3) -> list[str]:
    """Select Top-K candidates from Pareto front using normalized Euclidean distance to utopia point.

    If the strict Pareto front has fewer than k entries, pads from remaining Pass==100%
    candidates sorted by the same normalized utopian distance.
    """
    objectives = ('amcl_rmse_cm', 'az_rms', 'slew_pct')
    eligible = [r for r in rows if float(r['pass_pct']) >= 99.99]
    if not eligible:
        eligible = sorted(rows, key=lambda r: (-float(r['pass_pct']), float(r['amcl_rmse_cm'])))
    mins = {m: min(float(r[m]) for r in eligible) for m in objectives}
    spans = {
        m: max(1e-9, max(float(r[m]) for r in eligible) - mins[m])
        for m in objectives
    }

    def utopia_dist(r):
        # Slightly emphasize RMSE and Az equally alongside Slew (1.0, 1.0, 0.8)
        weights = {'amcl_rmse_cm': 1.0, 'az_rms': 1.0, 'slew_pct': 0.8}
        return math.sqrt(sum(weights[m] * ((float(r[m]) - mins[m]) / spans[m]) ** 2 for m in objectives))

    front_rows = sorted([r for r in eligible if r['candidate'] in front], key=utopia_dist)
    rest_rows = sorted([r for r in eligible if r['candidate'] not in front], key=utopia_dist)
    ordered = front_rows + rest_rows
    return [r['candidate'] for r in ordered[:k]]


def cleanup_orphan_lifecycle():
    try:
        out = subprocess.check_output(['ps', '-eo', 'pid,ppid,etimes,comm,args'], text=True)
        pids = []
        for line in out.splitlines()[1:]:
            parts = line.split(None, 4)
            if len(parts) >= 5:
                pid, ppid, etimes, comm, args = int(parts[0]), int(parts[1]), int(parts[2]), parts[3], parts[4]
                if ppid in (1, 2949) and etimes > 90 and (
                    'lifecycle_manag' in comm or 'nino_navigation/lib/nino_navigation/episode_manager' in args
                ):
                    pids.append(pid)
        for pid in pids:
            try:
                os.kill(pid, 9)
            except OSError:
                pass
    except Exception:
        pass


def write_effort_drive_cfg(out_dir: Path, base_ed: dict, name: str, wc_yaw: float, wo_yaw: float, b0_scale: float) -> Path:
    cfg = yaml.safe_load(yaml.safe_dump(base_ed))
    p = cfg['effort_drive']['ros__parameters']
    p['adrc_omega_c_linear'] = 45.0
    p['adrc_omega_o_linear'] = 135.0
    p['adrc_omega_c_yaw'] = float(wc_yaw)
    p['adrc_omega_o_yaw'] = float(wo_yaw)
    p['adrc_yaw_inertia_eff'] = round(I_YAW_NOM / float(b0_scale), 6)
    # Keep braking release enabled (no-op when residual disabled in baseline mode, active for SAC v3)
    p['speed_scale_filter_tau'] = 0.0
    p['speed_scale_release_low_speed'] = 0.15
    p['speed_scale_release_high_speed'] = 0.35
    path = out_dir / 'configs' / f'effort_drive_{name}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return path


def summarize_run_dir(run_dir: Path, cfg_reward: dict, map_key: str, ctrl_key: str) -> dict:
    eps = [ev.analyze_episode(sp, cfg_reward, map_key, ctrl_key)
           for sp in sorted(run_dir.glob('episode_*/steps.jsonl'))]
    n = len(eps)
    return dict(
        episodes=n,
        pass_pct=round(sum(e['mission_pass_pct'] for e in eps) / n, 2),
        nav_success_pct=round(sum(e['nav_success_pct'] for e in eps) / n, 2),
        reward=round(sum(e['reward'] for e in eps) / n, 2),
        reward_v2=round(sum(e['reward_v2'] for e in eps) / n, 2),
        amcl_rmse_cm=round(sum(e['amcl_rmse_cm'] for e in eps) / n, 3),
        max_ct_cm=round(sum(e['amcl_max_cm'] for e in eps) / n, 3),
        ay_rms=round(sum(e['ay_rms'] for e in eps) / n, 3),
        az_rms=round(sum(e['az_rms'] for e in eps) / n, 3),
        jerk_rms=round(sum(e['jerk_rms'] for e in eps) / n, 2),
        slew_pct=round(sum(e['slew_pct'] for e in eps) / n, 2),
        sat_pct=round(sum(e['sat_pct'] for e in eps) / n, 2),
        speed_scale_mean=round(sum(e['speed_scale_mean'] for e in eps) / n, 4),
    )


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_parallel_cells(pending, out_dir: Path, manifest: dict, manifest_path: Path, max_workers: int, base_domain: int):
    lock = threading.Lock()
    slots = list(range(max_workers))
    slot_lock = threading.Lock()

    def worker(item):
        key_id, map_key, map_yaml, world_sdf, mode, model_rel, ed_path, train_cfg, episodes, seed = item
        with slot_lock:
            slot = slots.pop(0)
        try:
            cleanup_orphan_lifecycle()
            run_dir = ev.run_cell(
                map_key, map_yaml, world_sdf, key_id, mode, model_rel,
                out_dir / 'logs', episodes, seed, base_domain + slot,
                effort_drive_cfg=str(ed_path), train_cfg=train_cfg, numa_node=(slot % 2),
            )
            with lock:
                manifest.setdefault(key_id, {})[map_key] = run_dir
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            return key_id, map_key, run_dir
        finally:
            cleanup_orphan_lifecycle()
            with slot_lock:
                slots.append(slot)

    (out_dir / 'logs').mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(worker, item) for item in pending]
        for fut in as_completed(futs):
            fut.result()


def plot_pareto_figure(out_path: Path, stage2_rows: list[dict], stage3_rows: list[dict], baseline_ref: dict, top3_names: list[str]):
    def g(o, k):
        v = o[k]
        return float(v['mean']) if isinstance(v, dict) else float(v)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300)
    plt.rcParams.update({'font.size': 10})

    # Panel A: Stage 2 long_hall screening (RMSE vs Az, color = Slew%, Pareto front)
    ax = axes[0]
    pass_rows = [r for r in stage2_rows if float(r['pass_pct']) >= 99.99]
    fail_rows = [r for r in stage2_rows if float(r['pass_pct']) < 99.99]

    if pass_rows:
        sc = ax.scatter(
            [float(r['amcl_rmse_cm']) for r in pass_rows],
            [float(r['az_rms']) for r in pass_rows],
            c=[float(r['slew_pct']) for r in pass_rows],
            cmap='viridis_r', s=95, edgecolors='black', linewidths=0.8, zorder=4, label='DecoupledADRC (Pass=100%)'
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label('Slew-limited (%)')
    if fail_rows:
        ax.scatter(
            [float(r['amcl_rmse_cm']) for r in fail_rows],
            [float(r['az_rms']) for r in fail_rows],
            marker='x', c='#dc2626', s=90, linewidths=2.0, zorder=4, label='DecoupledADRC (Pass<100%)'
        )

    # 2D (RMSE, Az) non-dominated lower-left envelope (clean monotonic curve)
    front_2d_names = compute_pareto_front(stage2_rows, objectives=('amcl_rmse_cm', 'az_rms'))
    p2_rows = sorted([r for r in pass_rows if r['candidate'] in front_2d_names], key=lambda r: float(r['amcl_rmse_cm']))
    if len(p2_rows) >= 2:
        ax.plot([float(r['amcl_rmse_cm']) for r in p2_rows], [float(r['az_rms']) for r in p2_rows],
                '--', color='#0f766e', linewidth=1.8, alpha=0.85, zorder=3, label='2D (RMSE, Az) Pareto Envelope')

    # Highlight 3D Pareto front (dashed teal ring) & Top-3 selected (solid emerald halo)
    p3_only = [r for r in pass_rows if r['pareto_front'] and r['candidate'] not in top3_names]
    if p3_only:
        ax.scatter(
            [float(r['amcl_rmse_cm']) for r in p3_only],
            [float(r['az_rms']) for r in p3_only],
            s=195, facecolors='none', edgecolors='#0f766e', linewidths=1.5, linestyles='--', zorder=5,
            label='3D Pareto Front (incl. Slew%)'
        )
    top3_rows = [r for r in pass_rows if r['candidate'] in top3_names]
    if top3_rows:
        ax.scatter(
            [float(r['amcl_rmse_cm']) for r in top3_rows],
            [float(r['az_rms']) for r in top3_rows],
            s=230, facecolors='none', edgecolors='#059669', linewidths=2.5, zorder=5,
            label='Top-3 Pareto Selected'
        )

    # Hand-tuned collision-free offsets for Panel A
    s2_offsets = {
        'wc90_wo225_b115': (8, 4, 'left', False),
        'wc100_wo240': (8, -4, 'left', False),
        'wc115_wo180_b115': (-10, 4, 'right', False),
        'wc90_wo180': (8, 4, 'left', False),
        'wc115_wo210': (-10, 2, 'right', False),
        'wc105_wo210': (8, 3, 'left', False),
        'wc105_wo180': (-10, -4, 'right', False),
        'wc115_wo180_b125': (-10, -3, 'right', False),
        'wc90_wo225': (6, 18, 'left', True),
        'wc90_wo225_b125': (-8, -24, 'center', True),
        'wc95_wo200': (8, 16, 'left', True),
        'wc115_wo180': (-12, -14, 'right', True),
        'wc100_wo200': (10, 6, 'left', False),
        'wc100_wo240_b125': (12, -12, 'left', True),
        'wc100_wo240_b115': (12, -10, 'left', True),
    }
    for r in pass_rows:
        cname = r['candidate']
        dx, dy, ha, use_arrow = s2_offsets.get(cname, (7, 4, 'left', False))
        is_top = cname in top3_names
        arrow_kw = dict(arrowstyle='-', color='#94a3b8', lw=0.8) if use_arrow else None
        ax.annotate(
            f"{cname}\n(k={float(r['wo_wc']):.2f})",
            (float(r['amcl_rmse_cm']), float(r['az_rms'])),
            textcoords='offset points', xytext=(dx, dy), ha=ha, va='center', fontsize=7.2,
            fontweight='bold' if is_top else 'normal',
            color='#065f46' if is_top else '#1f2937',
            arrowprops=arrow_kw,
        )
    for r in fail_rows:
        ax.annotate(
            f"{r['candidate']} ({float(r['pass_pct']):.0f}%)",
            (float(r['amcl_rmse_cm']), float(r['az_rms'])),
            textcoords='offset points', xytext=(7, -4), ha='left', va='center', fontsize=7.0, color='#b91c1c'
        )

    # Overlay classical baselines on long_hall
    base_markers = {'LQR': ('*', '#0ea5e9', 'LQR/LQI (100%)'), 'SMC': ('D', '#e11d48', 'SMC (60%)'),
                    'PID': ('^', '#6366f1', 'PID (60%)'), 'ADRC': ('s', '#d97706', 'LADRC wc30 (40%)')}
    for bk, (mk, col, lbl) in base_markers.items():
        bo = baseline_ref['by_map']['long_hall'][bk]
        bx, by = g(bo, 'amcl_rmse_cm'), g(bo, 'az_rms')
        ax.scatter([bx], [by], marker=mk, c=col, s=165 if mk == '*' else 95,
                   edgecolors='black', linewidths=0.8, zorder=6, label=lbl)
        if bk == 'LQR':
            ax.annotate('LQR', (bx, by), textcoords='offset points', xytext=(0, -14),
                        ha='center', fontsize=7.8, fontweight='bold', color='#0369a1')

    ax.set_xlim(3.75, 9.05)
    ax.set_ylim(4.05, 9.90)
    ax.set_xlabel('AMCL Cross-Track RMSE (cm)  [lower is better]')
    ax.set_ylabel('Vertical Acceleration Az RMS (m/s²)  [lower is better]')
    ax.set_title('Stage 2: long_hall Screening & Pareto Front (Pure ADRC)')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right', fontsize=7.4, framealpha=0.94)

    # Panel B: Stage 3 Overall 3-Map comparison (RMSE vs Az, label = Pass% & Slew%): Pure vs +SAC v3 vs Baselines
    ax2 = axes[1]
    ov_rows = [r for r in stage3_rows if r['map'] == 'OVERALL_3MAPS']
    s3_offsets = {
        ('wc100_wo240_b115', 'pure_adrc'): (12, -2, 'left', False),
        ('wc100_wo240_b115', 'adrc_plus_sac_v3'): (-12, 8, 'right', True),
        ('wc100_wo240_b125', 'pure_adrc'): (18, 22, 'left', True),
        ('wc115_wo180', 'pure_adrc'): (20, -16, 'left', True),
        ('wc100_wo240_b125', 'adrc_plus_sac_v3'): (16, -6, 'left', True),
        ('wc115_wo180', 'adrc_plus_sac_v3'): (-12, -6, 'right', True),
    }
    for r in ov_rows:
        is_sac = r['mode'] == 'adrc_plus_sac_v3'
        is_best = is_sac and r['candidate'] == 'wc100_wo240_b115'
        col = '#047857' if is_sac else '#0284c7'
        mk = 'o' if is_sac else 'P'
        rx, ry = float(r['amcl_rmse_cm']), float(r['az_rms'])
        ax2.scatter([rx], [ry], c=col, marker=mk, s=185 if is_best else 140,
                    edgecolors='black', linewidths=1.3 if is_best else 1.0, zorder=6 if is_best else 5)
        if is_best:
            ax2.scatter([rx], [ry], s=320, facecolors='none', edgecolors='#059669', linewidths=2.2, zorder=5)
        star = '  [BEST]' if is_best else ''
        tag = f"{r['candidate']} {'+SAC' if is_sac else 'Pure'}{star}\n(Pass {float(r['pass_pct']):.0f}%, Slew {float(r['slew_pct']):.1f}%)"
        dx, dy, ha, use_arrow = s3_offsets.get((r['candidate'], r['mode']), (8, 4, 'left', False))
        arrow_kw = dict(arrowstyle='-', color='#94a3b8', lw=0.8) if use_arrow else None
        ax2.annotate(
            tag, (rx, ry),
            textcoords='offset points', xytext=(dx, dy), ha=ha, va='center',
            fontsize=7.6, fontweight='bold' if is_sac else 'normal', color=col,
            arrowprops=arrow_kw,
        )

    # Connect each candidate's Pure -> +SAC arrow
    for cname in top3_names:
        pure_r = next((r for r in ov_rows if r['candidate'] == cname and r['mode'] == 'pure_adrc'), None)
        sac_r = next((r for r in ov_rows if r['candidate'] == cname and r['mode'] == 'adrc_plus_sac_v3'), None)
        if pure_r and sac_r:
            ax2.annotate(
                '', xy=(float(sac_r['amcl_rmse_cm']), float(sac_r['az_rms'])),
                xytext=(float(pure_r['amcl_rmse_cm']), float(pure_r['az_rms'])),
                arrowprops=dict(arrowstyle='->', color='#64748b', lw=1.4, ls='--', shrinkA=7, shrinkB=8), zorder=3
            )

    base_lbl_offsets = {
        'LQR': (-12, 2, 'right'),
        'SMC': (8, 8, 'left'),
        'ADRC': (8, 8, 'left'),
        'PID': (-10, 8, 'right'),
    }
    for bk, (mk, col, _) in base_markers.items():
        bo = baseline_ref['overall'][bk]
        bx, by = g(bo, 'amcl_rmse_cm'), g(bo, 'az_rms')
        p = g(bo, 'mission_pass_pct')
        sl = g(bo, 'slew_pct')
        ax2.scatter([bx], [by], marker=mk, c=col, s=185 if mk == '*' else 105,
                    edgecolors='black', linewidths=0.8, zorder=6, label=f"{bk} (Pass {p:.0f}%, Slew {sl:.1f}%)")
        dx, dy, ha = base_lbl_offsets[bk]
        ax2.annotate(bk, (bx, by), textcoords='offset points', xytext=(dx, dy), ha=ha, va='center',
                     fontsize=7.8, fontweight='bold', color=col)

    # Legend proxy handles for Pure vs +SAC
    ax2.scatter([], [], c='#0284c7', marker='P', s=110, edgecolors='black', label='Top-3 Pure DecoupledADRC')
    ax2.scatter([], [], c='#047857', marker='o', s=110, edgecolors='black', label='Top-3 DecoupledADRC + SAC v3')

    ax2.set_xlim(1.50, 6.08)
    ax2.set_ylim(2.72, 3.98)
    ax2.set_xlabel('3-Map Mean AMCL RMSE (cm)  [lower is better]')
    ax2.set_ylabel('3-Map Mean Az RMS (m/s²)  [lower is better]')
    ax2.set_title('Stage 3: 3-Map Overall Validation (Pure ADRC vs +SAC v3 vs Baselines)')
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.legend(loc='upper right', fontsize=7.6, framealpha=0.94)

    fig.suptitle('DecoupledBodyADRC Yaw-Channel Sensitivity, b0-Damping & Pareto Optimization', fontsize=12.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', help='Output directory (default: rl_training/runs/ladrc_pareto_search_<ts>)')
    parser.add_argument('--stage2-episodes', type=int, default=3)
    parser.add_argument('--stage3-episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--max-workers', type=int, default=2)
    parser.add_argument('--base-domain', type=int, default=94)
    parser.add_argument('--ms-max', type=float, default=2.2)
    parser.add_argument('--pm-min', type=float, default=40.0)
    parser.add_argument('--tier1-only', action='store_true')
    parser.add_argument('--replot-only', action='store_true',
                        help='Regenerate pareto_rmse_vs_az_slew.png from existing CSVs in --out-dir without running Gazebo.')
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / f'rl_training/runs/ladrc_pareto_search_{ts}')
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_ref = json.loads(BASE_BASELINE_REF.read_text(encoding='utf-8'))

    if args.replot_only:
        with (out_dir / 'stage2_long_hall_screen.csv').open(encoding='utf-8') as f:
            s2_rows = list(csv.DictReader(f))
        for r in s2_rows:
            r['pareto_front'] = str(r['pareto_front']).strip().lower() == 'true'
        with (out_dir / 'stage3_top3_3maps.csv').open(encoding='utf-8') as f:
            s3_rows = list(csv.DictReader(f))
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        plot_pareto_figure(out_dir / 'pareto_rmse_vs_az_slew.png', s2_rows, s3_rows, baseline_ref, summary['top3_candidates'])
        print(f'Replotted: {out_dir / "pareto_rmse_vs_az_slew.png"}', flush=True)
        return

    print(f'=== LADRC 3-Tier Pareto Search Output: {out_dir} ===', flush=True)

    base_ed = yaml.safe_load(BASE_EFFORT_CFG.read_text(encoding='utf-8'))
    cfg_reward = yaml.safe_load((ROOT / 'rl_training/config/multi_terrain_075ms/sac.yaml').read_text(encoding='utf-8'))['reward']

    # -------------------- TIER 1: FREQUENCY-DOMAIN FILTER --------------------
    tier1_specs = list(NOMINAL_CANDIDATES)
    for base_name, wc, wo in INITIAL_B0_DAMPING_BASE:
        for sc in B0_SCALES:
            tier1_specs.append((f'{base_name}_b{int(round(sc * 100))}', 'b0_damping_k25', wc, wo, sc))

    tier1_rows = [
        evaluate_tier1_candidate(name, grp, wc, wo, sc, ms_max=args.ms_max, pm_min=args.pm_min)
        for name, grp, wc, wo, sc in tier1_specs
    ]
    write_csv(out_dir / 'frequency_analysis.csv', tier1_rows)

    print('\n==================== TIER 1: FREQUENCY-DOMAIN SCREENING (<1s) ====================', flush=True)
    print(f"{'Candidate':18s} {'Group':15s} {'wo/wc':>5s} {'b0x':>4s} {'lam_o':>6s} | {'Ms(1ms)':>7s} {'PM(1ms)':>7s} | {'Ms_w':>6s} {'PM_w':>6s} | {'||CS||':>6s} | Status", flush=True)
    for r in tier1_rows:
        st = 'PASS' if r['tier1_pass'] else f"REJECT ({r['reject_reason']})"
        print(f"{r['candidate']:18s} {r['group']:15s} {r['wo_wc']:5.2f} {r['b0_scale']:4.2f} {r['lambda_o']:6.4f} | "
              f"{r['ms_nom_1ms']:7.3f} {r['pm_nom_1ms_deg']:6.1f}° | {r['ms_worst_25pct_I']:6.3f} {r['pm_worst_25pct_I_deg']:5.1f}° | "
              f"{r['h_noise_u_inf_nom']:6.2f} | {st}", flush=True)

    if args.tier1_only:
        return

    manifest_path = out_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}

    # -------------------- TIER 2a: SCREEN ALL TIER-1 SURVIVORS ON long_hall --------------------
    survivors = [r for r in tier1_rows if r['tier1_pass']]
    cand_meta = {r['candidate']: r for r in tier1_rows}

    def enqueue_stage2(spec_rows):
        pending = []
        for r in spec_rows:
            name = r['candidate']
            ed_path = write_effort_drive_cfg(out_dir, base_ed, name, r['wc_yaw'], r['wo_yaw'], r['b0_scale'])
            key_id = f's2_{name}'
            existing = manifest.get(key_id, {}).get('long_hall')
            if existing and len(list(Path(existing).glob('episode_*/steps.jsonl'))) == args.stage2_episodes:
                print(f'=== Skipping completed Stage 2 [{name}] -> {existing} ===', flush=True)
                continue
            pending.append((
                key_id, 'long_hall', 'maps/hall_01.yaml', 'long_hall.sdf',
                'baseline', None, ed_path, SAC_V3_TRAIN_CFG, args.stage2_episodes, args.seed,
            ))
        if pending:
            run_parallel_cells(pending, out_dir, manifest, manifest_path, args.max_workers, args.base_domain)

    print(f'\n==================== TIER 2: long_hall SCREENING ({len(survivors)} survivors x {args.stage2_episodes} eps) ====================', flush=True)
    enqueue_stage2(survivors)

    def collect_stage2_rows(spec_rows):
        rows = []
        for r in spec_rows:
            name = r['candidate']
            rd = Path(manifest[f's2_{name}']['long_hall'])
            m = summarize_run_dir(rd, cfg_reward, 'long_hall', name)
            rows.append(dict(
                candidate=name,
                group=r['group'],
                wc_yaw=r['wc_yaw'],
                wo_yaw=r['wo_yaw'],
                wo_wc=r['wo_wc'],
                b0_scale=r['b0_scale'],
                adrc_yaw_inertia_eff=r['adrc_yaw_inertia_eff'],
                ms_worst_25pct_I=r['ms_worst_25pct_I'],
                pm_worst_25pct_I_deg=r['pm_worst_25pct_I_deg'],
                h_noise_u_inf_nom=r['h_noise_u_inf_nom'],
                **m,
                pareto_front=False,
            ))
        return rows

    stage2_rows = collect_stage2_rows(survivors)

    # -------------------- TIER 2b: AUTO b0-DAMPING (1.15x, 1.25x) ON TOP-2 NOMINAL WINNERS --------------------
    nominal_stage2 = [r for r in stage2_rows if abs(r['b0_scale'] - 1.0) < 1e-6]
    nom_front = compute_pareto_front(nominal_stage2)
    top2_nom = rank_pareto_top_k(nominal_stage2, nom_front, k=2)
    extra_b0_rows = []
    for base_name in top2_nom:
        base_r = cand_meta[base_name]
        for sc in B0_SCALES:
            ename = f'{base_name}_b{int(round(sc * 100))}'
            if ename in cand_meta:
                continue
            t1 = evaluate_tier1_candidate(ename, 'b0_damping_top', base_r['wc_yaw'], base_r['wo_yaw'], sc,
                                          ms_max=args.ms_max, pm_min=args.pm_min)
            tier1_rows.append(t1)
            cand_meta[ename] = t1
            if t1['tier1_pass']:
                extra_b0_rows.append(t1)

    if extra_b0_rows:
        write_csv(out_dir / 'frequency_analysis.csv', tier1_rows)
        print(f'\n--- Tier 2b: Testing b0-damping on Top-2 nominal winners ({top2_nom}): {[r["candidate"] for r in extra_b0_rows]} ---', flush=True)
        enqueue_stage2(extra_b0_rows)
        survivors.extend(extra_b0_rows)
        stage2_rows = collect_stage2_rows(survivors)

    pareto_set = compute_pareto_front(stage2_rows)
    for r in stage2_rows:
        r['pareto_front'] = r['candidate'] in pareto_set
    top3_names = rank_pareto_top_k(stage2_rows, pareto_set, k=3)
    write_csv(out_dir / 'stage2_long_hall_screen.csv', stage2_rows)

    print('\n==================== TIER 2 RESULTS (long_hall, Pure ADRC) ====================', flush=True)
    print(f"{'Candidate':18s} {'wo/wc':>5s} {'b0x':>4s} | {'Pass%':>5s} {'Rew':>6s} {'RMSE':>6s} {'Max':>6s} {'Ay':>5s} {'Az':>5s} {'Jerk':>6s} {'Slew%':>5s} {'Sat%':>5s} | Pareto", flush=True)
    for r in sorted(stage2_rows, key=lambda x: (-x['pass_pct'], not x['pareto_front'], x['amcl_rmse_cm'])):
        tag = 'TOP3' if r['candidate'] in top3_names else ('FRONT' if r['pareto_front'] else '')
        print(f"{r['candidate']:18s} {r['wo_wc']:5.2f} {r['b0_scale']:4.2f} | {r['pass_pct']:5.1f} {r['reward']:6.1f} "
              f"{r['amcl_rmse_cm']:6.2f} {r['max_ct_cm']:6.2f} {r['ay_rms']:5.2f} {r['az_rms']:5.2f} "
              f"{r['jerk_rms']:6.1f} {r['slew_pct']:5.1f} {r['sat_pct']:5.1f} | {tag}", flush=True)
    print(f'Selected Top-3 Pareto Candidates for Tier 3: {top3_names}', flush=True)

    # -------------------- TIER 3: FULL 3-MAP VALIDATION (PURE + SAC v3) --------------------
    print(f'\n==================== TIER 3: TOP-3 VALIDATION ON ALL 3 MAPS ({args.stage3_episodes} eps/map, Pure + SAC v3) ====================', flush=True)
    pending_s3 = []
    for cname in top3_names:
        r = cand_meta[cname]
        ed_path = write_effort_drive_cfg(out_dir, base_ed, cname, r['wc_yaw'], r['wo_yaw'], r['b0_scale'])
        for mode_label, mode_arg, model_rel in (
            ('pure_adrc', 'baseline', None),
            ('adrc_plus_sac_v3', 'evaluate', SAC_V3_CHECKPOINT),
        ):
            key_id = f's3_{cname}_{mode_label}'
            for map_key, map_yaml, world_sdf in MAPS_3:
                existing = manifest.get(key_id, {}).get(map_key)
                if existing and len(list(Path(existing).glob('episode_*/steps.jsonl'))) == args.stage3_episodes:
                    print(f'=== Skipping completed Stage 3 [{cname} | {mode_label} | {map_key}] -> {existing} ===', flush=True)
                    continue
                pending_s3.append((
                    key_id, map_key, map_yaml, world_sdf,
                    mode_arg, model_rel, ed_path, SAC_V3_TRAIN_CFG, args.stage3_episodes, args.seed,
                ))

    if pending_s3:
        run_parallel_cells(pending_s3, out_dir, manifest, manifest_path, args.max_workers, args.base_domain)

    stage3_rows = []
    for cname in top3_names:
        r = cand_meta[cname]
        for mode_label in ('pure_adrc', 'adrc_plus_sac_v3'):
            key_id = f's3_{cname}_{mode_label}'
            per_map = []
            for map_key, _, _ in MAPS_3:
                rd = Path(manifest[key_id][map_key])
                m = summarize_run_dir(rd, cfg_reward, map_key, f'{cname}_{mode_label}')
                row = dict(
                    candidate=cname,
                    mode=mode_label,
                    map=map_key,
                    wc_yaw=r['wc_yaw'],
                    wo_yaw=r['wo_yaw'],
                    wo_wc=r['wo_wc'],
                    b0_scale=r['b0_scale'],
                    adrc_yaw_inertia_eff=r['adrc_yaw_inertia_eff'],
                    **m,
                )
                stage3_rows.append(row)
                per_map.append(row)
            # Overall 3-map unweighted mean across maps (matching eval_multi_terrain_ours)
            ov = dict(
                candidate=cname,
                mode=mode_label,
                map='OVERALL_3MAPS',
                wc_yaw=r['wc_yaw'],
                wo_yaw=r['wo_yaw'],
                wo_wc=r['wo_wc'],
                b0_scale=r['b0_scale'],
                adrc_yaw_inertia_eff=r['adrc_yaw_inertia_eff'],
                episodes=sum(x['episodes'] for x in per_map),
            )
            for k in ('pass_pct', 'nav_success_pct', 'reward', 'reward_v2', 'amcl_rmse_cm',
                      'max_ct_cm', 'ay_rms', 'az_rms', 'jerk_rms', 'slew_pct', 'sat_pct', 'speed_scale_mean'):
                ov[k] = round(sum(x[k] for x in per_map) / len(per_map), 3 if 'cm' in k or 'rms' in k or 'scale' in k else 2)
            stage3_rows.append(ov)

    write_csv(out_dir / 'stage3_top3_3maps.csv', stage3_rows)
    plot_pareto_figure(out_dir / 'pareto_rmse_vs_az_slew.png', stage2_rows, stage3_rows, baseline_ref, top3_names)

    # Save structured summary JSON
    summary = dict(
        out_dir=str(out_dir),
        tier1_count=len(tier1_rows),
        tier1_passed=[r['candidate'] for r in tier1_rows if r['tier1_pass']],
        tier1_rejected=[r['candidate'] for r in tier1_rows if not r['tier1_pass']],
        pareto_front=sorted(pareto_set),
        top3_candidates=top3_names,
        stage3_overall=[r for r in stage3_rows if r['map'] == 'OVERALL_3MAPS'],
    )
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print('\n==================== TIER 3 SUMMARY: TOP-3 PARETO ON ALL 3 MAPS ====================', flush=True)
    print(f"{'Candidate':18s} {'Mode':16s} {'Map':13s} | {'Pass%':>5s} {'RMSE':>6s} {'Max':>6s} {'Ay':>5s} {'Az':>5s} {'Jerk':>6s} {'Slew%':>5s} {'Sat%':>5s} {'Rew':>6s}", flush=True)
    for r in stage3_rows:
        print(f"{r['candidate']:18s} {r['mode']:16s} {r['map']:13s} | {r['pass_pct']:5.1f} {r['amcl_rmse_cm']:6.2f} "
              f"{r['max_ct_cm']:6.2f} {r['ay_rms']:5.2f} {r['az_rms']:5.2f} {r['jerk_rms']:6.1f} "
              f"{r['slew_pct']:5.1f} {r['sat_pct']:5.1f} {r['reward']:6.1f}", flush=True)

    print(f'\nArtifacts written to: {out_dir}', flush=True)
    print(f'  - {out_dir / "frequency_analysis.csv"}', flush=True)
    print(f'  - {out_dir / "stage2_long_hall_screen.csv"}', flush=True)
    print(f'  - {out_dir / "stage3_top3_3maps.csv"}', flush=True)
    print(f'  - {out_dir / "pareto_rmse_vs_az_slew.png"}', flush=True)


if __name__ == '__main__':
    main()
