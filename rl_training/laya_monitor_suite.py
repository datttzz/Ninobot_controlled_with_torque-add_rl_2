#!/usr/bin/env python3
"""Read-only live progress & Laya advisory monitor for train_all_models.py suites.

Reads status.json, sac_step_timing.jsonl, and episode_*/steps.jsonl strictly
read-only (no ROS/Gazebo connection, no GPU usage). Runs Laya offline on CPU
with 1 thread and nice +10 so live GPU training is unaffected.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / 'rl_training/runs'
DEFAULT_LAYA_PYTHON = Path('/home/tuanmac/ninorobot/.venv/bin/python')

QUESTIONS = {
    'dominant_issue': {
        'type': 'choice',
        'instructions': 'Which issue should the operator inspect first in the latest robot episodes?',
        'criteria': {
            'goal_accuracy': 'The robot reaches the end but misses the goal position or heading.',
            'path_tracking': 'The robot drifts off the reference path or path error rises.',
            'stability': 'Rollovers, collisions, or large body impacts dominate.',
            'slow_progress': 'Timeouts, stalls, or low progress dominate.',
            'no_clear_issue': 'Success is strong or the evidence does not identify one dominant issue.',
        },
    },
}


def find_latest_suite(runs_dir: Path = RUNS_DIR) -> Path | None:
    candidates = [p for p in runs_dir.glob('train_all_*') if (p / 'status.json').is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_last_json_line(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with path.open('rb') as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            if size == 0:
                return None
            chunk_size = min(size, 65536)
            stream.seek(size - chunk_size)
            data = stream.read().decode('utf-8', errors='replace')
        for line in reversed(data.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    except OSError:
        return None
    return None


def latest_timing(run_dir: Path) -> tuple[int, int]:
    """Return (num_timesteps, gradient_updates) from sac_step_timing*.jsonl."""
    timing_files = sorted(run_dir.glob('sac_step_timing*.jsonl'), key=lambda p: p.stat().st_mtime)
    for path in reversed(timing_files):
        last = read_last_json_line(path)
        if last and 'num_timesteps' in last:
            return (
                int(last.get('num_timesteps', 0)),
                int(last.get('gradient_updates_completed_observed', 0)),
            )
    return 0, 0


def summarize_episode(steps_path: Path) -> dict | None:
    """Summarize one episode_*/steps.jsonl safely even if still being written."""
    try:
        raw_lines = steps_path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return None
    rows: list[dict] = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # Ignore partial line currently being written.
    if not rows:
        return None

    last = rows[-1]
    outcome = last.get('outcome')
    complete = outcome in ('SUCCEEDED', 'FAILED', 'TIME_LIMIT')
    world = last.get('world') or rows[0].get('world') or 'unknown'
    goal_x = float((last.get('requested_goal') or [11.0, 0.0])[0] or 11.0)
    total_reward = sum(sum(float(v) for v in r.get('reward_terms', {}).values()) for r in rows)
    cross_tracks = [float(r['cross_track']) for r in rows if r.get('cross_track') is not None]
    ct_rmse = math.sqrt(sum(v * v for v in cross_tracks) / len(cross_tracks)) if cross_tracks else None
    ct_max = max((abs(v) for v in cross_tracks), default=None)

    az_sq_sum = 0.0
    az_dt_sum = 0.0
    for r in rows:
        imu_w = (r.get('sensor_windows') or {}).get('imu')
        if not imu_w:
            continue
        samples = [imu_w['left_sample'], *imu_w.get('samples', [])]
        s0, s1 = imu_w['start_sim_s'], imu_w['end_sim_s']
        for i, s in enumerate(samples):
            t0 = max(s['stamp_s'], s0)
            t1 = min(samples[i + 1]['stamp_s'], s1) if i + 1 < len(samples) else s1
            dt = max(0.0, t1 - t0)
            if dt > 0 and 'filtered' in s:
                az = float(s['filtered'][2])
                az_sq_sum += az * az * dt
                az_dt_sum += dt
    az_rms = math.sqrt(az_sq_sum / az_dt_sum) if az_dt_sum > 0 else None

    mission_pass = bool(last.get('mission_pass')) if complete else False
    nav2_ok = bool(last.get('nav2_succeeded')) if complete else False
    amcl_goal_xy = last.get('amcl_goal_xy_m')

    if not complete:
        termination = 'in_progress'
    elif mission_pass:
        termination = 'success'
    elif outcome == 'TIME_LIMIT':
        termination = 'timeout'
    elif nav2_ok and not mission_pass:
        if ct_max is not None and ct_max > 0.20:
            termination = 'off_path'
        else:
            termination = 'goal_missed'
    else:
        if ct_max is not None and ct_max > 0.20:
            termination = 'off_path'
        else:
            termination = 'failed'

    progress_frac = max(0.0, min(1.0, float(last.get('amcl_x', 0.0)) / goal_x)) if goal_x > 0 else None
    return {
        'episode_dir': steps_path.parent.name,
        'world': world,
        'complete': complete,
        'outcome': outcome or 'RUNNING',
        'termination': termination,
        'mission_pass': mission_pass,
        'nav2_succeeded': nav2_ok,
        'steps': len(rows),
        'sim_time_s': float(last.get('simulation_time', 0.0)),
        'reward': round(total_reward, 3),
        'progress_fraction': round(progress_frac, 4) if progress_frac is not None else None,
        'path_rmse_m': round(ct_rmse, 4) if ct_rmse is not None else None,
        'max_cross_track_m': round(ct_max, 4) if ct_max is not None else None,
        'amcl_goal_xy_m': round(float(amcl_goal_xy), 4) if amcl_goal_xy is not None else None,
        'az_rms_m_s2': round(az_rms, 4) if az_rms is not None else None,
    }


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def window_stats(rows: list[dict]) -> dict:
    counts = dict(sorted(Counter(r['termination'] for r in rows).items()))
    failure_groups = {
        'goal_accuracy': counts.get('goal_missed', 0),
        'path_tracking': counts.get('off_path', 0),
        'stability': counts.get('failed', 0),
        'slow_progress': counts.get('timeout', 0),
    }
    dominant_by_counts = (
        max(failure_groups, key=failure_groups.get)
        if any(failure_groups.values())
        else 'no_clear_issue'
    )
    per_world = {}
    for w in sorted({r['world'] for r in rows}):
        sub = [r for r in rows if r['world'] == w]
        per_world[w] = {
            'episodes': len(sub),
            'mission_pass_rate': _mean(sub, 'mission_pass'),
            'mean_reward': _mean(sub, 'reward'),
            'path_rmse_m': _mean(sub, 'path_rmse_m'),
            'az_rms_m_s2': _mean(sub, 'az_rms_m_s2'),
        }
    return {
        'episodes': len(rows),
        'mission_pass_rate': _mean(rows, 'mission_pass'),
        'nav2_success_rate': _mean(rows, 'nav2_succeeded'),
        'mean_reward': _mean(rows, 'reward'),
        'progress_fraction': _mean(rows, 'progress_fraction'),
        'path_rmse_m': _mean(rows, 'path_rmse_m'),
        'max_cross_track_m': _mean(rows, 'max_cross_track_m'),
        'amcl_goal_xy_m': _mean(rows, 'amcl_goal_xy_m'),
        'az_rms_m_s2': _mean(rows, 'az_rms_m_s2'),
        'termination_counts': counts,
        'most_common_failure_group': dominant_by_counts,
        'per_world': per_world,
    }


def classify_with_laya(job_id: str, current: dict, previous: dict | None, router) -> dict:
    state = (
        f'Robot RL training ({job_id}). Choose an issue using failure counts first. '
        f"Latest {current['episodes']} episodes: "
        f"mission pass rate {current['mission_pass_rate']}; "
        f"nav2 success rate {current['nav2_success_rate']}; "
        f"mean reward {current['mean_reward']}; "
        f"termination counts {current['termination_counts']}; "
        f"goal progress {current['progress_fraction']}; "
        f"AMCL path RMSE {current['path_rmse_m']} m; "
        f"AMCL max cross-track {current['max_cross_track_m']} m; "
        f"AMCL endpoint error {current['amcl_goal_xy_m']} m; "
        f"vertical vibration RMS Az {current['az_rms_m_s2']} m/s^2. "
        + (
            f"Previous {previous['episodes']} episodes: mission pass rate {previous['mission_pass_rate']}; "
            f"mean reward {previous['mean_reward']}; terminations {previous['termination_counts']}; "
            f"path RMSE {previous['path_rmse_m']} m."
            if previous
            else 'No previous comparison window yet.'
        )
    )
    worlds = current.get('per_world', {})
    if worlds:
        worst = min(worlds, key=lambda w: worlds[w]['mission_pass_rate'] or 0.0)
        state += f" Lowest recent terrain pass rate: {worst} ({worlds[worst]['mission_pass_rate']})."

    answer = router.predict(state, QUESTIONS)
    decision = answer['answers']['dominant_issue']
    return {
        'suggested_issue': decision['choice'],
        'answer_confidence': round(float(decision.get('answer_confidence', 0.0)), 4),
        'matches_most_common_failure_group': decision['choice'] == current['most_common_failure_group'],
    }


def active_train_configs() -> set[str]:
    """Return config paths of currently live train.py processes (read-only /proc scan)."""
    active: set[str] = set()
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        if not any(Path(a).name in ('train.py', 'train_fast_vec.py') for a in args[:4]):
            continue
        for idx, arg in enumerate(args):
            if arg == '--config' and idx + 1 < len(args):
                active.add(str(Path(args[idx + 1]).resolve()))
    return active


def inspect_job(job_id: str, entry: dict, window: int, min_episodes: int, router, live_configs: set[str] | None = None) -> dict:
    run_dirs = [Path(p) for p in entry.get('run_dirs', []) if Path(p).is_dir()]
    state = entry['state']
    if state == 'RUNNING' and live_configs is not None:
        last_cmd = entry.get('last_command') or []
        cfg_arg = None
        for idx, arg in enumerate(last_cmd):
            if arg == '--config' and idx + 1 < len(last_cmd):
                cfg_arg = str(Path(last_cmd[idx + 1]).resolve())
                break
        if cfg_arg is not None and cfg_arg not in live_configs:
            state = 'STOPPED'
    steps_now = int(entry.get('completed_steps', 0))
    updates_now = 0
    all_completed: list[dict] = []
    active_ep: dict | None = None

    for rdir in run_dirs:
        ts, upd = latest_timing(rdir)
        if ts >= steps_now:
            steps_now, updates_now = ts, upd
        ep_files = sorted(
            [*rdir.glob('episode_*/steps.jsonl'), *rdir.glob('worker_*/episode_*/steps.jsonl')],
            key=lambda p: p.stat().st_mtime,
        )
        for ep_file in ep_files:
            ep = summarize_episode(ep_file)
            if ep is None:
                continue
            if ep['complete']:
                all_completed.append(ep)
            else:
                active_ep = ep

    target = int(entry.get('target_steps', 100000))
    pct = round(100.0 * steps_now / target, 2) if target > 0 else 0.0

    eta_min = None
    started_utc = entry.get('started_utc')
    if started_utc and steps_now > 0 and state == 'RUNNING' and steps_now < target:
        try:
            elapsed_s = (datetime.now(timezone.utc) - datetime.fromisoformat(started_utc)).total_seconds()
            if elapsed_s > 10:
                rate = steps_now / elapsed_s
                eta_min = round((target - steps_now) / rate / 60.0, 1) if rate > 0 else None
        except ValueError:
            pass

    current = window_stats(all_completed[-window:]) if all_completed else None
    previous = window_stats(all_completed[-2 * window : -window]) if len(all_completed) > window else None

    laya_advisory = None
    if router is not None and current is not None and current['episodes'] >= min_episodes:
        laya_advisory = classify_with_laya(job_id, current, previous, router)

    return {
        'job_id': job_id,
        'model_key': entry['model_key'],
        'state': state,
        'domain_id': entry.get('domain_id'),
        'steps': steps_now,
        'target_steps': target,
        'progress_pct': pct,
        'gradient_updates': updates_now,
        'completed_episodes': len(all_completed),
        'active_episode': active_ep if state == 'RUNNING' else None,
        'eta_minutes': eta_min,
        'current_window': current,
        'laya': laya_advisory,
    }


def load_laya_router(threads: int):
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        import torch
        from laya import Router
    except ImportError as exc:
        raise RuntimeError(
            'Laya is not installed in this Python interpreter. Run using:\n'
            f'  {DEFAULT_LAYA_PYTHON} rl_training/laya_monitor_suite.py ...'
        ) from exc
    torch.set_num_threads(threads)
    return Router(device='cpu')


def format_report(suite_dir: Path, status: dict, summaries: list[dict], min_episodes: int) -> str:
    now_local = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        f'================ LAYA LIVE MONITOR ({now_local}) ================',
        f'Suite : {suite_dir.name} | State: {status.get("state")} | Parallel: {status.get("max_parallel")}',
        '-' * 98,
        f"{'Job':<26} {'State':<9} {'Steps':>13} {'%':>6} {'Upd':>6} {'Eps':>4} {'Pass%':>6} {'Rew':>7} {'RMSE':>6} {'Az':>5} {'Laya Advisory'}",
        '-' * 98,
    ]
    for s in summaries:
        cur = s['current_window']
        pass_s = f"{cur['mission_pass_rate'] * 100:5.1f}%" if (cur and cur['mission_pass_rate'] is not None) else '  N/A'
        rew_s = f"{cur['mean_reward']:7.1f}" if (cur and cur['mean_reward'] is not None) else '    N/A'
        rmse_s = f"{cur['path_rmse_m'] * 100:5.1f}c" if (cur and cur['path_rmse_m'] is not None) else '   N/A'
        az_s = f"{cur['az_rms_m_s2']:5.2f}" if (cur and cur['az_rms_m_s2'] is not None) else '  N/A'
        if s['laya']:
            tag = 'OK' if s['laya']['matches_most_common_failure_group'] else 'DIFF'
            laya_s = f"{s['laya']['suggested_issue']} ({s['laya']['answer_confidence']:.2f}, {tag})"
        elif s['state'] == 'PENDING':
            laya_s = '(pending)'
        else:
            laya_s = f"waiting ({s['completed_episodes']}/{min_episodes} eps)"
        steps_s = f"{s['steps']}/{s['target_steps']}"
        lines.append(
            f"{s['job_id']:<26} {s['state']:<9} {steps_s:>13} {s['progress_pct']:5.1f}% "
            f"{s['gradient_updates']:6d} {s['completed_episodes']:4d} {pass_s:>6} {rew_s:>7} "
            f"{rmse_s:>6} {az_s:>5} {laya_s}"
        )
        if s['active_episode']:
            ae = s['active_episode']
            eta_str = f" | ETA ~{s['eta_minutes']} min" if s['eta_minutes'] is not None else ''
            lines.append(
                f"   └─ live: {ae['world']} | ep_steps={ae['steps']} | t={ae['sim_time_s']:.1f}s "
                f"| rew={ae['reward']:.1f} | progress={(ae['progress_fraction'] or 0)*100:.0f}%{eta_str}"
            )
        if cur and cur['per_world']:
            pw = ' | '.join(
                f"{w.replace('long_hall', 'hall').replace('.sdf', '')}: "
                f"pass={(v['mission_pass_rate'] or 0)*100:.0f}% rew={v['mean_reward']:.0f} ({v['episodes']}ep)"
                for w, v in cur['per_world'].items()
            )
            lines.append(f"   └─ terrains: {pw} | counts={cur['termination_counts']}")
    lines.append('=' * 98)
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-dir', type=Path, help='train_all_* directory (default: latest in rl_training/runs)')
    parser.add_argument('--window', type=int, default=20, help='Recent completed episodes per window (default: 20)')
    parser.add_argument('--min-episodes', type=int, default=3, help='Minimum completed episodes before running Laya (default: 3)')
    parser.add_argument('--watch', action='store_true', help='Continuously refresh progress and Laya advisories')
    parser.add_argument('--interval', type=float, default=60.0, help='Refresh interval in seconds for --watch (default: 60)')
    parser.add_argument('--threads', type=int, default=1, help='CPU threads for Laya (default: 1)')
    parser.add_argument('--preview', action='store_true', help='Numeric metrics only, skip loading Laya')
    parser.add_argument('--json', action='store_true', help='Print JSON instead of formatted table')
    parser.add_argument('--output', type=Path, help='Append each snapshot JSON line to this file')
    args = parser.parse_args(argv)

    suite_dir = args.suite_dir.expanduser().resolve() if args.suite_dir else find_latest_suite()
    if suite_dir is None or not (suite_dir / 'status.json').is_file():
        parser.error('No train_all_* suite with status.json found in rl_training/runs')

    router = None if args.preview else load_laya_router(args.threads)

    try:
        while True:
            status = json.loads((suite_dir / 'status.json').read_text(encoding='utf-8'))
            live_cfgs = active_train_configs()
            summaries = [
                inspect_job(jid, entry, window=args.window, min_episodes=args.min_episodes, router=router, live_configs=live_cfgs)
                for jid, entry in status.get('jobs', {}).items()
            ]
            snapshot = {
                'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                'suite_dir': str(suite_dir),
                'suite_state': status.get('state'),
                'jobs': summaries,
            }
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(snapshot, ensure_ascii=False) + '\n')
            if args.json:
                print(json.dumps(snapshot, ensure_ascii=False, indent=2), flush=True)
            else:
                print(format_report(suite_dir, status, summaries, args.min_episodes), flush=True)
            if not args.watch or status.get('state') in ('COMPLETE', 'FAILED', 'INTERRUPTED'):
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
