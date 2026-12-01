#!/usr/bin/env python3
"""Two-stage LADRC/LESO parameter sweep without modifying tracked config files."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import mean
import threading
import time
import yaml

from rl_training.eval_multi_terrain_ours import CONFIG, MAPS, ROOT, analyze_episode, run_cell

STAGE1_CANDIDATES = [
    ('wc35_wo70', 99.0, 35.0, 70.0),
    ('wc45_wo75', 99.0, 45.0, 75.0),
    ('wc45_wo100', 99.0, 45.0, 100.0),
    ('wc55_wo90', 99.0, 55.0, 90.0),
    ('wc55_wo120', 99.0, 55.0, 120.0),
    ('wc65_wo110', 99.0, 65.0, 110.0),
]

GAO_HERBST_CANDIDATES = [
    ('b99_wc62_wo186', 99.0, 62.0, 186.0),
    ('b99_wc74_wo222', 99.0, 74.0, 222.0),
    ('b99_wc88_wo264', 99.0, 88.0, 264.0),
    ('b99_wc74_wo296', 99.0, 74.0, 296.0),
    ('b112_wc84_wo252', 112.0, 84.0, 252.0),
    ('b112_wc98_wo294', 112.0, 98.0, 294.0),
    ('b125_wc94_wo282', 125.3, 94.0, 282.0),
    ('b125_wc112_wo336', 125.3, 112.0, 336.0),
]


def make_candidate_yaml(out_dir: Path, name: str, omega_c: float, omega_o: float, b0: float = 99.0, dist_lim: float = 1.5) -> Path:
    base_path = ROOT / 'rl_training/config/multi_terrain_075ms/effort_drive_adrc.yaml'
    data = yaml.safe_load(base_path.read_text(encoding='utf-8'))
    params = data['effort_drive']['ros__parameters']
    params['adrc_b0'] = float(b0)
    params['adrc_omega_c'] = float(omega_c)
    params['adrc_omega_o'] = float(omega_o)
    params['adrc_disturbance_limit'] = float(dist_lim)
    cfg_dir = out_dir / 'configs'
    cfg_dir.mkdir(parents=True, exist_ok=True)
    dst = cfg_dir / f'effort_drive_{name}.yaml'
    dst.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    return dst


def summarize_cell(run_dir: str, map_key: str, name: str, cfg_reward: dict) -> dict:
    files = sorted(Path(run_dir).glob('episode_*/steps.jsonl'))
    eps = [analyze_episode(f, cfg_reward, map_key, name) for f in files]
    return {
        'name': name,
        'map_key': map_key,
        'n': len(eps),
        'pass_pct': mean(e['mission_pass_pct'] for e in eps),
        'reward': mean(e['reward'] for e in eps),
        'rmse_cm': mean(e['amcl_rmse_cm'] for e in eps),
        'max_cm': mean(e['amcl_max_cm'] for e in eps),
        'ay_rms': mean(e['ay_rms'] for e in eps),
        'az_rms': mean(e['az_rms'] for e in eps),
        'slew_pct': mean(e['slew_pct'] for e in eps),
        'run_dir': run_dir,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['screen', 'gao_herbst', 'refine', 'validate'], default='screen')
    parser.add_argument('--candidates', nargs='*', help='Candidate specs name:wc:wo or name:b0:wc:wo')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--domain-id', type=int, default=88)
    parser.add_argument('--max-workers', type=int, default=2)
    parser.add_argument('--out-dir', default=None)
    args = parser.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.out_dir or (ROOT / f'rl_training/runs/ladrc_tune_{args.stage}_{ts}')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.candidates:
        cands = []
        for spec in args.candidates:
            parts = spec.split(':')
            if len(parts) == 3:
                name, wc, wo = parts
                cands.append((name, 99.0, float(wc), float(wo)))
            elif len(parts) == 4:
                name, b0, wc, wo = parts
                cands.append((name, float(b0), float(wc), float(wo)))
            else:
                raise ValueError(f'Invalid candidate spec: {spec}')
    elif args.stage == 'gao_herbst':
        cands = GAO_HERBST_CANDIDATES
    else:
        cands = STAGE1_CANDIDATES

    target_maps = [MAPS[0]] if args.stage in ('screen', 'gao_herbst', 'refine') else MAPS
    cfg_reward = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))['reward']

    jobs = []
    for map_key, map_label, map_yaml, world_sdf in target_maps:
        for name, b0, wc, wo in cands:
            cfg_path = make_candidate_yaml(out_dir, name, wc, wo, b0=b0)
            rel_cfg = str(cfg_path.relative_to(ROOT))
            jobs.append((map_key, map_yaml, world_sdf, name, b0, wc, wo, rel_cfg))

    slot_queue = list(range(max(1, args.max_workers)))
    slot_lock = threading.Lock()
    results = []

    def _worker(job):
        map_key, map_yaml, world_sdf, name, b0, wc, wo, rel_cfg = job
        with slot_lock:
            slot = slot_queue.pop(0)
        try:
            run_dir = run_cell(
                map_key, map_yaml, world_sdf, name, 'baseline', None,
                out_dir, args.episodes, args.seed, args.domain_id + slot,
                effort_drive_cfg=rel_cfg, numa_node=(slot % 2),
            )
            st = summarize_cell(run_dir, map_key, name, cfg_reward)
            st['b0'] = b0
            st['omega_c'] = wc
            st['omega_o'] = wo
            st['kp_eff'] = wc / b0
            return st
        finally:
            with slot_lock:
                slot_queue.append(slot)

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (r['map_key'], -r['pass_pct'], -r['reward']))
    (out_dir / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

    print(f'\n==================== LADRC TUNE ({args.stage.upper()}) ====================')
    print(f"{'Map':<12} {'Candidate':<18} {'b0':>6} {'wc':>6} {'wo':>6} {'Kp':>5} {'Pass%':>6} {'Reward':>8} {'RMSE':>7} {'Max':>7} {'Ay':>6} {'Az':>6} {'Slew%':>6}")
    for r in results:
        print(f"{r['map_key']:<12} {r['name']:<18} {r['b0']:6.1f} {r['omega_c']:6.1f} {r['omega_o']:6.1f} {r['kp_eff']:5.2f} "
              f"{r['pass_pct']:6.1f} {r['reward']:8.2f} {r['rmse_cm']:7.2f} {r['max_cm']:7.2f} "
              f"{r['ay_rms']:6.2f} {r['az_rms']:6.2f} {r['slew_pct']:6.1f}")
    print(f'\nSaved: {out_dir / "results.json"}', flush=True)


if __name__ == '__main__':
    main()
