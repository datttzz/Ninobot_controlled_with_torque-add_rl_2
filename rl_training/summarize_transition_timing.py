#!/usr/bin/env python3
"""In thống kê timing từ log đã có; không mở ROS hoặc ghi báo cáo."""
import argparse
import json
import math
from pathlib import Path
import statistics


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(n=0, mean=None, p95=None, maximum=None)
    index = .95*(len(values)-1)
    low, high = math.floor(index), math.ceil(index)
    p95 = values[low]+(values[high]-values[low])*(index-low)
    return dict(n=len(values), mean=statistics.mean(values), p95=p95, maximum=values[-1])


def summarize(rows):
    elapsed = math.fsum(r['transition_elapsed_sim_s'] for r in rows)
    reward = math.fsum(r['reward_dt_s'] for r in rows)
    return dict(steps=len(rows), sum_transition_elapsed_sim_s=elapsed,
        sum_reward_dt_s=reward, reward_dt_over_transition=(reward/elapsed if elapsed else None),
        sum_unaccounted_reward_sim_s=math.fsum(r['unaccounted_reward_sim_s'] for r in rows),
        decision_gap_sim_s=distribution([r['decision_gap_sim_s'] for r in rows]),
        outside_step_wall_s=distribution([r['outside_step_wall_s'] for r in rows]))


def read_jsonl(path):
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line), f'{path}:{line_no}'
        except json.JSONDecodeError as exc:
            raise ValueError(f'JSON không hoàn chỉnh/hợp lệ tại {path}:{line_no}') from exc


def analyze(path, split_step=1000):
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob('episode_*/steps.jsonl'))
    run = path.parent.parent if path.is_file() else path
    rows, missing, invalid = [], [], []
    required = ('transition_elapsed_sim_s', 'reward_dt_s', 'unaccounted_reward_sim_s',
                'decision_gap_sim_s', 'outside_step_wall_s')
    for file in files:
        for row, source in read_jsonl(file):
            if not all(isinstance(row.get(k),(int,float)) and not isinstance(row[k],bool)
                       and math.isfinite(row[k]) for k in required):
                missing.append(source)
                continue
            row = dict(row, timing_source=source)
            rows.append(row)
            if row.get('transition_timing_valid') is not True:
                invalid.append(row)
    if not rows:
        raise ValueError('Không có timing hữu hạn; log cũ chưa chứa các trường này hoặc chưa có step hoàn tất.')
    result = dict(finite_timing_steps=len(rows), missing_or_nonfinite_steps=len(missing),
        invalid_clock_steps=len(invalid), all_finite_steps=summarize(rows),
        invalid_examples=[dict(source=r['timing_source'],status=r.get('transition_timing_status')) for r in invalid[:5]],
        notes=['Không trừ wall clock khỏi simulation clock. Hiệu âm được giữ nguyên.',
               'outside_step_wall gồm inference, callback/log I/O, optimizer và overhead; không phải thời gian optimizer riêng.'])
    if invalid:
        result['valid_clock_steps_only'] = summarize([r for r in rows if r.get('transition_timing_valid') is True])
    callbacks = {}
    for callback_path in sorted(run.glob('sac_step_timing*.jsonl')):
        for r, source in read_jsonl(callback_path):
            if r.get('env_index') != 0:
                raise ValueError('Script này chỉ đối chiếu môi trường đơn của repo.')
            key = (r.get('timing_episode_index'), r.get('timing_episode_step'))
            if None in key:
                continue
            if key in callbacks:
                raise ValueError('Khóa callback trùng: '+source)
            callbacks[key] = r
    if callbacks:
        before, after, unknown = [], [], []
        first = None
        for row in rows:
            r = callbacks.get((row.get('timing_episode_index'),row.get('timing_episode_step')))
            if r is None:
                unknown.append(row);continue
            observed, baseline = r['gradient_updates_completed_observed'], r['gradient_updates_at_training_start']
            if observed < baseline:
                raise ValueError('Bộ đếm update thấp hơn baseline callback.')
            if observed > baseline:
                after.append(row)
                first = r['num_timesteps'] if first is None else min(first,r['num_timesteps'])
            else:
                before.append(row)
        result.update(split_basis='callback: đã/chưa quan sát update mới hoàn tất so với đầu lần learn',
            first_observed_new_update_num_timesteps=first,
            before_first_observed_new_update=summarize(before),
            after_first_observed_new_update=summarize(after),
            unmatched_callback_steps=len(unknown))
        result['notes'].append('Callback ở sau env.step và trước update kế tiếp; update sau callback chưa nằm trong bộ đếm dòng đó. Mốc đầu tiên là mốc quan sát, không phải timestamp optimizer bắt đầu.')
    else:
        result.update(split_basis=f'XẤP XỈ: {split_step} dòng step đã log đầu và phần còn lại; không xác nhận gradient update',
            first_logged_steps=summarize(rows[:split_step]), remaining_logged_steps=summarize(rows[split_step:]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Thư mục Run: hoặc một episode_*/steps.jsonl')
    parser.add_argument('--split-step', type=int, default=1000,
                        help='Chỉ dùng khi thiếu callback; xấp xỉ theo số dòng đã log, không phải bộ đếm update')
    args = parser.parse_args()
    if args.split_step < 1:
        parser.error('--split-step phải >0')
    try:
        print(json.dumps(analyze(args.run,args.split_step),ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
