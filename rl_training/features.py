"""Features/reward in physical units, independent of ROS and the learner."""

from collections import deque
from math import asin, atan2, hypot, isfinite, sin, cos, pi

import numpy as np


class SensorWindowError(ValueError):
    """Không đủ dữ liệu nguồn để tính reward, không phải thất bại điều khiển."""


class TimedSamples:
    """Bộ đệm nguồn hữu hạn; tích phân causal ZOH, mỗi mẫu lọc đúng một lần.

    Mẫu tại t biểu diễn [t,t_next). Biên cửa sổ dùng mẫu trái, giữ tối đa
    max_gap; không ngoại suy qua mất dữ liệu dài. Không bình phương trung bình.
    """
    def __init__(self, max_gap, cutoff_hz=0., capacity=512, strict_duplicates=True, expected_period=None):
        if max_gap <= 0 or cutoff_hz < 0 or capacity < 2:
            raise ValueError('Invalid sensor window settings')
        self.max_gap = float(max_gap)
        self.tau = 1/(2*pi*cutoff_hz) if cutoff_hz else 0.
        self.queue = deque(maxlen=capacity)
        self.strict_duplicates = strict_duplicates
        self.expected_period = expected_period
        self.last_received = self.seed = self.end = None
        self.fault = None
        self.duplicates = self.revisions = self.dropped = 0

    def append(self, stamp, values, payload=None):
        values = np.asarray(values, dtype=float)
        if not isfinite(stamp) or values.ndim != 1 or not np.isfinite(values).all():
            self.fault = 'Nonfinite source timestamp/value'
            return
        if self.last_received is not None:
            old_t, old_v = self.last_received
            if stamp < old_t:
                self.fault = 'Source timestamp moved backwards'
                return
            if stamp == old_t:
                self.duplicates += 1
                if not np.array_equal(values, old_v):
                    self.revisions += 1
                    if self.strict_duplicates:
                        self.fault = 'Conflicting duplicate source sample'
                return
        if len(self.queue) == self.queue.maxlen:
            self.dropped += 1
        self.queue.append((float(stamp), values.copy(), payload or {}))
        self.last_received = (float(stamp), values.copy())

    def reset_boundary_sample(self, start):
        """Find a source sample for the start of an episode without consuming it."""
        seed = next((sample for sample in reversed(self.queue) if sample[0] <= start+1e-9), None)
        if seed is None:
            earliest = f'{self.queue[0][0]:.9f}s' if self.queue else 'none'
            raise SensorWindowError(f'No sample at or before reset {start:.9f}s; earliest={earliest}')
        age = start-seed[0]
        if age > self.max_gap+1e-9:
            raise SensorWindowError(f'Stale reset sample at {seed[0]:.9f}s for {start:.9f}s; '
                                    f'age={age:.9f}s exceeds {self.max_gap}s')
        return seed

    def reset(self, start):
        # Bỏ history/filter của startup; giữ duy nhất mẫu nguồn trái làm seed.
        seed = self.reset_boundary_sample(start)
        while self.queue and self.queue[0][0] <= seed[0]:
            self.queue.popleft()
        self.seed = (*seed, seed[1].copy())
        self.end = float(start)
        self.fault = None
        self.duplicates = self.revisions = self.dropped = 0

    def ready(self, end):
        if self.fault or self.dropped:
            raise SensorWindowError(self.fault or f'Buffer overflow: {self.dropped} samples lost')
        if self.last_received is None:
            return False
        age = end-self.last_received[0]
        return (-1e-9 <= age <= self.max_gap+1e-9 and
                (self.expected_period is None or age < self.expected_period-1e-9))

    def consume(self, start, end):
        if self.fault or self.dropped:
            raise SensorWindowError(self.fault or f'Buffer overflow: {self.dropped} samples lost')
        if self.seed is None or self.end is None or abs(start-self.end) > 1e-8 or end <= start:
            raise SensorWindowError('Invalid/noncontiguous sensor interval')
        previous_t, previous_raw, previous_payload, filtered = self.seed
        if start-previous_t > self.max_gap+1e-9:
            raise SensorWindowError('Stale left source sample')
        left = dict(stamp_s=previous_t, values=previous_raw.tolist(),
                    filtered=filtered.tolist(), **previous_payload)
        integral = np.zeros_like(filtered)
        cursor = float(start)
        samples = []
        while self.queue and self.queue[0][0] <= end+1e-9:
            stamp, raw, payload = self.queue.popleft()
            delta = stamp-previous_t
            if delta <= 0 or delta > self.max_gap+1e-9:
                raise SensorWindowError(f'Source gap {delta:.9f}s exceeds {self.max_gap}s')
            interval = min(stamp, end)-cursor
            if interval < -1e-9:
                raise SensorWindowError('Sensor sample predates consumed boundary')
            integral += filtered**2*max(0., interval)
            alpha = self.tau/(self.tau+delta) if self.tau else 0.
            filtered = alpha*filtered+(1-alpha)*raw
            samples.append(dict(stamp_s=stamp, values=raw.tolist(), filtered=filtered.tolist(), **payload))
            previous_t, previous_raw, previous_payload = stamp, raw, payload
            cursor = min(stamp, end)
        if end-previous_t > self.max_gap+1e-9:
            raise SensorWindowError(f'Missing right boundary coverage at {end:.9f}s')
        integral += filtered**2*(end-cursor)
        self.seed = (previous_t, previous_raw, previous_payload, filtered.copy())
        self.end = float(end)
        result = dict(start_sim_s=start, end_sim_s=end, covered_s=end-start,
            squared_integral=integral.tolist(), left_sample=left, samples=samples,
            duplicates=self.duplicates, revisions=self.revisions, dropped=self.dropped,
            integration='causal_zero_order_hold_bounded_by_source_gap', filter_tau_s=self.tau)
        self.duplicates = self.revisions = 0
        return result


def path_features(x, y, yaw, points):
    if len(points) < 2:
        raise ValueError('RL requires at least two reference points')
    nearest, prefix, best = None, 0.0, float('inf')
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        dx, dy = bx-ax, by-ay
        length = hypot(dx, dy)
        if length < 1e-9:
            continue
        t = np.clip(((x-ax)*dx+(y-ay)*dy)/(length*length), 0, 1)
        px, py = ax+t*dx, ay+t*dy
        distance = hypot(x-px, y-py)
        if distance < best:
            best = distance
            heading = atan2(dy, dx)
            signed = ((x-px)*(-dy)+(y-py)*dx)/length
            nearest = (signed, atan2(sin(yaw-heading), cos(yaw-heading)), prefix+t*length)
        prefix += length
    if nearest is None:
        raise ValueError('Reference contains only zero-length segments')
    return (*nearest, prefix-nearest[2])


def imu_features(acceleration, quaternion):
    x, y, z, w = quaternion
    norm = (x*x+y*y+z*z+w*w)**0.5
    if not isfinite(norm) or norm < 1e-6:
        raise ValueError('IMU orientation unavailable')
    x, y, z, w = (v/norm for v in quaternion)
    roll = atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = asin(np.clip(2*(w*y-z*x), -1, 1))
    gravity = 9.80665*np.array([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)])
    return np.asarray(acceleration)-gravity, roll, pitch


def calculate_reward(previous_progress, progress, cross_track, heading, acceleration,
                     action, previous_action, dt, outcome, weights, *, integrals=None):
    if weights.get('version') == 'integrated_tracking_vibration_v2':
        if integrals is None or abs(integrals['covered_s']-dt)>1e-8:
            raise SensorWindowError('Reward requires full source-time interval integrals')
        pose = np.asarray(integrals['pose_squared_s'], dtype=float)
        imu = np.asarray(integrals['imu_squared_s'], dtype=float)
        if (pose.shape != (2,) or imu.shape != (3,) or not np.isfinite(np.r_[pose,imu]).all()
                or np.any(np.r_[pose,imu]<0)):
            raise SensorWindowError('Invalid reward integrals')
        terms = {
            'progress': weights['progress']*float(np.clip(progress-previous_progress,-.25,.25)),
            'cross_track': -.5*weights['tracking']*float(pose[0])/weights['cross_track_ref_m']**2,
            'heading': -.5*weights['tracking']*float(pose[1])/weights['heading_ref_rad']**2,
            'vibration': -.5*weights['vibration']*float(
                imu[1]/weights['ay_ref_m_s2']**2+imu[2]/weights['az_ref_m_s2']**2),
            'effort': -weights['effort']*float(np.dot(action,action))*dt,
            'smoothness': -weights['smoothness']*float(np.sum((action-previous_action)**2)),
            'time': -weights['time']*dt,
            'terminal': weights['success'] if outcome=='SUCCEEDED' else weights['failure'] if outcome else 0.,
        }
        return sum(terms.values()), terms
    if weights.get('version') not in (None, 'legacy_v1'):
        raise ValueError('Unknown reward version')
    terms = {
        'progress': weights['progress']*float(np.clip(progress-previous_progress, -0.25, 0.25)),
        'cross_track': -weights['cross_track']*cross_track**2*dt,
        'heading': -weights['heading']*heading**2*dt,
        'vibration': -weights['vibration']*float(np.dot(acceleration, acceleration))*dt,
        'effort': -weights['effort']*float(np.dot(action, action))*dt,
        'smoothness': -weights['smoothness']*float(np.sum((action-previous_action)**2)),
        'time': -weights['time']*dt,
        'terminal': weights['success'] if outcome == 'SUCCEEDED' else
                    weights['failure'] if outcome else 0.0,
    }
    return sum(terms.values()), terms
