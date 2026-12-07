"""Pure-NumPy SAC v3 actor inference, IMU preprocessing, and safety runner for Nino."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from math import asin, atan2, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt, tan
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

MODE_ADRC_SAC = 0.0
MODE_PURE_ADRC = 1.0
MODE_VELOCITY_PI = 2.0
MODE_ESTOP = 3.0


@dataclass(frozen=True)
class PolicyMetadata:
    """Training metadata embedded inside an exported actor .npz archive."""

    obs_dim: int = 87
    frame_dim: int = 29
    action_dim: int = 2
    history_steps: int = 3
    num_hidden_layers: int = 2
    hidden_activation: str = "relu"
    squash_output: bool = True
    action_low: tuple[float, ...] = (-1.0, -1.0)
    action_high: tuple[float, ...] = (1.0, 1.0)
    action_mode: str = "speed_diff_gated"
    min_speed_scale: float = 0.65
    diff_residual_limit: float = 0.25
    residual_limit: float = 0.25
    action_ema_alpha_speed: float = 0.35
    action_ema_alpha_diff: float = 0.75
    asymmetric_gate: dict[str, Any] = field(
        default_factory=lambda: {
            "norm": "l2",
            "roll_deadzone_deg": 0.5,
            "roll_scale_deg": 2.0,
            "gyro_x_deadzone_rad_s": 0.15,
            "gyro_x_scale_rad_s": 0.45,
            "cross_track_scale_m": 0.04,
            "delta_dead": 0.35,
            "delta_full": 1.0,
            "decay": 0.5,
        }
    )
    scaling: dict[str, float] = field(
        default_factory=lambda: {
            "max_path_deviation": 0.2,
            "heading_scale": pi,
            "roll_scale": 0.5,
            "pitch_scale": 0.5,
            "acc_scale": 10.0,
            "gyro_scale": 3.0,
            "speed_scale": 0.5,
            "yaw_rate_scale": 1.0,
            "wheel_vel_scale": 12.0,
            "base_torque_scale": 2.0,
            "residual_limit": 0.25,
            "eso_body_linear_scale": 2.5,
            "eso_body_yaw_scale": 2.0,
            "base_torque_limit": 2.0,
            "obs_clip": 10.0,
        }
    )
    include_remaining: bool = False
    include_eso_disturbance: bool = False
    include_body_eso_disturbance: bool = True
    include_body_vel_error: bool = True
    include_base_sat_ratio: bool = True
    use_filtered_imu_obs: bool = True
    sensor_cutoff_hz: float = 5.0
    imu_period_s: float = 0.02
    sensor_processing: dict[str, float] = field(
        default_factory=lambda: {
            "cutoff_hz": 5.0,
            "imu_max_gap_s": 0.03,
            "pose_max_gap_s": 0.06,
            "imu_period_s": 0.02,
        }
    )
    step_seconds: float = 0.05
    frame_obs_names: tuple[str, ...] = ()
    checkpoint_path: str = ""
    checkpoint_sha256: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PolicyMetadata:
        defaults = cls()
        scaling = dict(defaults.scaling)
        scaling.update({k: float(v) for k, v in (raw.get("scaling") or {}).items()})
        gate = dict(defaults.asymmetric_gate)
        gate.update(raw.get("asymmetric_gate") or {})
        sensor_proc = dict(defaults.sensor_processing)
        sensor_proc.update({k: float(v) for k, v in (raw.get("sensor_processing") or {}).items()})
        return cls(
            obs_dim=int(raw.get("obs_dim", defaults.obs_dim)),
            frame_dim=int(raw.get("frame_dim", defaults.frame_dim)),
            action_dim=int(raw.get("action_dim", defaults.action_dim)),
            history_steps=int(raw.get("history_steps", defaults.history_steps)),
            num_hidden_layers=int(raw.get("num_hidden_layers", defaults.num_hidden_layers)),
            hidden_activation=str(raw.get("hidden_activation", defaults.hidden_activation)),
            squash_output=bool(raw.get("squash_output", defaults.squash_output)),
            action_low=tuple(float(v) for v in raw.get("action_low", defaults.action_low)),
            action_high=tuple(float(v) for v in raw.get("action_high", defaults.action_high)),
            action_mode=str(raw.get("action_mode", defaults.action_mode)),
            min_speed_scale=float(raw.get("min_speed_scale", defaults.min_speed_scale)),
            diff_residual_limit=float(
                raw.get("diff_residual_limit", defaults.diff_residual_limit)
            ),
            residual_limit=float(raw.get("residual_limit", defaults.residual_limit)),
            action_ema_alpha_speed=float(
                raw.get("action_ema_alpha_speed", defaults.action_ema_alpha_speed)
            ),
            action_ema_alpha_diff=float(
                raw.get("action_ema_alpha_diff", defaults.action_ema_alpha_diff)
            ),
            asymmetric_gate=gate,
            scaling=scaling,
            include_remaining=bool(raw.get("include_remaining", defaults.include_remaining)),
            include_eso_disturbance=bool(
                raw.get("include_eso_disturbance", defaults.include_eso_disturbance)
            ),
            include_body_eso_disturbance=bool(
                raw.get("include_body_eso_disturbance", defaults.include_body_eso_disturbance)
            ),
            include_body_vel_error=bool(
                raw.get("include_body_vel_error", defaults.include_body_vel_error)
            ),
            include_base_sat_ratio=bool(
                raw.get("include_base_sat_ratio", defaults.include_base_sat_ratio)
            ),
            use_filtered_imu_obs=bool(
                raw.get("use_filtered_imu_obs", defaults.use_filtered_imu_obs)
            ),
            sensor_cutoff_hz=float(raw.get("sensor_cutoff_hz", sensor_proc["cutoff_hz"])),
            imu_period_s=float(raw.get("imu_period_s", sensor_proc["imu_period_s"])),
            sensor_processing=sensor_proc,
            step_seconds=float(raw.get("step_seconds", defaults.step_seconds)),
            frame_obs_names=tuple(raw.get("frame_obs_names") or ()),
            checkpoint_path=str(raw.get("checkpoint_path", "")),
            checkpoint_sha256=str(raw.get("checkpoint_sha256", "")),
        )


def _apply_activation(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "tanh":
        return np.tanh(x)
    if activation == "elu":
        return np.where(x > 0.0, x, np.expm1(x))
    if activation == "silu":
        return x / (1.0 + np.exp(-x))
    raise ValueError(f"Unsupported activation: {activation}")


class NumpySACActor:
    """Deterministic SAC MLP actor executing in pure NumPy (<0.05 ms per step)."""

    def __init__(
        self,
        hidden_layers: Sequence[tuple[np.ndarray, np.ndarray]],
        mu_weight: np.ndarray,
        mu_bias: np.ndarray,
        metadata: PolicyMetadata,
    ) -> None:
        if not hidden_layers:
            raise ValueError("NumpySACActor requires at least one hidden layer")
        self.metadata = metadata
        # Pre-transpose as contiguous float64 for fast, deterministic dot products.
        self._hidden = [
            (
                np.ascontiguousarray(np.asarray(weight, dtype=np.float64).T),
                np.ascontiguousarray(np.asarray(bias, dtype=np.float64)),
            )
            for weight, bias in hidden_layers
        ]
        self._mu_w_t = np.ascontiguousarray(np.asarray(mu_weight, dtype=np.float64).T)
        self._mu_b = np.ascontiguousarray(np.asarray(mu_bias, dtype=np.float64))
        self._action_low = np.asarray(metadata.action_low, dtype=np.float64)
        self._action_high = np.asarray(metadata.action_high, dtype=np.float64)
        self._action_span = self._action_high - self._action_low
        self._activation = metadata.hidden_activation
        self._squash = metadata.squash_output
        self.obs_dim = int(self._hidden[0][0].shape[0])
        self.action_dim = int(self._mu_b.shape[0])

    @classmethod
    def from_npz(cls, path: str | Path) -> NumpySACActor:
        archive_path = Path(path)
        if not archive_path.is_file():
            raise FileNotFoundError(f"Actor archive not found: {archive_path}")
        with np.load(str(archive_path), allow_pickle=False) as data:
            raw_meta = json.loads(str(data["metadata_json"].item()))
            metadata = PolicyMetadata.from_dict(raw_meta)
            hidden_layers = [
                (data[f"layer_{i}_weight"], data[f"layer_{i}_bias"])
                for i in range(metadata.num_hidden_layers)
            ]
            mu_weight = data["mu_weight"]
            mu_bias = data["mu_bias"]
        return cls(hidden_layers, mu_weight, mu_bias, metadata)

    def predict(self, obs: np.ndarray | Sequence[float]) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if x.ndim == 1:
            if x.shape[0] != self.obs_dim:
                raise ValueError(f"Expected obs shape ({self.obs_dim},), got {x.shape}")
        elif x.ndim == 2:
            if x.shape[1] != self.obs_dim:
                raise ValueError(f"Expected obs shape (N, {self.obs_dim}), got {x.shape}")
        else:
            raise ValueError(f"Expected 1D or 2D observation, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("Observation contains non-finite values")
        for weight_t, bias in self._hidden:
            x = _apply_activation(x @ weight_t + bias, self._activation)
        mean_action = x @ self._mu_w_t + self._mu_b
        if self._squash:
            squashed = np.tanh(mean_action)
            action = self._action_low + 0.5 * (squashed + 1.0) * self._action_span
        else:
            action = np.clip(mean_action, self._action_low, self._action_high)
        return action.astype(np.float32)


NumpySacActor = NumpySACActor


def _rpy_deg_to_matrix_and_quat(
    rpy_deg: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    roll = radians(float(rpy_deg[0]))
    pitch = radians(float(rpy_deg[1]))
    yaw = radians(float(rpy_deg[2]))
    cr, sr = cos(roll), sin(roll)
    cp, sp = cos(pitch), sin(pitch)
    cy, sy = cos(yaw), sin(yaw)
    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll) mapping imu_link vectors into base_link.
    rot = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    chr_, shr = cos(hr), sin(hr)
    chp, shp = cos(hp), sin(hp)
    chy, shy = cos(hy), sin(hy)
    qx = shr * chp * chy - chr_ * shp * shy
    qy = chr_ * shp * chy + shr * chp * shy
    qz = chr_ * chp * shy - shr * shp * chy
    qw = chr_ * chp * chy + shr * shp * shy
    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return rot, quat


def _quat_multiply_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def rotate_imu_to_base(
    accel: Sequence[float] | np.ndarray,
    gyro: Sequence[float] | np.ndarray,
    quat_xyzw: Sequence[float] | np.ndarray,
    rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform IMU accel, gyro, and orientation quaternion from imu_link to base_link.

    rpy_deg specifies the static ZYX Euler mounting rotation R_{base<-imu} in degrees.
    """
    accel_arr = np.asarray(accel, dtype=np.float64)
    gyro_arr = np.asarray(gyro, dtype=np.float64)
    quat_arr = np.asarray(quat_xyzw, dtype=np.float64)
    if accel_arr.shape != (3,) or gyro_arr.shape != (3,) or quat_arr.shape != (4,):
        raise ValueError("Expected accel(3), gyro(3), quat_xyzw(4)")
    if not (np.all(np.isfinite(accel_arr)) and np.all(np.isfinite(gyro_arr)) and np.all(np.isfinite(quat_arr))):
        raise ValueError("Non-finite IMU input")
    q_norm = float(np.linalg.norm(quat_arr))
    if not isfinite(q_norm) or q_norm < 1e-6:
        raise ValueError("IMU orientation unavailable")
    quat_unit = quat_arr / q_norm

    r_deg = (float(rpy_deg[0]), float(rpy_deg[1]), float(rpy_deg[2]))
    if r_deg == (0.0, 0.0, 0.0):
        return accel_arr.copy(), gyro_arr.copy(), quat_unit

    rot_b_from_i, q_b_from_i = _rpy_deg_to_matrix_and_quat(r_deg)
    accel_base = rot_b_from_i @ accel_arr
    gyro_base = rot_b_from_i @ gyro_arr
    # R_{W<-B} = R_{W<-I} @ R_{B<-I}^T  =>  q_{W<-B} = q_{W<-I} * conj(q_{B<-I})
    q_i_from_b = np.array([-q_b_from_i[0], -q_b_from_i[1], -q_b_from_i[2], q_b_from_i[3]], dtype=np.float64)
    quat_base = _quat_multiply_xyzw(quat_unit, q_i_from_b)
    quat_base /= float(np.linalg.norm(quat_base))
    return accel_base, gyro_base, quat_base


def imu_features(
    acceleration: Sequence[float] | np.ndarray,
    quaternion: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Remove gravity from specific force and return (linear_accel, roll_rad, pitch_rad)."""
    x, y, z, w = (float(v) for v in quaternion)
    norm = (x * x + y * y + z * z + w * w) ** 0.5
    if not isfinite(norm) or norm < 1e-6:
        raise ValueError("IMU orientation unavailable")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    roll = atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    gravity = 9.80665 * np.array(
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        dtype=np.float64,
    )
    return np.asarray(acceleration, dtype=np.float64) - gravity, roll, pitch


def process_imu_sample(
    accel: Sequence[float] | np.ndarray,
    gyro: Sequence[float] | np.ndarray,
    quat_xyzw: Sequence[float] | np.ndarray,
    rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Rotate IMU sample into base_link and return (gravity_removed_accel, gyro_base, roll, pitch)."""
    acc_b, gyro_b, quat_b = rotate_imu_to_base(accel, gyro, quat_xyzw, rpy_deg)
    lin_acc, roll, pitch = imu_features(acc_b, quat_b)
    return lin_acc, gyro_b, roll, pitch


class CausalFirstOrderLPF:
    """Exact 1st-order causal RC low-pass filter matching rl_training/features.py TimedSamples.

    tau = 1 / (2 * pi * cutoff_hz)
    alpha = tau / (tau + dt)
    y[k] = alpha * y[k-1] + (1 - alpha) * x[k]
    """

    def __init__(self, cutoff_hz: float = 5.0, default_dt: float = 0.02) -> None:
        if not isfinite(cutoff_hz) or cutoff_hz < 0.0:
            raise ValueError("cutoff_hz must be finite and non-negative")
        if not isfinite(default_dt) or default_dt <= 0.0:
            raise ValueError("default_dt must be finite and positive")
        self.cutoff_hz = float(cutoff_hz)
        self.tau = 1.0 / (2.0 * pi * self.cutoff_hz) if self.cutoff_hz > 0.0 else 0.0
        self.default_dt = float(default_dt)
        self._state: np.ndarray | None = None
        self._last_stamp: float | None = None

    def reset(self) -> None:
        self._state = None
        self._last_stamp = None

    @property
    def value(self) -> np.ndarray | None:
        return None if self._state is None else self._state.copy()

    def update(
        self,
        sample: Sequence[float] | np.ndarray,
        *,
        dt: float | None = None,
        stamp_s: float | None = None,
    ) -> np.ndarray:
        raw = np.asarray(sample, dtype=np.float64)
        if not np.all(np.isfinite(raw)):
            raise ValueError("Non-finite sample passed to CausalFirstOrderLPF")
        if self._state is None:
            self._state = raw.copy()
            self._last_stamp = stamp_s
            return self._state.copy()
        if stamp_s is not None and self._last_stamp is not None:
            delta = float(stamp_s) - self._last_stamp
            self._last_stamp = float(stamp_s)
            if delta <= 0.0:
                return self._state.copy()
        else:
            delta = self.default_dt if dt is None else float(dt)
            if stamp_s is not None:
                self._last_stamp = float(stamp_s)
        if delta <= 0.0:
            return self._state.copy()
        alpha = self.tau / (self.tau + delta) if self.tau > 0.0 else 0.0
        self._state = alpha * self._state + (1.0 - alpha) * raw
        return self._state.copy()


class SecondOrderButterworthLPF:
    """Pure-NumPy 2nd-order Butterworth IIR low-pass filter (bilinear transform, DF2T)."""

    def __init__(self, cutoff_hz: float = 5.0, sample_rate_hz: float = 50.0) -> None:
        if not isfinite(cutoff_hz) or cutoff_hz <= 0.0:
            raise ValueError("cutoff_hz must be finite and positive")
        if not isfinite(sample_rate_hz) or sample_rate_hz <= 2.0 * cutoff_hz:
            raise ValueError("sample_rate_hz must exceed 2 * cutoff_hz (Nyquist)")
        self.cutoff_hz = float(cutoff_hz)
        self.sample_rate_hz = float(sample_rate_hz)
        k = tan(pi * self.cutoff_hz / self.sample_rate_hz)
        k2 = k * k
        sqrt2_k = sqrt(2.0) * k
        norm = 1.0 / (1.0 + sqrt2_k + k2)
        self.b0 = k2 * norm
        self.b1 = 2.0 * self.b0
        self.b2 = self.b0
        self.a1 = 2.0 * (k2 - 1.0) * norm
        self.a2 = (1.0 - sqrt2_k + k2) * norm
        self._z1: np.ndarray | None = None
        self._z2: np.ndarray | None = None
        self._last: np.ndarray | None = None

    def reset(self) -> None:
        self._z1 = None
        self._z2 = None
        self._last = None

    @property
    def value(self) -> np.ndarray | None:
        return None if self._last is None else self._last.copy()

    def update(
        self,
        sample: Sequence[float] | np.ndarray,
        *,
        dt: float | None = None,
        stamp_s: float | None = None,
    ) -> np.ndarray:
        del dt, stamp_s
        x = np.asarray(sample, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite sample passed to SecondOrderButterworthLPF")
        if self._z1 is None:
            # Initialize delay states to exact DC steady state for x so step response has zero startup spike.
            self._z2 = (self.b2 - self.a2) * x
            self._z1 = (self.b1 - self.a1) * x + self._z2
            self._last = x.copy()
            return self._last.copy()
        y = self.b0 * x + self._z1
        self._z1 = self.b1 * x - self.a1 * y + self._z2
        self._z2 = self.b2 * x - self.a2 * y
        self._last = y.copy()
        return y.copy()


LowPass2ndOrder = SecondOrderButterworthLPF


class AsymmetricGate:
    """Soft IMU/cross-track asymmetry gate matching rl_training/features.py identically."""

    def __init__(
        self,
        roll_deadzone_deg: float = 0.5,
        roll_scale_deg: float = 1.5,
        gyro_x_deadzone_rad_s: float = 0.15,
        gyro_x_scale_rad_s: float = 0.35,
        decay: float = 0.5,
        norm: str = "linf",
        delta_dead: float = 0.25,
        delta_full: float = 1.0,
        cross_track_scale_m: float | None = None,
    ) -> None:
        if (
            roll_deadzone_deg < 0
            or roll_scale_deg <= 0
            or gyro_x_deadzone_rad_s < 0
            or gyro_x_scale_rad_s <= 0
            or not 0.0 <= decay < 1.0
            or norm not in ("linf", "l2")
            or delta_dead < 0
            or delta_full <= delta_dead
            or (
                cross_track_scale_m is not None
                and (not isfinite(float(cross_track_scale_m)) or float(cross_track_scale_m) <= 0.0)
            )
        ):
            raise ValueError("Invalid AsymmetricGate parameters")
        self.roll_deadzone = float(roll_deadzone_deg) * pi / 180.0
        self.roll_scale = float(roll_scale_deg) * pi / 180.0
        self.gyro_x_deadzone = float(gyro_x_deadzone_rad_s)
        self.gyro_x_scale = float(gyro_x_scale_rad_s)
        self.cross_track_scale = None if cross_track_scale_m is None else float(cross_track_scale_m)
        self.decay = float(decay)
        self.norm = str(norm)
        self.delta_dead = float(delta_dead)
        self.delta_full = float(delta_full)
        self.value = 0.0

    def reset(self) -> None:
        self.value = 0.0

    def peek(self, roll_rad: float, gyro_x_rad_s: float, cross_track_m: float = 0.0) -> float:
        if self.norm == "l2":
            rx = float(roll_rad) / self.roll_scale
            gx = float(gyro_x_rad_s) / self.gyro_x_scale
            if self.cross_track_scale is not None:
                ey = float(cross_track_m) / self.cross_track_scale
                e_asym = sqrt(rx * rx + gx * gx + ey * ey)
            else:
                e_asym = hypot(rx, gx)
            raw = float(np.clip((e_asym - self.delta_dead) / (self.delta_full - self.delta_dead), 0.0, 1.0))
        else:
            s_roll = max(0.0, (abs(float(roll_rad)) - self.roll_deadzone) / self.roll_scale)
            s_gx = max(0.0, (abs(float(gyro_x_rad_s)) - self.gyro_x_deadzone) / self.gyro_x_scale)
            if self.cross_track_scale is not None:
                s_ey = abs(float(cross_track_m)) / self.cross_track_scale
                raw = min(1.0, max(s_roll, s_gx, s_ey))
            else:
                raw = min(1.0, max(s_roll, s_gx))
        return max(raw, self.decay * self.value)

    def commit(self, value: float) -> float:
        self.value = float(np.clip(value, 0.0, 1.0))
        return self.value


class ObservationHistory:
    """Idempotent fixed-length frame stack matching rl_training/features.py identically."""

    def __init__(self, frame_dim: int, steps: int = 1) -> None:
        if not isinstance(steps, int) or steps < 1 or frame_dim < 1:
            raise ValueError("ObservationHistory requires positive integer frame_dim and steps")
        self.frame_dim = int(frame_dim)
        self.steps = int(steps)
        self.buffer: deque[np.ndarray] = deque(maxlen=self.steps)

    def reset(self) -> None:
        self.buffer.clear()

    def peek(self, frame: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.shape != (self.frame_dim,):
            raise ValueError(f"Expected frame shape ({self.frame_dim},), got {arr.shape}")
        if self.steps == 1:
            return arr.copy()
        if not self.buffer:
            frames = [arr] * self.steps
        else:
            frames = list(self.buffer)[-(self.steps - 1) :] + [arr]
            if len(frames) < self.steps:
                frames = [frames[0]] * (self.steps - len(frames)) + frames
        return np.concatenate(frames, axis=0).astype(np.float32, copy=False)

    def commit(self, frame: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32).copy()
        if arr.shape != (self.frame_dim,):
            raise ValueError(f"Expected frame shape ({self.frame_dim},), got {arr.shape}")
        if not self.buffer:
            for _ in range(self.steps):
                self.buffer.append(arr.copy())
        else:
            self.buffer.append(arr)
        return self.peek(arr)


def decode_speed_diff_residual(
    action: Sequence[float] | np.ndarray,
    gate: float,
    min_speed_scale: float,
    diff_limit: float,
    total_limit: float,
) -> tuple[np.ndarray, float, float]:
    """Map [a_speed, a_diff] in [-1, 1]^2 to bounded [-diff, +diff] (N.m) and speed_scale."""
    min_sc = float(min_speed_scale)
    d_lim = float(diff_limit)
    t_lim = float(total_limit)
    if (
        not isfinite(min_sc)
        or not 0.0 < min_sc <= 1.0
        or not isfinite(d_lim)
        or d_lim < 0.0
        or not isfinite(t_lim)
        or t_lim <= 0.0
    ):
        raise ValueError("Invalid decode_speed_diff_residual limits")
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    g = float(np.clip(gate, 0.0, 1.0))
    speed_scale = float(np.clip(1.0 - max(0.0, -float(a[0])) * (1.0 - min_sc), min_sc, 1.0))
    diff = g * float(a[1]) * d_lim
    left = float(np.clip(-diff, -t_lim, t_lim))
    right = float(np.clip(diff, -t_lim, t_lim))
    return np.array([left, right], dtype=np.float64), speed_scale, diff


def compute_path_features(
    x: float,
    y: float,
    yaw: float,
    points: Sequence[tuple[float, float]],
) -> tuple[float, float, float, float]:
    """Return (signed_cross_track, heading_error, progress, remaining) along polyline."""
    if len(points) < 2:
        raise ValueError("RL requires at least two reference points")
    nearest = None
    prefix = 0.0
    best = float("inf")
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        dx, dy = bx - ax, by - ay
        length = hypot(dx, dy)
        if length < 1e-9:
            continue
        t = float(np.clip(((x - ax) * dx + (y - ay) * dy) / (length * length), 0.0, 1.0))
        px, py = ax + t * dx, ay + t * dy
        distance = hypot(x - px, y - py)
        if distance < best:
            best = distance
            heading = atan2(dy, dx)
            signed = ((x - px) * (-dy) + (y - py) * dx) / length
            nearest = (signed, atan2(sin(yaw - heading), cos(yaw - heading)), prefix + t * length)
        prefix += length
    if nearest is None:
        raise ValueError("Reference contains only zero-length segments")
    return (*nearest, prefix - nearest[2])


path_features = compute_path_features


def build_opt1_frame_obs(
    *,
    cross_track: float,
    heading_error: float,
    roll: float,
    pitch: float,
    obs_acceleration: Sequence[float] | np.ndarray,
    gyro: Sequence[float] | np.ndarray,
    v_meas: float,
    omega_meas: float,
    cmd_linear_x: float,
    cmd_angular_z: float,
    wheel_vel_left: float,
    wheel_vel_right: float,
    tau_base_left: float,
    tau_base_right: float,
    last_action: Sequence[float] | np.ndarray,
    tau_res_left: float,
    tau_res_right: float,
    asymmetric_gate_val: float | None = None,
    eso_dist_torque_linear: float = 0.0,
    eso_dist_torque_yaw: float = 0.0,
    vel_err_v: float | None = None,
    vel_err_omega: float | None = None,
    base_sat_left: float | None = None,
    base_sat_right: float | None = None,
    remaining: float = 0.0,
    metadata: PolicyMetadata | None = None,
) -> np.ndarray:
    """Build the single-frame observation vector matching rl_training/ros_env.py bit-for-bit."""
    meta = PolicyMetadata() if metadata is None else metadata
    sc = meta.scaling
    acc = np.asarray(obs_acceleration, dtype=np.float64)
    gyr = np.asarray(gyro, dtype=np.float64)
    prev_act = np.asarray(last_action, dtype=np.float64)
    if acc.shape != (3,) or gyr.shape != (3,) or prev_act.shape != (2,):
        raise ValueError("Expected obs_acceleration(3), gyro(3), last_action(2)")

    obs_values: list[float] = [
        float(cross_track) / sc["max_path_deviation"],
        float(heading_error) / sc["heading_scale"],
    ]
    if meta.include_remaining:
        obs_values.append(float(remaining) / 10.0)
    obs_values.extend([
        float(roll) / sc["roll_scale"],
        float(pitch) / sc["pitch_scale"],
        float(acc[0]) / sc["acc_scale"],
        float(acc[1]) / sc["acc_scale"],
        float(acc[2]) / sc["acc_scale"],
        float(gyr[0]) / sc["gyro_scale"],
        float(gyr[1]) / sc["gyro_scale"],
        float(gyr[2]) / sc["gyro_scale"],
        float(v_meas) / sc["speed_scale"],
        float(omega_meas) / sc["yaw_rate_scale"],
        float(cmd_linear_x) / sc["speed_scale"],
        float(cmd_angular_z) / sc["yaw_rate_scale"],
        float(wheel_vel_left) / sc["wheel_vel_scale"],
        float(wheel_vel_right) / sc["wheel_vel_scale"],
        float(tau_base_left) / sc["base_torque_scale"],
        float(tau_base_right) / sc["base_torque_scale"],
        float(prev_act[0]),
        float(prev_act[1]),
        float(tau_res_left) / sc["residual_limit"],
        float(tau_res_right) / sc["residual_limit"],
    ])
    if meta.action_mode in ("common_diff_gated", "speed_diff_gated"):
        if asymmetric_gate_val is None:
            raise ValueError("asymmetric_gate_val is required for gated action modes")
        obs_values.append(float(asymmetric_gate_val))
    if meta.include_body_eso_disturbance:
        obs_values.extend([
            float(eso_dist_torque_linear) / sc["eso_body_linear_scale"],
            float(eso_dist_torque_yaw) / sc["eso_body_yaw_scale"],
        ])
    if meta.include_body_vel_error:
        err_v = (float(cmd_linear_x) - float(v_meas)) if vel_err_v is None else float(vel_err_v)
        err_w = (float(cmd_angular_z) - float(omega_meas)) if vel_err_omega is None else float(vel_err_omega)
        obs_values.extend([
            err_v / sc["speed_scale"],
            err_w / sc["yaw_rate_scale"],
        ])
    if meta.include_base_sat_ratio:
        base_limit = sc["base_torque_limit"]
        sat_l = abs(float(tau_base_left)) / base_limit if base_sat_left is None else float(base_sat_left)
        sat_r = abs(float(tau_base_right)) / base_limit if base_sat_right is None else float(base_sat_right)
        obs_values.extend([sat_l, sat_r])
    return np.array(obs_values, dtype=np.float32)


build_frame_observation = build_opt1_frame_obs


@dataclass
class SafetyConfig:
    """Real-robot runtime safety, kinematics, and progressive ramp-up settings."""

    wheel_radius: float = 0.060
    wheel_separation: float = 0.345
    dry_run: bool = True
    residual_gain_scale: float = 0.3
    ctrl_mode: int = 0
    enable_speed_scale: bool = True
    imu_to_base_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_filter_type: str = "first_order"
    sensor_timeout_s: float = 0.15
    cmd_vel_timeout_s: float = 0.50
    stop_speed_threshold: float = 0.05
    max_tilt_deg: float = 25.0
    allow_teleop_without_plan: bool = True


@dataclass
class PolicyStepOutput:
    """Complete control output and diagnostic telemetry for one 20 Hz tick."""

    rl_action: tuple[float, float, float, float]
    dry_run: bool
    watchdog_ok: bool
    watchdog_reason: str
    mode_cmd: float
    raw_speed_scale: float
    raw_diff_nm: float
    applied_speed_scale: float
    applied_res: tuple[float, float]
    gate: float
    roll_deg: float
    pitch_deg: float
    cross_track_cm: float
    heading_error_deg: float
    nav_path_active: bool
    stop_deadband_active: bool
    tilt_estop: bool
    inference_ms: float

    def to_status_dict(self, motor_status_byte: int | None = None) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "watchdog_ok": self.watchdog_ok,
            "watchdog_reason": self.watchdog_reason,
            "mode_cmd": self.mode_cmd,
            "raw_speed_scale": self.raw_speed_scale,
            "raw_diff_nm": self.raw_diff_nm,
            "applied_speed_scale": self.applied_speed_scale,
            "applied_res": [self.applied_res[0], self.applied_res[1]],
            "gate": self.gate,
            "roll_deg": self.roll_deg,
            "pitch_deg": self.pitch_deg,
            "cross_track_cm": self.cross_track_cm,
            "heading_error_deg": self.heading_error_deg,
            "nav_path_active": self.nav_path_active,
            "stop_deadband_active": self.stop_deadband_active,
            "tilt_estop": self.tilt_estop,
            "motor_status_byte": motor_status_byte,
            "inference_ms": self.inference_ms,
        }


class SACResidualController:
    """Pure-Python 20 Hz SAC residual controller with watchdog, Shadow Mode, and tilt E-stop."""

    def __init__(self, actor: NumpySACActor, safety: SafetyConfig | None = None) -> None:
        self.actor = actor
        self.meta = actor.metadata
        self.safety = SafetyConfig() if safety is None else safety
        self._validate_safety(self.safety)

        if self.safety.imu_filter_type == "butterworth2":
            sample_hz = 1.0 / max(self.meta.imu_period_s, 1e-4)
            self.imu_lpf: CausalFirstOrderLPF | SecondOrderButterworthLPF = SecondOrderButterworthLPF(
                cutoff_hz=self.meta.sensor_cutoff_hz,
                sample_rate_hz=sample_hz,
            )
        else:
            self.imu_lpf = CausalFirstOrderLPF(
                cutoff_hz=self.meta.sensor_cutoff_hz,
                default_dt=self.meta.imu_period_s,
            )
        gate_cfg = self.meta.asymmetric_gate
        self.asymmetric_gate = AsymmetricGate(
            roll_deadzone_deg=gate_cfg.get("roll_deadzone_deg", 0.5),
            roll_scale_deg=gate_cfg.get("roll_scale_deg", 2.0),
            gyro_x_deadzone_rad_s=gate_cfg.get("gyro_x_deadzone_rad_s", 0.15),
            gyro_x_scale_rad_s=gate_cfg.get("gyro_x_scale_rad_s", 0.45),
            decay=gate_cfg.get("decay", 0.5),
            norm=gate_cfg.get("norm", "l2"),
            delta_dead=gate_cfg.get("delta_dead", 0.35),
            delta_full=gate_cfg.get("delta_full", 1.0),
            cross_track_scale_m=gate_cfg.get("cross_track_scale_m", 0.04),
        )
        self.obs_history = ObservationHistory(
            frame_dim=self.meta.frame_dim,
            steps=self.meta.history_steps,
        )
        self.ema_alphas = np.array(
            [self.meta.action_ema_alpha_speed, self.meta.action_ema_alpha_diff],
            dtype=np.float32,
        )
        self.last_action = np.zeros(2, dtype=np.float32)
        self.shadow_last_action = np.zeros(2, dtype=np.float32)
        self.last_stacked_obs: np.ndarray | None = None

        self._latest_imu: tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float] | None = None
        self._imu_fault: str | None = None

    @staticmethod
    def _validate_safety(cfg: SafetyConfig) -> None:
        if not isfinite(cfg.wheel_radius) or cfg.wheel_radius <= 0.0:
            raise ValueError("wheel_radius must be finite and positive")
        if not isfinite(cfg.wheel_separation) or cfg.wheel_separation <= 0.0:
            raise ValueError("wheel_separation must be finite and positive")
        if not isfinite(cfg.residual_gain_scale) or not 0.0 <= cfg.residual_gain_scale <= 1.0:
            raise ValueError("residual_gain_scale must be in [0.0, 1.0]")
        if int(cfg.ctrl_mode) not in (0, 1, 2, 3):
            raise ValueError("ctrl_mode must be in {0, 1, 2, 3}")
        if cfg.imu_filter_type not in ("first_order", "butterworth2"):
            raise ValueError("imu_filter_type must be 'first_order' or 'butterworth2'")
        if not isfinite(cfg.sensor_timeout_s) or cfg.sensor_timeout_s <= 0.0:
            raise ValueError("sensor_timeout_s must be finite and positive")
        if not isfinite(cfg.stop_speed_threshold) or cfg.stop_speed_threshold < 0.0:
            raise ValueError("stop_speed_threshold must be finite and non-negative")
        if not isfinite(cfg.max_tilt_deg) or cfg.max_tilt_deg <= 0.0:
            raise ValueError("max_tilt_deg must be finite and positive")

    def reset_control_state(self) -> None:
        self.last_action = np.zeros(2, dtype=np.float32)
        self.shadow_last_action = np.zeros(2, dtype=np.float32)
        self.asymmetric_gate.reset()
        self.obs_history.reset()

    def update_imu(
        self,
        accel: Sequence[float] | np.ndarray,
        gyro: Sequence[float] | np.ndarray,
        quat_xyzw: Sequence[float] | np.ndarray,
        *,
        stamp_s: float | None = None,
        received_monotonic_s: float,
    ) -> None:
        """Process one 50 Hz IMU sample into base_link frame and update the 5 Hz LPF."""
        try:
            lin_acc, gyro_b, roll, pitch = process_imu_sample(
                accel, gyro, quat_xyzw, self.safety.imu_to_base_rpy_deg
            )
            filtered_acc = self.imu_lpf.update(lin_acc, stamp_s=stamp_s)
        except ValueError as exc:
            self._imu_fault = str(exc)
            self._latest_imu = None
            self.imu_lpf.reset()
            return
        self._imu_fault = None
        self._latest_imu = (
            lin_acc,
            filtered_acc,
            gyro_b,
            roll,
            pitch,
            float(received_monotonic_s),
        )

    def _safe_output(
        self,
        *,
        mode_cmd: float,
        watchdog_ok: bool,
        reason: str,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        cross_track_cm: float = 0.0,
        heading_error_deg: float = 0.0,
        nav_path_active: bool = False,
        tilt_estop: bool = False,
    ) -> PolicyStepOutput:
        return PolicyStepOutput(
            rl_action=(1.0, 0.0, 0.0, mode_cmd),
            dry_run=self.safety.dry_run,
            watchdog_ok=watchdog_ok,
            watchdog_reason=reason,
            mode_cmd=mode_cmd,
            raw_speed_scale=1.0,
            raw_diff_nm=0.0,
            applied_speed_scale=1.0,
            applied_res=(0.0, 0.0),
            gate=0.0,
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            cross_track_cm=cross_track_cm,
            heading_error_deg=heading_error_deg,
            nav_path_active=nav_path_active,
            stop_deadband_active=False,
            tilt_estop=tilt_estop,
            inference_ms=0.0,
        )

    def step(
        self,
        *,
        now_s: float,
        motor_fb: tuple[float, float] | None,
        motor_fb_stamp_s: float | None,
        adrc_state: Sequence[float] | None,
        adrc_state_stamp_s: float | None,
        cmd_vel: tuple[float, float] | None,
        cmd_vel_stamp_s: float | None,
        cross_track: float = 0.0,
        heading_error: float = 0.0,
        nav_path_active: bool = False,
        odom_twist: tuple[float, float] | None = None,
    ) -> PolicyStepOutput:
        """Compute one 20 Hz /rl_action decision with full safety hierarchy.

        /adrc_state contract (10 floats):
            [0] tau_base_L     [1] tau_base_R
            [2] tau_res_L      [3] tau_res_R
            [4] eso_z2_v       [5] eso_z2_omega
            [6] vel_err_v      [7] vel_err_omega
            [8] base_sat_L     [9] base_sat_R
        """
        timeout = self.safety.sensor_timeout_s
        requested_mode = float(self.safety.ctrl_mode)
        neutral_mode = MODE_VELOCITY_PI if requested_mode == MODE_VELOCITY_PI else MODE_PURE_ADRC

        # 1. Tilt E-stop takes absolute priority whenever IMU is fresh and finite.
        if self._latest_imu is not None and (now_s - self._latest_imu[5]) <= timeout:
            roll_deg = degrees(self._latest_imu[3])
            pitch_deg = degrees(self._latest_imu[4])
            if abs(roll_deg) > self.safety.max_tilt_deg or abs(pitch_deg) > self.safety.max_tilt_deg:
                self.reset_control_state()
                return self._safe_output(
                    mode_cmd=MODE_ESTOP,
                    watchdog_ok=False,
                    reason=(
                        f"tilt_estop: roll={roll_deg:.1f}deg pitch={pitch_deg:.1f}deg "
                        f"> {self.safety.max_tilt_deg:.1f}deg"
                    ),
                    roll_deg=roll_deg,
                    pitch_deg=pitch_deg,
                    cross_track_cm=cross_track * 100.0 if isfinite(cross_track) else 0.0,
                    heading_error_deg=degrees(heading_error) if isfinite(heading_error) else 0.0,
                    nav_path_active=nav_path_active,
                    tilt_estop=True,
                )

        # 2. Explicit software E-stop mode request.
        if requested_mode == MODE_ESTOP:
            self.reset_control_state()
            roll_d = degrees(self._latest_imu[3]) if self._latest_imu is not None else 0.0
            pitch_d = degrees(self._latest_imu[4]) if self._latest_imu is not None else 0.0
            return self._safe_output(
                mode_cmd=MODE_ESTOP,
                watchdog_ok=False,
                reason="requested_estop_mode",
                roll_deg=roll_d,
                pitch_deg=pitch_d,
                cross_track_cm=cross_track * 100.0 if isfinite(cross_track) else 0.0,
                heading_error_deg=degrees(heading_error) if isfinite(heading_error) else 0.0,
                nav_path_active=nav_path_active,
            )

        # 3. Stale-sensor / NaN watchdog across /imu/data, /motor_fb, /adrc_state (and optional /plan).
        stale_reasons: list[str] = []
        if self._imu_fault is not None:
            stale_reasons.append(f"imu_fault({self._imu_fault})")
        elif self._latest_imu is None or (now_s - self._latest_imu[5]) > timeout:
            stale_reasons.append("imu_stale")

        if motor_fb is None or motor_fb_stamp_s is None or (now_s - motor_fb_stamp_s) > timeout:
            stale_reasons.append("motor_fb_stale")
        elif len(motor_fb) != 2 or not all(isfinite(float(v)) for v in motor_fb):
            stale_reasons.append("motor_fb_nonfinite")

        if adrc_state is None or adrc_state_stamp_s is None or (now_s - adrc_state_stamp_s) > timeout:
            stale_reasons.append("adrc_state_stale")
        elif len(adrc_state) < 10 or not all(isfinite(float(v)) for v in adrc_state[:10]):
            stale_reasons.append("adrc_state_invalid")

        if cmd_vel is not None and (not isfinite(float(cmd_vel[0])) or not isfinite(float(cmd_vel[1]))):
            stale_reasons.append("cmd_vel_nonfinite")

        if not isfinite(cross_track) or not isfinite(heading_error):
            stale_reasons.append("path_nonfinite")
        elif not self.safety.allow_teleop_without_plan and not nav_path_active:
            stale_reasons.append("nav_path_unavailable")

        if stale_reasons:
            self.reset_control_state()
            roll_d = degrees(self._latest_imu[3]) if self._latest_imu is not None else 0.0
            pitch_d = degrees(self._latest_imu[4]) if self._latest_imu is not None else 0.0
            return self._safe_output(
                mode_cmd=neutral_mode,
                watchdog_ok=False,
                reason=", ".join(stale_reasons),
                roll_deg=roll_d,
                pitch_deg=pitch_d,
                cross_track_cm=cross_track * 100.0 if isfinite(cross_track) else 0.0,
                heading_error_deg=degrees(heading_error) if isfinite(heading_error) else 0.0,
                nav_path_active=nav_path_active,
            )

        assert self._latest_imu is not None
        assert motor_fb is not None
        assert adrc_state is not None
        lin_acc, filtered_acc, gyro_b, roll, pitch, _ = self._latest_imu
        obs_acc = filtered_acc if self.meta.use_filtered_imu_obs else lin_acc

        if cmd_vel is not None and cmd_vel_stamp_s is not None and (now_s - cmd_vel_stamp_s) <= self.safety.cmd_vel_timeout_s:
            cmd_lin, cmd_ang = float(cmd_vel[0]), float(cmd_vel[1])
        else:
            cmd_lin, cmd_ang = 0.0, 0.0

        wheel_l = float(motor_fb[0])
        wheel_r = float(motor_fb[1])
        if odom_twist is not None and all(isfinite(float(v)) for v in odom_twist):
            v_meas = float(odom_twist[0])
            omega_meas = float(odom_twist[1])
        else:
            r = self.safety.wheel_radius
            sep = self.safety.wheel_separation
            v_meas = 0.5 * r * (wheel_l + wheel_r)
            omega_meas = r * (wheel_r - wheel_l) / sep

        tau_base_l = float(adrc_state[0])
        tau_base_r = float(adrc_state[1])
        tau_res_l = float(adrc_state[2])
        tau_res_r = float(adrc_state[3])
        eso_lin = float(adrc_state[4])
        eso_yaw = float(adrc_state[5])
        vel_err_v = float(adrc_state[6])
        vel_err_omega = float(adrc_state[7])
        base_sat_l = float(adrc_state[8])
        base_sat_r = float(adrc_state[9])

        gate_val = self.asymmetric_gate.peek(roll, float(gyro_b[0]), cross_track_m=cross_track)
        frame_obs = build_opt1_frame_obs(
            cross_track=cross_track,
            heading_error=heading_error,
            roll=roll,
            pitch=pitch,
            obs_acceleration=obs_acc,
            gyro=gyro_b,
            v_meas=v_meas,
            omega_meas=omega_meas,
            cmd_linear_x=cmd_lin,
            cmd_angular_z=cmd_ang,
            wheel_vel_left=wheel_l,
            wheel_vel_right=wheel_r,
            tau_base_left=tau_base_l,
            tau_base_right=tau_base_r,
            last_action=self.last_action,
            tau_res_left=tau_res_l,
            tau_res_right=tau_res_r,
            asymmetric_gate_val=gate_val,
            eso_dist_torque_linear=eso_lin,
            eso_dist_torque_yaw=eso_yaw,
            vel_err_v=vel_err_v,
            vel_err_omega=vel_err_omega,
            base_sat_left=base_sat_l,
            base_sat_right=base_sat_r,
            metadata=self.meta,
        )
        obs_clip = self.meta.scaling["obs_clip"]
        stacked_obs = np.clip(self.obs_history.peek(frame_obs), -obs_clip, obs_clip)
        self.last_stacked_obs = stacked_obs
        self.asymmetric_gate.commit(gate_val)
        self.obs_history.commit(frame_obs)

        t0 = perf_counter()
        raw_action = np.clip(self.actor.predict(stacked_obs), -1.0, 1.0)
        inference_ms = (perf_counter() - t0) * 1000.0

        shadow_like = self.safety.dry_run or requested_mode != MODE_ADRC_SAC
        ema_prev = self.shadow_last_action if shadow_like else self.last_action
        effective_action = (
            (1.0 - self.ema_alphas) * ema_prev + self.ema_alphas * raw_action
        ).astype(np.float32)

        _, raw_speed_scale, raw_diff_nm = decode_speed_diff_residual(
            effective_action,
            gate_val,
            self.meta.min_speed_scale,
            self.meta.diff_residual_limit,
            self.meta.residual_limit,
        )

        deadband_active = (
            abs(cmd_lin) < self.safety.stop_speed_threshold
            and abs(cmd_ang) < self.safety.stop_speed_threshold
        )

        # 4. Shadow Mode (dry_run=True) or non-SAC baseline mode (PURE_ADRC / VELOCITY_PI).
        if shadow_like:
            self.shadow_last_action = effective_action
            self.last_action = np.zeros(2, dtype=np.float32)
            out_mode = neutral_mode
            return PolicyStepOutput(
                rl_action=(1.0, 0.0, 0.0, out_mode),
                dry_run=self.safety.dry_run,
                watchdog_ok=True,
                watchdog_reason="",
                mode_cmd=out_mode,
                raw_speed_scale=raw_speed_scale,
                raw_diff_nm=raw_diff_nm,
                applied_speed_scale=1.0,
                applied_res=(0.0, 0.0),
                gate=gate_val,
                roll_deg=degrees(roll),
                pitch_deg=degrees(pitch),
                cross_track_cm=cross_track * 100.0,
                heading_error_deg=degrees(heading_error),
                nav_path_active=nav_path_active,
                stop_deadband_active=deadband_active,
                tilt_estop=False,
                inference_ms=inference_ms,
            )

        # 5. Active ADRC + SAC mode with stop deadband and progressive residual_gain_scale.
        if deadband_active:
            applied_speed_scale = 1.0
            applied_res = (0.0, 0.0)
            self.last_action = np.zeros(2, dtype=np.float32)
        else:
            applied_speed_scale = raw_speed_scale if self.safety.enable_speed_scale else 1.0
            scaled_diff = raw_diff_nm * self.safety.residual_gain_scale
            res_lim = self.meta.residual_limit
            applied_res = (
                float(np.clip(-scaled_diff, -res_lim, res_lim)),
                float(np.clip(scaled_diff, -res_lim, res_lim)),
            )
            self.last_action = effective_action

        self.shadow_last_action = self.last_action.copy()
        return PolicyStepOutput(
            rl_action=(applied_speed_scale, applied_res[0], applied_res[1], MODE_ADRC_SAC),
            dry_run=False,
            watchdog_ok=True,
            watchdog_reason="",
            mode_cmd=MODE_ADRC_SAC,
            raw_speed_scale=raw_speed_scale,
            raw_diff_nm=raw_diff_nm,
            applied_speed_scale=applied_speed_scale,
            applied_res=applied_res,
            gate=gate_val,
            roll_deg=degrees(roll),
            pitch_deg=degrees(pitch),
            cross_track_cm=cross_track * 100.0,
            heading_error_deg=degrees(heading_error),
            nav_path_active=nav_path_active,
            stop_deadband_active=deadband_active,
            tilt_estop=False,
            inference_ms=inference_ms,
        )


RealRobotPolicyRunner = SACResidualController
