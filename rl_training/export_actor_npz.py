"""Export a Stable-Baselines3 SAC deterministic actor to a self-contained pure-NumPy .npz archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import pi
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
RL_TRAINING_DIR = Path(__file__).resolve().parent
if str(RL_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(RL_TRAINING_DIR))

DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "rl_training"
    / "runs"
    / "train_20261203_181748_612956"
    / "checkpoints"
    / "step_100000"
    / "model.zip"
)
DEFAULT_CONFIG = DEFAULT_CHECKPOINT.parent / "config.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "src" / "nino_control" / "config" / "opt1_100k_actor.npz"

_SUPPORTED_ACTIVATIONS = {
    "ReLU": "relu",
    "Tanh": "tanh",
    "ELU": "elu",
    "SiLU": "silu",
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _observation_names_from_env_cfg(env_cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    frame = [
        "cross_track", "heading_error", "remaining", "roll", "pitch",
        "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
        "speed", "yaw_rate", "cmd_speed", "cmd_yaw_rate", "wheel_left", "wheel_right",
        "base_left", "base_right", "previous_action_left", "previous_action_right",
        "residual_left", "residual_right",
    ]
    if not env_cfg.get("include_remaining", True):
        frame.remove("remaining")
    if env_cfg.get("action_mode", "direct") in ("common_diff_gated", "speed_diff_gated"):
        frame.append("asymmetric_gate")
    if env_cfg.get("include_eso_disturbance", False):
        frame.extend(["eso_dist_left", "eso_dist_right"])
    if env_cfg.get("include_body_eso_disturbance", False):
        frame.extend(["eso_body_v", "eso_body_omega"])
    if env_cfg.get("include_body_vel_error", False):
        frame.extend(["vel_err_linear", "vel_err_yaw"])
    if env_cfg.get("include_base_sat_ratio", False):
        frame.extend(["base_sat_left", "base_sat_right"])
    steps = int(env_cfg.get("history_steps", 1))
    if steps < 1:
        raise ValueError("history_steps must be a positive integer")
    if steps == 1:
        return frame, list(frame)
    stacked = [
        f"t-{steps - 1 - i}:{name}" if i < steps - 1 else f"t0:{name}"
        for i in range(steps)
        for name in frame
    ]
    return frame, stacked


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


def _numpy_forward(
    obs: np.ndarray,
    weights: list[tuple[np.ndarray, np.ndarray]],
    mu_w: np.ndarray,
    mu_b: np.ndarray,
    activation: str,
    squash_output: bool,
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> np.ndarray:
    x = np.asarray(obs, dtype=np.float64)
    for weight, bias in weights:
        x = _apply_activation(
            x @ np.asarray(weight, dtype=np.float64).T + np.asarray(bias, dtype=np.float64),
            activation,
        )
    mean_action = x @ np.asarray(mu_w, dtype=np.float64).T + np.asarray(mu_b, dtype=np.float64)
    if squash_output:
        squashed = np.tanh(mean_action)
        low64 = np.asarray(action_low, dtype=np.float64)
        high64 = np.asarray(action_high, dtype=np.float64)
        return (low64 + 0.5 * (squashed + 1.0) * (high64 - low64)).astype(np.float32)
    return np.clip(mean_action, action_low, action_high).astype(np.float32)


def export_sac_actor_npz(
    checkpoint_zip: str | Path = DEFAULT_CHECKPOINT,
    config_yaml: str | Path = DEFAULT_CONFIG,
    output_npz: str | Path = DEFAULT_OUTPUT,
    *,
    verify: bool = True,
    verify_samples: int = 200,
    seed: int = 42,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Export deterministic SAC actor weights + training metadata to .npz and verify parity."""
    import torch.nn as nn
    from stable_baselines3 import SAC

    checkpoint_path = Path(checkpoint_zip).resolve()
    config_path = Path(config_yaml).resolve()
    output_path = Path(output_npz).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    env_cfg = cfg.get("environment", {})
    sensor_cfg = cfg.get("sensor_processing", {})
    frame_names, stacked_names = _observation_names_from_env_cfg(env_cfg)

    model = SAC.load(str(checkpoint_path), device="cpu")
    actor = model.policy.actor
    actor.eval()

    obs_shape = tuple(model.observation_space.shape)
    act_shape = tuple(model.action_space.shape)
    if obs_shape != (len(stacked_names),):
        raise ValueError(
            f"Observation dimension mismatch: model={obs_shape}, config={len(stacked_names)}"
        )

    hidden_layers: list[tuple[np.ndarray, np.ndarray]] = []
    activations_seen: list[str] = []
    for module in actor.latent_pi:
        if isinstance(module, nn.Linear):
            hidden_layers.append((
                module.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                module.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            ))
        elif type(module).__name__ in _SUPPORTED_ACTIVATIONS:
            activations_seen.append(_SUPPORTED_ACTIVATIONS[type(module).__name__])
        else:
            raise ValueError(f"Unsupported layer in actor.latent_pi: {type(module).__name__}")

    if not hidden_layers:
        raise ValueError("actor.latent_pi contains no Linear layers")
    if len(set(activations_seen)) != 1 or len(activations_seen) != len(hidden_layers):
        raise ValueError(
            f"Expected one consistent activation per hidden layer, got {activations_seen}"
        )
    activation_name = activations_seen[0]

    if not isinstance(actor.mu, nn.Linear):
        raise ValueError(f"Expected nn.Linear for actor.mu, got {type(actor.mu).__name__}")
    mu_weight = actor.mu.weight.detach().cpu().numpy().astype(np.float32, copy=True)
    mu_bias = actor.mu.bias.detach().cpu().numpy().astype(np.float32, copy=True)

    action_low = np.asarray(model.action_space.low, dtype=np.float32)
    action_high = np.asarray(model.action_space.high, dtype=np.float32)
    squash_output = bool(getattr(model.policy, "squash_output", True))

    gate_cfg = dict(env_cfg.get("asymmetric_gate") or {})
    alpha_default = float(env_cfg.get("action_ema_alpha", 1.0))
    alpha_speed = float(env_cfg.get("action_ema_alpha_speed", alpha_default))
    alpha_diff = float(env_cfg.get("action_ema_alpha_diff", alpha_default))

    try:
        rel_ckpt = str(checkpoint_path.relative_to(REPO_ROOT))
    except ValueError:
        rel_ckpt = str(checkpoint_path)

    metadata: dict[str, Any] = {
        "format_version": 1,
        "obs_dim": len(stacked_names),
        "frame_dim": len(frame_names),
        "action_dim": int(act_shape[0]),
        "history_steps": int(env_cfg.get("history_steps", 1)),
        "num_hidden_layers": len(hidden_layers),
        "hidden_activation": activation_name,
        "squash_output": squash_output,
        "action_low": action_low.tolist(),
        "action_high": action_high.tolist(),
        "action_mode": str(env_cfg.get("action_mode", "direct")),
        "min_speed_scale": float(env_cfg.get("min_speed_scale", 0.65)),
        "diff_residual_limit": float(
            env_cfg.get("diff_residual_limit", env_cfg.get("residual_limit", 0.25))
        ),
        "residual_limit": float(env_cfg.get("residual_limit", 0.25)),
        "action_ema_alpha_speed": alpha_speed,
        "action_ema_alpha_diff": alpha_diff,
        "asymmetric_gate": {
            "norm": str(gate_cfg.get("norm", "linf")),
            "roll_deadzone_deg": float(gate_cfg.get("roll_deadzone_deg", 0.5)),
            "roll_scale_deg": float(gate_cfg.get("roll_scale_deg", 1.5)),
            "gyro_x_deadzone_rad_s": float(gate_cfg.get("gyro_x_deadzone_rad_s", 0.15)),
            "gyro_x_scale_rad_s": float(gate_cfg.get("gyro_x_scale_rad_s", 0.35)),
            "cross_track_scale_m": (
                None
                if gate_cfg.get("cross_track_scale_m") is None
                else float(gate_cfg["cross_track_scale_m"])
            ),
            "delta_dead": float(gate_cfg.get("delta_dead", 0.25)),
            "delta_full": float(gate_cfg.get("delta_full", 1.0)),
            "decay": float(gate_cfg.get("decay", 0.5)),
        },
        "scaling": {
            "max_path_deviation": float(env_cfg.get("max_path_deviation", 0.2)),
            "heading_scale": pi,
            "roll_scale": 0.5,
            "pitch_scale": 0.5,
            "acc_scale": 10.0,
            "gyro_scale": 3.0,
            "speed_scale": 0.5,
            "yaw_rate_scale": 1.0,
            "wheel_vel_scale": 12.0,
            "base_torque_scale": 2.0,
            "residual_limit": float(env_cfg.get("residual_limit", 0.25)),
            "eso_body_linear_scale": float(env_cfg.get("eso_body_linear_scale", 2.5)),
            "eso_body_yaw_scale": float(env_cfg.get("eso_body_yaw_scale", 2.0)),
            "base_torque_limit": float(env_cfg.get("base_torque_limit", 2.0)),
            "obs_clip": 10.0,
        },
        "include_remaining": bool(env_cfg.get("include_remaining", True)),
        "include_eso_disturbance": bool(env_cfg.get("include_eso_disturbance", False)),
        "include_body_eso_disturbance": bool(env_cfg.get("include_body_eso_disturbance", False)),
        "include_body_vel_error": bool(env_cfg.get("include_body_vel_error", False)),
        "include_base_sat_ratio": bool(env_cfg.get("include_base_sat_ratio", False)),
        "use_filtered_imu_obs": bool(env_cfg.get("use_filtered_imu_obs", False)),
        "sensor_cutoff_hz": float(sensor_cfg.get("cutoff_hz", 5.0)),
        "imu_period_s": float(sensor_cfg.get("imu_period_s", 0.02)),
        "sensor_processing": {
            "cutoff_hz": float(sensor_cfg.get("cutoff_hz", 5.0)),
            "imu_max_gap_s": float(sensor_cfg.get("imu_max_gap_s", 0.03)),
            "pose_max_gap_s": float(sensor_cfg.get("pose_max_gap_s", 0.06)),
            "imu_period_s": float(sensor_cfg.get("imu_period_s", 0.02)),
        },
        "step_seconds": float(env_cfg.get("step_seconds", 0.05)),
        "frame_obs_names": frame_names,
        "stacked_obs_names": stacked_names,
        "checkpoint_path": rel_ckpt,
        "checkpoint_sha256": _file_sha256(checkpoint_path),
    }

    arrays: dict[str, np.ndarray] = {}
    for idx, (weight, bias) in enumerate(hidden_layers):
        arrays[f"layer_{idx}_weight"] = weight
        arrays[f"layer_{idx}_bias"] = bias
    arrays["mu_weight"] = mu_weight
    arrays["mu_bias"] = mu_bias
    arrays["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output_path), **arrays)

    result: dict[str, Any] = {
        "output_npz": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "obs_dim": metadata["obs_dim"],
        "frame_dim": metadata["frame_dim"],
        "history_steps": metadata["history_steps"],
        "verified": bool(verify),
    }
    if not verify:
        return result

    # Verify exported archive directly against SB3 deterministic prediction
    # (operating range U(-0.5, 0.5)) and exact float64 PyTorch forward pass (full box U(-10, 10)).
    import torch

    rng = np.random.default_rng(seed)
    obs_low = np.where(np.isfinite(model.observation_space.low), model.observation_space.low, -10.0)
    obs_high = np.where(np.isfinite(model.observation_space.high), model.observation_space.high, 10.0)
    op_low = np.maximum(obs_low, -0.5)
    op_high = np.minimum(obs_high, 0.5)
    test_obs = rng.uniform(op_low, op_high, size=(verify_samples, obs_shape[0])).astype(np.float32)
    wide_obs = rng.uniform(obs_low, obs_high, size=(verify_samples, obs_shape[0])).astype(np.float32)

    with np.load(str(output_path), allow_pickle=False) as loaded:
        loaded_meta = json.loads(str(loaded["metadata_json"].item()))
        loaded_hidden = [
            (loaded[f"layer_{i}_weight"], loaded[f"layer_{i}_bias"])
            for i in range(int(loaded_meta["num_hidden_layers"]))
        ]
        loaded_mu_w = loaded["mu_weight"]
        loaded_mu_b = loaded["mu_bias"]

    sb3_actions = np.empty((verify_samples, act_shape[0]), dtype=np.float32)
    np_actions = np.empty((verify_samples, act_shape[0]), dtype=np.float32)
    for i in range(verify_samples):
        act, _ = model.predict(test_obs[i], deterministic=True)
        sb3_actions[i] = act

    # Warm up and benchmark pure-NumPy forward latency with pre-transposed weights.
    pre_hidden = [
        (np.ascontiguousarray(w.astype(np.float64).T), np.ascontiguousarray(b.astype(np.float64)))
        for w, b in loaded_hidden
    ]
    pre_mu_w = np.ascontiguousarray(loaded_mu_w.astype(np.float64).T)
    pre_mu_b = np.ascontiguousarray(loaded_mu_b.astype(np.float64))
    act_low64 = np.asarray(loaded_meta["action_low"], dtype=np.float64)
    act_high64 = np.asarray(loaded_meta["action_high"], dtype=np.float64)
    act_span64 = act_high64 - act_low64
    act_name = loaded_meta["hidden_activation"]
    sq_flag = bool(loaded_meta["squash_output"])

    t0 = perf_counter()
    for i in range(verify_samples):
        x = test_obs[i].astype(np.float64)
        for wt, b in pre_hidden:
            x = _apply_activation(x @ wt + b, act_name)
        m = x @ pre_mu_w + pre_mu_b
        if sq_flag:
            np_actions[i] = (act_low64 + 0.5 * (np.tanh(m) + 1.0) * act_span64).astype(np.float32)
        else:
            np_actions[i] = np.clip(m, act_low64, act_high64).astype(np.float32)
    avg_latency_ms = (perf_counter() - t0) * 1000.0 / max(verify_samples, 1)

    abs_diff = np.abs(sb3_actions - np_actions)
    max_abs_error = float(np.max(abs_diff))
    mean_abs_error = float(np.mean(abs_diff))
    if max_abs_error >= tolerance:
        raise RuntimeError(
            f"Export parity failed vs SB3 predict: max_abs_error={max_abs_error:.3e} >= {tolerance:.3e}"
        )

    # Full-range [-10, 10] exact float64 parity check eliminates float32 BLAS summation drift.
    actor.double()
    with torch.no_grad():
        t_obs64 = torch.as_tensor(wide_obs, dtype=torch.float64)
        t_mean64 = actor.mu(actor.latent_pi(t_obs64))
        if squash_output:
            t_sq = torch.tanh(t_mean64).numpy()
            low64 = action_low.astype(np.float64)
            high64 = action_high.astype(np.float64)
            torch_wide64 = low64 + 0.5 * (t_sq + 1.0) * (high64 - low64)
        else:
            torch_wide64 = np.clip(t_mean64.numpy(), action_low, action_high)
    np_wide64 = np.empty_like(torch_wide64)
    for i in range(verify_samples):
        x64 = wide_obs[i].astype(np.float64)
        for wt, b in pre_hidden:
            x64 = _apply_activation(x64 @ wt + b, act_name)
        m64 = x64 @ pre_mu_w + pre_mu_b
        if squash_output:
            np_wide64[i] = act_low64 + 0.5 * (np.tanh(m64) + 1.0) * act_span64
        else:
            np_wide64[i] = np.clip(m64, act_low64, act_high64)
    max_abs_error_wide_f64 = float(np.max(np.abs(torch_wide64 - np_wide64)))
    if max_abs_error_wide_f64 >= 1e-12:
        raise RuntimeError(
            f"Export float64 parity failed: max_abs_error_wide_f64={max_abs_error_wide_f64:.3e}"
        )

    result.update(
        {
            "verify_samples": verify_samples,
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
            "max_abs_error_wide_f64": max_abs_error_wide_f64,
            "avg_numpy_latency_ms": avg_latency_ms,
        }
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Verify exported NumPy actor against SB3 deterministic predict (default: enabled)",
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Skip SB3 parity verification",
    )
    parser.add_argument("--verify-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    result = export_sac_actor_npz(
        args.checkpoint,
        args.config,
        args.output,
        verify=args.verify,
        verify_samples=args.verify_samples,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
