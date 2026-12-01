# Graph Report - Ninobot_controlled_with_torque-add_rl_2-main  (2026-11-30)

## Corpus Check
- 126 files · ~93,215 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 29 file(s) not represented in the graph (top: (none) 5, .STL 5, .sdf 4)

## Summary
- 2823 nodes · 4921 edges · 152 communities (142 shown, 10 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 352 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- EpisodeManager
- ros__parameters
- train_all_models.py
- pathlib
- environment
- environment
- ros_env.py
- environment
- dashboard.py
- argparse
- json
- ros__parameters
- FollowPath
- FollowPath
- FollowPath
- ros__parameters
- episode_metrics
- math
- ros__parameters
- ros__parameters
- ros__parameters
- NinoResidualEnv
- ros__parameters
- Control
- ros__parameters
- ros__parameters
- SensorWindowError
- test_pothole_world.py
- EffortDrive
- InfrastructureFault
- test_episode_manager.py
- ros__parameters
- environment
- .step
- eval_multi_terrain_ours.py
- ros__parameters
- ros__parameters
- ros__parameters
- main
- test_asymmetric_gate.py
- environment
- nino
- sim.launch.py
- ros__parameters
- ros__parameters
- LinearWheelADRC
- ros__parameters
- ros__parameters
- environment
- ros__parameters
- Residual SAC cho Nino trên laptop Ubuntu
- fake_step_env
- ros__parameters
- clamp
- report_reward_comparison.py
- Chạy thử Nino và RL trên laptop Ubuntu
- ros__parameters
- ramp_1ms/nav2.yaml
- ros__parameters
- config/nav2.yaml
- ros__parameters
- ResidualGate
- multi_terrain_075ms/nav2.yaml
- ros__parameters
- ros__parameters
- ros__parameters
- laya_monitor_suite.py
- RosWaitTimeout
- analyze_ablation_50k.py
- scan
- ros__parameters
- scan
- parametrize
- ros__parameters
- DifferentialDriveLQI
- ros__parameters
- ros__parameters
- scan
- export_file_catalog.py
- reward
- reward
- reward
- simple_charging_dock
- test_observation_refresh.py
- simple_charging_dock
- pytest
- ros__parameters
- ros__parameters
- mission_conditions
- IntegralWheelSMC
- ros__parameters
- main
- SensorMonitor
- Tạo bản đồ và điều hướng Nino (ROS 2 Jazzy)
- numpy
- Nino Robot — ROS 2 Jazzy, Gazebo Sim, sensors, and torque control
- ros__parameters
- ros__parameters
- controller
- ros__parameters
- ObservationHistory
- test_ablation_suite.py
- test_transition_timing.py
- MeasurementDerivative
- ros__parameters
- controller
- ros__parameters
- README.md
- ros__parameters
- PI / PID / PI + SAC: chạy và đọc kết quả
- ros__parameters
- ros__parameters
- sac
- sac
- sac
- ros__parameters
- ros__parameters
- fake_ack_env
- ros__parameters
- ros__parameters
- 12. Terminal 1: chọn số step và train theo từng chặng
- FootprintApproach
- FootprintApproach
- summarize_transition_timing.py
- SACTimingCallback
- FootprintApproach
- AbsoluteMilestoneCallback
- hall_01.yaml
- hall_pothole_2cm.yaml
- hall_ramp_7cm.yaml
- simple_smoother
- simple_smoother
- test_features.py
- simple_smoother
- asymmetric_gate
- Servers
- sensor_processing
- asymmetric_gate
- sensor_processing
- sensor_processing
- test_milestone_orchestration_is_sequential_and_keeps_failures
- Nino Robotics Development Guidelines
- general_goal_checker
- general_goal_checker
- general_goal_checker
- progress_checker
- Recording
- test_sync_pause_barrier_uses_extended_lease_ack_timeout
- GIT_DATA_POLICY.md
- slam_toolbox

## God Nodes (most connected - your core abstractions)
1. `NinoResidualEnv` - 72 edges
2. `ros__parameters` - 57 edges
3. `episode_metrics()` - 40 edges
4. `EpisodeManager` - 39 edges
5. `ros__parameters` - 38 edges
6. `FollowPath` - 38 edges
7. `ros__parameters` - 38 edges
8. `FollowPath` - 38 edges
9. `ros__parameters` - 38 edges
10. `FollowPath` - 38 edges

## Surprising Connections (you probably didn't know these)
- `7. Terminal 1: tạo môi trường Python cho RL` --references--> `prepare_matplotlib_namespace()`  [INFERRED]
  HUONG_DAN_CHAY_TREN_LAPTOP.md → rl_training/plotting_compat.py
- `Liên kết với SAC` --references--> `SACTimingCallback`  [INFERRED]
  rl_training/TRANSITION_TIMING.md → rl_training/train.py
- `test_checkpoint_is_verified_from_bytes_and_metadata()` --calls--> `checkpoint_evidence()`  [EXTRACTED]
  rl_training/tests/test_fixed3_metrics.py → benchmark_pi_pid_sac.py
- `test_csv_writes_explicit_na_with_no_zero_imputation()` --calls--> `write_csv()`  [EXTRACTED]
  rl_training/tests/test_fixed3_metrics.py → benchmark_pi_pid_sac.py
- `Các mốc và hiệu thời gian` --references--> `calculate_reward()`  [INFERRED]
  rl_training/TRANSITION_TIMING.md → rl_training/features.py

## Import Cycles
- None detected.

## Communities (152 total, 10 thin omitted)

### Community 0 - "EpisodeManager"
Cohesion: 0.06
Nodes (16): Clock, EpisodeManager, main(), PoseUnavailableError, SimulationLease, OdomWarmup, cross_track_error(), test_synchronous_odom_checks_source_age_and_bounded_wall_stall() (+8 more)

### Community 1 - "ros__parameters"
Cohesion: 0.04
Nodes (57): angle_variance_penalty, base_frame, ceres_dogleg_type, ceres_linear_solver, ceres_loss_function, ceres_preconditioner, ceres_trust_strategy, check_min_dist_and_heading_precisely (+49 more)

### Community 2 - "train_all_models.py"
Cohesion: 0.09
Nodes (29): make_zip(), test_all_six_models_validate_against_repo(), test_auto_resume_retry_and_resume_dir(), fake_popen(), test_dry_run_and_list_models_without_ros(), test_find_latest_model_pair_prefers_highest_paired_steps(), test_parallel_execution_isolates_domain_and_partition(), fake_popen() (+21 more)

### Community 3 - "pathlib"
Cohesion: 0.08
Nodes (20): active_gazebo(), active_jobs(), ancestors(), resource_snapshot(), ResourceGuard, ResourceStop, main(), model_pair() (+12 more)

### Community 4 - "environment"
Cohesion: 0.04
Nodes (46): environment, effort_drive_config, goal_x, goal_y, headless, max_episode_seconds, max_path_deviation, nav2_params_file (+38 more)

### Community 5 - "environment"
Cohesion: 0.04
Nodes (46): environment, effort_drive_config, goal_x, goal_y, headless, max_episode_seconds, max_path_deviation, nav2_params_file (+38 more)

### Community 6 - "ros_env.py"
Cohesion: 0.09
Nodes (5): transition_fields(), main(), joint(), test_nonfinite_backwards_and_gap_reset_shared_state(), test_stale_duplicate_blocks_pi_pid_residual_and_no_fake_odom()

### Community 7 - "environment"
Cohesion: 0.05
Nodes (43): environment, goal_x, goal_y, headless, max_episode_seconds, max_path_deviation, reference_path_file, residual_limit (+35 more)

### Community 8 - "dashboard.py"
Cohesion: 0.09
Nodes (23): Dashboard, JobReader, last_record(), Lines, main(), make_handler(), demo_request(), do_GET() (+15 more)

### Community 9 - "argparse"
Cohesion: 0.10
Nodes (15): main(), main(), run_mode(), transform_action(), prepare_matplotlib_namespace(), resolve_device(), verify_model_device(), test_resume_uses_total_target_instead_of_adding_another_50m() (+7 more)

### Community 10 - "json"
Cohesion: 0.13
Nodes (28): array(), build_report(), table_latex(), checkpoint_evidence(), clean(), format_stats(), latex_escape(), load_group() (+20 more)

### Community 11 - "ros__parameters"
Cohesion: 0.05
Nodes (38): costmap_topic, dock_collision_threshold, footprint_topic, k_delta, k_phi, projection_time, simulation_step, transform_tolerance (+30 more)

### Community 12 - "FollowPath"
Cohesion: 0.05
Nodes (38): acc_lim_theta, acc_lim_x, acc_lim_y, angular_granularity, BaseObstacle.scale, critics, decel_lim_theta, decel_lim_x (+30 more)

### Community 13 - "FollowPath"
Cohesion: 0.05
Nodes (38): acc_lim_theta, acc_lim_x, acc_lim_y, angular_granularity, BaseObstacle.scale, critics, decel_lim_theta, decel_lim_x (+30 more)

### Community 14 - "FollowPath"
Cohesion: 0.05
Nodes (38): acc_lim_theta, acc_lim_x, acc_lim_y, angular_granularity, BaseObstacle.scale, critics, decel_lim_theta, decel_lim_x (+30 more)

### Community 15 - "ros__parameters"
Cohesion: 0.05
Nodes (36): effort_drive, ros__parameters, base_frame_id, command_timeout, control_rate, integral_limit, left_wheel_joint, lqr_enabled (+28 more)

### Community 16 - "episode_metrics"
Cohesion: 0.11
Nodes (27): episode_metrics(), filtered_jerk(), integrated_window_metrics(), mission_reasons(), peak(), percentile(), projection(), rms() (+19 more)

### Community 17 - "math"
Cohesion: 0.14
Nodes (19): checkpoint_info(), completed_results(), execute(), geometry_hash(), group_spec(), launch_worker(), machine_lock(), main() (+11 more)

### Community 18 - "ros__parameters"
Cohesion: 0.06
Nodes (35): ros__parameters, alpha1, alpha2, alpha3, alpha4, alpha5, beam_skip_distance, beam_skip_error_threshold (+27 more)

### Community 19 - "ros__parameters"
Cohesion: 0.06
Nodes (35): ros__parameters, alpha1, alpha2, alpha3, alpha4, alpha5, beam_skip_distance, beam_skip_error_threshold (+27 more)

### Community 20 - "ros__parameters"
Cohesion: 0.06
Nodes (35): ros__parameters, alpha1, alpha2, alpha3, alpha4, alpha5, beam_skip_distance, beam_skip_error_threshold (+27 more)

### Community 21 - "NinoResidualEnv"
Cohesion: 0.11
Nodes (5): NinoResidualEnv, wait_ready_and_fresh(), ready(), ready(), test_process_exit_is_not_misreported_as_service_timeout()

### Community 22 - "ros__parameters"
Cohesion: 0.06
Nodes (32): effort_drive, ros__parameters, base_frame_id, command_timeout, control_rate, integral_limit, left_wheel_joint, max_effort_rate (+24 more)

### Community 23 - "Control"
Cohesion: 0.11
Nodes (13): CloseDemo, Control, DemoEnv, make_handler(), do_GET(), do_POST(), send_json(), RestartDemo (+5 more)

### Community 24 - "ros__parameters"
Cohesion: 0.07
Nodes (29): effort_drive, ros__parameters, adrc_b0, adrc_disturbance_limit, adrc_enabled, adrc_omega_c, adrc_omega_o, base_frame_id (+21 more)

### Community 25 - "ros__parameters"
Cohesion: 0.07
Nodes (29): effort_drive, ros__parameters, adrc_b0, adrc_disturbance_limit, adrc_enabled, adrc_omega_c, adrc_omega_o, base_frame_id (+21 more)

### Community 26 - "SensorWindowError"
Cohesion: 0.14
Nodes (9): SensorWindowError, TimedSamples, Bridge, test_bad_sensor_windows_do_not_become_zero_reward(), test_identical_duplicate_is_counted_but_not_integrated_twice(), test_source_filter_uses_source_dt_and_reset_discards_old_filter(), test_source_window_integrates_squares_not_squared_average_and_consumes_once(), test_pre_goal_tf_fresh_rejects_stale_amcl_and_accepts_fresh() (+1 more)

### Community 27 - "test_pothole_world.py"
Cohesion: 0.09
Nodes (8): canonical(), cross(), dot(), PotholeWorldTests, canonical(), cross(), dot(), RampWorldTests

### Community 28 - "EffortDrive"
Cohesion: 0.16
Nodes (13): EffortDrive, main(), rig(), test_adrc_mode_estimates_disturbance_and_publishes_status(), test_conditional_anti_windup_halts_integral_under_saturation_and_unwinds(), test_default_pi_arithmetic_is_unchanged(), test_pid_resets_integral_and_filter_for_invalid_or_old_measurement(), message() (+5 more)

### Community 29 - "InfrastructureFault"
Cohesion: 0.15
Nodes (21): InfrastructureFault, navigation_outcome(), retry_startup(), StartupFault, test_multi_world_round_robin_preserves_world_on_startup_retry(), reset_once(), test_deviation_is_still_task_failure(), test_odom_timeout_is_not_a_robot_failure_reward() (+13 more)

### Community 30 - "test_episode_manager.py"
Cohesion: 0.20
Nodes (19): Rig, rig(), test_busy_main_executor_does_not_fake_odom_loss(), test_cancel_during_planning(), test_cancel_service_reports_canceled(), test_cancel_while_following(), test_cancel_with_late_follow_acceptance(), test_controller_failure_never_replans() (+11 more)

### Community 31 - "ros__parameters"
Cohesion: 0.07
Nodes (26): effort_drive, ros__parameters, base_frame_id, command_timeout, control_rate, derivative_filter_seconds, integral_limit, left_wheel_joint (+18 more)

### Community 32 - "environment"
Cohesion: 0.07
Nodes (27): environment, action_ema_alpha, action_mode, common_residual_limit, diff_residual_limit, effort_drive_config, eso_disturbance_scale, goal_x (+19 more)

### Community 33 - ".step"
Cohesion: 0.12
Nodes (8): paused(), Bằng chứng và giới hạn, Chẩn đoán thời gian transition SAC, Các mốc và hiệu thời gian, Liên kết với SAC, Lệnh chạy chẩn đoán mới 1.500 step, Sửa ACK tại action biên ±1 (2026-11-02), Transition đồng bộ và watchdog

### Community 34 - "eval_multi_terrain_ours.py"
Cohesion: 0.14
Nodes (11): analyze_episode(), build_report(), render_summary_table(), fmt(), main(), run_cell(), weighted_quantile(), weighted_rms() (+3 more)

### Community 35 - "ros__parameters"
Cohesion: 0.08
Nodes (24): effort_drive, ros__parameters, base_frame_id, command_timeout, control_rate, integral_limit, left_wheel_joint, max_effort_rate (+16 more)

### Community 36 - "ros__parameters"
Cohesion: 0.08
Nodes (24): effort_drive, ros__parameters, base_frame_id, command_timeout, control_rate, integral_limit, left_wheel_joint, max_effort_rate (+16 more)

### Community 37 - "ros__parameters"
Cohesion: 0.08
Nodes (24): effort_drive, ros__parameters, base_frame_id, command_timeout, control_rate, integral_limit, left_wheel_joint, max_effort_rate (+16 more)

### Community 38 - "main"
Cohesion: 0.14
Nodes (18): main(), fallback(), identity(), combine(), measurement(), ranking(), rejection_reasons(), signal_timing() (+10 more)

### Community 39 - "test_asymmetric_gate.py"
Cohesion: 0.13
Nodes (9): AsymmetricGate, decode_gated_residual(), observation_names_for_config(), test_asymmetric_gate_closed_on_flat_and_symmetric_ramps_and_open_on_roll(), test_decode_gated_residual_blocks_diff_when_gate_closed_and_bounds_total(), test_eso_obs_names_and_action_ema_smoothing(), test_gated_env_observation_and_step_apply_consistent_gate(), test_l2_euclidean_asymmetric_gate_matches_smooth_energy_formula() (+1 more)

### Community 40 - "environment"
Cohesion: 0.09
Nodes (23): environment, action_mode, common_residual_limit, diff_residual_limit, effort_drive_config, goal_x, goal_y, headless (+15 more)

### Community 41 - "nino"
Cohesion: 0.09
Nodes (21): context, dockerfile, DISPLAY, GALLIUM_DRIVER, MESA_D3D12_DEFAULT_ADAPTER_NAME, QT_X11_NO_MITSHM, WAYLAND_DISPLAY, XDG_RUNTIME_DIR (+13 more)

### Community 42 - "sim.launch.py"
Cohesion: 0.16
Nodes (4): bringup(), generate_launch_description(), generate_launch_description(), launch_navigation()

### Community 43 - "ros__parameters"
Cohesion: 0.09
Nodes (22): plugin, plugin, ros__parameters, plugin, assisted_teleop, backup, behavior_plugins, cycle_frequency (+14 more)

### Community 44 - "ros__parameters"
Cohesion: 0.09
Nodes (22): plugin, plugin, ros__parameters, plugin, assisted_teleop, backup, behavior_plugins, cycle_frequency (+14 more)

### Community 45 - "LinearWheelADRC"
Cohesion: 0.17
Nodes (7): LinearWheelADRC, test_adrc_clamps_disturbance_and_resets_cleanly(), test_adrc_exact_zoh_remains_stable_at_coarse_dt(), test_adrc_rejects_constant_load_disturbance_and_viscous_drag(), test_adrc_rejects_invalid_parameters(), test_eso_disturbance_estimate_is_orthogonal_to_rl_residual_torque(), simulate()

### Community 46 - "ros__parameters"
Cohesion: 0.09
Nodes (22): plugin, plugin, ros__parameters, plugin, assisted_teleop, backup, behavior_plugins, cycle_frequency (+14 more)

### Community 47 - "ros__parameters"
Cohesion: 0.14
Nodes (21): ros__parameters, cost_scaling_factor, inflation_radius, plugin, ros__parameters, always_send_full_costmap, global_frame, height (+13 more)

### Community 48 - "environment"
Cohesion: 0.10
Nodes (21): environment, action_mode, effort_drive_config, goal_x, goal_y, headless, history_steps, include_remaining (+13 more)

### Community 49 - "ros__parameters"
Cohesion: 0.14
Nodes (20): ros__parameters, cost_scaling_factor, inflation_radius, plugin, ros__parameters, always_send_full_costmap, height, inflation_layer (+12 more)

### Community 50 - "Residual SAC cho Nino trên laptop Ubuntu"
Cohesion: 0.10
Nodes (20): 1. Chuẩn bị môi trường, 2. Kiểm tra CUDA trước khi train, 3. Baseline và smoke, 4. Train mới với số step tùy chọn, 5. Resume: tiếp tục model cũ, 6. Đánh giá PI / PID / PI + SAC, 7. Theo dõi một job train dài, 8. Dữ liệu, dung lượng và lỗi hạ tầng (+12 more)

### Community 51 - "fake_step_env"
Cohesion: 0.14
Nodes (18): fake_step_env(), command(), observe(), wait(), test_boundary_ack_handshake_and_timeout_evidence(), wait(), test_clock_rewind_keeps_signed_values_and_old_reward_dt(), backwards() (+10 more)

### Community 52 - "ros__parameters"
Cohesion: 0.14
Nodes (20): ros__parameters, cost_scaling_factor, inflation_radius, plugin, ros__parameters, always_send_full_costmap, height, inflation_layer (+12 more)

### Community 53 - "clamp"
Cohesion: 0.18
Nodes (12): clamp(), integrate_wheel_odometry(), limit_effort_commands(), wheel_angular_targets(), test_clamp(), test_effort_is_slew_limited(), test_negative_soft_speed_limit_is_symmetric(), test_rotation_wheel_targets_are_opposite() (+4 more)

### Community 54 - "report_reward_comparison.py"
Cohesion: 0.24
Nodes (13): checkpoint(), collect(), component_table(), episode(), figures(), fmt(), group(), main() (+5 more)

### Community 55 - "Chạy thử Nino và RL trên laptop Ubuntu"
Cohesion: 0.11
Nodes (18): 10. Terminal 1: chạy baseline ngắn trước, 11. Terminal 1: kiểm tra SAC ngắn, 13. Xem kết quả và đánh giá model, 14. Lỗi thường gặp, 15. Đánh giá ba controller hiện hành, 1. Phạm vi hướng dẫn, 2. Phân biệt với bài PID trước đó, 3. Chuẩn bị terminal (+10 more)

### Community 56 - "ros__parameters"
Cohesion: 0.11
Nodes (18): plugin, max_collision_dist, plugin, plugin, plugin, plugin, AdjustSpeedLimit, boundary_radius_to_achieve_node (+10 more)

### Community 57 - "ramp_1ms/nav2.yaml"
Cohesion: 0.11
Nodes (17): amcl, behavior_server, bt_navigator, collision_monitor, controller_server, docking_server, global_costmap, global_costmap (+9 more)

### Community 58 - "ros__parameters"
Cohesion: 0.11
Nodes (18): plugin, max_collision_dist, plugin, plugin, plugin, plugin, AdjustSpeedLimit, boundary_radius_to_achieve_node (+10 more)

### Community 59 - "config/nav2.yaml"
Cohesion: 0.11
Nodes (17): amcl, behavior_server, bt_navigator, collision_monitor, controller_server, docking_server, global_costmap, global_costmap (+9 more)

### Community 60 - "ros__parameters"
Cohesion: 0.11
Nodes (18): plugin, max_collision_dist, plugin, plugin, plugin, plugin, AdjustSpeedLimit, boundary_radius_to_achieve_node (+10 more)

### Community 61 - "ResidualGate"
Cohesion: 0.26
Nodes (5): ResidualGate, test_bounds_timeout_and_zero_velocity(), test_invalid_message_and_episode_transition_clear_old_residual(), test_residual_is_disabled_by_default(), test_total_operating_limit_preserved()

### Community 62 - "multi_terrain_075ms/nav2.yaml"
Cohesion: 0.12
Nodes (16): amcl, behavior_server, bt_navigator, collision_monitor, docking_server, global_costmap, global_costmap, local_costmap (+8 more)

### Community 63 - "ros__parameters"
Cohesion: 0.12
Nodes (17): ros__parameters, base_frame_id, base_shift_correction, cmd_vel_in_topic, cmd_vel_out_topic, observation_sources, odom_frame_id, polygons (+9 more)

### Community 64 - "ros__parameters"
Cohesion: 0.12
Nodes (17): ros__parameters, base_frame_id, base_shift_correction, cmd_vel_in_topic, cmd_vel_out_topic, observation_sources, odom_frame_id, polygons (+9 more)

### Community 65 - "ros__parameters"
Cohesion: 0.12
Nodes (17): ros__parameters, base_frame_id, base_shift_correction, cmd_vel_in_topic, cmd_vel_out_topic, observation_sources, odom_frame_id, polygons (+9 more)

### Community 66 - "laya_monitor_suite.py"
Cohesion: 0.24
Nodes (11): classify_with_laya(), find_latest_suite(), format_report(), inspect_job(), latest_timing(), load_laya_router(), main(), _mean() (+3 more)

### Community 67 - "RosWaitTimeout"
Cohesion: 0.17
Nodes (11): remaining(), RosWaitTimeout, test_clear_graph_does_not_ignore_external_publishers(), wait(), test_initialpose_timeout_is_retryable_after_localization_check(), wait(), test_stale_pre_goal_tf_timeout_is_retryable_startup_fault(), client() (+3 more)

### Community 68 - "analyze_ablation_50k.py"
Cohesion: 0.19
Nodes (7): analyze_episode(), fmt(), main(), weighted_rms(), agg(), main(), mean()

### Community 69 - "scan"
Cohesion: 0.13
Nodes (15): enabled, max_obstacle_height, observation_sources, plugin, scan, obstacle_layer, clearing, data_type (+7 more)

### Community 70 - "ros__parameters"
Cohesion: 0.13
Nodes (15): ros__parameters, movement_time_allowance, plugin, required_movement_radius, controller_frequency, controller_plugins, enable_stamped_cmd_vel, failure_tolerance (+7 more)

### Community 71 - "scan"
Cohesion: 0.13
Nodes (15): enabled, max_obstacle_height, observation_sources, plugin, scan, obstacle_layer, clearing, data_type (+7 more)

### Community 72 - "parametrize"
Cohesion: 0.14
Nodes (11): received(), residual_receipt_matches(), same_world_statistics_publishers(), test_ack_matches_controller_clamp_at_float32_action_boundaries(), test_ack_still_rejects_stale_wrong_or_invalid_receipts(), test_ack_uses_controller_limit_not_assumed_actor_scale(), test_fast_stats_requires_unique_matching_world_publisher(), test_missing_or_nonfresh_ack_stops_bounded_without_stepping() (+3 more)

### Community 73 - "ros__parameters"
Cohesion: 0.14
Nodes (14): controller_manager, ros__parameters, joint_state_broadcaster, ros__parameters, type, enforce_command_limits, joint_state_broadcaster, joints (+6 more)

### Community 74 - "DifferentialDriveLQI"
Cohesion: 0.20
Nodes (4): DifferentialDriveLQI, solve_lqi_care_1d(), test_lqi_tracks_linear_and_yaw_under_asymmetric_disturbance(), test_solve_lqi_care_1d_satisfies_riccati_equation_exactly()

### Community 75 - "ros__parameters"
Cohesion: 0.13
Nodes (14): episode_manager, ros__parameters, base_frame, candidate_timeout, episode_timeout, global_frame, max_path_deviation, monitor_rate (+6 more)

### Community 76 - "ros__parameters"
Cohesion: 0.13
Nodes (15): ros__parameters, movement_time_allowance, plugin, required_movement_radius, controller_frequency, controller_plugins, enable_stamped_cmd_vel, failure_tolerance (+7 more)

### Community 77 - "scan"
Cohesion: 0.13
Nodes (15): enabled, max_obstacle_height, observation_sources, plugin, scan, obstacle_layer, clearing, data_type (+7 more)

### Community 78 - "export_file_catalog.py"
Cohesion: 0.22
Nodes (8): build(), describe(), fallback(), group_for(), inventory(), add(), main(), python_structure()

### Community 79 - "reward"
Cohesion: 0.14
Nodes (14): reward, ay_ref_m_s2, az_ref_m_s2, cross_track_ref_m, effort, failure, heading_ref_rad, progress (+6 more)

### Community 80 - "reward"
Cohesion: 0.14
Nodes (14): reward, ay_ref_m_s2, az_ref_m_s2, cross_track_ref_m, effort, failure, heading_ref_rad, progress (+6 more)

### Community 81 - "reward"
Cohesion: 0.14
Nodes (14): reward, ay_ref_m_s2, az_ref_m_s2, cross_track_ref_m, effort, failure, heading_ref_rad, progress (+6 more)

### Community 82 - "simple_charging_dock"
Cohesion: 0.14
Nodes (14): simple_charging_dock, docking_threshold, external_detection_rotation_pitch, external_detection_rotation_roll, external_detection_rotation_yaw, external_detection_timeout, external_detection_translation_x, external_detection_translation_y (+6 more)

### Community 83 - "test_observation_refresh.py"
Cohesion: 0.16
Nodes (8): capture(), ObservationNotReady, test_callback_failure_is_propagated_instead_of_training_on_old_data(), test_invalid_observation_is_not_silently_retried(), test_queued_sensor_callbacks_are_processed_before_observation(), observe(), test_ros_callbacks_keep_running_while_learner_is_busy(), sleep()

### Community 84 - "simple_charging_dock"
Cohesion: 0.14
Nodes (14): simple_charging_dock, docking_threshold, external_detection_rotation_pitch, external_detection_rotation_roll, external_detection_rotation_yaw, external_detection_timeout, external_detection_translation_x, external_detection_translation_y (+6 more)

### Community 85 - "pytest"
Cohesion: 0.31
Nodes (8): resample_signal(), source_pose(), terminal_pose(), test_duplicate_gap_backwards_and_angle_wrap(), test_relative_clock_is_not_absolute_terminal(), test_signal_interpolation_rejects_gap_backwards_and_extrapolation(), test_source_weights_ignore_row_clock_offset(), test_terminal_needs_fixed_clock_bracket_not_best_pose()

### Community 86 - "ros__parameters"
Cohesion: 0.15
Nodes (13): deadband_velocity, enable_stamped_cmd_vel, feedback, max_accel, max_decel, max_velocity, min_velocity, odom_duration (+5 more)

### Community 87 - "ros__parameters"
Cohesion: 0.15
Nodes (13): deadband_velocity, feedback, max_accel, max_decel, max_velocity, min_velocity, odom_duration, odom_topic (+5 more)

### Community 88 - "mission_conditions"
Cohesion: 0.23
Nodes (6): mission_conditions(), pose_evidence(), test_exact_inclusive_threshold_without_rounding(), test_missing_pose_is_unknown_but_known_violation_still_fails(), test_nav_and_amcl_are_separate(), test_pose_evidence_uses_original_tf()

### Community 89 - "IntegralWheelSMC"
Cohesion: 0.26
Nodes (4): IntegralWheelSMC, test_smc_anti_windup_halts_integral_under_saturation(), test_smc_rejects_invalid_parameters_and_resets_on_nan(), test_smc_tracks_velocity_under_constant_ramp_disturbance()

### Community 90 - "ros__parameters"
Cohesion: 0.15
Nodes (13): deadband_velocity, feedback, max_accel, max_decel, max_velocity, min_velocity, odom_duration, odom_topic (+5 more)

### Community 93 - "Tạo bản đồ và điều hướng Nino (ROS 2 Jazzy)"
Cohesion: 0.17
Nodes (12): 1. Chạy robot và tạo bản đồ, 2. Lưu bản đồ, 3. Điều hướng trên bản đồ đã lưu, Chuẩn bị, Cấu hình để bạn tự tìm hiểu, Giới hạn của phép đo, Hiểu luồng dữ liệu, Kiểm chứng chế độ đường cố định (+4 more)

### Community 94 - "numpy"
Cohesion: 0.42
Nodes (7): compose(), interpolate_pose(), inverse(), wrap(), test_duplicate_and_backwards_stamps(), test_se2_inverse_preserves_same_point(), test_wrap_gap_and_no_extrapolation()

### Community 95 - "Nino Robot — ROS 2 Jazzy, Gazebo Sim, sensors, and torque control"
Cohesion: 0.17
Nodes (12): Build and run, Control wheel torque directly, Drive with `/cmd_vel`, Hành lang không dây, hai bục lên → phẳng → xuống cao 7 cm, Install dependencies, Moving from Gazebo to Xiaomi CyberGear hardware, Nav2 and Linorobot2 compatibility, Nino Robot — ROS 2 Jazzy, Gazebo Sim, sensors, and torque control (+4 more)

### Community 96 - "ros__parameters"
Cohesion: 0.17
Nodes (12): ros__parameters, plugin, plugin, bt_loop_duration, default_server_timeout, error_code_names, navigate_through_poses, navigate_to_pose (+4 more)

### Community 97 - "ros__parameters"
Cohesion: 0.17
Nodes (12): ros__parameters, plugin, plugin, bt_loop_duration, default_server_timeout, error_code_names, global_frame, navigate_through_poses (+4 more)

### Community 98 - "controller"
Cohesion: 0.17
Nodes (12): costmap_topic, dock_collision_threshold, footprint_topic, k_delta, k_phi, projection_time, simulation_step, transform_tolerance (+4 more)

### Community 99 - "ros__parameters"
Cohesion: 0.17
Nodes (12): ros__parameters, base_frame, dock_approach_timeout, dock_backwards, dock_plugins, dock_prestaging_tolerance, fixed_frame, initial_perception_timeout (+4 more)

### Community 100 - "ObservationHistory"
Cohesion: 0.23
Nodes (6): ObservationHistory, fixture(), test_observation_order_units_and_scaling_unchanged(), test_telemetry_and_terminal_support_need_only_amcl_and_sensors(), test_observation_history_idempotent_peek_and_rolling_commit(), test_observe_respects_include_remaining_false_history_and_gate_override()

### Community 101 - "test_ablation_suite.py"
Cohesion: 0.27
Nodes (7): args(), model(), test_checkpoint_uses_saved_counter_not_name(), test_pid_must_be_explicit_and_does_not_change_sac(), test_reject_unsupported_checkpoint_and_wrong_scale(), test_saved_reference_endpoint_and_shape_validation(), test_serial_execution_stop_resume_and_no_overwrite()

### Community 102 - "test_transition_timing.py"
Cohesion: 0.21
Nodes (7): simulation_lease_class(), test_bridge_keeps_imu_quaternion_and_acceleration_from_same_source_message(), test_explicit_pause_freezes_active_time_but_not_residual_watchdog(), test_lease_does_not_hide_frozen_clock_owner_loss_or_unexpected_motion(), test_lease_renewal_uses_reader_timestamp_and_cannot_ack_stale_input(), test_reward_reset_can_use_new_paused_boundary_after_one_sensor_interval(), test_synchronous_step_retains_reward_and_has_no_physical_gap_during_learner_delay()

### Community 103 - "MeasurementDerivative"
Cohesion: 0.30
Nodes (4): MeasurementDerivative, test_clock_reset_and_missing_samples(), test_reject_bad_filter(), test_variable_dt_filter_and_constant_measurement()

### Community 104 - "ros__parameters"
Cohesion: 0.17
Nodes (12): ros__parameters, plugin, plugin, bt_loop_duration, default_server_timeout, error_code_names, global_frame, navigate_through_poses (+4 more)

### Community 105 - "controller"
Cohesion: 0.17
Nodes (12): costmap_topic, dock_collision_threshold, footprint_topic, k_delta, k_phi, projection_time, simulation_step, transform_tolerance (+4 more)

### Community 106 - "ros__parameters"
Cohesion: 0.17
Nodes (12): ros__parameters, base_frame, dock_approach_timeout, dock_backwards, dock_plugins, dock_prestaging_tolerance, fixed_frame, initial_perception_timeout (+4 more)

### Community 107 - "README.md"
Cohesion: 0.24
Nodes (5): Ninobot_controlled_with_torque, Ninobot_controlled_with_torque, Ninobot_controlled_with_torque, Ninobot_controlled_with_torque, Hướng dẫn WSL lịch sử

### Community 108 - "ros__parameters"
Cohesion: 0.18
Nodes (11): controller_server, ros__parameters, controller_frequency, controller_plugins, failure_tolerance, goal_checker_plugins, min_theta_velocity_threshold, min_x_velocity_threshold (+3 more)

### Community 109 - "PI / PID / PI + SAC: chạy và đọc kết quả"
Cohesion: 0.20
Nodes (9): 1. Hai lệnh chính, 2. Chuẩn bị một terminal chạy xe, 3. Chọn một checkpoint và chạy ba controller, 4. Phân tích ba thư mục, 5. Đọc kết quả đúng cách, 6. Nguồn dữ liệu và hạn chế, 7. PID: tái sử dụng log và chỉ hai lượt xác minh mới, 8. Dừng và chạy tiếp (+1 more)

### Community 110 - "ros__parameters"
Cohesion: 0.20
Nodes (10): allow_unknown, plugin, tolerance, use_astar, planner_server, ros__parameters, costmap_update_timeout, expected_planner_frequency (+2 more)

### Community 111 - "ros__parameters"
Cohesion: 0.20
Nodes (10): action_server_result_timeout, loop_rate, stop_on_failure, wait_at_waypoint, waypoint_task_executor_plugin, enabled, plugin, waypoint_pause_duration (+2 more)

### Community 112 - "sac"
Cohesion: 0.20
Nodes (10): sac, batch_size, buffer_size, gamma, gradient_steps, learning_rate, learning_starts, net_arch (+2 more)

### Community 113 - "sac"
Cohesion: 0.20
Nodes (10): sac, batch_size, buffer_size, gamma, gradient_steps, learning_rate, learning_starts, net_arch (+2 more)

### Community 114 - "sac"
Cohesion: 0.20
Nodes (10): sac, batch_size, buffer_size, gamma, gradient_steps, learning_rate, learning_starts, net_arch (+2 more)

### Community 115 - "ros__parameters"
Cohesion: 0.20
Nodes (10): allow_unknown, plugin, tolerance, use_astar, planner_server, ros__parameters, costmap_update_timeout, expected_planner_frequency (+2 more)

### Community 116 - "ros__parameters"
Cohesion: 0.20
Nodes (10): action_server_result_timeout, loop_rate, stop_on_failure, wait_at_waypoint, waypoint_task_executor_plugin, enabled, plugin, waypoint_pause_duration (+2 more)

### Community 117 - "fake_ack_env"
Cohesion: 0.20
Nodes (5): fake_ack_env(), test_ack_expiring_during_lease_handshake_requires_new_ack(), test_delayed_ack_waits_paused_then_steps_with_fresh_receipt(), test_heartbeat_and_main_thread_cannot_publish_old_phase_after_new_phase(), publish()

### Community 119 - "ros__parameters"
Cohesion: 0.20
Nodes (10): allow_unknown, plugin, tolerance, use_astar, planner_server, ros__parameters, costmap_update_timeout, expected_planner_frequency (+2 more)

### Community 120 - "ros__parameters"
Cohesion: 0.20
Nodes (10): action_server_result_timeout, loop_rate, stop_on_failure, wait_at_waypoint, waypoint_task_executor_plugin, enabled, plugin, waypoint_pause_duration (+2 more)

### Community 121 - "12. Terminal 1: chọn số step và train theo từng chặng"
Cohesion: 0.22
Nodes (9): 12.1. Train thử ban đầu, 12.2. Step, episode và số lần train khác nhau thế nào?, 12.3. Train mới với số step tùy chọn, 12.4. Mức chạy gợi ý cho laptop hiện tại, 12.5. Tiếp tục model 2.000 bước tới tổng 10.000 bước, 12.6. Dừng giữa chừng và tiếp tục từ checkpoint, 12.7. Nên chạy bao nhiêu lượt đánh giá và bao nhiêu seed?, 12.8. Theo dõi dung lượng và tải máy (+1 more)

### Community 122 - "FootprintApproach"
Cohesion: 0.22
Nodes (9): action_type, enabled, footprint_topic, min_points, simulation_time_step, time_before_collision, type, visualize (+1 more)

### Community 123 - "FootprintApproach"
Cohesion: 0.22
Nodes (9): action_type, enabled, footprint_topic, min_points, simulation_time_step, time_before_collision, type, visualize (+1 more)

### Community 124 - "summarize_transition_timing.py"
Cohesion: 0.36
Nodes (7): analyze(), distribution(), main(), read_jsonl(), summarize(), test_summary_exact_totals_ratios_and_observed_update_join(), test_summary_retains_negative_invalid_rows_and_counts_legacy()

### Community 125 - "SACTimingCallback"
Cohesion: 0.39
Nodes (3): test_callback_never_overwrites_existing_file(), test_callback_observes_counter_without_training_and_uses_info_not_reset_env(), SACTimingCallback

### Community 126 - "FootprintApproach"
Cohesion: 0.22
Nodes (9): action_type, enabled, footprint_topic, min_points, simulation_time_step, time_before_collision, type, visualize (+1 more)

### Community 128 - "hall_01.yaml"
Cohesion: 0.25
Nodes (7): free_thresh, image, mode, negate, occupied_thresh, origin, resolution

### Community 129 - "hall_pothole_2cm.yaml"
Cohesion: 0.25
Nodes (7): free_thresh, image, mode, negate, occupied_thresh, origin, resolution

### Community 130 - "hall_ramp_7cm.yaml"
Cohesion: 0.25
Nodes (7): free_thresh, image, mode, negate, occupied_thresh, origin, resolution

### Community 131 - "simple_smoother"
Cohesion: 0.25
Nodes (8): simple_smoother, smoother_plugins, do_refinement, max_its, plugin, tolerance, smoother_server, ros__parameters

### Community 132 - "simple_smoother"
Cohesion: 0.25
Nodes (8): simple_smoother, smoother_plugins, do_refinement, max_its, plugin, tolerance, smoother_server, ros__parameters

### Community 133 - "test_features.py"
Cohesion: 0.39
Nodes (7): calculate_reward(), imu_features(), path_features(), test_failure_dominates_stationary_reward(), test_gravity_removed_at_rest_and_when_tilted(), test_integrated_reward_has_known_units_no_second_dt_and_sum_matches(), test_signed_error_progress_and_heading()

### Community 134 - "simple_smoother"
Cohesion: 0.25
Nodes (8): simple_smoother, smoother_plugins, do_refinement, max_its, plugin, tolerance, smoother_server, ros__parameters

### Community 135 - "asymmetric_gate"
Cohesion: 0.29
Nodes (7): decay, delta_dead, delta_full, gyro_x_scale_rad_s, norm, roll_scale_deg, asymmetric_gate

### Community 137 - "sensor_processing"
Cohesion: 0.33
Nodes (5): sensor_processing, cutoff_hz, imu_max_gap_s, imu_period_s, pose_max_gap_s

### Community 138 - "asymmetric_gate"
Cohesion: 0.33
Nodes (6): decay, gyro_x_deadzone_rad_s, gyro_x_scale_rad_s, roll_deadzone_deg, roll_scale_deg, asymmetric_gate

### Community 139 - "sensor_processing"
Cohesion: 0.33
Nodes (5): sensor_processing, cutoff_hz, imu_max_gap_s, imu_period_s, pose_max_gap_s

### Community 140 - "sensor_processing"
Cohesion: 0.33
Nodes (5): sensor_processing, cutoff_hz, imu_max_gap_s, imu_period_s, pose_max_gap_s

### Community 141 - "test_milestone_orchestration_is_sequential_and_keeps_failures"
Cohesion: 0.40
Nodes (3): test_milestone_orchestration_is_sequential_and_keeps_failures(), pair(), popen()

### Community 142 - "Nino Robotics Development Guidelines"
Cohesion: 0.40
Nodes (4): Development Rules, Environment, Learning Mode, Nino Robotics Development Guidelines

### Community 143 - "general_goal_checker"
Cohesion: 0.40
Nodes (5): plugin, stateful, xy_goal_tolerance, yaw_goal_tolerance, general_goal_checker

### Community 144 - "general_goal_checker"
Cohesion: 0.40
Nodes (5): plugin, stateful, xy_goal_tolerance, yaw_goal_tolerance, general_goal_checker

### Community 145 - "general_goal_checker"
Cohesion: 0.40
Nodes (5): plugin, stateful, xy_goal_tolerance, yaw_goal_tolerance, general_goal_checker

### Community 146 - "progress_checker"
Cohesion: 0.50
Nodes (4): movement_time_allowance, plugin, required_movement_radius, progress_checker

## Knowledge Gaps
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `NinoResidualEnv` connect `NinoResidualEnv` to `.step`, `pathlib`, `ObservationHistory`, `RosWaitTimeout`, `ros_env.py`, `test_asymmetric_gate.py`, `argparse`, `math`, `test_observation_refresh.py`, `test_sync_pause_barrier_uses_extended_lease_ack_timeout`, `Control`, `SensorWindowError`, `InfrastructureFault`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Are the 22 inferred relationships involving `NinoResidualEnv` (e.g. with `InfrastructureFault` and `ResourceGuard`) actually correct?**
  _`NinoResidualEnv` has 22 INFERRED edges - model-reasoned connections that need verification._
- **Should `EpisodeManager` be split into smaller, more focused modules?**
  _Cohesion score 0.06201923076923077 - nodes in this community are weakly interconnected._
- **Why does `Chạy thử Nino và RL trên laptop Ubuntu` connect `Chạy thử Nino và RL trên laptop Ubuntu` to `12. Terminal 1: chọn số step và train theo từng chặng`, `README.md`?**
  _High betweenness centrality (0.012) - this node is a cross-community bridge._
- **Should `ros__parameters` be split into smaller, more focused modules?**
  _Cohesion score 0.03508771929824561 - nodes in this community are weakly interconnected._
- **Why does `prepare_matplotlib_namespace()` connect `argparse` to `analyze_ablation_50k.py`, `math`, `report_reward_comparison.py`, `Chạy thử Nino và RL trên laptop Ubuntu`, `summarize_transition_timing.py`?**
  _High betweenness centrality (0.011) - this node is a cross-community bridge._
- **Should `train_all_models.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0946938775510204 - nodes in this community are weakly interconnected._