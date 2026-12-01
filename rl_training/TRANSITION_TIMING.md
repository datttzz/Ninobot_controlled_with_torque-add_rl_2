# Chẩn đoán thời gian transition SAC

Có hai chế độ: config cũ thiếu `environment.synchronous_steps` vẫn chạy tự do
và chỉ ghi timing; khi đặt `synchronous_steps: true`, môi trường điều phối
Gazebo bằng các transition có pause/barrier. Phần sửa timing giữ nguyên
observation 23D, action scaling, gain, sampling cảm biến và giới hạn.
Reward mới được bổ sung sau khi xác minh timing, mô tả ở [README](README.md).
Instrumentation và file I/O vẫn có overhead; đây không phải profiler optimizer.
Config mặc định hiện bật đồng bộ. Config/replay cũ vẫn được giữ nguyên;
không trộn replay của hai cơ chế transition. Resume vẫn kiểm tra config trùng.

## Transition đồng bộ và watchdog

- Chỉ mô phỏng: world `long_hall`, physics step được đọc từ SDF đang cài.
  `step_seconds` phải là bội nguyên của physics step; không gán dt reward giả.
- `reset()` vẫn khởi chạy và phục hồi startup như trước, sau đó pause và xác
  nhận bằng stats + ROS clock trước khi chụp observation đầu episode.
- Ngoài `step()`, vật lý giữ nguyên. Optimizer/inference/logging có thể tốn
  wall time nhưng không chiếm một khoảng chuyển động không được ghi reward.
- Mỗi step: giữ lease `paused`, publish action mới và chờ ACK **đã nhận**
  còn mới; handshake `stepping` với EpisodeManager và kiểm tra lại tuổi ACK;
  yêu cầu đúng số iteration;
  chờ stats **thực sự kết thúc** + clock; handshake `paused`; lấy observation.
  Boolean reply từ dịch vụ world-control không được coi là hoàn tất transition.
- ACK `/wheel_residual_receipt` chỉ chứng minh nhận lệnh, không chứng minh
  mô-men vật lý đã tác động. Diagnostics ghi riêng residual sau gate/trước slew
  và lệnh mô-men cuối sau limiter. Đây là lệnh controller, không phải torque sensor.
- Keepalive action 20 ms chỉ hoạt động trong step; ngoài step không kéo dài
  tuổi lệnh cũ. Residual watchdog `monotonic()` **vẫn 0,2 s**. Sau pause lâu,
  bắt buộc nhận action mới trước khi vật lý chạy lại.
- Thời gian chờ giao tiếp ACK dùng `sensor_timeout` hiện có (0,75 s),
  độc lập với watchdog. Tuổi ACK phải không âm và không vượt
  `residual_timeout` đọc từ controller (0,2 s hiện tại), timestamp nhận phải
  từ sau request và giá trị phải khớp lệnh đã clamp. Nếu ACK hết hạn trong
  handshake `stepping`, trở về lease `paused` và đợi lại trong cùng ngân
  sách; không chạy physics bằng ACK cũ. Keepalive 20 ms vẫn hoạt động trong
  step, bỏ vòng gửi lặp mỗi 2 ms khi đợi ACK để giảm hàng đợi DDS.
  Timeout vẫn dừng dưới dạng lỗi hạ tầng; `residual_ack_timeout.json` ghi thêm
  deadline, ngân sách, ngưỡng freshness, lease, ACK gần nhất và mốc gửi
  heartbeat. Watchdog của lệnh residual vẫn là 0,2 giây wall time.
- EpisodeManager mặc định không đổi. Chỉ khi launch bật
  `synchronous_simulation:=true` và `use_sim_time=true`, một lease có
  sequence/episode/clock + heartbeat 20 ms xác nhận pause có chủ đích.
  Luồng gửi độc lập với callback cảm biến. Bên nhận ghi thời điểm đến trên
  luồng đọc odom/heartbeat rồi xác nhận lease trên executor chính.
  Khi train đồng bộ đã xác nhận lease, ngưỡng tuổi odom là 0,5 giây mô phỏng
  và có giới hạn 3 giây wall time đang chạy. Nếu heartbeat mất quá 0,75 giây
  wall time hoặc đồng hồ mô phỏng chạy khi còn lease paused, phiên phải dừng.
- `close()`/lỗi/reset unpause trước cancel, sau đó dừng đúng các child do env
  sở hữu. ResourceGuard hiện có cũng hoạt động trong chế độ đồng bộ.
- Bridge world-control riêng dùng ROS async. Python transport chỉ đọc stats;
  không gọi RPC blocking trong cùng process có callback transport.

`control_timing_samples` lấy diagnostics 50 Hz trong `(start,end]`, bộ đệm 512
mẫu có đếm overflow. `residual_watchdog_cycles` là bộ đếm trong control loop;
không suy mọi hành vi 1 kHz chỉ từ vài mẫu diagnostics 50 Hz.

## Các mốc và hiệu thời gian

Các mốc `_sim_s` là ROS simulation clock tuyệt đối, đơn vị giây, không phải
thời gian tính từ đầu episode. Các hiệu `_wall_s` chỉ dùng `time.monotonic()`.
Không trộn hai đồng hồ.

| Trường | Quy ước |
|---|---|
| `transition_start_sim_s` | `now` của transition trước; đầu episode dùng đúng `self.start_sim` hiện có. |
| `step_entry_sim_s` | Đọc clock sát đầu `step()`, ngay sau guard yêu cầu reset. |
| `reward_start_sim_s` | Mốc `before` gốc, giữ nguyên vị trí trong luồng. |
| `action_request_sim_s` | Clock phía publisher ngay trước `bridge.command(physical)`. |
| `action_publish_return_sim_s` | Clock phía publisher ngay sau lời gọi trên trả về. Không phải controller nhận/áp dụng action. |
| `transition_end_sim_s` | Đúng mốc `now` gốc sau khi lấy observation. |
| `decision_gap_sim_s` | entry − start, cùng simulation clock. |
| `transition_elapsed_sim_s` | end − start, cùng simulation clock. |
| `reward_dt_s` | Chính xác `dt = max(now-before, 1e-6)` cũ đã truyền vào `calculate_reward()`. |
| `unaccounted_reward_sim_s` | transition_elapsed − reward_dt; giữ cả giá trị âm. |
| `outside_step_wall_s` | entry monotonic − mốc sát return của step trước, sau reward/log/stop command. |
| `step_wall_s` | monotonic tại mốc end − monotonic sát đầu step. Không gồm reward/log/stop phía sau end. |

Mốc wall đầu episode lấy ngay sau dòng gán `self.start_sim` gốc. Do reset đã lấy
observation trước dòng này, outside wall bước đầu gồm phần bookkeeping còn lại
của reset và công việc learner trước step đầu. Dòng đầu ghi
`outside_step_wall_origin=episode_start_during_reset`; các dòng sau ghi
`previous_step_return`. Không gán toàn bộ outside wall cho optimizer.

Trạng thái timing được xóa đầu mỗi `_reset_once()` (kể cả startup retry), rồi
khởi tạo khi đạt mốc start episode. Mỗi dòng có `timing_episode_index` và
`timing_episode_step` (từ 1) để nối callback mà không dựa vào reset hiện tại của
DummyVecEnv; callback terminal có thể được gọi sau auto-reset.

`transition_timing_valid/status` phát hiện clock lùi giữa các mốc đã chụp.
Không clamp hiệu âm, không thay dt cũ hoặc cơ chế xử lý lỗi. Không giám sát được
mọi rewind xảy ra rồi hồi phục hoàn toàn giữa hai lần đọc clock. Step bị lỗi
trước khi ghi record vẫn đi theo exception/cleanup cũ, không tạo transition giả.
ROS clock int-ns và monotonic bình thường tạo số hữu hạn; nếu có nguồn clock
không hữu hạn ngoài hợp đồng, diagnostic đánh invalid và ghi null thay NaN/Inf,
không tạo giá trị 0. Script tổng hợp công khai số dòng thiếu/invalid.

## Liên kết với SAC

Train/smoke ghi thêm `RUN/sac_step_timing.jsonl` bằng `SACTimingCallback` ngay
trong `train.py`, kết hợp
với CheckpointCallback cũ, không sửa lớp SAC và không gọi synchronize.
File được mở `x`, không ghi đè file đã có; đóng cả khi learn lỗi/ngắt.

- `num_timesteps`: bộ đếm model tại callback sau `env.step`.
- `gradient_updates_completed_observed`: `_n_updates` đã hoàn tất được quan sát.
- `gradient_updates_at_training_start`: baseline tại đầu lần learn này.
- Callback chạy trước update SAC kế tiếp; bộ đếm không bao gồm update sau callback.
  Dòng callback cuối cũng có thể ít update hơn `result.json` vì update cuối
  diễn ra sau callback cuối.
- Đánh giá đầu tiên sau update dựa trên **lần đầu callback quan sát bộ đếm tăng**,
  không khẳng định toàn bộ khoảng chờ đó là optimizer hoặc timestamp update chính xác.
- Callback ghi lại info của transition, không đọc trạng thái env sau auto-reset.

## Lệnh chạy chẩn đoán mới 1.500 step

Không mở sẵn Gazebo/phiên train khác cùng domain. Không dùng `--mode smoke`
vì smoke thay learning_starts/batch/network và episode limit. Config hiện tại
`headless: true`; CLI không có cờ `--headless`, chỉ có `--gui` để bật GUI.

```bash
cd /home/tiendat/project/Ninobot_controlled_with_torque-add_rl_2
source /opt/ros/jazzy/setup.bash
colcon build --packages-select nino_navigation --symlink-install \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
source rl_training/.venv/bin/activate
export ROS_DOMAIN_ID=78
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION=nino_laptop_rl

python rl_training/train.py \
  --mode train \
  --map maps/hall_01.yaml \
  --config rl_training/config/sac.yaml \
  --steps 1500 \
  --seed 1 \
  --device cuda
```

Không resume model cũ; không thêm `--gui`; giữ config/learning_starts=1000 hiện
có. Checkpoint định kỳ mặc định của CLI là 100000, không trùng điểm bắt đầu
update trong bài 1500 step này. Các run bên dưới ghi rõ chế độ đã chạy;
không dùng pilot timing làm bằng chứng model học tốt.

Sau đó thay RUN bằng đúng thư mục ở dòng `Run:` vừa in:

```bash
RUN=/home/tiendat/project/Ninobot_controlled_with_torque-add_rl_2/rl_training/runs/train_THOI_GIAN_MOI
python rl_training/summarize_transition_timing.py "$RUN"
```

Script in tổng transition/reward dt, tỷ lệ của hai tổng, tổng phần chênh;
Mean/P95/Max decision gap và outside wall. Có callback thì tách theo lần đầu
quan sát update mới; dòng không nối được được đếm riêng. Thiếu callback thì
chỉ chia 1000 dòng đầu/phần còn lại và ghi rõ **xấp xỉ**, không chứng minh update.
Mọi dòng hữu hạn kể cả hiệu âm vẫn xuất hiện trong thống kê all; nếu clock
invalid còn có thống kê valid-only, không âm thầm làm sạch lỗi.

## Sửa ACK tại action biên ±1 (2026-11-02)

Float32 `1*0.3` tạo `0.30000001192092896`; controller clamp đúng `0.3`.
So ACK với giá trị publisher bằng atol=1e-8 gây từ chối lệnh hợp lệ vì chênh
1.19209e-8. `_sync_prepare_action()` hiện so với float64 được clamp bằng
`max_residual_torque` đọc từ controller. Không đổi lệnh publish, action scaling,
giới hạn mô-men; không tăng atol. Bản sửa so khớp ban đầu giữ timeout ACK
0,2 s. Luồng chờ hiện tại dùng ngân sách giao tiếp 0,75 s và vẫn giữ
watchdog 0,2 s như mô tả ở trên.

Lần dừng `train_20261102_013723_076373` đã lưu model/replay tại 15015 step,
14015 update, replay pos=15015. Quan sát cuối có IMU Y/Z bị clip về 10 như
quy ước observation cũ; actor cho deterministic action phải=-1, phù hợp điều
kiện tái hiện lỗi. Log cũ không lưu ACK của bước lỗi nên không coi đây là
chứng minh mọi timeout đều cùng nguyên nhân. Các timeout sau sẽ lưu
`episode_*/residual_ack_timeout.json` trước cleanup: lệnh gửi, giá trị mong đợi
sau clamp, limit controller, ACK cuối, trạng thái episode/controller và physics.

46 test trực tiếp đã đạt; một lượt headless 12 step với các action ±1 và
trung gian xác nhận ACK hợp lệ, dt vật lý đúng 0,1 s, simulation gap=0,
watchdog cycle=0. Model/replay nguồn giữ nguyên SHA. Hồ sơ:
`runs/residual_ack_fix_20261102/VALIDATION.json`. Không train tiếp tự động.

## Bằng chứng và giới hạn

Run chẩn đoán cũ đã chạy thật 1500 step / 500 gradient update:
`rl_training/runs/train_20261101_234555_254781`.
Trước/sau lần đầu callback quan sát update mới (step 1002): outside-step wall
mean 1,53 / 32,63 ms; tỷ lệ reward dt / elapsed sim 95,83% / 73,78%.
Tổng 173,759 sim s nhưng reward chỉ tính 151,465 s. Capture thụ động có khoảng
ngắt publish 222,86 ms và residual về 0 ở cuối khoảng đó.

Probe pause gốc nằm tại `pause_probe_retry/evidence.json` trong run này:
100 iterations làm physics tiến đúng 0,100 s; chờ 0,26 wall s rồi step không
publish mới thấy residual về 0; pause 0,70 wall s làm manager STOPPING.
Lần probe đầu lỗi stale TF trước khi kiểm tra pause cũng được giữ nguyên.

Hồ sơ kiểm tra sửa timing/watchdog:
`rl_training/runs/timing_watchdog_sync_validation_20261102`.
Kiểm chứng 15 step với hai khoảng chờ chủ động 0,85 wall s đã đạt:
simulation gap 0, dt thực 0,1 s, manager vẫn FOLLOWING, 5 mẫu diagnostics/step
và không mẫu watchdog-expired. Lỗi startup/control-bridge của lần thử trước
được giữ trong `integration.log`; lần đạt là `integration_retry.log`.

Pilot đồng bộ thật: `rl_training/runs/train_20261102_000319_549579`, 1500 step,
500 update, không resume, hyperparameter train thật. Tổng transition 150 s,
tổng reward dt 150 s, tỷ lệ 100%, decision gap sim và unaccounted sim bằng 0
ở cả trước/sau update đầu được quan sát. Sai số dt tối đa khoảng 8,6e-15 s
do biểu diễn float. 7500 mẫu chẩn đoán, không overflow, watchdog cycle count 0;
tuổi lệnh residual lớn nhất trong mẫu khoảng 20,55 ms. Đây là kiểm tra timing,
không là đánh giá chất lượng policy hoặc tính đầy đủ IMU cho reward.

Probe cuối trên code có khóa publish/sequence và lease revoke:
`fault_probe_retry_result.json`, 5 step đổi dấu action, có chờ 0,85 wall s.
23 mẫu active khớp action mới, 2 mẫu gate an toàn về 0. Khi ngừng heartbeat,
manager STOPPING sau khoảng 0,201 wall s với lý do heartbeat expired.
Lần `fault_probe` trước đó dùng assertion sai rằng mọi mẫu FOLLOWING phải có
residual; log giữ nguyên cho thấy cmd_vel lúc bắt đầu vẫn 0. Đã ghi rõ
`residual_gate_reason`, giữ cách chặn lệnh dừng. Trong pilot, 28 mẫu request
khác action actor đều thuộc cuối lượt STOPPING/SUCCEEDED, residual về 0;
không ép xuyên qua các gate để đạt assertion.

Các test trực tiếp có kiểm tra clock/lease, thứ tự publish giữa hai thread,
mất ACK, teardown khi RPC lỗi, overflow/boundary diagnostics, và ROS kiểm tra
watchdog residual/mất odometry/TF/cancel. Chưa kiểm chứng GUI, checkpoint I/O
lớn hoặc train dài. Các lần lỗi/gián đoạn vẫn nằm trong thư mục validation.
30 test liên quan đã đạt; py_compile và git diff --check đạt. `VALIDATION.json`
ghi phạm vi từng lần chạy: pilot dài nhất diễn ra trước các chỉnh sửa cuối về
khóa publish/lease revoke; probe 5 step sau đó kiểm tra nhánh đồng bộ mới nhất.

Các run timing ở trên là giai đoạn **trước** khi sửa reward. Hiện config mới
đã dùng cửa sổ nguồn IMU/pose và reward v2, xem README và
`runs/integrated_reward_20261102`. Log/config cũ không bị đổi. Không kết luận
timing là nguyên nhân duy nhất model suy giảm hoặc pilot chứng minh học tốt.
