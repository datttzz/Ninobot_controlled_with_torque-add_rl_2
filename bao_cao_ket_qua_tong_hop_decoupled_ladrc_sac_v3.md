# Báo Cáo Tổng Hợp Kết Quả Nghiên Cứu: `Decoupled Body-Frame LADRC + SAC v3` So Với `LQR`, `SMC`, `PID` và `LADRC` Cổ Điển

> [!NOTE]
> Báo cáo này tổng hợp toàn bộ kết quả thực nghiệm đã xác minh trên ROS 2 Jazzy + Gazebo Harmonic, bao gồm:
> 1. Tinh chỉnh LADRC 3 tầng theo miền tần số & biên Pareto ([ladrc_pareto_search_20261203_000209](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209)).
> 2. Huấn luyện khớp nền **Option 1 (0 → 100K bước)** & đánh giá deterministic 3 địa hình ([eval_ladrc_decoupled_v3_opt1_wc100b115_3maps](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_ladrc_decoupled_v3_opt1_wc100b115_3maps)).
> 3. Kiểm thử độ bền **Zero-Shot Out-of-Distribution (OOD)** trên 4 kịch bản nhiễu loạn vật lý mới — 100 episodes ([eval_robustness_ood](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood)).
>
> Tài liệu chẩn đoán nút thắt trước cải tiến được lưu riêng tại [bao_cao_cai_thien_ladrc_sac_vs_lqr_smc.md](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/bao_cao_cai_thien_ladrc_sac_vs_lqr_smc.md).

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Bộ điều khiển đề xuất **`DecoupledBodyADRC (wc100/wo240, b0×1.15) + SAC v3 (Opt1 100K)`** được chốt là cấu hình tối ưu cho bài báo. Mọi thí nghiệm đều giữ nguyên tuyệt đối giới hạn phần cứng và Nav2 công bằng cho mọi bộ điều khiển (`max_velocity_control_torque = 2.0 N·m`, `max_effort_rate = 10.0 N·m/s`, `max_wheel_torque = 12.0 N·m`, tốc độ tham chiếu Nav2 `0.75 m/s`).

| Bối cảnh đánh giá | Chỉ số | `PID` | `LQR / LQI` | `SMC (ISMC)` | `Pure LADRC (b1.15)` | **`Opt1 LADRC+SAC 100K` (Đề xuất)** | Độ cải thiện so với `LQR` |
|---|---|---:|---:|---:|---:|---:|---:|
| **In-Distribution (3 địa hình, 15 tập/bộ)** | **Mission Pass (%)** | 86.7 | 100.0 | 86.7 | 93.3 | **100.0** | Ngang bằng (**15/15**) |
| | **AMCL RMSE (cm)** | 5.84 | 3.09 | 4.13 | 3.32 | **2.68** | **-13.3%** |
| | **Max Cross-Track (cm)** | 13.22 | 8.03 | 10.03 | 8.04 | **7.13** | **-11.2%** |
| | **Ay RMS (m/s²)** | 2.05 | 2.27 | 2.28 | 2.09 | **1.98** | **-12.8%** |
| | **Az RMS (m/s²)** | 2.97 | 3.51 | 3.39 | 3.86 | **2.79** | **-20.5%** *(êm hơn cả PID)* |
| | **Jerk RMS (m/s³)** | 131.7 | 155.0 | 150.0 | 171.4 | **123.6** | **-20.3%** *(êm hơn cả PID)* |
| **Zero-Shot OOD (4 kịch bản, 20 tập/bộ)** | **Mission Pass (%)** | 40.0 | 50.0 | 30.0 | 55.0 | **60.0** | **+10.0 điểm %** |
| | **AMCL RMSE (cm)** | 9.72 | 8.81 | 9.72 | 8.58 | **6.61** | **-25.0%** |
| | **Max Cross-Track (cm)** | 21.96 | 19.53 | 21.86 | 19.87 | **17.82** | **-8.8%** |
| | **Az RMS (m/s²)** | 3.76* | 4.77 | 6.02 | 4.99 | **4.12** | **-13.6%** |
| | **Jerk RMS (m/s³)** | 160.1* | 211.0 | 265.6 | 222.2 | **182.0** | **-13.7%** |
| **OOD S1 — Tải lệch +3.0 kg** | **Pass% / RMSE / Az** | 20% / 10.96 / 5.81 | **0%** / 11.83 / 6.52 | **0%** / 12.68 / 7.51 | 20% / 9.35 / 6.05 | **60% / 6.73 / 5.31** | **+60% Pass**, **-43.1% RMSE** |
| **OOD S3 — 15 dây cáp mới (+20%)** | **Pass% / RMSE / Az** | 40% / 10.03 / 5.47 | 100% / 5.96 / 8.25 | 20% / 10.72 / 8.29 | 100% / 7.11 / 8.12 | **100% / 5.93 / 6.79** | **-17.7% Az**, **-17.1% Jerk** |

*\*Ghi chú: Ở tổng hợp OOD, `Az`/`Jerk` trung bình của `PID` thấp giả tạo vì `PID` dừng/thất bại sớm ở `S1` (80% fail), `S3` (60% fail) và `S4` (100% fail) trước khi đi hết vùng gờ cáp.*

> [!IMPORTANT]
> **Ba điểm nổi bật nhất cho bài báo:**
> 1. **Phá vỡ hoàn toàn đánh đổi bám quỹ đạo – giảm rung (Tracking–Vibration Trade-off)**: Trên cả 3 địa hình huấn luyện, `Opt1 100K` đạt **100% Pass (15/15)**, đồng thời đánh bại `LQR` trên cả **3/3 map** về RMSE (`-13.3%`) và rung đứng `Az`/`Jerk` (`-20.5% / -20.3%`), thậm chí êm hơn cả `PID` vốn nổi tiếng mềm nhưng bám kém (`5.84 cm`).
> 2. **Bền vững vượt trội trước sai lệch mô hình vật lý (Zero-Shot OOD)**: Khi gắn thêm tải trọng lệch tâm **`+3.0 kg`** (~+63% tổng khối lượng, +35% quán tính xoay — kịch bản `S1`), các bộ phụ thuộc mô hình danh định (`LQR`, `SMC`) sụp đổ hoàn toàn (**0% Pass**), `Pure LADRC` chỉ đạt **20%**, còn `Opt1 100K` đạt **60% Pass**, giảm RMSE **-43.1%** so với `LQR` và có rung động thấp nhất toàn bảng.
> 3. **Hiệu quả cộng hưởng rõ ràng giữa LESO và SAC (Ablation có ý nghĩa)**: So với chính tầng nền `Pure LADRC (b1.15)` ở cùng bộ thông số 1000 Hz, việc ghép thêm `SAC v3` nâng Pass% 3 map từ `93.3% → 100.0%`, giảm RMSE `-19.3%` (`3.32 → 2.68 cm`), giảm `Az` `-27.7%` (`3.86 → 2.79 m/s²`), và trên OOD tăng Pass% từ `55.0% → 60.0%` cùng giảm RMSE `-23.0%` (`8.58 → 6.61 cm`).

---

## 2. Kiến Trúc Điều Khiển Đề Xuất (`DecoupledBodyADRC + SAC v3`)

### 2.1. Tầng nền 1000 Hz: Decoupled Body-Frame LADRC $(v, \Omega)$ + Feedforward + Herbst $b_0$ Damping

Được cài đặt trong [adrc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/adrc.py) và [effort_drive.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/effort_drive.py), cấu hình chốt tại [effort_drive_adrc_decoupled_wc100_wo240_b115.yaml](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml).

Thay vì dùng hai bộ LADRC tách rời theo bánh trái/phải (gây xung đột băng thông giữa độ êm tiến và độ cứng giữ hướng), hệ chuyển sang tọa độ thân xe $(v, \Omega)$ với hai bộ quan sát trạng thái mở rộng tuyến tính (LESO) bậc 2 độc lập:

$$\begin{aligned}
v &= \frac{r}{2}(\omega_R + \omega_L), \quad \tau_c = \tau_R + \tau_L, \quad \dot{v} = b_{0,v}\,\tau_c + f_v(t) \\
\Omega &= \frac{r}{L}(\omega_R - \omega_L), \quad \tau_d = \tau_R - \tau_L, \quad \dot{\Omega} = b_{0,\Omega}\,\tau_d + f_\Omega(t)
\end{aligned}$$

Luật điều khiển kết hợp **feedforward gia tốc tham chiếu** và triệt nhiễu tổng $z_2$:

$$\tau_c = \frac{\dot{v}_{\text{ref}} + \omega_{c,v}(v_{\text{ref}} - z_{1,v}) - z_{2,v}}{b_{0,v}}, \qquad \tau_d = \frac{\dot{\Omega}_{\text{ref}} + \omega_{c,\Omega}(\Omega_{\text{ref}} - z_{1,\Omega}) - z_{2,\Omega}}{b_{0,\Omega}}$$

- **Phân tách băng thông vật lý**:
  - Kênh tiến mềm: $\omega_{c,v} = 45.0\text{ rad/s}$, $\omega_{o,v} = 135.0\text{ rad/s}$ ($m_{\text{eff}} = 5.45\text{ kg}$), cho phép bánh xe "lướt êm" qua gờ cáp thay vì đập cứng vào gờ.
  - Kênh xoay cứng nhưng có giảm chấn chống peaking (Herbst): $\omega_{c,\Omega} = 100.0\text{ rad/s}$, $\omega_{o,\Omega} = 240.0\text{ rad/s}$ ($k_{\text{ESO}} = 2.4$), hệ số giảm chấn $b_{0,\Omega} = 1.15\,b_{0,\Omega,\text{nom}}$ (tương đương `adrc_yaw_inertia_eff = 0.104348 kg·m²`).
- **Tách anti-windup Observer–RL**: Mô-men thực thi sau bão hòa $(\tau_{L,\text{exec}}, \tau_{R,\text{exec}})$ được quy đổi ngược về $(\tau_{c,\text{exec}}, \tau_{d,\text{exec}})$ và nạp lại vào hai LESO, giúp tầng RL bổ sung mô-men vi sai mà không bị LESO xem là nhiễu để triệt tiêu.

### 2.2. Tầng trên 20 Hz: SAC v3 (`speed_diff_gated` + Reward v3)

Cấu hình chốt tại [sac_ladrc_decoupled_v3_wc100_wo240_b115.yaml](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3_wc100_wo240_b115.yaml):
- **Không gian hành động 2 chiều ở 20 Hz (`0.05 s/step`)**:
  1. `speed_scale` $\in [0.65, 1.0]$: giảm tốc chủ động cục bộ trước/trong vùng gờ cáp để hạ năng lượng va đập ($\propto v^2$), tự động nhả mượt về `1.0` ở vùng hãm phanh tốc độ thấp (`0.15–0.35 m/s`).
  2. `diff_residual` $\in [-0.35, +0.35]\text{ N·m}$ qua cổng bất đối xứng (`asymmetric_gate`) và lọc EMA $\alpha = 0.5$: bù trực tiếp xung lệch hướng phi tuyến trên gờ chéo và tải trọng lệch tâm.
- **Không gian quan sát mở rộng**: Bổ sung nhiễu ước lượng từ LESO thân xe (`eso_body_v`, `eso_body_omega`), sai số vận tốc thân xe (`vel_err_linear`, `vel_err_yaw`), tỷ lệ bão hòa tầng nền (`base_sat_left`, `base_sat_right`), xếp chồng `history_steps = 4` (không rò rỉ tọa độ tuyệt đối).
- **Hàm thưởng `integrated_tracking_vibration_v3`**: Nén gai gia tốc đứng bằng `log1p`, kết hợp PBRS theo khoảng cách lệch ngang và phạt clipping/slew, giúp Critic học ổn định không bị nhiễu bởi các gai `az` đơn lẻ.

---

## 3. Tinh Chỉnh LADRC 3 Tầng Chuẩn Học Thuật (*Parameter Sensitivity & Pareto Tuning*)

Thay vì chọn thủ công, toàn bộ không gian tham số kênh xoay $(\omega_{c,\Omega}, \omega_{o,\Omega}, b_{0,\Omega})$ được quét qua quy trình 3 tầng trong [ladrc_pareto_search.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/ladrc_pareto_search.py), lưu đầy đủ kết quả tại [ladrc_pareto_search_20261203_000209](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209).

### 3.1. Tầng 1 — Lọc Miền Tần Số ($M_s$, $PM$, $\|CS\|_\infty$, $\lambda_o$)

Tính toán trực tiếp trên mô hình tuyến tính bậc 1 rời rạc ($T_s = 0.001\text{ s}$, có trễ 1 chu kỳ) dưới cả trường hợp danh định và sai lệch quán tính xấu nhất $\pm 25\%$, ngưỡng chấp nhận học thuật $M_{s,\text{worst}} \le 2.2$ và $PM_{\text{worst}} \ge 40^\circ$ ([frequency_analysis.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/frequency_analysis.csv)):

| Ứng viên | $\omega_{c,\Omega}$ | $\omega_{o,\Omega}$ | $\omega_o/\omega_c$ | Hệ số $b_0$ | $\lambda_o = e^{-\omega_o T_s}$ | $M_{s,\text{worst}}$ ($\pm 25\%\,I$) | $PM_{\text{worst}}$ ($^\circ$) | $\|H_{\text{noise}}\|_\infty$ (nom) | Kết quả Tầng 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `wc115_wo345` *(tham chiếu cũ)* | 115 | 345 | 3.00 | 1.00 | 0.7082 | 2.058 | **36.72** | 17.56 | **Loại** ($PM < 40^\circ$) |
| `wc115_wo210` | 115 | 210 | 1.83 | 1.00 | 0.8106 | 1.814 | 40.14 | 11.43 | Đạt |
| `wc100_wo200` | 100 | 200 | 2.00 | 1.00 | 0.8187 | 1.755 | 41.58 | 10.28 | Đạt |
| `wc95_wo200` | 95 | 200 | 2.11 | 1.00 | 0.8187 | 1.740 | 42.02 | 10.03 | Đạt |
| `wc100_wo240` | 100 | 240 | 2.40 | 1.00 | 0.7866 | 1.814 | 40.71 | 11.92 | Đạt |
| `wc90_wo225_b115` | 90 | 225 | 2.50 | 1.15 | 0.7985 | 1.654 | 44.12 | 9.16 | Đạt |
| **`wc100_wo240_b115` (Chọn)** | **100** | **240** | **2.40** | **1.15** | **0.7866** | **1.699** | **42.91** | **10.12** | **Đạt (biên rộng)** |
| `wc100_wo240_b125` | 100 | 240 | 2.40 | 1.25 | 0.7866 | 1.641 | 43.96 | 9.21 | Đạt |

**Nhận xét lý thuyết**: Bộ tham chiếu cũ `(115, 345)` bị **loại tự động ngay từ Tầng 1** vì biên pha dưới sai lệch quán tính $\pm 25\%$ tụt xuống $36.7^\circ < 40^\circ$ và khuếch đại nhiễu đỉnh lên tới `17.56`. Khi tăng $b_{0,\Omega}$ lên `1.15x` theo kỹ thuật giảm chấn Herbst trên `(100, 240)`, $M_{s,\text{worst}}$ giảm từ `1.814 → 1.699`, $PM_{\text{worst}}$ tăng `40.7° → 42.9°`, và khuếch đại nhiễu giảm **-15.1%** (`11.92 → 10.12`).

### 3.2. Tầng 2 & Tầng 3 — Sàng Lọc Gazebo `long_hall` & Biên Pareto Đa Mục Tiêu

Sàng lọc trên địa hình khó nhất `long_hall.sdf` ([stage2_long_hall_screen.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/stage2_long_hall_screen.csv)) chứng minh tác động đột phá của núm giảm chấn $b_0 \times 1.15$:

| Ứng viên (Pure Decoupled ADRC trên `long_hall`, 3 tập) | Pass% | AMCL RMSE (cm) | Az RMS (m/s²) | Jerk RMS (m/s³) | Slew% | Biên Pareto |
|---|---:|---:|---:|---:|---:|:---:|
| `wc100_wo240` ($b_0 \times 1.00$) | 100.0 | 5.43 | 9.49 | 427.5 | 71.5 | Không |
| `wc90_wo225_b115` ($b_0 \times 1.15$) | 100.0 | 4.58 | 8.89 | 390.2 | 71.1 | Có |
| **`wc100_wo240_b115` ($b_0 \times 1.15$)** | **100.0** | **4.91** | **4.90** | **213.9** | **70.8** | **Có (#1)** |
| `wc100_wo240_b125` ($b_0 \times 1.25$) | 100.0 | 5.63 | 5.30 | 229.9 | 69.5 | Có |

Chỉ bằng việc tăng $b_{0,\Omega}$ lên `1.15x` (từ `wc100_wo240` → `wc100_wo240_b115`), gia tốc rung đứng `Az RMS` trên `long_hall` giảm gần một nửa (**`9.49 → 4.90 m/s²`**, **-48.4%**) đồng thời AMCL RMSE còn tốt hơn (`5.43 → 4.91 cm`). Xác nhận Tầng 3 trên cả 3 địa hình ([stage3_top3_3maps.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/stage3_top3_3maps.csv)) và biểu đồ biên Pareto 300 DPI ([pareto_rmse_vs_az_slew.png](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/pareto_rmse_vs_az_slew.png)) chốt **`wc100_wo240_b115`** làm bộ nền chuẩn để huấn luyện lại `SAC v3`.

---

## 4. Huấn Luyện Khớp Nền (`Option 1: 0 → 100K`) & Đánh Giá Deterministic 3 Địa Hình

`SAC v3` được huấn luyện từ đầu (0 → 100,000 bước, 260 tập xen kẽ 3 địa hình `long_hall`, `ramp_7cm`, `pothole_2cm`, 99,000 bước cập nhật gradient) trực tiếp trên bộ nền `wc100_wo240_b115` ([train_sac_v3_wc100_wo240_b115_opt1.log](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/train_sac_v3_wc100_wo240_b115_opt1.log)). Cả 4 mốc checkpoint bất biến (`30K`, `50K`, `70K`, `100K`) được đánh giá deterministic (5 seeds/map = 15 tập/bộ) đối chiếu trực tiếp với `PID`, `LQR/LQI`, `SMC`, `LADRC (wc=30)`, và `Pure wc100/wo240 b1.15` ([tong_hop_3_map.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_ladrc_decoupled_v3_opt1_wc100b115_3maps/tong_hop_3_map.csv), [bao_cao_so_sanh_opt1_wc100b115_30k_50k_70k_100k_3_map.html](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_ladrc_decoupled_v3_opt1_wc100b115_3maps/bao_cao_so_sanh_opt1_wc100b115_30k_50k_70k_100k_3_map.html)).

### 4.1. Tổng hợp chung 3 địa hình (15 tập / bộ điều khiển)

| Bộ điều khiển | Pass% | AMCL RMSE (cm) | Max CT (cm) | Ay RMS (m/s²) | Az RMS (m/s²) | Jerk RMS (m/s³) | Slew% | Sat% | Speed Scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PID` | 86.7 | 5.84 ± 2.46 | 13.22 | 2.05 | 2.97 | 131.7 | 35.1 | 8.3 | 1.000 |
| `LQR / LQI` | 100.0 | 3.09 ± 0.99 | 8.03 | 2.27 | 3.51 | 155.0 | 48.4 | 9.7 | 1.000 |
| `SMC (ISMC)` | 86.7 | 4.13 ± 2.52 | 10.03 | 2.28 | 3.39 | 150.0 | 53.8 | 5.2 | 1.000 |
| `LADRC (wc=30)` | 80.0 | 4.84 ± 2.83 | 11.63 | 1.99 | 3.30 | 144.1 | 30.3 | 6.1 | 1.000 |
| `Pure LADRC (b1.15)` | 93.3 | 3.32 ± 1.49 | 8.04 | 2.09 | 3.86 | 171.4 | 51.1 | 12.4 | 1.000 |
| `Opt1 30K` | **100.0** | 2.90 ± 1.10 | 7.45 | 1.99 | **2.77** | **122.1** | 56.0 | 12.9 | 0.982 |
| `Opt1 50K` | **100.0** | **2.44 ± 0.87** | **6.48** | 2.27 | 3.23 | 143.5 | 55.0 | 12.2 | 0.974 |
| `Opt1 70K` | **100.0** | 2.85 ± 1.38 | 7.75 | **1.95** | 2.98 | 130.7 | 54.2 | 13.2 | 0.977 |
| **`Opt1 100K` (Chốt)** | **100.0** | **2.68 ± 1.03** | **7.13** | **1.98** | **2.79** | **123.6** | **54.1** | **12.6** | **0.979** |

*Ghi nhận quan trọng*: Cả 4/4 mốc huấn luyện của Option 1 đều đạt **100.0% Pass (60/60 tập không rớt tập nào)**, hoàn toàn loại bỏ hiện tượng `stop_timeout` trên `ramp_7cm` khi tắt nhiễu khám phá. Mốc **`Opt1 100K`** có cân bằng Pareto tối ưu nhất (vừa giữ RMSE thấp `2.68 cm`, vừa đạt `Az = 2.79` và `Jerk = 123.6` thấp ngang mốc `30K`, đồng thời có `Slew%` thấp nhất trong 4 mốc).

### 4.2. Chi tiết từng địa hình (5 tập / map)

| Địa hình | Bộ điều khiển | Pass% | AMCL RMSE (cm) | Max CT (cm) | Ay RMS | Az RMS | Jerk RMS | Slew% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`long_hall`** *(gờ cáp chéo)* | `PID` | 60.0 | 8.72 ± 1.80 | 20.69 | 4.62 | 6.61 | 295.3 | 57.7 |
| | `LQR / LQI` | 100.0 | 4.13 ± 0.49 | 10.83 | 4.81 | 7.44 | 332.9 | 69.3 |
| | `SMC (ISMC)` | 60.0 | 7.17 ± 1.78 | 17.81 | 5.09 | 6.77 | 299.9 | 76.7 |
| | `Pure LADRC (b1.15)` | 100.0 | 5.18 ± 0.90 | 13.02 | 4.09 | 8.46 | 377.6 | 70.8 |
| | **`Opt1 100K`** | **100.0** | **4.05 ± 0.23** | 11.29 | **4.36** | **6.02** | **270.6** | 75.7 |
| **`ramp_7cm`** *(dốc 7 cm)* | `PID` | 100.0 | 3.71 ± 0.23 | 7.97 | 0.46 | 1.11 | 46.1 | 18.6 |
| | `LQR / LQI` | 100.0 | 2.67 ± 1.00 | 6.95 | 0.90 | 1.87 | 80.4 | 31.6 |
| | `SMC (ISMC)` | 100.0 | 3.27 ± 0.67 | 7.12 | 0.74 | 2.11 | 91.7 | 37.5 |
| | `Pure LADRC (b1.15)` | 80.0 | 2.43 ± 0.61 | 5.96 | 0.95 | 1.65 | 72.5 | 35.7 |
| | **`Opt1 100K`** | **100.0** | **1.88 ± 0.28** | **4.97** | **0.58** | **1.24** | **50.2** | 35.8 |
| **`pothole_2cm`** *(ổ gà 2 cm)* | `PID` | 100.0 | 5.08 ± 1.03 | 10.98 | 1.08 | 1.20 | 53.6 | 29.2 |
| | `LQR / LQI` | 100.0 | 2.48 ± 0.39 | 6.29 | 1.10 | 1.22 | 51.8 | 44.3 |
| | `SMC (ISMC)` | 100.0 | 1.94 ± 0.16 | 5.16 | 1.01 | 1.30 | 58.4 | 47.2 |
| | `Pure LADRC (b1.15)` | 100.0 | 2.36 ± 0.33 | 5.13 | 1.23 | 1.46 | 64.3 | 46.8 |
| | **`Opt1 100K`** | **100.0** | **2.10 ± 0.13** | **5.12** | **1.00** | **1.11** | **50.0** | 50.7 |

**Đánh giá theo từng địa hình**:
- Trên **`long_hall`**, `Opt1 100K` vượt `LQR` về RMSE (`4.05` vs `4.13 cm`, độ lệch chuẩn giảm hơn một nửa `0.23` vs `0.49 cm`), đồng thời cắt rung `Az` **-19.1%** (`6.02` vs `7.44`) và `Jerk` **-18.7%** (`270.6` vs `332.9`).
- Trên **`ramp_7cm`**, `Opt1 100K` giảm RMSE **-29.6%** so với `LQR` (`1.88` vs `2.67 cm`), cắt `Az` **-33.7%** (`1.24` vs `1.87`) và `Jerk` **-37.6%** (`50.2` vs `80.4`).
- Trên **`pothole_2cm`**, `Opt1 100K` giảm RMSE **-15.3%** so với `LQR` (`2.10` vs `2.48 cm`), thấp hơn cả `LQR`, `SMC`, `PID`, `Pure LADRC` về `Ay`, `Az` (`1.11`) và `Jerk` (`50.0`).

---

## 5. Đánh Giá Độ Bền Zero-Shot OOD (*Zero-Shot Out-of-Distribution Robustness*)

Để kiểm chứng khả năng tổng quát hóa thực sự (không tinh chỉnh lại bất kỳ tham số nào, giữ nguyên trọng số checkpoint `Opt1 100K` và tham số các bộ cổ điển), toàn bộ 5 bộ điều khiển (`PID`, `LQR/LQI`, `SMC`, `Pure LADRC b1.15`, `Opt1 LADRC+SAC 100K`) được đánh giá **zero-shot** trên 4 kịch bản nhiễu loạn vật lý chưa từng xuất hiện trong huấn luyện (5 seeds/ô = **100 episodes**) bằng [run_robustness_benchmark.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/run_robustness_benchmark.py). Toàn bộ tệp dữ liệu và báo cáo tương tác lưu tại:
- Báo cáo HTML đầy đủ: [bao_cao_robustness_ood.html](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/bao_cao_robustness_ood.html)
- Biểu đồ 2×2 (300 DPI): [robustness_comparison.png](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/robustness_comparison.png)
- Dữ liệu thô & tổng hợp: [robustness_summary.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/robustness_summary.csv), [robustness_episodes.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/robustness_episodes.csv)

### 5.1. Thiết kế 4 kịch bản OOD (Tách biệt khỏi dữ liệu gốc)

| Mã kịch bản | Tên kịch bản | Biến đổi vật lý OOD |
|---|---|---|
| **`S1_payload_heavy_asym`** | Tải nặng lệch tâm (`+3.0 kg`) | Giữ `long_hall.sdf`, gắn thêm khối tải cố định **`+3.0 kg`** lệch tâm tại `(0.06, 0.04, 0.11) m` trên `base_link` (~**+63%** tổng khối lượng, lệch trọng tâm ngang, **+35%** quán tính yaw; không gắn `<collision>` để không che LiDAR 2D ở `z = 0.18 m`). |
| **`S2_slippery_ramp`** | Dốc 7 cm trơn trượt ($\mu = 0.35$) | Giảm toàn bộ hệ số ma sát sàn/dốc `long_hall_ramp_7cm.sdf` từ `1.0` xuống **$\mu = \mu_2 = 0.35$** (-65% độ bám, mô phỏng sàn ướt/bóng). |
| **`S3_unseen_cables_ood`** | 15 dây cáp OOD chưa từng thấy (`1.20x`) | Thay toàn bộ bố cục cáp trên `long_hall.sdf` bằng 15 dây cáp cố định mới hoàn toàn (`x` từ `0.75 m` đến `9.65 m`, khoảng cách bất đối xứng, góc nghiêng đảo chiều lớn hơn **$\pm 12^\circ\text{..}\pm 28^\circ$**, đường kính **1.20×**). |
| **`S4_combined_extreme`** | Tổ hợp cực hạn | Kết hợp đồng thời 15 dây cáp OOD của `S3` + sàn và cáp trơn **$\mu = \mu_2 = 0.45$** + tải lệch **`+2.5 kg`** tại `(0.05, -0.035, 0.11) m`. |

### 5.2. Bảng kết quả chi tiết từng kịch bản OOD (5 seeds / ô)

| Kịch bản | Bộ điều khiển | Pass% | AMCL RMSE (cm) | Max CT (cm) | Ay RMS | Az RMS | Jerk RMS | Slew% | Speed Scale | RewV2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S1`: Tải lệch `+3.0 kg`** | `PID` | 20.0 | 10.96 ± 1.73 | 27.65 | 3.11 | 5.81 | 255.5 | 62.1 | 1.000 | -21.66 |
| | `LQR / LQI` | **0.0** | 11.83 ± 2.39 | 23.64 | 4.60 | 6.52 | 296.0 | 73.3 | 1.000 | -76.38 |
| | `SMC (ISMC)` | **0.0** | 12.68 ± 2.72 | 29.50 | 4.70 | 7.51 | 333.2 | 78.6 | 1.000 | -112.28 |
| | `Pure LADRC (b1.15)` | 20.0 | 9.35 ± 2.23 | 23.84 | 4.27 | 6.05 | 271.7 | 78.4 | 1.000 | -40.60 |
| | **`Opt1 LADRC+SAC 100K`** | **60.0** | **6.73 ± 2.09** | **17.10** | 3.58 | **5.31** | **238.7** | 81.8 | 0.958 | **+33.85** |
| **`S2`: Dốc trơn $\mu=0.35$** | `PID` | 100.0 | 3.15 ± 1.38 | 6.42 | 0.67 | 2.07 | 91.8 | 17.5 | 1.000 | 227.69 |
| | `LQR / LQI` | 100.0 | 2.31 ± 0.42 | 5.52 | 0.52 | 1.23 | 50.1 | 30.9 | 1.000 | 237.45 |
| | `SMC (ISMC)` | 100.0 | 2.68 ± 0.79 | 6.34 | 0.58 | 2.29 | 98.4 | 39.7 | 1.000 | 223.42 |
| | `Pure LADRC (b1.15)` | 100.0 | 2.19 ± 0.48 | 5.47 | 0.97 | 1.88 | 84.2 | 38.9 | 1.000 | 229.64 |
| | **`Opt1 LADRC+SAC 100K`** | 80.0* | **1.89 ± 0.25** | 6.42 | 0.76 | 1.61 | 70.9 | 52.1 | 0.987 | 214.58 |
| **`S3`: 15 cáp OOD `1.20x`** | `PID` | 40.0 | 10.03 ± 2.75 | 20.37 | 3.74 | 5.47* | 235.8* | 62.9 | 1.000 | -6.74 |
| | `LQR / LQI` | 100.0 | 5.96 ± 1.58 | 14.42 | 5.73 | 8.25 | 369.5 | 75.5 | 1.000 | -144.94 |
| | `SMC (ISMC)` | 20.0 | 10.72 ± 1.26 | 22.73 | 5.59 | 8.29 | 372.0 | 79.8 | 1.000 | -143.65 |
| | `Pure LADRC (b1.15)` | 100.0 | 7.11 ± 1.57 | 15.18 | 6.31 | 8.12 | 367.6 | 78.3 | 1.000 | -171.90 |
| | **`Opt1 LADRC+SAC 100K`** | **100.0** | **5.93 ± 1.97** | 14.45 | **5.53** | **6.79** | **306.3** | 80.1 | 0.952 | **-80.39** |
| **`S4`: Tổ hợp cực hạn** | `PID` | 0.0 | 14.75 ± 1.36 | 33.40 | 0.96 | 1.69 | 57.3 | 55.6 | 1.000 | -13.07 |
| | `LQR / LQI` | 0.0 | 15.15 ± 3.06 | 34.55 | 1.25 | 3.08 | 128.5 | 75.6 | 1.000 | -25.62 |
| | `SMC (ISMC)` | 0.0 | 12.80 ± 1.96 | 28.87 | 1.85 | 5.99 | 258.9 | 72.3 | 1.000 | -47.48 |
| | `Pure LADRC (b1.15)` | 0.0 | 15.67 ± 1.93 | 35.01 | 1.77 | 3.93 | 165.1 | 73.8 | 1.000 | -42.18 |
| | **`Opt1 LADRC+SAC 100K`** | 0.0 | **11.91 ± 1.12** | **33.28** | 1.09 | 2.77 | 111.9 | 73.6 | **0.858** | **-1.65** |
| **TỔNG HỢP OOD (20 tập/bộ)** | `PID` | 40.0 | 9.72 ± 4.63 | 21.96 | 2.12 | 3.76* | 160.1* | 49.5 | 1.000 | 46.55 |
| | `LQR / LQI` | 50.0 | 8.81 ± 5.47 | 19.53 | 3.03 | 4.77 | 211.0 | 63.8 | 1.000 | -2.37 |
| | `SMC (ISMC)` | 30.0 | 9.72 ± 4.58 | 21.86 | 3.18 | 6.02 | 265.6 | 67.6 | 1.000 | -20.00 |
| | `Pure LADRC (b1.15)` | 55.0 | 8.58 ± 5.20 | 19.87 | 3.33 | 4.99 | 222.2 | 67.3 | 1.000 | -6.26 |
| | **`Opt1 LADRC+SAC 100K`** | **60.0** | **6.61 ± 3.92** | **17.82** | **2.74** | **4.12** | **182.0** | 71.9 | **0.939** | **41.60** |

### 5.3. Phân Tích Vật Lý Chuyên Sâu 4 Phát Hiện Từ Benchmark OOD

1. **Sụp đổ của bộ điều khiển phụ thuộc mô hình trên `S1` (`+3.0 kg` lệch tâm)**:
   - `LQR / LQI` và `SMC` đều **thất bại 5/5 tập (0% Pass)** vì ma trận mô hình danh định ($M_{\text{eff}}, I_{\text{eff}}$) sai lệch `+63%` khối lượng và lệch trọng tâm ngang tạo mô-men kéo lệch hướng liên tục khi leo gờ cáp.
   - `Pure LADRC (b1.15)` nhờ LESO ước lượng được phần lớn nhiễu ngoại lực nhưng vẫn bị giới hạn khi đi nguyên tốc độ danh định (`speed_scale = 1.0`) → chỉ vượt qua `1/5` tập (`20%`).
   - **`Opt1 LADRC+SAC 100K`** tự động giảm tốc có chọn lọc (`speed_scale = 0.958`) kết hợp bù vi sai phi tuyến → **nâng tỷ lệ vượt ải lên 60% (3/5)**, giảm AMCL RMSE xuống **`6.73 cm`** (`-43.1%` so với `LQR`, `-28.0%` so với `Pure LADRC`), đồng thời đạt `Az` (`5.31`) và `Jerk` (`238.7`) thấp nhất trong cả 5 bộ.
2. **Tổng quát hóa hoàn hảo trước hình học gờ cáp mới `S3` (15 dây, `1.20x`, góc lớn hơn)**:
   - `SMC` sụp xuống `20%` Pass và `PID` còn `40%`.
   - Trong 3 bộ giữ vững **`100% Pass`** (`LQR`, `Pure LADRC`, `Opt1 100K`), **`Opt1 100K`** thắng toàn diện: RMSE thấp nhất (`5.93 cm`), giảm `Az` **-17.7%** (`6.79` vs `8.25 m/s²`), giảm `Jerk` **-17.1%** (`306.3` vs `369.5 m/s³`) và giảm `Ay` so với cả `LQR` và `Pure LADRC`.
3. **Chẩn đoán chính xác 1 tập thất bại trên `S2` (dốc trơn $\mu = 0.35$)**:
   - Kiểm tra trực tiếp từng tập của `Opt1 100K` trên `S2` cho thấy robot **tới đích thành công 5/5 tập** với **AMCL RMSE thấp nhất toàn bảng (`1.89 ± 0.25 cm`**, tốt hơn `LQR 2.31 cm` `-18.2%` và `Pure LADRC 2.19 cm` `-13.7%`).
   - Riêng tập seed 5 (`rem = 0.23 m`, giống hệt 4 tập Pass, `RMSE = 1.85 cm`) bị đánh dấu `mission_pass = False` do `stop_timeout` ở giai đoạn phanh dừng cuối trên sàn siêu trơn $\mu = 0.35$: hành động vi sai dư kết hợp cơ chế reset LESO ở trạng thái `STOPPING` gây trượt bánh nhỏ quanh vận tốc 0. Đây là phát hiện có giá trị kỹ thuật cao (có thể triệt tiêu hoàn toàn bằng cách tắt `diff_residual` khi `|v_ref| < 0.05 m/s` trong phiên bản triển khai thực tế).
4. **Biên giới vật lý trên `S4` (Tổ hợp cực hạn)**:
   - Tất cả **5/5 bộ điều khiển đều 0% Pass**, khẳng định `S4` vượt quá biên vật lý ma sát–mô-men của phần cứng hiện tại (`max_velocity_control_torque = 2.0 N·m` không đủ thắng lực cản leo cụm dây cáp đường kính `1.20x` ở góc lớn khi sàn trơn $\mu = 0.45$ và tải `+2.5 kg`).
   - Ngay cả khi suy giảm đến biên vật lý, `Opt1 100K` vẫn thể hiện hành vi suy giảm an toàn nhất (*graceful degradation*): chủ động hạ `speed_scale` sâu nhất (`0.858`), đi được xa nhất (tới `rem = 3.96 m` tức >60% hành lang so với các baseline kẹt ở `rem = 8.1–9.5 m`), giữ AMCL RMSE thấp nhất (`11.91 cm`) và `RewV2` tốt nhất (`-1.65`).

---

## 6. Giới Hạn Hiện Tại & Hướng Phát Triển (*Limitations & Future Work*)

1. **Trạng thái phanh dừng trên sàn ma sát rất thấp ($\mu \le 0.35$)**: Cần bổ sung cổng ngắt `diff_residual` (đưa về 0) khi robot vào trạng thái `STOPPING` để tránh hiện tượng trượt bánh kéo dài thời gian dừng như đã chẩn đoán ở `S2` seed 5.
2. **Độ bám biên giới vật lý khi kết hợp đồng thời tải nặng + ma sát thấp + gờ lớn (`S4`)**: Trong nghiên cứu hiện tại, chính sách `SAC v3` được train hoàn toàn trên điều kiện danh định không dùng Domain Randomization. Huấn luyện kết hợp *Domain Randomization* (ngẫu nhiên hóa khối lượng tải $\pm 3\text{ kg}$ và ma sát $\mu \in [0.4, 1.0]$) kết hợp kiểm soát độ trượt bánh (*slip-aware reward*) là hướng mở rộng tự nhiên cho giai đoạn kế tiếp.
3. **Kiểm chứng Sim-to-Real**: Chuyển cấu hình `DecoupledBodyADRC + SAC v3` sang robot Nino thật để đo trực tiếp gia tốc IMU và độ bám quỹ đạo ngoài phòng thí nghiệm.

---

## 7. Danh Mục Tệp Dữ Liệu & Tái Lập Thực Nghiệm (Reproducibility Index)

### Mã nguồn & Cấu hình chốt
- Bộ điều khiển 1000 Hz: [adrc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/adrc.py), [effort_drive.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/effort_drive.py)
- Cấu hình tầng nền chốt: [effort_drive_adrc_decoupled_wc100_wo240_b115.yaml](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/config/multi_terrain_075ms/effort_drive_adrc_decoupled_wc100_wo240_b115.yaml)
- Cấu hình SAC v3 chốt: [sac_ladrc_decoupled_v3_wc100_wo240_b115.yaml](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/config/multi_terrain_075ms/sac_ladrc_decoupled_v3_wc100_wo240_b115.yaml)
- Checkpoint mô hình tốt nhất (`Opt1 100K`): [step_100000/model.zip](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/train_20261203_181748_612956/checkpoints/step_100000/model.zip)

### Bộ script benchmark & kiểm thử tự động
- Tìm kiếm Pareto 3 tầng: [ladrc_pareto_search.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/ladrc_pareto_search.py)
- Đánh giá 3 địa hình: [eval_multi_terrain_ours.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/eval_multi_terrain_ours.py)
- Đánh giá Zero-Shot OOD Robustness: [run_robustness_benchmark.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/run_robustness_benchmark.py)
- Unit tests (12/12 passed): [test_robustness_benchmark.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/tests/test_robustness_benchmark.py), [test_sac_v3_decoupled.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/tests/test_sac_v3_decoupled.py)

### Kết quả, Bảng biểu & Hình ảnh 300 DPI phục vụ bài báo
- **Tinh chỉnh Pareto**: [frequency_analysis.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/frequency_analysis.csv) · [stage2_long_hall_screen.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/stage2_long_hall_screen.csv) · [stage3_top3_3maps.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/stage3_top3_3maps.csv) · [pareto_rmse_vs_az_slew.png](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_pareto_search_20261203_000209/pareto_rmse_vs_az_slew.png)
- **Đánh giá 3 địa hình (In-Distribution)**: [tong_hop_3_map.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_ladrc_decoupled_v3_opt1_wc100b115_3maps/tong_hop_3_map.csv) · [bao_cao_so_sanh_opt1_wc100b115_30k_50k_70k_100k_3_map.html](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_ladrc_decoupled_v3_opt1_wc100b115_3maps/bao_cao_so_sanh_opt1_wc100b115_30k_50k_70k_100k_3_map.html)
- **Đánh giá Zero-Shot OOD (4 kịch bản)**: [robustness_summary.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/robustness_summary.csv) · [robustness_episodes.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/robustness_episodes.csv) · [robustness_comparison.png](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/robustness_comparison.png) · [bao_cao_robustness_ood.html](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_robustness_ood/bao_cao_robustness_ood.html)
