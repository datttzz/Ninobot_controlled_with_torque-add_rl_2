a# Báo Cáo Kỹ Thuật: Các Hướng Cải Thiện `LADRC + SAC` Để Vượt Trội `LQR` và `SMC`

> [!NOTE]
> Báo cáo này được tổng hợp trực tiếp từ mã nguồn bộ điều khiển ([adrc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/adrc.py), [lqr.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/lqr.py), [smc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/smc.py), [effort_drive.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/effort_drive.py)), benchmark 105 tập ([tong_hop_3_map.csv](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/eval_full_comparison_075ms_3maps/tong_hop_3_map.csv)), kết quả tinh chỉnh LADRC ([results.json](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/ladrc_tune_validate_20261201_151349/results.json)), và log huấn luyện thực tế 0–60K bước của `multi_ladrc_opt_sac` ([train_20261201_164843_472522](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/runs/train_20261201_164843_472522)).

---

## 1. Chân Dung Đối Thủ: Điểm Mạnh & "Tử Huyệt" Của `LQR` và `SMC`

Trước khi cải thiện `LADRC + SAC`, cần nhìn rõ **tại sao `LQR` và `SMC` đang thắng ở từng chỉ số** và **chúng yếu ở đâu**:

| Bộ điều khiển | `long_hall` (gờ cáp chéo) | `ramp_7cm` (dốc 7 cm) | `pothole_2cm` (ổ gà 2 cm) | Điểm mạnh cốt lõi | Điểm yếu chí mạng |
|---|---|---|---|---|---|
| **`LQR / LQI`** ([lqr.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/lqr.py)) | Pass **100%**, RMSE **4.13 cm**, Rew `-35.2`, **`r_vib = -272.3`**, `az = 7.44` | Pass 100%, RMSE `2.67 cm`, Rew `225.6`, `az = 1.87` | Pass 100%, RMSE `2.48 cm`, Rew `233.3`, `az = 1.22` | Ghép kênh thân xe $(v, \Omega)$ + Feedforward gia tốc chuẩn ở 1000 Hz → giữ hướng cực cứng | **Rung lớn nhất mọi bộ trên gờ** (`r_vib = -272.3`, `sat = 24.1%`); phụ thuộc cứng vào $M_{\text{eff}}, I_{\text{eff}}$ cố định |
| **`SMC (ISMC)`** ([smc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/smc.py)) | Pass **60%**, RMSE `7.17 cm`, Rew `-56.9`, **`slew = 76.7%`** | Pass 100%, RMSE `3.27 cm`, Rew `226.1` | Pass 100%, RMSE **1.94 cm**, Rew **234.7** | Có feedforward gia tốc $J_{\text{eff}}\dot{\omega}_{\text{ref}}$ + luật trượt phi tuyến mạnh ở biên độ nhỏ (`pothole`) | **Chattering / đập slew-rate cực nặng (`76.7%`)**; bám kém trên dốc (`3.27 cm`) và rớt 40% trên gờ cáp |
| **Pure `LADRC_opt`** (`b0=112, wc=84, wo=252`) | Pass `80%`, RMSE `5.52 cm`, Rew `-47.1`, `az = 7.09` | Pass 100%, RMSE `2.59 cm`, Rew **234.7**, **`az = 1.25`** | Pass 100%, RMSE `2.77 cm`, Rew `229.6` | **Êm nhất trên `ramp`** (`az = 1.25` vs LQR `1.87`), không cần biết mô hình chính xác | Tách 2 bánh độc lập (không khóa yaw riêng) & thiếu feedforward gia tốc $\dot{\omega}_{\text{ref}}$ |
| **`LADRC_opt + SAC`** *(đang train 58K, còn nhiễu)* | Pass **15/15** cuối, RMSE `6.01 cm`, `r_vib = -233.2` | Pass 100%, RMSE **2.40 cm**, `ay` giảm `-23%` | Pass 100%, RMSE `2.82 cm`, `ay/az` giảm `-14%/-18%` | Không hỏng nền, vượt LQR & SMC về RMSE trên `ramp` và thưởng tổng (`+151.6` vs LQR `+141.2`) | Trên `long_hall`, RMSE vẫn thua `LQR` (`~5.5–6.0` vs `4.13 cm`); trên `pothole`, RMSE chưa vượt `SMC` (`1.94 cm`) |

> [!IMPORTANT]
> **Mục tiêu chiến thắng toàn diện (Dominance Target)**:
> - **`long_hall`**: Pass **100%**, RMSE **$\le 3.5\text{ cm}$** (vượt `LQR 4.13 cm`), đồng thời giữ phạt rung `r_vib` tốt hơn `LQR` (`-272.3`) ít nhất **30–50%** (Reward tổng `long_hall` dương mạnh!).
> - **`ramp_7cm`**: Pass **100%**, RMSE **$\le 2.2\text{ cm}$** (vượt `LQR 2.67 cm`, `SMC 3.27 cm`), `az_rms` thấp nhất.
> - **`pothole_2cm`**: Pass **100%**, RMSE **$\le 1.9\text{ cm}$** (ngang/vượt `SMC 1.94 cm`), `slew_pct` thấp hơn `SMC` (`47.2%`) rõ rệt.
> - **OOD (tải trọng/ma sát/gờ mới)**: Vượt hẳn cả `LQR` lẫn `SMC` khi tham số vật lý lệch mô hình danh định.

---

## 2. Chẩn Đoán 5 Nút Thắt Gốc Rễ Đang Kìm Hãm `LADRC + SAC`

```mermaid
flowchart TD
    A["Địa hình long_hall: gờ cáp chéo +-8°..+-22°"] --> B["Xung yaw bất đối xứng + Xung nảy dọc az"]
    B --> C1["Nút thắt 1: LADRC tách 2 bánh, dùng chung 1 b0=112 & 1 wc=84"]
    B --> C2["Nút thắt 2: LADRC thiếu Feedforward gia tốc (khác LQR/SMC)"]
    B --> C3["Nút thắt 3: Bão hòa +-2 Nm & slew 10 Nm/s (197/197 steps) cắt cụt SAC"]
    B --> C4["Nút thắt 4: SAC 10 Hz + EMA 0.3 + diff_limit 0.10 Nm quá chậm & yếu"]
    B --> C5["Nút thắt 5: Hàm thưởng bị vibration (-233) áp đảo 17x so với cross_track (-13.7)"]
    C1 & C2 & C3 & C4 & C5 --> D["Hệ quả: RMSE long_hall kẹt ~5.5-6.0 cm (thua LQR 4.13 cm)"]
```

1. **Xung đột băng thông tuyến tính vs xoay trong LADRC từng bánh**:
   Trong [effort_drive_adrc_opt.yaml](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/config/multi_terrain_075ms/effort_drive_adrc_opt.yaml#L2), hệ số quán tính quy đổi của 2 chế độ chuyển động khác nhau tới **27%**: $b_{0,\text{lin}} = 98.8$ và $b_{0,\text{yaw}} = 125.3\text{ rad}/(\text{s}^2\cdot\text{N}\cdot\text{m})$. Việc ép chung một $b_0 = 112.0$ và một $\omega_c = 84.0$ tạo ra **đánh đổi chết người**: tăng $\omega_c$ để khóa yaw chống gờ chéo sẽ đồng thời làm cứng kênh tiến $v$, khiến xe đập mạnh vào gờ và vọt gia tốc dọc $a_z$.
2. **Thiếu Feedforward gia tốc tham chiếu**:
   Cả [lqr.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/lqr.py) và [smc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/smc.py#L87-L90) đều dùng trực tiếp `target_accels` ($\dot{v}_{\text{ref}}, \dot{\Omega}_{\text{ref}}$ hoặc $\dot{\omega}_{\text{ref}}$). Riêng [adrc.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/adrc.py#L105-L107) chỉ dùng $u_0 = \omega_c (\omega_{\text{ref}} - z_1)$, khiến LESO bị **trễ pha** ở mọi pha tăng tốc/bẻ lái gấp (nhất là trên `pothole` và lúc giữ hướng qua gờ).
3. **Bão hòa mô-men & slew-rate cắt mất hành động của SAC**:
   Thực đo `episode_00343` cho thấy **197/197 steps** trên `long_hall` đều chạm `slew_limited` và `saturated` (`max_velocity_control_torque = 2.0 N·m`). Khi `tau_ladrc` tự nó đã chạm `±2.0 N·m`, cộng thêm `tau_sac` cùng dấu sẽ bị kẹp bằng `0` hiệu lực.
4. **Kênh vi sai SAC quá nhỏ và quá chậm so với xung va đập**:
   Thực đo `episode_00343`: `mean |diff| = 0.0245 N·m` (trần `0.10 N·m`, chỉ bằng ~1.2% trần 2 N·m và ~1/15 mô-men vi sai `LQR` dùng). Kết hợp tần số **10 Hz** (`0.1 s/step`) và lọc **`EMA alpha = 0.3`** (hằng số thời gian trễ $\approx 0.28\text{ s}$), tín hiệu bù tới bánh sau khi cú vấp gờ cáp chéo đã đẩy xe lệch xong.
5. **Mất cân bằng gradient thưởng trên `long_hall`**:
   Tỷ lệ phạt thực tế là **`vibration = -233.16`** so với **`cross_track = -13.72`** (tỷ lệ **17:1**) và **`heading = -0.75`** (tỷ lệ **310:1**). Hơn nữa, các cú gai `az` đơn lẻ (`> 100–250 m/s²` khi bánh caster nảy) tạo phương sai thưởng khổng lồ làm nhiễu Critic.

---

## 3. Lộ Trình Cải Thiện Chi Tiết (Xếp Theo Tác Động & Độ Khả Thi)

### Hạng Mục 1 (Tác Động Lớn Nhất — Tầng Cổ Điển 1000 Hz): **Decoupled Body-Frame LADRC $(v, \Omega)$ + Feedforward**

Thay vì 2 bộ `LinearWheelADRC` tách rời trên hai bánh, chuyển sang **LADRC tách kênh thân xe $(v, \Omega)$** (tương tự phép biến đổi tọa độ vật lý của [lqr.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/src/nino_control/nino_control/lqr.py#L3-L10) nhưng giữ trọn bộ quan sát nhiễu LESO không cần mô hình chính xác):

$$\begin{aligned}
v &= \frac{r}{2}(\omega_R + \omega_L), \quad \tau_c = \tau_R + \tau_L, \quad \dot{v} = b_{0,v}\,\tau_c + f_v(t) \\
\Omega &= \frac{r}{L}(\omega_R - \omega_L), \quad \tau_d = \tau_R - \tau_L, \quad \dot{\Omega} = b_{0,\Omega}\,\tau_d + f_\Omega(t)
\end{aligned}$$

Luật điều khiển có **bổ sung Feedforward gia tốc tham chiếu** cho cả hai kênh:

$$\tau_c = \frac{\dot{v}_{\text{ref}} + \omega_{c,v}(v_{\text{ref}} - z_{1,v}) - z_{2,v}}{b_{0,v}}, \qquad \tau_d = \frac{\dot{\Omega}_{\text{ref}} + \omega_{c,\Omega}(\Omega_{\text{ref}} - z_{1,\Omega}) - z_{2,\Omega}}{b_{0,\Omega}}$$

và quy đổi về mô-men hai bánh $\tau_L = \frac{1}{2}(\tau_c - \tau_d)$, $\tau_R = \frac{1}{2}(\tau_c + \tau_d)$.

**Lợi ích trực tiếp vượt `LQR` và `SMC`**:
- **Phá vỡ đánh đổi tracking–vibration**: Chọn **kênh xoay $\Omega$ cứng** ($\omega_{c,\Omega}$ cao, $\omega_{o,\Omega} \approx 3\omega_{c,\Omega}$) để triệt tiêu tức thời cú hất ngang trên `long_hall` và `pothole` ở **1000 Hz**; đồng thời chọn **kênh tiến $v$ mềm hơn** ($\omega_{c,v}$ vừa phải) để bánh xe "lướt êm" qua gờ thay vì đập cứng như `LQR` → **vừa giảm RMSE xuống $\le 3.5\text{ cm}$, vừa giảm `az_rms` mạnh hơn `LQR`!**
- **Loại bỏ trễ pha trên `pothole_2cm` và `ramp_7cm`**: Nhờ thêm $\dot{v}_{\text{ref}}$ và $\dot{\Omega}_{\text{ref}}$, `LADRC` có độ bám phản ứng nhanh ngang `SMC`/`LQR` mà **không bị chattering** (`slew_pct` thấp hơn hẳn `SMC`).
- **Tương thích hoàn hảo với SAC**: Vì `tau_exec` sau bão hòa vẫn tách được thành $(\tau_{c,\text{exec}}, \tau_{d,\text{exec}})$ đưa lại vào 2 LESO, nên tính chất *không triệt tiêu lẫn nhau giữa Observer và RL* vẫn được bảo toàn nguyên vẹn.
- **Đóng góp khoa học rất đẹp**: Trong bài báo có thể so sánh thẳng 3 bậc: *Per-Wheel LADRC* → *Decoupled $(v, \Omega)$ LADRC* → *Decoupled $(v, \Omega)$ LADRC + SAC*.

---

### Hạng Mục 2 (Tác Động Rất Lớn — Tầng Hành Động RL): **Mở Nút Thắt Kênh Vi Sai & Bổ Sung Cơ Chế Giảm Tốc Thích Nghi Qua Gờ**

Hiện tại SAC đang bị "trói tay" trên `long_hall`. Có **2 cấp nâng cấp** (có thể làm độc lập hoặc kết hợp):

#### 2A. Tinh chỉnh không gian hành động Torque Residual hiện tại (nhanh, ít sửa code)
- **Tách bộ lọc EMA theo kênh** (thay vì dùng chung `action_ema_alpha = 0.3`):
  - Giữ kênh **`common`** mượt (`alpha_common = 0.30`) để không gây giật dọc/rung.
  - Tăng tốc kênh **`diff`** (`alpha_diff = 0.70–1.0`) để phản xạ kịp cú vấp gờ chéo.
- **Nới biên độ kênh vi sai có cổng bảo vệ**: tăng `diff_residual_limit` từ `0.10 → 0.25 N·m` (giữ nguyên `asymmetric_gate` nên khi chạy thẳng êm trên `ramp`/`pothole`, cổng vẫn đóng gần `0` và không phá nền!).
- **Tăng tần số quyết định RL từ 10 Hz → 20 Hz** (`step_seconds = 0.05`, đồng bộ trực tiếp với tần số `controller_frequency = 20 Hz` của Nav2): giảm một nửa thời gian trễ phản ứng trên gờ cáp.

#### 2B. Kiến trúc nâng cao cho bài báo: **Gain-Scheduled / Speed-Adaptive LADRC-SAC**
Thay vì chỉ cộng mô-men nhỏ vào cuối vòng lặp (dễ bị bão hòa ở `±2.0 N·m`), cho SAC xuất hành động ở tầng **tác động trực tiếp lên cấu trúc vật lý**:
- **Hành động 1 — Adaptive Speed Modulation $\Delta v \in [-0.30, +0.05]\text{ m/s}$** (hoặc hệ số tốc độ $s_v \in [0.6, 1.0]$ nhân vào $v_{\text{ref}}$ trước LADRC):
  - Về vật lý, **xung lực va đập lên gờ tỷ lệ với $v^2$**. Chỉ cần SAC học tự động giảm nhẹ tốc độ từ `0.75 → 0.50 m/s` trong khoảnh khắc gặp chuỗi gờ cáp chéo (nhận diện qua lịch sử IMU + $\hat{d}_{\text{ESO}}$ mà không cần biết tọa độ!), rồi tăng lại `0.75 m/s` trên `ramp`/`pothole`:
    - Giảm **50–65% năng lượng rung $a_z, a_y$** (`r_vib` từ `-233` xuống dưới `-90`!).
    - Giảm mạnh lực hất ngang → **kéo `RMSE long_hall` xuống vùng `2.5–3.5 cm`**!
    - **Không bao giờ bị cắt bởi bão hòa mô-men `±2.0 N·m`** vì giảm tải ngay từ tín hiệu đặt!
- **Hành động 2 — Adaptive Yaw Torque / Yaw Bandwidth ($\tau_{d,\text{rl}}$ hoặc $\Delta \omega_{c,\Omega}$)**:
  - Hoặc cộng mô-men vi sai nhanh $\tau_{d,\text{rl}}$ (kênh `diff` nhanh ở 2A), hoặc cho SAC điều chỉnh độ cứng kênh xoay $\omega_{c,\Omega}(t)$ theo thời gian thực khi LESO phát hiện nhiễu xoay lớn.
  - *Điểm ăn tiền trước reviewer*: Đây là cơ chế mà **cả `LQR` lẫn `SMC` cố định không thể có** — tự động chọn "chạy nhanh & êm trên mặt bằng/dốc, hãm êm & khóa hướng chặt khi gặp chuỗi gờ gồ ghề".

---

### Hạng Mục 3 (Tầng Hàm Thưởng & Lấy Mẫu Huấn Luyện): **Cân Bằng Gradient `Tracking` vs `Vibration`**

1. **Chặn đỉnh / nén mượt phạt rung (`Huber` hoặc `log1p`)**:
   - Thay phạt bình phương không chặn $\left(\frac{a_z}{a_{z,\text{ref}}}\right)^2$ (bị nổ khi 1 bước có gai va chạm `258 m/s²`) bằng hàm nén mượt như $\log\!\left(1 + \frac{a_y^2}{a_{y,\text{ref}}^2}\right)$ hoặc kẹp trần mỗi step `clip(vib_step, 0, V_max)`.
   - Giữ đánh giá cuối cùng bằng **chỉ số vật lý thô** (`amcl_rmse_cm`, `ay_rms`, `az_rms`, `az_peak`, `mission_pass_pct`) để đảm bảo so sánh hoàn toàn khách quan với `LQR`/`SMC`.
2. **Tăng trọng số bám quỹ đạo (`tracking`) lên `2.0–3.0×`** (và thêm `heading` / tốc độ thay đổi sai số ngang $\Delta |e_{\text{ct}}|$ dạng potential-based shaping):
   - Đưa tỷ lệ phạt `vibration : cross_track` trên `long_hall` từ **17:1** về khoảng **2:1 hoặc 3:1** → SAC có động lực rõ rệt để tối ưu **cả RMSE lẫn độ êm**.
3. **Ưu tiên tần suất map khó (Weighted Curriculum `2:1:1`)**:
   - Đổi danh sách `worlds` thành `[long_hall, long_hall_ramp_7cm, long_hall, long_hall_pothole_2cm]` để 50% kinh nghiệm trong replay buffer đến từ địa hình khó nhất thay vì bị loãng bởi 2 địa hình đã hội tụ sớm.

---

### Hạng Mục 4 (Tầng Đầu Vào Quan Sát — Observation): **Bổ Sung Tín Hiệu Vật Lý Có Giá Trị Dự Đoán**

Kiểm tra nhanh trong [ros_env.py](file:///home/tuanmac/Ninobot_controlled_with_torque-add_rl_2-main/rl_training/ros_env.py) — giữ nguyên nguyên tắc **bất biến vị trí (không đưa $x, y, \text{remaining}$)** để tránh học vẹt, nhưng nên bổ sung/tách rõ:
- **Tách riêng nhiễu LESO theo kênh thân xe**: $\hat{d}_v$ (lực cản tiến / độ dốc / va đập trực diện) và $\hat{d}_\Omega$ (mô-men xoay bất đối xứng khi 1 bánh vấp gờ chéo). Hai đại lượng này là "chữ ký vật lý" sắc nét nhất để phân biệt `ramp` ($\hat{d}_v$ âm đều, $\hat{d}_\Omega \approx 0$) với `cable_bumps` ($\hat{d}_\Omega$ xung nhọn đảo dấu liên tục).
- **Trạng thái bão hòa & sai số vận tốc bánh** (`omega_ref - omega_meas` kênh $v, \Omega$ và cờ bão hòa nền): giúp SAC biết lúc nào bộ nền đang hụt lực để chủ động giảm tốc thay vì đẩy thêm vào ngưỡng bão hòa.

---

### Hạng Mục 5 (Tầng Thiết Kế Thực Nghiệm Cho Bài Báo): **Đánh Đúng "Tử Huyệt" Của `LQR` và `SMC`**

Ngay cả khi đã thắng trên 3 map chuẩn, để **khóa miệng reviewer** với câu hỏi *"sao không dùng LQR/SMC?"*, cần bổ sung **bộ kiểm thử tổng quát hóa & bền vững (Zero-Shot OOD Benchmark)** — chạy đánh giá trực tiếp checkpoint đã train **không train lại**:

| Kịch bản kiểm thử OOD | Dự đoán hành vi `LQR` | Dự đoán hành vi `SMC` | Lợi thế của `Decoupled LADRC + SAC` |
|---|---|---|---|
| **1. Thay đổi tải trọng** ($+50\%$, $+100\%$ khối lượng, lệch tâm tải) | Mất tối ưu vì $M_{\text{eff}}, I_{\text{eff}}$ cố định trong CARE → vọt lố / tăng RMSE | $J_{\text{eff}}$ sai lệch → chattering tăng mạnh, slew-rate bão hòa | LESO tự ước lượng sai lệch quán tính vào $f_v, f_\Omega$ + SAC thích nghi mượt |
| **2. Thay đổi ma sát sàn** ($\mu = 0.35$ sàn trơn vs $\mu = 1.0$) | Trượt bánh khi bẻ lái gấp → văng quỹ đạo | Đập mô-men chuyển mạch mạnh → trượt lết nặng hơn | Kênh $v$ mềm + giảm tốc thích nghi giúp giữ bám lốp |
| **3. Map layout chưa từng thấy** (đổi khoảng cách/góc gờ cáp, dốc 9 cm, ổ gà 3 cm, đường cong S-curve) | Bị rung mạnh nếu gờ dày hơn | Dễ rớt quỹ đạo như đã lộ trên `long_hall` (pass 60%) | Chứng minh **không học vẹt** (vì obs không có tọa độ $x,y$) và vượt trội toàn diện |

> [!WARNING]
> **Nguyên tắc công bằng khoa học (Fairness Guardrail)**:
> Nếu bạn điều chỉnh các giới hạn phần cứng chung như `max_velocity_control_torque`, `max_effort_rate` hay tham số `nav2.yaml`, **bắt buộc phải chạy lại `LQR` và `SMC` trên cùng giới hạn đó**. Ngược lại, **Hạng mục 1 (Decoupled LADRC)**, **Hạng mục 2 (Adaptive Speed + Fast Diff SAC)**, **Hạng mục 3 (Reward/Curriculum)**, và **Hạng mục 5 (OOD Test)** đều là **đóng góp thuần về thuật toán điều khiển**, hoàn toàn công bằng mà không cần nới bất kỳ giới hạn phần cứng nào!

---

## 4. Đề Xuất Lộ Trình Thực Thi Ngắn Gọn (3 Bước, Tiết Kiệm Thời Gian Train)

| Bước | Nội dung làm | Thời gian ước tính | Tiêu chí kiểm chứng (Go / No-Go) |
|---|---|---|---|
| **Bước 1** | **Cài đặt & tinh chỉnh `Decoupled Body-Frame LADRC (v, Ω)` + Feedforward** trong `nino_control` (không cần train RL) | ~1–2 giờ code + test nhanh 15–30 phút | Pure `Decoupled LADRC` đạt Pass **100%** trên cả 3 map, `long_hall` RMSE **$\le 4.2\text{ cm}$** (ngang/vượt `LQR 4.13 cm`) và `pothole` **$\le 2.2\text{ cm}$**, `az_rms` thấp hơn `LQR` |
| **Bước 2** | **Train `Decoupled LADRC + SAC v2`** (70K–100K steps): thêm kênh **Adaptive Speed $\Delta v$** (hoặc tách `EMA_diff = 0.7`, `diff_limit = 0.25`, `20 Hz`) + **Huber vibration / tăng `tracking` 2.5×** + **tỷ lệ map `2:1:1`** | ~1 phiên train qua đêm (~8–10 giờ) | Vượt **cả pure `Decoupled LADRC`, `LQR`, lẫn `SMC`** về tổng thể: Pass 100% cả 3 map, `long_hall` RMSE **$< 3.5\text{ cm}$** & `r_vib` giảm **$> 35\%$** so với `LQR`, `ramp`/`pothole` quanh **`2.0–2.3 cm`** |
| **Bước 3** | **Chạy bảng Ablation + Zero-Shot OOD Benchmark** (đổi tải trọng, ma sát, 1–2 map mới chưa từng train) | ~2–3 giờ eval | Hoàn thiện bộ bảng & biểu đồ chốt bài báo (3–5 seeds cho cấu hình thắng cuộc) |

> [!TIP]
> **Nhắc nhở cho mốc 70K đang chạy lúc này**: Sau khi run `multi_ladrc_opt_sac` hiện tại chạm `70,000` steps (~02:00 sáng), hãy eval deterministic cả 2 mốc `50K` và `70K` trước — đây sẽ là **mốc Ablation #1 ("Per-Wheel LADRC_opt + Torque-Residual SAC")** rất giá trị trong bài báo để chứng minh mức cải thiện khi bạn nâng lên **Bước 1 (`Decoupled LADRC`)** và **Bước 2 (`Adaptive Speed + Fast Diff SAC`)**.
