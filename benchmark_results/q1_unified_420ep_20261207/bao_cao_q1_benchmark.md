# Báo Cáo So Sánh Thực Nghiệm Chuẩn Q1 — 7 Bộ Điều Khiển (420 Lượt Chạy)

## 1. Giao Thức Thí Nghiệm Đồng Bộ 100%

- **Bước đồng bộ**: `0.05 s` (`50 ms / 20 Hz`) cho tất cả 7 bộ điều khiển · **Tầng nội**: `1000 Hz` · **Nav2 DWB**: `20 Hz (0.75 m/s)`.
- **Giới hạn phần cứng đồng nhất**: `max_velocity_control_torque = 2.0 N·m`, `max_effort_rate = 10.0 N·m/s`, `max_wheel_torque = 12.0 N·m`, `IMU LPF = 5.0 Hz`.
- **Quy mô**: 6 kịch bản (3 địa hình huấn luyện `ID1–ID3` + 3 kịch bản OOD `S1–S3`, **bỏ `S4`**) × 7 bộ điều khiển × 10 seeds/ô = **420 lượt**.
- **Lưu ý công bằng**: `Thời gian hoàn thành tuyến (s)` **chỉ tính trên các lượt đạt nhiệm vụ** (`mission_pass = Đạt`), loại bỏ các lượt dừng sớm do lệch hành lang.

## 2. Tổng Hợp 3 Địa Hình Huấn Luyện (ID1–ID3 — 30 lượt / bộ)

![Biểu đồ thanh ngang 7 chỉ số trên 3 địa hình huấn luyện](q1_indist_comparison.png)

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 73,3 | 93,3 | 90,0 | 80,0 | 93,3 | 96,7 | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 5,72 ± 3,12 | 3,30 ± 1,58 | 4,30 ± 2,85 | 5,05 ± 2,84 | 3,69 ± 1,56 | 3,67 ± 1,76 | **2,75 ± 1,24** |
| Độ lệch ngang cực đại (cm) | 13,65 ± 7,61 | 7,91 ± 3,69 | 10,34 ± 7,25 | 11,97 ± 6,83 | 9,07 ± 4,56 | 9,01 ± 4,72 | **7,19 ± 3,40** |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | **1,84 ± 1,84** | 2,05 ± 1,81 | 2,22 ± 1,86 | 1,94 ± 1,78 | 2,25 ± 1,78 | 2,00 ± 1,67 | 1,95 ± 1,76 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 3,12 ± 2,47 | 3,04 ± 2,43 | 3,26 ± 2,72 | 3,29 ± 2,91 | 3,44 ± 2,80 | 3,26 ± 3,14 | **2,90 ± 2,35** |
| Thời gian hoàn thành tuyến — chỉ lượt đạt (s) | **17,27 ± 0,87 (n=22)** | 17,88 ± 1,46 (n=28) | 17,63 ± 1,29 (n=27) | 17,52 ± 1,14 (n=24) | 17,99 ± 1,44 (n=28) | 18,09 ± 1,45 (n=29) | 18,28 ± 1,63 (n=30) |
| Vận tốc trung bình thực tế (m/s) | 0,604 ± 0,044 | 0,615 ± 0,033 | **0,618 ± 0,028** | 0,612 ± 0,033 | 0,612 ± 0,030 | 0,606 ± 0,032 | 0,603 ± 0,036 |

## 3. Tổng Hợp Độ Bền Ngoài Phân Phối OOD: S1–S3 (Bỏ S4 — 30 lượt / bộ)

![Biểu đồ thanh ngang 7 chỉ số ngoài phân phối OOD S1-S3](q1_ood_comparison.png)

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 36,7 | 66,7 | 43,3 | 36,7 | 73,3 | 63,3 | **83,3** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 8,75 ± 4,30 | 6,48 ± 4,22 | 8,64 ± 4,61 | 8,54 ± 4,52 | 6,23 ± 3,18 | 6,73 ± 3,80 | **4,83 ± 2,44** |
| Độ lệch ngang cực đại (cm) | 20,13 ± 10,25 | 14,93 ± 9,54 | 20,93 ± 11,08 | 21,05 ± 10,98 | 14,90 ± 7,68 | 16,55 ± 10,34 | **12,18 ± 6,52** |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | 3,05 ± 2,42 | 3,39 ± 2,46 | 3,15 ± 2,50 | **2,54 ± 2,09** | 3,24 ± 2,05 | 3,19 ± 1,93 | 3,07 ± 1,98 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 5,38 ± 3,92 | 4,97 ± 3,19 | 4,79 ± 3,20 | **4,49 ± 3,18** | 4,91 ± 2,66 | 5,21 ± 2,95 | 4,70 ± 2,74 |
| Thời gian hoàn thành tuyến — chỉ lượt đạt (s) | 17,51 ± 1,29 (n=11) | 18,94 ± 2,07 (n=20) | 18,09 ± 1,75 (n=13) | **17,37 ± 1,11 (n=11)** | 19,30 ± 2,06 (n=22) | 19,42 ± 2,11 (n=19) | 20,34 ± 2,84 (n=25) |
| Vận tốc trung bình thực tế (m/s) | 0,557 ± 0,060 | 0,565 ± 0,059 | 0,565 ± 0,066 | 0,559 ± 0,059 | **0,566 ± 0,048** | 0,557 ± 0,051 | 0,550 ± 0,058 |

## 4. Bản Đồ Nhiệt So Sánh Chi Tiết Từng Địa Hình & Kịch Bản OOD (ID1–ID3 | S1–S3)

![Bản đồ nhiệt so sánh 7 bộ điều khiển trên từng kịch bản](q1_scenario_heatmap.png)

## 5. Đồ Thị Quỹ Đạo Đường Đi Trung Bình y(x) Trên 6 Kịch Bản

![Đồ thị quỹ đạo đường đi trung bình y(x)](q1_trajectories_xy.png)

## 6. Phụ Lục: Cách Tính 7 Thông Số Báo Cáo & Giải Thích Ý Nghĩa Vật Lý Của Đơn Vị

Tất cả 7 chỉ số được tính trực tiếp từ `episode_*/steps.jsonl` với phép lấy trung bình/RMS theo trọng số thời gian giữ bậc không (Zero-Order Hold — ZOH).

| Chỉ số báo cáo | Đơn vị | Công thức & Cách tính trong mã nguồn | Giải thích vì sao có đơn vị này |
|---|---|---|---|
| **Tỷ lệ hoàn thành nhiệm vụ** | `%` | Pass(%) = 100 × (N_đạt / N_tổng), trong đó 1 lượt chạy được tính là Đạt khi Nav2 tới đích trong sai số vị trí/góc cho phép (xy ≤ 0,25 m, yaw ≤ 0,25 rad), dừng ổn định không bị stop_timeout và không vượt quá hành lang lệch ngang tối đa 0,20 m. | Đơn vị phần trăm (%) là đại lượng không thứ nguyên biểu diễn xác suất thành công thực nghiệm trên tổng số lượt chạy (ví dụ 10/10 lượt = 100%). |
| **Sai số bám ngang hiệu dụng (RMSE)** | `cm` | e_RMSE = 100 × sqrt( Σ (e_y,k² · Δt_k) / Σ Δt_k ), tính theo trọng số thời gian (Zero-Order Hold — ZOH) trên khoảng thời gian Δt_k giữa các mẫu định vị AMCL so với quỹ đạo tham chiếu cố định (reference_hall01.json). | Sai số gốc đo theo chuẩn ROS là mét (m); bình phương rồi lấy căn bậc hai giữ nguyên thứ nguyên chiều dài (m), sau đó nhân 100 để đổi sang centimet (cm) cho dễ đọc ở thang sai số vài cm. |
| **Độ lệch ngang cực đại** | `cm` | e_max = 100 × max_k |e_y,k| trong toàn bộ lượt chạy (sau đó lấy trung bình trên các seed). | Thứ nguyên chiều dài quy đổi từ m sang cm (×100), dùng để kiểm chứng trực tiếp khoảng cách an toàn so với ngưỡng cắt hành lang 20 cm (0,20 m). |
| **Gia tốc rung ngang hiệu dụng (Ay)** | `m/s²` | Ay_RMS = sqrt( Σ (a_y,k² · Δt_k) / Σ Δt_k ), tính trên tín hiệu gia tốc trục Y của cảm biến IMU (tần số lấy mẫu 50 Hz) sau bộ lọc thông thấp bậc 1 tần số cắt 5 Hz. | Gia tốc là đạo hàm bậc hai của vị trí theo thời gian (d²y/dt²), nên thứ nguyên SI là mét trên giây bình phương (m/s²). Phép lấy RMS (căn bậc hai của trung bình bình phương) bảo toàn nguyên vẹn đơn vị m/s². |
| **Gia tốc rung đứng hiệu dụng (Az)** | `m/s²` | Az_RMS = sqrt( Σ (a_z,k² · Δt_k) / Σ Δt_k ), tính trên thành phần gia tốc rung trục Z (đã loại trọng trường g và lọc thông thấp 5 Hz tại 50 Hz). | Là đạo hàm bậc hai của dịch chuyển thẳng đứng (d²z/dt²), có đơn vị SI là m/s²; dùng chuẩn ISO 2631 để định lượng cường độ xóc khi xe vượt gờ cáp, dốc và ổ gà. |
| **Thời gian hoàn thành tuyến (chỉ lượt đạt)** | `s (giây)` | T_đạt = mean{ t_sim(cuối lượt) | mission_pass = Đạt }: chỉ lọc và tính trung bình ± độ lệch chuẩn trên các lượt hoàn thành hết tuyến 11 m, loại bỏ hoàn toàn các lượt thất bại/dừng sớm để so sánh công bằng. | Đo khoảng thời gian vật lý di chuyển hết tuyến đường 11 m (đơn vị SI cơ bản là giây — s), giúp đánh giá chính xác liệu việc giảm tốc cục bộ có làm xe chậm đáng kể hay không. |
| **Vận tốc trung bình thực tế** | `m/s` | v_k = (r/2)·(ω_L,k + ω_R,k) với r = 0,0625 m; v_TB = Σ (|v_k| · Δt_k) / Σ Δt_k trên các mẫu trạng thái điều khiển 50 Hz. | Tích của bán kính bánh xe (m) và vận tốc góc bánh xe (rad/s) cho thứ nguyên vận tốc dài là mét trên giây (m/s). |
