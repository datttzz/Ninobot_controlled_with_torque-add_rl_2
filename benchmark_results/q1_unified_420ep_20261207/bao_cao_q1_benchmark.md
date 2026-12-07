# Báo Cáo So Sánh Thực Nghiệm Chuẩn Bài Báo Q1 — 7 Bộ Điều Khiển (420 Lượt Chạy)

## 1. Giao Thức Thí Nghiệm Đồng Bộ 100%

| Tham số giao thức đồng bộ | Giá trị chuẩn Q1 áp dụng cho TẤT CẢ 7 bộ điều khiển |
|---|---|
| Bước mô phỏng đồng bộ (`step_seconds`) | **0.05 s (50 ms / 20 Hz)** — đồng bộ hoàn toàn giữa các bộ cổ điển và RL |
| Tần số điều khiển tầng nội (`control_rate`) | **1000 Hz (1 ms)** |
| Tần số bộ lập kế hoạch cục bộ Nav2 DWB | **20 Hz** (tốc độ tham chiếu **0.75 m/s**) |
| Giới hạn mô-men điều khiển tốc độ (`max_velocity_control_torque`) | **2.0 N·m** |
| Giới hạn tốc độ biến thiên mô-men (`max_effort_rate`) | **10.0 N·m/s** |
| Trần mô-men cực đại bánh xe (`max_wheel_torque`) | **12.0 N·m** |
| Hình học robot mô phỏng | Bán kính bánh `r = 0.0625 m`, khoảng cách 2 bánh `L = 0.34273666 m` |
| Xử lý cảm biến IMU | Lấy mẫu **50 Hz (`0.02 s`)**, lọc thông thấp bậc 1 **`5.0 Hz`** |
| Ngưỡng cắt lệch hành lang & giới hạn thời gian | `max_path_deviation = 0.2 m`, `max_episode_seconds = 90.0 s` |
| Quy mô thực nghiệm | **6 kịch bản** (3 địa hình huấn luyện + 3 kịch bản OOD `S1–S3`, **bỏ `S4`**) × **7 bộ điều khiển** × **10 seeds/ô** = **420 lượt** |
| Chính sách chỉ số đánh giá | **100% chỉ số vật lý khách quan**, loại bỏ hoàn toàn `RewV2` / hàm thưởng RL khỏi bảng so sánh |

## 2. Bảng Tổng Hợp Trên 3 Địa Hình Huấn Luyện (In-Distribution — 30 lượt / bộ)

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 73,3 | 93,3 | 90,0 | 80,0 | 93,3 | 96,7 | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 5,72 ± 3,12 | 3,30 ± 1,58 | 4,30 ± 2,85 | 5,05 ± 2,84 | 3,69 ± 1,56 | 3,67 ± 1,76 | **2,75 ± 1,24** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 11,88 ± 7,44 | 6,65 ± 3,50 | 8,59 ± 5,97 | 10,37 ± 6,49 | 7,51 ± 3,75 | 7,41 ± 4,08 | **5,64 ± 2,83** |
| Độ lệch ngang cực đại (cm) | 13,65 ± 7,61 | 7,91 ± 3,69 | 10,34 ± 7,25 | 11,97 ± 6,83 | 9,07 ± 4,56 | 9,01 ± 4,72 | **7,19 ± 3,40** |
| Sai số góc hướng hiệu dụng (°) | 2,44 ± 1,23 | **2,02 ± 0,74** | 2,72 ± 1,40 | 3,03 ± 1,04 | 2,22 ± 0,78 | 2,27 ± 0,90 | 2,73 ± 0,95 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | **1,84 ± 1,84** | 2,05 ± 1,81 | 2,22 ± 1,86 | 1,94 ± 1,78 | 2,25 ± 1,78 | 2,00 ± 1,67 | 1,95 ± 1,76 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 3,12 ± 2,47 | 3,04 ± 2,43 | 3,26 ± 2,72 | 3,29 ± 2,91 | 3,44 ± 2,80 | 3,26 ± 3,14 | **2,90 ± 2,35** |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 135,0 ± 109,5 | 134,9 ± 109,5 | 141,1 ± 121,0 | 144,7 ± 129,5 | 153,1 ± 126,4 | 144,2 ± 141,1 | **128,7 ± 106,3** |
| Thời gian hoàn thành tuyến (s) | **15,30 ± 3,44** | 17,62 ± 1,84 | 16,93 ± 2,47 | 16,61 ± 2,38 | 18,02 ± 1,44 | 17,87 ± 1,86 | 18,28 ± 1,63 |
| Vận tốc trung bình thực tế (m/s) | 0,604 ± 0,044 | 0,615 ± 0,033 | **0,618 ± 0,028** | 0,612 ± 0,033 | 0,612 ± 0,030 | 0,606 ± 0,032 | 0,603 ± 0,036 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,981 | 0,977 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,423 ± 0,077** | 0,437 ± 0,074 | 0,452 ± 0,082 | 0,435 ± 0,079 | 0,444 ± 0,068 | 0,443 ± 0,066 | 0,446 ± 0,064 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | **5,33 ± 1,68** | 7,06 ± 3,03 | 7,13 ± 2,96 | 6,40 ± 2,47 | 7,44 ± 2,94 | 7,28 ± 2,79 | 7,61 ± 2,93 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 35,9 ± 18,3 | 50,8 ± 15,5 | 55,0 ± 16,3 | **30,6 ± 20,4** | 54,7 ± 13,7 | 53,6 ± 15,2 | 56,6 ± 14,8 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 8,0 ± 10,2 | 9,9 ± 10,8 | **5,1 ± 6,8** | 5,8 ± 7,5 | 12,2 ± 11,3 | 12,2 ± 10,9 | 12,6 ± 11,3 |

### Kiểm định thống kê Wilcoxon ghép cặp — Tổng hợp 3 địa hình huấn luyện (`Ours` so với từng đối thủ)

| Đối thủ so sánh | Chỉ số đánh giá | Số cặp (n) | Bộ đề xuất (Ours) | Đối thủ | Chênh lệch (%) | Wilcoxon p-value | Cohen's d |
|---|---|---:|---:|---:|---:|---:|---:|
| PID | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 2,755 | 5,718 | -51,8% | <0,001 (***) | -1,40 |
| PID | Độ lệch ngang cực đại (cm) | 30 | 7,192 | 13,647 | -47,3% | <0,001 (***) | -1,25 |
| PID | Sai số góc hướng hiệu dụng (°) | 30 | 2,732 | 2,443 | 11,8% | 0,0667 (ns) | 0,29 |
| PID | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 1,950 | 1,843 | 5,9% | 0,6263 (ns) | 0,08 |
| PID | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 2,896 | 3,124 | -7,3% | 0,3818 (ns) | -0,13 |
| PID | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 128,678 | 134,960 | -4,7% | 0,4161 (ns) | -0,07 |
| PID | Thời gian hoàn thành tuyến (s) | 30 | 18,283 | 15,297 | 19,5% | <0,001 (***) | 0,63 |
| PID | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,446 | 0,423 | 5,5% | <0,001 (***) | 1,32 |
| LQR / LQI | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 2,755 | 3,299 | -16,5% | 0,0066 (**) | -0,38 |
| LQR / LQI | Độ lệch ngang cực đại (cm) | 30 | 7,192 | 7,905 | -9,0% | 0,2988 (ns) | -0,20 |
| LQR / LQI | Sai số góc hướng hiệu dụng (°) | 30 | 2,732 | 2,016 | 35,5% | <0,001 (***) | 1,02 |
| LQR / LQI | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 1,950 | 2,049 | -4,8% | 0,4771 (ns) | -0,11 |
| LQR / LQI | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 2,896 | 3,040 | -4,8% | 0,4280 (ns) | -0,10 |
| LQR / LQI | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 128,678 | 134,932 | -4,6% | 0,4522 (ns) | -0,09 |
| LQR / LQI | Thời gian hoàn thành tuyến (s) | 30 | 18,283 | 17,623 | 3,7% | <0,001 (***) | 0,43 |
| LQR / LQI | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,446 | 0,437 | 2,1% | 0,0028 (**) | 0,65 |
| SMC (ISMC) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 2,755 | 4,299 | -35,9% | <0,001 (***) | -0,81 |
| SMC (ISMC) | Độ lệch ngang cực đại (cm) | 30 | 7,192 | 10,337 | -30,4% | <0,001 (***) | -0,64 |
| SMC (ISMC) | Sai số góc hướng hiệu dụng (°) | 30 | 2,732 | 2,720 | 0,4% | 0,3387 (ns) | 0,01 |
| SMC (ISMC) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 1,950 | 2,216 | -12,0% | 0,1519 (ns) | -0,29 |
| SMC (ISMC) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 2,896 | 3,258 | -11,1% | 0,0803 (ns) | -0,23 |
| SMC (ISMC) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 128,678 | 141,076 | -8,8% | 0,1347 (ns) | -0,16 |
| SMC (ISMC) | Thời gian hoàn thành tuyến (s) | 30 | 18,283 | 16,925 | 8,0% | <0,001 (***) | 0,46 |
| SMC (ISMC) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,446 | 0,452 | -1,3% | 0,7151 (ns) | -0,30 |
| LADRC cổ điển (wc=30) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 2,755 | 5,046 | -45,4% | <0,001 (***) | -1,16 |
| LADRC cổ điển (wc=30) | Độ lệch ngang cực đại (cm) | 30 | 7,192 | 11,967 | -39,9% | <0,001 (***) | -0,97 |
| LADRC cổ điển (wc=30) | Sai số góc hướng hiệu dụng (°) | 30 | 2,732 | 3,030 | -9,8% | 0,0208 (*) | -0,34 |
| LADRC cổ điển (wc=30) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 1,950 | 1,938 | 0,6% | 0,8236 (ns) | 0,01 |
| LADRC cổ điển (wc=30) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 2,896 | 3,287 | -11,9% | 0,1241 (ns) | -0,24 |
| LADRC cổ điển (wc=30) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 128,678 | 144,744 | -11,1% | 0,1241 (ns) | -0,22 |
| LADRC cổ điển (wc=30) | Thời gian hoàn thành tuyến (s) | 30 | 18,283 | 16,605 | 10,1% | <0,001 (***) | 0,54 |
| LADRC cổ điển (wc=30) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,446 | 0,435 | 2,6% | 0,0040 (**) | 0,66 |
| Dec-LADRC thuần (b1.15) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 2,755 | 3,687 | -25,3% | <0,001 (***) | -1,23 |
| Dec-LADRC thuần (b1.15) | Độ lệch ngang cực đại (cm) | 30 | 7,192 | 9,066 | -20,7% | <0,001 (***) | -0,87 |
| Dec-LADRC thuần (b1.15) | Sai số góc hướng hiệu dụng (°) | 30 | 2,732 | 2,219 | 23,1% | <0,001 (***) | 0,79 |
| Dec-LADRC thuần (b1.15) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 1,950 | 2,253 | -13,4% | 0,0803 (ns) | -0,34 |
| Dec-LADRC thuần (b1.15) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 2,896 | 3,445 | -15,9% | 0,0699 (ns) | -0,34 |
| Dec-LADRC thuần (b1.15) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 128,678 | 153,101 | -16,0% | 0,0767 (ns) | -0,32 |
| Dec-LADRC thuần (b1.15) | Thời gian hoàn thành tuyến (s) | 30 | 18,283 | 18,017 | 1,5% | <0,001 (***) | 0,98 |
| Dec-LADRC thuần (b1.15) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,446 | 0,444 | 0,5% | 0,1191 (ns) | 0,29 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 2,755 | 3,673 | -25,0% | <0,001 (***) | -0,80 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Độ lệch ngang cực đại (cm) | 30 | 7,192 | 9,007 | -20,2% | 0,0037 (**) | -0,57 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Sai số góc hướng hiệu dụng (°) | 30 | 2,732 | 2,268 | 20,4% | <0,001 (***) | 0,72 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 1,950 | 1,998 | -2,4% | 0,5291 (ns) | -0,05 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 2,896 | 3,259 | -11,2% | 0,2621 (ns) | -0,18 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 128,678 | 144,160 | -10,7% | 0,3707 (ns) | -0,17 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Thời gian hoàn thành tuyến (s) | 30 | 18,283 | 17,873 | 2,3% | 0,0420 (*) | 0,25 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,446 | 0,443 | 0,8% | 0,0022 (**) | 0,56 |

## 3. Bảng Tổng Hợp Độ Bền Ngoài Phân Phối Zero-Shot OOD: S1–S3 (Bỏ S4 — 30 lượt / bộ)

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 36,7 | 66,7 | 43,3 | 36,7 | 73,3 | 63,3 | **83,3** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 8,75 ± 4,30 | 6,48 ± 4,22 | 8,64 ± 4,61 | 8,54 ± 4,52 | 6,23 ± 3,18 | 6,73 ± 3,80 | **4,83 ± 2,44** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 18,09 ± 9,82 | 13,37 ± 9,41 | 18,62 ± 11,03 | 18,47 ± 10,69 | 13,08 ± 7,50 | 14,06 ± 9,15 | **10,11 ± 5,96** |
| Độ lệch ngang cực đại (cm) | 20,13 ± 10,25 | 14,93 ± 9,54 | 20,93 ± 11,08 | 21,05 ± 10,98 | 14,90 ± 7,68 | 16,55 ± 10,34 | **12,18 ± 6,52** |
| Sai số góc hướng hiệu dụng (°) | 4,37 ± 2,47 | 3,97 ± 2,42 | 6,02 ± 4,99 | 4,37 ± 3,70 | **3,91 ± 1,88** | 4,15 ± 2,23 | 5,21 ± 2,63 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | 3,05 ± 2,42 | 3,39 ± 2,46 | 3,15 ± 2,50 | **2,54 ± 2,09** | 3,24 ± 2,05 | 3,19 ± 1,93 | 3,07 ± 1,98 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 5,38 ± 3,92 | 4,97 ± 3,19 | 4,79 ± 3,20 | **4,49 ± 3,18** | 4,91 ± 2,66 | 5,21 ± 2,95 | 4,70 ± 2,74 |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 239,8 ± 178,5 | 222,8 ± 146,7 | 210,3 ± 150,8 | **192,9 ± 146,5** | 215,1 ± 122,0 | 228,7 ± 134,2 | 207,1 ± 121,6 |
| Thời gian hoàn thành tuyến (s) | 13,29 ± 4,47 | 16,22 ± 4,89 | 13,21 ± 5,57 | **12,77 ± 3,85** | 17,04 ± 4,49 | 17,30 ± 4,40 | 18,93 ± 4,65 |
| Vận tốc trung bình thực tế (m/s) | 0,557 ± 0,060 | 0,565 ± 0,059 | 0,565 ± 0,066 | 0,559 ± 0,059 | **0,566 ± 0,048** | 0,557 ± 0,051 | 0,550 ± 0,058 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,967 | 0,964 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,536 ± 0,129** | 0,550 ± 0,131 | 0,564 ± 0,134 | 0,547 ± 0,129 | 0,562 ± 0,133 | 0,560 ± 0,133 | 0,552 ± 0,125 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | 7,60 ± 4,11 | 10,02 ± 5,43 | 8,22 ± 5,13 | **7,24 ± 2,36** | 10,91 ± 5,25 | 10,93 ± 4,99 | 11,95 ± 5,95 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 48,7 ± 22,4 | 63,4 ± 20,9 | 66,7 ± 19,4 | **47,0 ± 23,0** | 67,5 ± 19,3 | 67,3 ± 21,0 | 67,6 ± 18,5 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 18,3 ± 12,1 | 21,6 ± 14,1 | **11,9 ± 8,4** | 14,1 ± 9,6 | 24,9 ± 14,5 | 24,5 ± 14,6 | 23,8 ± 13,7 |

### Kiểm định thống kê Wilcoxon ghép cặp — Tổng hợp 3 kịch bản OOD `S1–S3` (`Ours` so với từng đối thủ)

| Đối thủ so sánh | Chỉ số đánh giá | Số cặp (n) | Bộ đề xuất (Ours) | Đối thủ | Chênh lệch (%) | Wilcoxon p-value | Cohen's d |
|---|---|---:|---:|---:|---:|---:|---:|
| PID | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 4,827 | 8,749 | -44,8% | <0,001 (***) | -1,53 |
| PID | Độ lệch ngang cực đại (cm) | 30 | 12,182 | 20,129 | -39,5% | <0,001 (***) | -1,47 |
| PID | Sai số góc hướng hiệu dụng (°) | 30 | 5,209 | 4,368 | 19,2% | 0,0062 (**) | 0,45 |
| PID | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 3,073 | 3,046 | 0,9% | 0,8394 (ns) | 0,01 |
| PID | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 4,699 | 5,381 | -12,7% | 0,1909 (ns) | -0,25 |
| PID | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 207,100 | 239,814 | -13,6% | 0,1706 (ns) | -0,25 |
| PID | Thời gian hoàn thành tuyến (s) | 30 | 18,932 | 13,292 | 42,4% | <0,001 (***) | 0,94 |
| PID | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,552 | 0,536 | 2,9% | 0,0017 (**) | 0,63 |
| LQR / LQI | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 4,827 | 6,477 | -25,5% | 0,0062 (**) | -0,53 |
| LQR / LQI | Độ lệch ngang cực đại (cm) | 30 | 12,182 | 14,931 | -18,4% | 0,0732 (ns) | -0,37 |
| LQR / LQI | Sai số góc hướng hiệu dụng (°) | 30 | 5,209 | 3,971 | 31,2% | <0,001 (***) | 0,57 |
| LQR / LQI | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 3,073 | 3,395 | -9,5% | 0,6850 (ns) | -0,16 |
| LQR / LQI | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 4,699 | 4,968 | -5,4% | 0,7766 (ns) | -0,09 |
| LQR / LQI | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 207,100 | 222,765 | -7,0% | 0,9677 (ns) | -0,11 |
| LQR / LQI | Thời gian hoàn thành tuyến (s) | 30 | 18,932 | 16,217 | 16,7% | 0,0012 (**) | 0,42 |
| LQR / LQI | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,552 | 0,550 | 0,2% | 0,6120 (ns) | 0,07 |
| SMC (ISMC) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 4,827 | 8,644 | -44,2% | <0,001 (***) | -1,38 |
| SMC (ISMC) | Độ lệch ngang cực đại (cm) | 30 | 12,182 | 20,930 | -41,8% | <0,001 (***) | -1,28 |
| SMC (ISMC) | Sai số góc hướng hiệu dụng (°) | 30 | 5,209 | 6,023 | -13,5% | 1,0000 (ns) | -0,18 |
| SMC (ISMC) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 3,073 | 3,147 | -2,4% | 0,5561 (ns) | -0,04 |
| SMC (ISMC) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 4,699 | 4,792 | -1,9% | 0,8394 (ns) | -0,04 |
| SMC (ISMC) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 207,100 | 210,316 | -1,5% | 0,7766 (ns) | -0,03 |
| SMC (ISMC) | Thời gian hoàn thành tuyến (s) | 30 | 18,932 | 13,208 | 43,3% | <0,001 (***) | 0,84 |
| SMC (ISMC) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,552 | 0,564 | -2,3% | 0,0164 (*) | -0,57 |
| LADRC cổ điển (wc=30) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 4,827 | 8,537 | -43,5% | <0,001 (***) | -1,43 |
| LADRC cổ điển (wc=30) | Độ lệch ngang cực đại (cm) | 30 | 12,182 | 21,053 | -42,1% | <0,001 (***) | -1,27 |
| LADRC cổ điển (wc=30) | Sai số góc hướng hiệu dụng (°) | 30 | 5,209 | 4,368 | 19,3% | <0,001 (***) | 0,27 |
| LADRC cổ điển (wc=30) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 3,073 | 2,541 | 20,9% | 0,0919 (ns) | 0,29 |
| LADRC cổ điển (wc=30) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 4,699 | 4,492 | 4,6% | 0,6408 (ns) | 0,06 |
| LADRC cổ điển (wc=30) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 207,100 | 192,872 | 7,4% | 0,5978 (ns) | 0,09 |
| LADRC cổ điển (wc=30) | Thời gian hoàn thành tuyến (s) | 30 | 18,932 | 12,767 | 48,3% | <0,001 (***) | 1,03 |
| LADRC cổ điển (wc=30) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,552 | 0,547 | 0,8% | 0,3707 (ns) | 0,21 |
| Dec-LADRC thuần (b1.15) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 4,827 | 6,235 | -22,6% | <0,001 (***) | -0,67 |
| Dec-LADRC thuần (b1.15) | Độ lệch ngang cực đại (cm) | 30 | 12,182 | 14,903 | -18,3% | 0,0208 (*) | -0,45 |
| Dec-LADRC thuần (b1.15) | Sai số góc hướng hiệu dụng (°) | 30 | 5,209 | 3,907 | 33,3% | <0,001 (***) | 0,81 |
| Dec-LADRC thuần (b1.15) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 3,073 | 3,243 | -5,2% | 0,6554 (ns) | -0,12 |
| Dec-LADRC thuần (b1.15) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 4,699 | 4,910 | -4,3% | 0,6702 (ns) | -0,08 |
| Dec-LADRC thuần (b1.15) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 207,100 | 215,072 | -3,7% | 0,6850 (ns) | -0,07 |
| Dec-LADRC thuần (b1.15) | Thời gian hoàn thành tuyến (s) | 30 | 18,932 | 17,043 | 11,1% | 0,0078 (**) | 0,28 |
| Dec-LADRC thuần (b1.15) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,552 | 0,562 | -1,8% | 0,0017 (**) | -0,65 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Sai số bám ngang hiệu dụng — RMSE (cm) | 30 | 4,827 | 6,734 | -28,3% | <0,001 (***) | -0,72 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Độ lệch ngang cực đại (cm) | 30 | 12,182 | 16,553 | -26,4% | 0,0062 (**) | -0,54 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Sai số góc hướng hiệu dụng (°) | 30 | 5,209 | 4,149 | 25,5% | <0,001 (***) | 0,72 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Gia tốc rung ngang hiệu dụng Ay (m/s²) | 30 | 3,073 | 3,188 | -3,6% | 0,5561 (ns) | -0,09 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Gia tốc rung đứng hiệu dụng Az (m/s²) | 30 | 4,699 | 5,206 | -9,7% | 0,3931 (ns) | -0,19 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Độ giật đứng hiệu dụng — Jerk (m/s³) | 30 | 207,100 | 228,727 | -9,5% | 0,4280 (ns) | -0,18 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Thời gian hoàn thành tuyến (s) | 30 | 18,932 | 17,295 | 9,5% | 0,0050 (**) | 0,34 |
| Dec-LADRC + SAC (Chỉ giảm tốc) | Mô-men bánh xe hiệu dụng (N·m) | 30 | 0,552 | 0,560 | -1,5% | 0,1191 (ns) | -0,35 |

## 4. Bảng Chi Tiết Từng Địa Hình & Từng Kịch Bản OOD

### ID1: Dây cáp chéo (long_hall) (10 lượt / bộ điều khiển)

_Địa hình hành lang có cụm dây cáp chéo danh định (long_hall.sdf, ma sát μ = 1,0)._

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 20,0 | 90,0 | 70,0 | 40,0 | 90,0 | 90,0 | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 9,83 ± 1,23 | 4,68 ± 2,03 | 7,78 ± 2,17 | 8,79 ± 1,39 | 5,62 ± 0,84 | 5,61 ± 1,65 | **4,32 ± 0,88** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 21,49 ± 4,01 | 10,02 ± 4,09 | 15,86 ± 4,67 | 18,64 ± 4,39 | 12,20 ± 2,21 | 12,05 ± 3,69 | **9,10 ± 2,20** |
| Độ lệch ngang cực đại (cm) | 23,39 ± 4,51 | 11,32 ± 4,25 | 19,14 ± 5,84 | 20,84 ± 3,99 | 14,76 ± 2,88 | 14,54 ± 3,86 | **11,28 ± 2,63** |
| Sai số góc hướng hiệu dụng (°) | 3,73 ± 0,99 | **2,85 ± 0,52** | 4,43 ± 1,04 | 4,25 ± 0,85 | 3,13 ± 0,36 | 3,26 ± 0,89 | 3,86 ± 0,68 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | **3,58 ± 2,32** | 4,35 ± 1,07 | 4,55 ± 1,30 | 4,08 ± 1,46 | 4,53 ± 0,91 | 4,08 ± 1,14 | 4,23 ± 1,00 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | **5,68 ± 2,71** | 6,05 ± 1,64 | 6,42 ± 2,41 | 6,87 ± 2,23 | 6,83 ± 2,15 | 7,03 ± 2,68 | 5,91 ± 1,29 |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | **241,0 ± 129,3** | 269,9 ± 75,2 | 278,6 ± 114,3 | 303,0 ± 101,1 | 305,1 ± 98,9 | 312,7 ± 122,8 | 263,6 ± 60,5 |
| Thời gian hoàn thành tuyến (s) | **11,89 ± 4,34** | 19,11 ± 2,68 | 17,01 ± 4,43 | 15,77 ± 4,12 | 20,01 ± 0,13 | 19,33 ± 2,75 | 20,53 ± 0,33 |
| Vận tốc trung bình thực tế (m/s) | 0,545 ± 0,020 | 0,570 ± 0,008 | **0,581 ± 0,010** | 0,570 ± 0,019 | 0,570 ± 0,002 | 0,562 ± 0,004 | 0,554 ± 0,010 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,975 | 0,961 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,530 ± 0,005** | 0,539 ± 0,005 | 0,563 ± 0,012 | 0,542 ± 0,010 | 0,535 ± 0,004 | 0,532 ± 0,003 | 0,532 ± 0,002 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | **6,67 ± 2,41** | 11,08 ± 1,50 | 10,70 ± 2,53 | 9,25 ± 2,32 | 11,47 ± 0,19 | 10,92 ± 1,52 | 11,61 ± 0,21 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 60,4 ± 2,8 | 71,0 ± 2,0 | 76,9 ± 2,8 | **58,7 ± 4,4** | 72,5 ± 1,2 | 73,5 ± 1,4 | 75,8 ± 2,7 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 22,1 ± 1,0 | 24,8 ± 2,0 | **14,5 ± 1,2** | 16,2 ± 1,0 | 27,9 ± 0,8 | 27,3 ± 1,3 | 28,2 ± 0,9 |

### ID2: Dốc 7 cm + Gờ vòm (ramp_7cm) (10 lượt / bộ điều khiển)

_Địa hình dốc nâng 7 cm kèm gờ chuyển tiếp (long_hall_ramp_7cm.sdf, ma sát μ = 1,0)._

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | **100,0** | **100,0** | **100,0** | **100,0** | 90,0 | **100,0** | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 3,06 ± 0,69 | 2,83 ± 0,76 | 3,16 ± 0,53 | 3,10 ± 0,55 | 2,29 ± 0,36 | 2,29 ± 0,54 | **1,93 ± 0,19** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 5,61 ± 1,36 | 5,41 ± 1,70 | 6,16 ± 1,27 | 5,90 ± 1,14 | 4,30 ± 1,00 | 4,28 ± 1,23 | **3,89 ± 0,66** |
| Độ lệch ngang cực đại (cm) | 7,71 ± 1,87 | 6,79 ± 2,22 | 7,19 ± 1,39 | 7,41 ± 1,49 | 5,45 ± 1,20 | 5,53 ± 1,65 | **5,33 ± 1,25** |
| Sai số góc hướng hiệu dụng (°) | **1,20 ± 0,46** | 1,73 ± 0,44 | 1,98 ± 0,35 | 2,47 ± 0,38 | 1,61 ± 0,32 | 1,59 ± 0,28 | 2,25 ± 0,41 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | 0,73 ± 0,52 | 0,78 ± 0,62 | 0,92 ± 0,50 | 0,71 ± 0,57 | 1,15 ± 0,75 | 0,89 ± 0,63 | **0,66 ± 0,42** |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 2,32 ± 0,90 | 1,92 ± 0,87 | 1,89 ± 1,01 | 1,74 ± 0,79 | 2,19 ± 0,92 | **1,53 ± 0,85** | 1,73 ± 0,83 |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 103,3 ± 43,8 | 84,0 ± 42,2 | 81,9 ± 46,5 | 75,7 ± 37,5 | 97,6 ± 45,1 | **67,5 ± 39,8** | 76,6 ± 41,0 |
| Thời gian hoàn thành tuyến (s) | 17,05 ± 0,05 | **16,95 ± 0,10** | **16,95 ± 0,10** | 17,08 ± 0,06 | 17,08 ± 0,08 | 17,20 ± 0,19 | 17,21 ± 0,11 |
| Vận tốc trung bình thực tế (m/s) | 0,629 ± 0,001 | 0,633 ± 0,003 | **0,634 ± 0,003** | 0,629 ± 0,002 | 0,629 ± 0,003 | 0,625 ± 0,007 | 0,625 ± 0,004 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,987 | 0,989 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,382 ± 0,002** | 0,400 ± 0,004 | 0,417 ± 0,003 | 0,402 ± 0,003 | 0,418 ± 0,006 | 0,417 ± 0,004 | 0,425 ± 0,005 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | **4,98 ± 0,05** | 5,43 ± 0,11 | 5,90 ± 0,09 | 5,52 ± 0,08 | 5,98 ± 0,17 | 5,97 ± 0,16 | 6,22 ± 0,14 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 18,1 ± 0,6 | 34,9 ± 1,8 | 39,9 ± 2,9 | **14,7 ± 0,7** | 40,3 ± 1,8 | 37,7 ± 1,9 | 41,2 ± 1,5 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 1,7 ± 0,2 | 2,6 ± 0,3 | **0,8 ± 0,3** | 1,2 ± 0,2 | 4,8 ± 0,5 | 4,8 ± 0,4 | 5,5 ± 0,5 |

### ID3: Ổ gà & Rãnh 2 cm (pothole_2cm) (10 lượt / bộ điều khiển)

_Địa hình ổ gà tròn và rãnh lõm sâu 2 cm (long_hall_pothole_2cm.sdf, ma sát μ = 1,0)._

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | **100,0** | 90,0 | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 4,26 ± 0,52 | 2,39 ± 0,33 | **1,96 ± 0,27** | 3,24 ± 0,50 | 3,15 ± 0,61 | 3,11 ± 0,60 | 2,01 ± 0,25 |
| Sai số bám ngang phân vị 95 — P95 (cm) | 8,53 ± 1,22 | 4,51 ± 0,55 | **3,76 ± 0,62** | 6,56 ± 0,84 | 6,04 ± 1,13 | 5,90 ± 1,12 | 3,92 ± 0,67 |
| Độ lệch ngang cực đại (cm) | 9,84 ± 1,37 | 5,60 ± 0,83 | **4,68 ± 0,65** | 7,65 ± 0,96 | 6,99 ± 1,39 | 6,96 ± 1,46 | 4,97 ± 0,91 |
| Sai số góc hướng hiệu dụng (°) | 2,40 ± 0,32 | **1,46 ± 0,27** | 1,75 ± 0,39 | 2,37 ± 0,40 | 1,91 ± 0,54 | 1,95 ± 0,15 | 2,09 ± 0,40 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | 1,22 ± 0,34 | 1,02 ± 0,42 | 1,18 ± 0,28 | 1,02 ± 0,23 | 1,08 ± 0,34 | 1,02 ± 0,23 | **0,96 ± 0,27** |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 1,37 ± 0,37 | 1,15 ± 0,31 | 1,46 ± 0,34 | 1,25 ± 0,46 | 1,31 ± 0,45 | 1,22 ± 0,17 | **1,05 ± 0,28** |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 60,5 ± 15,6 | 50,9 ± 14,9 | 62,8 ± 14,5 | 55,6 ± 20,9 | 56,6 ± 16,1 | 52,3 ± 6,4 | **45,9 ± 13,4** |
| Thời gian hoàn thành tuyến (s) | 16,95 ± 0,05 | **16,82 ± 0,10** | 16,83 ± 0,20 | 16,97 ± 0,10 | 16,96 ± 0,06 | 17,10 ± 0,16 | 17,11 ± 0,10 |
| Vận tốc trung bình thực tế (m/s) | 0,637 ± 0,001 | **0,642 ± 0,003** | 0,640 ± 0,007 | 0,638 ± 0,003 | 0,636 ± 0,002 | 0,631 ± 0,006 | 0,630 ± 0,003 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,979 | 0,981 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,358 ± 0,003** | 0,373 ± 0,002 | 0,377 ± 0,004 | 0,361 ± 0,005 | 0,379 ± 0,004 | 0,381 ± 0,003 | 0,382 ± 0,003 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | **4,33 ± 0,09** | 4,67 ± 0,07 | 4,78 ± 0,06 | 4,42 ± 0,11 | 4,88 ± 0,09 | 4,95 ± 0,08 | 5,00 ± 0,08 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 29,0 ± 1,8 | 46,6 ± 2,5 | 48,1 ± 2,8 | **18,5 ± 1,5** | 51,2 ± 2,6 | 49,6 ± 2,1 | 52,8 ± 2,4 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 0,2 ± 0,2 | 2,3 ± 0,8 | 0,0 ± 0,1 | **0,0 ± 0,0** | 4,1 ± 0,9 | 4,4 ± 1,0 | 4,0 ± 1,0 |

### S1 (OOD): Tải nặng lệch tâm (+3,0 kg) (10 lượt / bộ điều khiển)

_Giữ long_hall.sdf, gắn tải cố định +3,0 kg đặt lệch tại (0,06; 0,04; 0,11) m trên base_link (+63% tổng khối lượng, lệch trọng tâm ngang, +35% quán tính yaw; không gắn collision che LiDAR)._

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 10,0 | 30,0 | 20,0 | 0,0 | 40,0 | 30,0 | **50,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 10,68 ± 2,11 | 10,36 ± 3,92 | 12,37 ± 2,45 | 12,07 ± 1,30 | 8,80 ± 1,79 | 9,46 ± 2,33 | **6,87 ± 1,73** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 26,37 ± 6,09 | 22,25 ± 8,69 | 28,58 ± 7,70 | 27,60 ± 3,93 | 19,58 ± 5,52 | 20,67 ± 7,23 | **15,60 ± 5,52** |
| Độ lệch ngang cực đại (cm) | 28,93 ± 5,70 | 24,20 ± 7,91 | 31,22 ± 7,48 | 30,87 ± 3,64 | 21,53 ± 4,64 | 23,04 ± 6,65 | **17,94 ± 5,83** |
| Sai số góc hướng hiệu dụng (°) | 6,38 ± 1,74 | 6,03 ± 2,33 | 10,86 ± 5,72 | 6,55 ± 5,37 | **5,28 ± 1,11** | 5,58 ± 1,54 | 6,44 ± 1,14 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | 3,63 ± 1,21 | 3,77 ± 1,52 | 3,60 ± 1,71 | **3,02 ± 1,83** | 3,63 ± 1,53 | 3,67 ± 1,65 | 3,65 ± 1,08 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 6,13 ± 3,25 | 5,77 ± 2,06 | **5,65 ± 2,57** | 5,74 ± 3,87 | 5,84 ± 1,89 | 6,33 ± 3,22 | 5,90 ± 2,01 |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 272,9 ± 144,8 | 257,9 ± 96,7 | **247,5 ± 128,4** | 247,7 ± 180,4 | 252,4 ± 95,4 | 278,0 ± 151,7 | 256,6 ± 88,6 |
| Thời gian hoàn thành tuyến (s) | 11,59 ± 4,70 | 13,25 ± 6,17 | 10,24 ± 6,34 | **9,33 ± 1,66** | 14,36 ± 6,04 | 13,66 ± 5,66 | 16,91 ± 6,58 |
| Vận tốc trung bình thực tế (m/s) | 0,504 ± 0,036 | 0,509 ± 0,047 | 0,504 ± 0,058 | 0,503 ± 0,036 | **0,521 ± 0,019** | 0,515 ± 0,015 | 0,516 ± 0,011 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,974 | 0,958 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,686 ± 0,022** | 0,703 ± 0,020 | 0,720 ± 0,025 | 0,697 ± 0,023 | 0,721 ± 0,015 | 0,716 ± 0,013 | 0,704 ± 0,013 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | 11,06 ± 4,79 | 13,32 ± 6,59 | 10,90 ± 7,11 | **9,14 ± 1,96** | 14,73 ± 5,66 | 13,89 ± 5,34 | 16,72 ± 6,40 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 64,6 ± 2,9 | 76,3 ± 2,7 | 79,4 ± 1,9 | **63,1 ± 3,8** | 82,2 ± 4,5 | 82,6 ± 2,7 | 81,1 ± 1,9 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 28,5 ± 1,2 | 33,1 ± 2,3 | **19,9 ± 2,7** | 23,3 ± 1,8 | 36,1 ± 2,6 | 36,6 ± 2,6 | 35,1 ± 2,3 |

### S2 (OOD): Dốc 7 cm trơn trượt (μ = 0,35) (10 lượt / bộ điều khiển)

_Bản sao long_hall_ramp_7cm.sdf giảm toàn bộ hệ số ma sát sàn/dốc từ 1,0 xuống μ = μ2 = 0,35 (-65% độ bám mô phỏng sàn ướt/bóng)._

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | **100,0** | **100,0** | 90,0 | **100,0** | **100,0** | 90,0 | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 3,17 ± 0,91 | 2,25 ± 0,54 | 2,90 ± 0,82 | 2,43 ± 0,28 | 2,33 ± 0,68 | 2,53 ± 0,54 | **1,93 ± 0,19** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 5,80 ± 1,64 | 4,45 ± 1,06 | 5,60 ± 2,11 | 4,55 ± 0,73 | 4,42 ± 1,20 | 4,62 ± 1,39 | **3,77 ± 0,46** |
| Độ lệch ngang cực đại (cm) | 7,11 ± 2,15 | 5,40 ± 1,41 | 7,96 ± 3,11 | 6,76 ± 1,30 | 5,68 ± 1,84 | 5,81 ± 1,58 | **4,96 ± 0,68** |
| Sai số góc hướng hiệu dụng (°) | **1,41 ± 0,42** | 1,47 ± 0,40 | 1,89 ± 0,69 | 1,75 ± 0,44 | 1,77 ± 0,44 | 1,55 ± 0,25 | 2,03 ± 0,21 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | **0,49 ± 0,29** | 0,77 ± 0,59 | 0,54 ± 0,13 | 0,59 ± 0,48 | 1,00 ± 0,63 | 1,11 ± 0,62 | 0,81 ± 0,40 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 1,78 ± 1,33 | 1,63 ± 0,82 | **1,47 ± 0,75** | 2,04 ± 1,16 | 2,07 ± 1,07 | 2,22 ± 0,93 | 1,61 ± 0,66 |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 78,3 ± 62,3 | 71,2 ± 40,1 | **60,9 ± 38,3** | 90,4 ± 55,0 | 90,5 ± 52,1 | 95,4 ± 43,7 | 72,2 ± 29,9 |
| Thời gian hoàn thành tuyến (s) | 17,12 ± 0,08 | **16,95 ± 0,11** | 16,99 ± 0,10 | 17,04 ± 0,10 | 17,12 ± 0,08 | 17,26 ± 0,14 | 17,22 ± 0,12 |
| Vận tốc trung bình thực tế (m/s) | 0,628 ± 0,003 | 0,634 ± 0,003 | **0,634 ± 0,004** | 0,632 ± 0,003 | 0,629 ± 0,003 | 0,624 ± 0,006 | 0,626 ± 0,004 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,983 | 0,988 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,380 ± 0,002** | 0,389 ± 0,003 | 0,400 ± 0,003 | 0,388 ± 0,004 | 0,401 ± 0,004 | 0,398 ± 0,004 | 0,404 ± 0,003 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | **4,94 ± 0,06** | 5,12 ± 0,06 | 5,44 ± 0,07 | 5,12 ± 0,09 | 5,51 ± 0,12 | 5,47 ± 0,10 | 5,62 ± 0,12 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 17,8 ± 0,6 | 34,6 ± 3,5 | 39,9 ± 2,5 | **15,2 ± 0,9** | 41,1 ± 1,4 | 38,4 ± 2,4 | 42,2 ± 2,0 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 1,8 ± 0,4 | 2,2 ± 0,4 | **0,8 ± 0,3** | 1,2 ± 0,3 | 5,0 ± 0,5 | 4,5 ± 0,7 | 5,0 ± 0,5 |

### S3 (OOD): 15 dây cáp chưa từng thấy (1,20×) (10 lượt / bộ điều khiển)

_Thay toàn bộ bố cục cáp bằng 15 dây cáp cố định mới hoàn toàn (x ∈ [0,75; 9,65] m, khoảng cách bất đối xứng, góc nghiêng ±12°..±28°, bán kính 1,20×)._

| Chỉ số đánh giá (Vật lý) | PID | LQR / LQI | SMC (ISMC) | LADRC cổ điển (wc=30) | Dec-LADRC thuần (b1.15) | Dec-LADRC + SAC (Chỉ giảm tốc) | Dec-LADRC + SAC v3 (Đề xuất) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tỷ lệ hoàn thành nhiệm vụ (%) | 0,0 | 70,0 | 20,0 | 10,0 | 80,0 | 70,0 | **100,0** |
| Sai số bám ngang hiệu dụng — RMSE (cm) | 12,39 ± 0,97 | 6,83 ± 2,26 | 10,65 ± 2,29 | 11,11 ± 1,18 | 7,58 ± 1,64 | 8,21 ± 3,24 | **5,68 ± 1,16** |
| Sai số bám ngang phân vị 95 — P95 (cm) | 22,09 ± 2,99 | 13,43 ± 5,73 | 21,68 ± 4,38 | 23,27 ± 4,35 | 15,23 ± 3,72 | 16,88 ± 7,70 | **10,96 ± 2,21** |
| Độ lệch ngang cực đại (cm) | 24,36 ± 2,73 | 15,19 ± 5,66 | 23,61 ± 4,21 | 25,53 ± 4,12 | 17,49 ± 3,80 | 20,81 ± 10,12 | **13,65 ± 2,29** |
| Sai số góc hướng hiệu dụng (°) | 5,31 ± 1,10 | **4,42 ± 1,19** | 5,33 ± 1,21 | 4,81 ± 1,42 | 4,66 ± 1,45 | 5,32 ± 1,54 | 7,16 ± 1,96 |
| Gia tốc rung ngang hiệu dụng Ay (m/s²) | 5,03 ± 2,31 | 5,65 ± 1,86 | 5,31 ± 2,04 | **4,02 ± 1,91** | 5,09 ± 1,09 | 4,79 ± 0,98 | 4,75 ± 1,45 |
| Gia tốc rung đứng hiệu dụng Az (m/s²) | 8,23 ± 3,63 | 7,50 ± 2,77 | 7,25 ± 2,46 | **5,70 ± 2,50** | 6,83 ± 2,03 | 7,07 ± 1,21 | 6,59 ± 1,88 |
| Độ giật đứng hiệu dụng — Jerk (m/s³) | 368,3 ± 171,1 | 339,2 ± 128,2 | 322,5 ± 122,4 | **240,5 ± 126,9** | 302,3 ± 94,4 | 312,8 ± 52,9 | 292,5 ± 88,8 |
| Thời gian hoàn thành tuyến (s) | **11,17 ± 4,23** | 18,46 ± 4,80 | 12,40 ± 5,77 | 11,94 ± 3,28 | 19,66 ± 3,59 | 20,97 ± 0,77 | 22,67 ± 1,79 |
| Vận tốc trung bình thực tế (m/s) | 0,537 ± 0,035 | 0,553 ± 0,010 | **0,557 ± 0,032** | 0,542 ± 0,015 | 0,549 ± 0,012 | 0,532 ± 0,026 | 0,508 ± 0,035 |
| Hệ số điều chỉnh tốc độ trung bình | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | 0,945 | 0,946 |
| Mô-men bánh xe hiệu dụng (N·m) | **0,543 ± 0,029** | 0,560 ± 0,009 | 0,573 ± 0,020 | 0,558 ± 0,008 | 0,563 ± 0,011 | 0,565 ± 0,027 | 0,547 ± 0,011 |
| Chỉ số năng lượng điều khiển bậc hai (N²·m²·s) | **6,80 ± 3,09** | 11,62 ± 3,18 | 8,31 ± 4,21 | 7,45 ± 2,23 | 12,48 ± 2,32 | 13,42 ± 1,43 | 13,52 ± 0,56 |
| Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men (%) | 63,6 ± 5,0 | 79,3 ± 1,8 | 80,9 ± 2,9 | **62,8 ± 1,5** | 79,4 ± 1,6 | 80,8 ± 3,3 | 79,4 ± 4,5 |
| Tỷ lệ bão hòa mô-men điều khiển (%) | 24,5 ± 3,0 | 29,4 ± 1,4 | **14,9 ± 2,2** | 17,7 ± 1,9 | 33,7 ± 2,0 | 32,4 ± 2,8 | 31,4 ± 2,3 |

## 5. Phụ Lục: Cách Tính Các Thông Số Báo Cáo & Giải Thích Ý Nghĩa Vật Lý Của Đơn Vị

Tất cả các chỉ số trên được tính trực tiếp từ dữ liệu ghi lại theo từng bước mô phỏng (`episode_*/steps.jsonl`) bằng hàm `analyze_episode` trong `rl_training/eval_multi_terrain_ours.py` và tổng hợp bởi `rl_training/run_q1_benchmark.py`. Để tránh sai lệch do khoảng thời gian lấy mẫu không đều, mọi đại lượng liên tục theo thời gian đều dùng phép tính **trọng số thời gian giữ bậc không (Zero-Order Hold — ZOH)** theo độ rộng từng khoảng $\Delta t_k$.

| Chỉ số báo cáo | Đơn vị | Công thức & Cách tính trong mã nguồn | Giải thích vì sao có đơn vị này |
|---|---|---|---|
| **Tỷ lệ hoàn thành nhiệm vụ** | `%` | Pass(%) = 100 × (N_đạt / N_tổng), trong đó 1 lượt chạy được tính là Đạt khi Nav2 tới đích trong sai số vị trí/góc cho phép (xy ≤ 0,25 m, yaw ≤ 0,25 rad), dừng ổn định không bị stop_timeout và không vượt quá hành lang lệch ngang tối đa 0,20 m. | Đơn vị phần trăm (%) là đại lượng không thứ nguyên biểu diễn xác suất thành công thực nghiệm trên tổng số lượt chạy (ví dụ 10/10 lượt = 100%). |
| **Sai số bám ngang hiệu dụng (RMSE)** | `cm` | e_RMSE = 100 × sqrt( Σ (e_y,k² · Δt_k) / Σ Δt_k ), tính theo trọng số thời gian (Zero-Order Hold — ZOH) trên khoảng thời gian Δt_k giữa các mẫu định vị AMCL so với quỹ đạo tham chiếu cố định (reference_hall01.json). | Sai số gốc đo theo chuẩn ROS là mét (m); bình phương rồi lấy căn bậc hai giữ nguyên thứ nguyên chiều dài (m), sau đó nhân 100 để đổi sang centimet (cm) cho dễ đọc ở thang sai số vài cm. |
| **Sai số bám ngang phân vị 95 (P95)** | `cm` | e_P95 = 100 × Q_0,95(|e_y,k|; trọng số Δt_k): giá trị mà 95% tổng thời gian chạy độ lệch ngang tuyệt đối không vượt quá ngưỡng này. | Cùng thứ nguyên chiều dài với độ lệch ngang |e_y| (m), quy đổi sang cm (×100) để đồng nhất thang đo với sai số hiệu dụng và cực đại. |
| **Độ lệch ngang cực đại** | `cm` | e_max = 100 × max_k |e_y,k| trong toàn bộ lượt chạy (sau đó lấy trung bình trên các seed). | Thứ nguyên chiều dài quy đổi từ m sang cm (×100), dùng để kiểm chứng trực tiếp khoảng cách an toàn so với ngưỡng cắt hành lang 20 cm (0,20 m). |
| **Sai số góc hướng hiệu dụng** | `° (độ)` | ψ_RMSE = (180/π) × sqrt( Σ (Δψ_k² · Δt_k) / Σ Δt_k ), với Δψ_k là góc lệch hướng chuẩn hóa về [-π, π] rad giữa hướng robot (AMCL) và tiếp tuyến quỹ đạo tham chiếu. | Sai số góc trong ROS có đơn vị radian (rad); sau khi tính căn bậc hai trung bình bình phương theo thời gian vẫn giữ thứ nguyên góc, rồi nhân 180/π để đổi sang độ (°) giúp trực quan hóa độ lệch hướng thân xe. |
| **Gia tốc rung ngang hiệu dụng (Ay)** | `m/s²` | Ay_RMS = sqrt( Σ (a_y,k² · Δt_k) / Σ Δt_k ), tính trên tín hiệu gia tốc trục Y của cảm biến IMU (tần số lấy mẫu 50 Hz) sau bộ lọc thông thấp bậc 1 tần số cắt 5 Hz. | Gia tốc là đạo hàm bậc hai của vị trí theo thời gian (d²y/dt²), nên thứ nguyên SI là mét trên giây bình phương (m/s²). Phép lấy RMS (căn bậc hai của trung bình bình phương) bảo toàn nguyên vẹn đơn vị m/s². |
| **Gia tốc rung đứng hiệu dụng (Az)** | `m/s²` | Az_RMS = sqrt( Σ (a_z,k² · Δt_k) / Σ Δt_k ), tính trên thành phần gia tốc rung trục Z (đã loại trọng trường g và lọc thông thấp 5 Hz tại 50 Hz). | Là đạo hàm bậc hai của dịch chuyển thẳng đứng (d²z/dt²), có đơn vị SI là m/s²; dùng chuẩn ISO 2631 để định lượng cường độ xóc khi xe vượt gờ cáp, dốc và ổ gà. |
| **Độ giật đứng hiệu dụng (Jerk)** | `m/s³` | J_k = (a_z(t_{k+1}) - a_z(t_k)) / (t_{k+1} - t_k) với 10⁻⁴ s < Δt_k ≤ 0,10 s; sau đó tính RMS theo trọng số thời gian: J_RMS = sqrt( Σ (J_k² · Δt_k) / Σ Δt_k ). | Độ giật là tốc độ thay đổi của gia tốc theo thời gian (da_z/dt = d³z/dt³). Chia đơn vị gia tốc (m/s²) cho thời gian (s) cho ra đơn vị mét trên giây lập phương (m/s³). |
| **Thời gian hoàn thành tuyến** | `s (giây)` | T_hoàn_thành = t_sim(cuối lượt) trích xuất từ đồng hồ mô phỏng Gazebo tại thời điểm kết thúc lượt chạy. | Đo khoảng thời gian vật lý di chuyển hết tuyến đường 11 m (đơn vị SI cơ bản là giây — s), dùng để kiểm tra xem việc giảm tốc cục bộ có làm xe chậm đáng kể hay không. |
| **Vận tốc trung bình thực tế** | `m/s` | v_k = (r/2)·(ω_L,k + ω_R,k) với r = 0,0625 m; v_TB = Σ (|v_k| · Δt_k) / Σ Δt_k trên các mẫu trạng thái điều khiển 50 Hz. | Tích của bán kính bánh xe (m) và vận tốc góc bánh xe (rad/s) cho thứ nguyên vận tốc dài là mét trên giây (m/s). |
| **Hệ số điều chỉnh tốc độ trung bình** | `không thứ nguyên` | s_TB = (1/N_step) Σ s_k, trong đó s_k ∈ [0,65; 1,00] là lệnh nhân tỷ lệ tốc độ do tầng SAC xuất ở 20 Hz (bằng 1,000 với các bộ điều khiển cổ điển). | Là tỷ số giữa vận tốc mong muốn sau điều chỉnh và vận tốc tham chiếu Nav2 (v_đặt / v_ref), nên thứ nguyên triệt tiêu (m/s chia m/s = không thứ nguyên). |
| **Mô-men bánh xe hiệu dụng** | `N·m` | τ_RMS = sqrt( Σ [0,5·(τ_L,k² + τ_R,k²) · Δt_k] / Σ Δt_k ), tính trên lệnh mô-men cuối cùng xuất ra hai bánh sau bộ giới hạn ở 50 Hz. | Mô-men xoắn là tích của lực tiếp tuyến (N) và cánh tay đòn/bán kính bánh xe (m), đơn vị SI là Niutơn-mét (N·m). Bình phương, lấy trung bình theo thời gian rồi khai căn giữ nguyên đơn vị N·m. |
| **Chỉ số năng lượng điều khiển bậc hai** | `N²·m²·s` | E_ctrl = Σ (τ_L,k² + τ_R,k²) · Δt_k ≈ ∫₀ᵀ (τ_L(t)² + τ_R(t)²) dt (chỉ số tổn hao điều khiển kiểu LQR/Joule tỉ lệ với tổn hao đồng I²R trên cuộn dây động cơ). | Lấy bình phương mô-men xoắn ((N·m)² = N²·m²) rồi nhân với khoảng thời gian tích phân Δt (s) cho ra thứ nguyên N²·m²·s. Vì dòng điện động cơ I ∝ τ, đại lượng này tỷ lệ thuận trực tiếp với nhiệt lượng tổn hao đồng ∫ I²R dt (Joule) khi R và hằng số mô-men K_t không đổi. |
| **Tỷ lệ chạm giới hạn tốc độ biến thiên mô-men** | `%` | Slew(%) = 100 × Σ (1_{bị_cắt_slew,k} · Δt_k) / Σ Δt_k, đo phần trăm thời gian mà ít nhất một bánh xe bị kẹp tốc độ biến thiên |dτ/dt| ≤ 10,0 N·m/s. | Là tỷ số giữa tổng thời gian bị giới hạn (s) và tổng thời gian chạy (s) nhân 100, nên là đại lượng không thứ nguyên có đơn vị phần trăm (%). |
| **Tỷ lệ bão hòa mô-men điều khiển** | `%` | Sat(%) = 100 × Σ (1_{bão_hòa,k} · Δt_k) / Σ Δt_k, đo phần trăm thời gian mà ít nhất một bánh xe chạm trần mô-men điều khiển tốc độ 2,0 N·m. | Tương tự Slew(%), là tỷ số thời gian chạm bão hòa trên tổng thời gian chạy nhân 100, đơn vị phần trăm (%). |
| **Kiểm định Wilcoxon ghép cặp (p-value) & Cohen's d** | `không thứ nguyên` | Ghép cặp từng (kịch bản, seed) giống hệt nhau giữa bộ đề xuất (Ours) và từng đối thủ: tính d_i = x_Ours,i - x_Base,i; chạy kiểm định phi tham số Wilcoxon signed-rank 2 phía để lấy p-value (* p<0,05; ** p<0,01; *** p<0,001; ns không có ý nghĩa) và kích thước hiệu ứng ghép cặp Cohen's d = mean(d_i) / std(d_i). | Cả p-value (xác suất thống kê trong [0, 1]) và Cohen's d (tỷ số giữa chênh lệch trung bình và độ lệch chuẩn có cùng đơn vị nên triệt tiêu) đều là đại lượng không thứ nguyên. |
