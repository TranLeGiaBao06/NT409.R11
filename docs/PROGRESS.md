# Báo cáo tiến độ: QAOA Max-Cut cho phân bổ kênh Wi-Fi/5G (đồ án NT409)

*Cập nhật: 08/11/2026. Bạn không truy cập được file của tôi, nên mọi thông tin cần thiết đều ở trong tài liệu này.*

**Yêu cầu của tôi lần này:** [điền câu hỏi vào đây]

## Tóm tắt trạng thái

- Đã xong: toàn bộ thí nghiệm Exp A, B, D, E, E2, F; file nguồn `results/checks.json`; notebook và bảng LaTeX chạy trên 20 mặt bằng; README cập nhật.
- `results/` đã là bản 20 mặt bằng. Bản gốc được giữ ở `results_archive/full_20plans_goc/`.
- Exp D đã có 20 mặt bằng cho biến thể không nhiễu và giữ góc; biến thể tối ưu lại giữ ở 5 mặt bằng.
- Còn lại: chỉnh vài điểm trong tài liệu "Cơ sở lý thuyết" (mục 5 bên dưới); biên dịch thử bảng LaTeX.

## 1. Quy tắc bắt buộc

1. Hai chỉ số chính không được đổi: **gap chuẩn hóa G của ⟨H_C⟩** (0 = tối ưu, 1 = ngang gán ngẫu nhiên) và **xác suất đo trúng nghiệm tối ưu**.
2. Mọi con số báo cáo phải lấy từ file kết quả, không ước lượng bằng tay.
3. Không dùng "best of 2048 mẫu" để so sánh thuật toán. Ở N ≤ 12, Random best-of-2048 cũng đạt xấp xỉ 1. Chỉ số này chỉ được giữ làm đối chứng.
4. Trước khi sửa code phải đọc mục "Lưu ý khi viết báo cáo" trong README.

## 2. Mô hình

- N AP đặt ngẫu nhiên trên sàn 60 m × 40 m, cách nhau tối thiểu 4 m.
- w_ij = (d_ij / 1 m)^(−α), α = 3,0, chuẩn hóa để trung bình w = 1. Shadowing mặc định tắt.
- 2 nhóm kênh, 1 qubit mỗi AP. C(b) = Σ w_ij·[b_i = b_j]; H_C = Σ (w_ij/2) Z_i Z_j + W/2.
- QAOA: |+⟩^N, U_C = exp(−iγH_C), mixer RX(2β), p = 1, 2, 3.
- Tối ưu mặc định: 5 khởi tạo ngẫu nhiên; COBYLA tối đa 100 vòng; SPSA 100 vòng (khoảng 210 lần gọi hàm); sau đó lấy 2048 mẫu.
- Baseline: Random, Greedy, Simulated Annealing (SA), duyệt cạn để biết nghiệm tối ưu.
- Môi trường: Windows, Python 3.11.9, qiskit 2.6.2, qiskit-aer 0.18.2.

## 3. Các yêu cầu đã đưa ra và tình trạng

| # | Yêu cầu | Tình trạng | Sản phẩm |
|---|---|---|---|
| 1 | Đọc dự án, tạo venv, cài gói, chạy `--quick` | Xong | `.venv`, `requirements.txt` |
| 2 | Mạch Qiskit, test so với `qaoa_expectation`, sai lệch < 1e-8, cờ `--backend numpy\|qiskit` | Xong, test đạt. Chưa chạy bản đầy đủ với Qiskit | `qaoa/qaoa_qiskit.py`, `tests/test_qaoa_qiskit.py` |
| 3 | Nhiễu depolarizing (1 qubit 0,1%, 2 qubit 1%), N=8, 10, p=1..3, fig5, ghi vào summary | Xong (20 mặt bằng; tối ưu lại 5 mặt bằng) | `experiments/run_noise.py`, `results/fig5_noise.png` |
| 4 | Exp A ở N=10, 12 với maxiter 100/300/1000 và 5/20 khởi tạo | Xong (Exp E cho p=3, Exp E2 cho p=1, 2) | `experiments/run_budget.py`, `results/exp_e*_table.md` |
| 5 | α ∈ {2,5; 3,0; 3,7}, shadowing 0/4 dB: kết luận có đổi không | Xong, 20 mặt bằng, chỉ COBYLA | `experiments/run_sensitivity.py`, `results/fig6_sensitivity.png` |
| 6 | Notebook vẽ lại fig1–fig4 tiếng Việt, xuất bảng LaTeX | Xong, chạy trên 20 mặt bằng. Chưa biên dịch thử `.tex` | `report.ipynb`, `results/report_figs/`, `results/report_tables/` |
| 7 | Quy tắc ở mục 1 | Đang áp dụng. Số tổng hợp có nguồn trong `results/checks.json` | `experiments/run_checks.py` |
| 8 | Danh sách 6 việc ưu tiên từ lần tư vấn trước | Xong cả 6 mục; bảng lý thuyết ở mục 4 đã được sửa trong tài liệu | Xem mục 5 của tài liệu này |

## 4. Kết quả

Nguồn: `results/summary.csv` và `results/checks.json`, trừ khi ghi khác.

### Exp A: 20 mặt bằng, không nhiễu, COBYLA

**Gap G của ⟨H_C⟩:**

| N | p=1 | p=2 | p=3 |
|---|---|---|---|
| 6 | 0,289 | 0,210 | 0,177 |
| 8 | 0,387 | 0,303 | 0,345 |
| 10 | 0,470 | 0,510 | 0,439 |
| 12 | 0,537 | 0,533 | 0,512 |

**Xác suất đo trúng nghiệm tối ưu:**

| N | p=1 | p=2 | p=3 |
|---|---|---|---|
| 6 | 10,46% | 13,78% | 17,12% |
| 8 | 3,44% | 3,81% | 4,87% |
| 10 | 1,07% | 0,82% | 1,05% |
| 12 | 0,31% | 0,47% | 0,30% |

Xác suất này cao hơn lấy mẫu đều 3,3–9,7 lần.

**Baseline:** gap của Greedy 0,027–0,033, của SA 0,000–0,023. Thời gian mỗi mặt bằng: Greedy khoảng 0,1 ms, SA 18–27 ms, QAOA p=1 0,28–0,44 s, QAOA p=3 0,74–1,09 s. Gap của QAOA là kỳ vọng trên cả phân bố, còn của Greedy và SA là một nghiệm cụ thể.

Bảng này chạy lại bằng backend **NumPy**, không phải Qiskit. Số lệch nhẹ so với bản gốc (gap COBYLA tối đa khoảng 0,009), nghi do khác phiên bản thư viện so với môi trường tạo bản gốc (chưa kiểm chứng riêng).

**Độ nhạy với seed:** cùng mặt bằng, cùng giao thức (5 khởi tạo, 100 vòng), chỉ khác điểm khởi tạo, gap trung bình lệch nhau 0,04–0,14. Lớn nhất ở N=10, p=2: 0,510 (Exp A), 0,395 (Exp E2), 0,371 (Exp D). Ở N=12, p=3: 0,512 (Exp A), 0,459 (Exp E). Chênh lệch giữa các p trong bảng này có cùng cỡ, nên không đọc xu hướng từ một ô riêng lẻ, và không so từng con số với bài báo khác.

### Exp B: COBYLA so với SPSA (N=10, p=2, 10 mặt bằng × 5 khởi tạo)

Gap tại điểm thuật toán trả về:

| Mục tiêu | Trung bình mọi khởi tạo: COBYLA / SPSA | COBYLA tốt hơn / SPSA tốt hơn, Wilcoxon p | Khởi tạo tốt nhất trong 5: COBYLA / SPSA | COBYLA tốt hơn / SPSA tốt hơn, Wilcoxon p |
|---|---|---|---|---|
| Chính xác | 0,619 / 0,791 | 9 / 1, p=0,004 | 0,436 / 0,642 | 8 / 2, p=0,049 |
| 1024 shot | 0,725 / 0,761 | 5 / 5, p=0,70 | 0,509 / 0,593 | 6 / 4, p=0,43 |

- Với hàm mục tiêu chính xác, COBYLA tốt hơn SPSA. **Với 1024 shot, chưa thấy khác biệt.** Không viết "COBYLA tốt hơn SPSA" cho trường hợp có shot, cũng không viết ngược lại.
- Với 1024 shot, COBYLA dừng sớm sau trung bình 40 lần gọi hàm, SPSA dùng 210.
- Exp A cùng chiều với trường hợp chính xác: COBYLA có gap thấp hơn SPSA ở 11/12 ô (N × p).
- Số cũ trong README (SPSA 0,61 so với COBYLA 0,71 khi có shot) là "tốt nhất đã đánh giá": min năng lượng chính xác trên mọi điểm, gồm cả điểm nhiễu loạn của SPSA. Thuật toán không biết giá trị này và không trả về các điểm đó. README đã sửa.

### Exp D: nhiễu depolarizing (20 mặt bằng mỗi N, giữ nguyên góc đã tối ưu)

| N | p | Gap không nhiễu | Gap có nhiễu | Tăng do nhiễu (ghép cặp, ± sai số chuẩn) | P(tối ưu) không nhiễu | P(tối ưu) có nhiễu |
|---|---|---|---|---|---|---|
| 8 | 1 | 0,431 | 0,483 | 0,052 ± 0,004 | 3,36% | 3,02% |
| 8 | 2 | 0,352 | 0,480 | 0,128 ± 0,007 | 5,31% | 4,04% |
| 8 | 3 | 0,292 | 0,501 | 0,210 ± 0,009 | 5,46% | 3,62% |
| 10 | 1 | 0,478 | 0,544 | 0,066 ± 0,006 | 0,88% | 0,76% |
| 10 | 2 | 0,371 | 0,536 | 0,165 ± 0,010 | 1,43% | 0,96% |
| 10 | 3 | 0,482 | 0,683 | 0,200 ± 0,012 | 1,26% | 0,72% |

- Nhiễu làm gap tăng ở cả 20/20 mặt bằng tại mọi ô, và mức tăng ở p=3 lớn hơn p=1 ở 20/20 mặt bằng (Wilcoxon p ≈ 2e-6).
- **Nhiễu xóa lợi ích của p.** N=8: không nhiễu thì p=3 tốt hơn p=1 (p = 0,002), có nhiễu thì không còn khác biệt (p = 0,62). N=10: có nhiễu thì p=3 xấu hơn p=1 (16/20 mặt bằng, p = 0,015).
- **Đính chính:** bản 5 mặt bằng trước đây cho thấy "ở N=8, có nhiễu thì gap tăng theo p" (0,341 / 0,395 / 0,463). Với 20 mặt bằng, gap gần như phẳng (0,483 / 0,480 / 0,501). Câu đó không được dùng. Điều đứng vững là mức tăng do nhiễu lớn dần theo p.
- Độ lệch chuẩn giữa các mặt bằng là 0,09–0,21, nhưng các so sánh trên là ghép cặp theo từng mặt bằng.
- Biến thể tối ưu lại (một lần, từ góc cũ, tối đa 100 vòng) chỉ có 5 mặt bằng đầu: giảm gap tối đa 0,015 so với giữ góc trên cùng 5 mặt bằng đó. Chưa loại trừ được khả năng tối ưu từ đầu dưới nhiễu cho kết quả tốt hơn.
- Mỗi RZZ được tính là một cổng 2 qubit. Nếu tách thành 2 CX thì lỗi mỗi cạnh khoảng gấp đôi.

### Exp E và E2: ngân sách tối ưu (20 mặt bằng mỗi N, COBYLA, không nhiễu)

| N | Khởi tạo | maxiter | Gap p=1 | Gap p=2 | Gap p=3 | p=3 so với p=1 (tốt/xấu, Wilcoxon p) | p=3 so với p=2 (tốt/xấu, Wilcoxon p) | P(tối ưu) p=1 / 2 / 3 |
|---|---|---|---|---|---|---|---|---|
| 10 | 5 | 100 | 0,382 | 0,395 | 0,453 | 10/10, 0,15 | 8/12, 0,17 | 1,24 / 1,74 / 1,75% |
| 10 | 5 | 300 | 0,382 | 0,380 | 0,398 | 12/8, 0,93 | 9/11, 0,60 | 1,24 / 1,65 / 1,91% |
| 10 | 5 | 1000 | 0,382 | 0,374 | 0,388 | 13/7, 0,87 | 9/11, 0,65 | 1,24 / 1,73 / 2,00% |
| 10 | 20 | 100 | 0,342 | 0,271 | 0,277 | 17/3, 0,0083 | 9/11, 0,76 | 1,31 / 2,29 / 2,79% |
| 10 | 20 | 300 | 0,342 | 0,252 | 0,244 | 19/1, 1,3e-4 | 12/8, 0,52 | 1,31 / 2,35 / 3,07% |
| 10 | 20 | 1000 | 0,342 | 0,246 | 0,234 | 19/1, 8,2e-5 | 13/7, 0,52 | 1,31 / 2,43 / 3,19% |
| 12 | 5 | 100 | 0,464 | 0,487 | 0,459 | 12/8, 0,90 | 11/9, 0,55 | 0,34 / 0,43 / 0,50% |
| 12 | 5 | 300 | 0,464 | 0,469 | 0,406 | 13/7, 0,48 | 13/7, 0,23 | 0,34 / 0,49 / 0,69% |
| 12 | 5 | 1000 | 0,464 | 0,446 | 0,373 | 14/6, 0,20 | 15/5, 0,11 | 0,34 / 0,49 / 0,88% |
| 12 | 20 | 100 | 0,362 | 0,326 | 0,359 | 13/7, 0,55 | 10/10, 0,55 | 0,43 / 0,88 / 0,72% |
| 12 | 20 | 300 | 0,362 | 0,300 | 0,284 | 17/3, 0,0017 | 11/9, 0,41 | 0,43 / 0,94 / 1,02% |
| 12 | 20 | 1000 | 0,362 | 0,294 | 0,263 | 19/1, 1,7e-4 | 16/4, 0,0073 | 0,43 / 0,98 / 1,24% |

- Tăng ngân sách làm gap p=3 giảm, và tăng số khởi tạo có tác dụng lớn hơn tăng maxiter.
- Với 20 khởi tạo, maxiter từ 300 trở lên, p=3 tốt hơn rõ so với p=1. p=3 và p=2 chưa phân biệt được, trừ ô N=12, maxiter 1000. Nên viết "chưa phân biệt được", không viết "p=3 không hơn p=2".
- p=2 so với p=1 (kiểm định riêng): với 20 khởi tạo, p=2 tốt hơn ở mọi mức maxiter (18–19/20 mặt bằng, p ≤ 0,003). Với 5 khởi tạo, trung bình chưa khác biệt (p ≥ 0,22). Vì vậy câu "p=1 lên p=2 có ích, sau đó chưa thấy cải thiện thêm" chỉ đúng khi đủ ngân sách, và chỉ mới kiểm tra ở N=10, 12, không nhiễu.
- Khi so với bài báo khác, lưu ý gap 0,284 ở N=12 là mức 20 khởi tạo, maxiter 300. Với 20 khởi tạo, maxiter 100 thì là 0,359. Cả hai đều là bài toán của đồ án này, khác bài toán của bài báo.
- **Không viết "p càng lớn càng tốt".** Các giá trị p chưa hiệu chỉnh đa so sánh (24 phép kiểm định).
- Ngay ở ngân sách lớn nhất, gap p=3 (0,234 và 0,263) vẫn cao hơn Greedy (0,030 và 0,027).

### Exp F: độ nhạy theo α và shadowing

6 cấu hình × 4 giá trị N × 20 mặt bằng, ngân sách như Exp A, chỉ COBYLA.

- **QAOA so với Greedy/SA: kết luận không đổi.** ⟨H_C⟩ của QAOA p=3 kém hơn chi phí Greedy ở 478/480 trường hợp, kém hơn SA ở 480/480.
- **Tác dụng của p: kết luận không đổi.** Gap giảm từ p=1 sang p=3 ở 22/24 ô, nhưng chỉ 7 ô giảm quá 2 sai số chuẩn (N=6: 5 ô, N=8: 1 ô, N=10: 1 ô).
- α lớn hơn cho gap thấp hơn: trung bình gap p=3 là 0,414 / 0,368 / 0,278 với α = 2,5 / 3,0 / 3,7 khi không có shadowing, và 0,387 / 0,361 / 0,301 khi shadowing 4 dB.

### Backend Qiskit

⟨H_C⟩ khớp NumPy tới 2,8e-14. Qiskit chậm hơn khoảng 14–22 lần mỗi lần đánh giá, thay cho con số "khoảng 5 lần" trước đây. Với N=8, p=2, SPSA, 9/30 lần chạy lệch >1e-4 giữa hai backend, đúng bằng tỉ lệ khi chỉ thêm nhiễu giả 1e-14 vào NumPy, nên không so từng dòng giữa hai backend.

## 5. Việc còn tồn đọng

1. **Các câu cần chỉnh trong tài liệu "Cơ sở lý thuyết":**
   - Mục 3: "đồ án cũng giới hạn ở mô phỏng lý tưởng" đã lỗi thời, vì Exp D có mô hình nhiễu depolarizing. Nên ghi: kết quả chính là mô phỏng lý tưởng, có thêm một thí nghiệm nhiễu giả định, chưa chạy trên phần cứng thật.
   - Mục 3: "mô phỏng statevector không nhiễu trong Qiskit". Thực tế kết quả chính chạy bằng simulator NumPy tự viết; mạch Qiskit đã được kiểm chứng khớp tới 2,8e-14.
   - Mục 7: "nên dùng khoảng 30 mặt bằng". Thực tế dùng 20.
   - Mục 3 và 7: "chi phí của mẫu tốt nhất" nên kèm lưu ý rằng ở N ≤ 12 chỉ số này không phân biệt được thuật toán.
2. **Chưa so được con số với Ma et al.:** Claude Code không có số liệu bài báo để đối chiếu, nên mọi so sánh với bài báo cần được kiểm tra riêng.
3. **Chưa biên dịch thử bảng LaTeX.** `fig5` và `fig6` đang có chú thích tiếng Anh, chưa nằm trong notebook.
4. **Backend Qiskit:** chưa chạy bản đầy đủ. Thư mục `results_archive/qiskit_quick/` vẫn là bản `--quick`.
