# QAOA Max-Cut cho phân bổ kênh Wi-Fi/5G (đồ án NT409)

## Chạy
Chạy mọi lệnh từ thư mục gốc của dự án (thư mục chứa README này).
```
python -m experiments.run_experiments          # đầy đủ: 20 mặt bằng mỗi N, ~2 phút trên 2 lõi
python -m experiments.run_experiments --quick  # chạy thử 3 mặt bằng mỗi N
python -m experiments.run_experiments --ratio-only  # không mô phỏng: vẽ lại fig7 và bảng ratio từ exp_a_raw.csv
```
Cần: numpy, scipy, matplotlib, pandas, networkx. Qiskit chỉ cần khi dùng `--backend qiskit`:
```
python -m experiments.run_experiments --backend qiskit   # mạch Qiskit (qaoa/qaoa_qiskit.py) + Statevector; ghi vào results_archive/qiskit/ (hoặc qiskit_quick/ nếu thêm --quick)
python -m tests.test_qaoa_qiskit                 # kiểm tra Qiskit khớp core.py (sai lệch < 1e-8)
python -m tests.test_graph                       # kiểm tra đồ thị networkx: trọng số, giá trị cut, max cut bằng duyệt cạn
```
Backend mặc định `numpy` không cần Qiskit. Backend `qiskit` chậm hơn khoảng 14–22 lần mỗi lần đánh giá (`backend_speed` trong `results/checks.json`; số này dao động nhẹ giữa các lần đo).

Các thí nghiệm bổ sung (cần chạy `run_experiments.py` trước vì chúng dùng chung `results/`):
```
python -m experiments.run_noise                  # Exp D đủ 3 biến thể (Aer), 5 mặt bằng mỗi N, mất 37 phút trên máy này
python -m experiments.run_noise --reuse-only     # Exp D: mở rộng "không nhiễu" và "giữ góc" lên 20 mặt bằng, giữ nguyên dòng tối ưu lại
python -m experiments.run_noise --merge-only     # ghép lại dòng nhiễu vào summary.csv sau khi chạy lại run_experiments.py
python -m experiments.run_budget                 # Exp E: p=3, ngân sách tối ưu
python -m experiments.run_budget --depth-compare # Exp E2: p=1, 2 cùng ngân sách, so với p=3 (cần Exp E)
python -m experiments.run_sensitivity            # Exp F: alpha và shadowing
python -m experiments.run_checks                 # sinh results/checks.json (chạy cuối cùng, khi máy rảnh)
```

## Cấu trúc
| File | Nội dung |
|---|---|
| `qaoa/core.py` | Mặt bằng + đồ thị nhiễu (`networkx.Graph`, chuyển thành ma trận w cho bộ giải), cost vector (đường chéo của H_C), duyệt cạn, Random/Greedy/SA, mô phỏng QAOA statevector, COBYLA (SciPy), SPSA (tự viết), chỉ số đánh giá |
| `qaoa/instances.py` | `make_graph` (đồ thị networkx theo seed), `make_instance` (cùng mặt bằng dưới dạng mảng `pos`, `w`; dùng chung cho các thí nghiệm), `ALPHA`, `SHADOW_DB` |
| `experiments/run_experiments.py` | Exp A (chất lượng theo N, p=1..3, COBYLA và SPSA), Exp B (hội tụ COBYLA vs SPSA), vẽ hình, ghi bảng |
| `qaoa/qaoa_qiskit.py`, `tests/` | Mạch QAOA bằng Qiskit, mô phỏng nhiễu bằng Aer, test so với `core.py`; `tests/test_graph.py` kiểm tra đồ thị networkx |
| `experiments/`: `run_noise.py`, `run_budget.py`, `run_sensitivity.py`, `run_checks.py` | Exp D, Exp E và E2, Exp F, và file nguồn cho các số tổng hợp |
| `report.ipynb` | Vẽ lại fig1–fig4 tiếng Việt (`results/report_figs/`), xuất bảng LaTeX (`results/report_tables/`) |
| `results/` | `fig1…fig7`, `summary.csv`, `exp_a_raw.csv`, `exp_b_traces.json`, `extra_stats.json`, `exp_a_ratio_table.*`, `exp_d_*`, `exp_e_*`, `exp_e2_*`, `exp_f_*`, `checks.json` |
| `docs/PROGRESS.md` | Nhật ký tiến độ |
| `results_archive/qiskit_quick/` | Kết quả chạy thử `--quick` với backend Qiskit |
| `results_archive/full_20plans_goc/` | Kết quả 20 mặt bằng gốc của bản được giao, giữ để đối chiếu. Số trong README lấy từ `results/` |

## Mô hình (khớp mục 2 của báo cáo)
- N AP đặt ngẫu nhiên trong sàn 60 m × 40 m, cách nhau tối thiểu 4 m.
- w_ij = (d_ij / 1 m)^(−α), **α = 3,0** (giả định Wi-Fi trong nhà, chỉnh ở `ALPHA` trong `qaoa/instances.py`), chuẩn hóa để trung bình w = 1. Có tùy chọn shadowing (`SHADOW_DB`), đang tắt.
- Đồ thị nhiễu được dựng bằng networkx (`interference_graph`): đỉnh là AP (thuộc tính `pos`), mọi cặp AP là một cạnh (thuộc tính `weight` = w_ij, `distance`). Bộ giải và mô phỏng QAOA dùng ma trận w lấy từ đồ thị (`graph_to_weights`) vì nhanh hơn. Kết quả trong `results/` không đổi: ma trận lấy từ đồ thị trùng từng bit với cách tính cũ.
- 2 nhóm kênh, 1 qubit mỗi AP. C(b) = Σ w_ij·[b_i = b_j]; H_C = Σ (w_ij/2) Z_i Z_j + W/2.
- QAOA: |+⟩^N, U_C = exp(−iγH_C), mixer RX(2β) mọi qubit, p = 1, 2, 3.
- Tối ưu: 5 khởi tạo ngẫu nhiên; COBYLA tối đa 100 vòng; SPSA 100 vòng (≈ 210 lần gọi hàm); sau đó 2048 mẫu.

## Backend Qiskit
`qaoa/qaoa_qiskit.py` dựng mạch H → [RZZ(γ·w_ij) mọi cạnh, RX(2β) mọi qubit] × p, AP i ↔ qubit n−1−i để khớp thứ tự bit của core.py. ⟨H_C⟩ khớp NumPy tới 2,8e-14 trên 5 mặt bằng, p=1..3 (`qiskit_vs_numpy` trong `results/checks.json`). Hai backend không trùng từng lần chạy tối ưu hóa, vì bộ tối ưu khuếch đại sai số làm tròn: với N=8, p=2, SPSA, 9/30 lần chạy có ⟨H_C⟩ cuối lệch >1e-4 giữa NumPy và Qiskit, đúng bằng tỉ lệ khi chỉ thêm nhiễu giả 1e-14 vào NumPy (`backend_divergence`). Không so từng dòng của `exp_a_raw.csv` giữa hai backend.

## Đã kiểm tra tính đúng
- Mô phỏng khớp unitary dày (`expm`) với sai lệch ~1e-16 (N=4); chuẩn trạng thái bằng 1.
- ⟨H_C⟩ ở γ=β=0 đúng bằng W/2; cost vector đối xứng s ↔ ~s (nghiệm tối ưu luôn đúng 2 chuỗi bit).
- Random trung bình đúng W/2.

## Kết quả chính (trung bình 20 mặt bằng, COBYLA, mô phỏng không nhiễu)
Gap chuẩn hóa G của ⟨H_C⟩ (0 = tối ưu, 1 = ngang gán ngẫu nhiên):

| | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|
| p=1 | 0,29 | 0,39 | 0,47 | 0,54 |
| p=2 | 0,21 | 0,30 | 0,51 | 0,53 |
| p=3 | 0,18 | 0,34 | 0,44 | 0,51 |

Xác suất đo trúng nghiệm tối ưu cao hơn lấy mẫu đều 3,3–9,7 lần ở mọi N và p (p=3: 5,5×, 6,2×, 5,4×, 6,2× cho N=6, 8, 10, 12), nhưng giá trị tuyệt đối giảm nhanh theo N (p=3: 17,1% → 0,30%). Nguồn: `exp_a_main` trong `results/checks.json`.

Approximation ratio của ⟨H_C⟩ theo p và N (`results/fig7_ratio.png`, `results/exp_a_ratio_table.md`; COBYLA, trung bình 20 mặt bằng; 1 = tối ưu, chia ngẫu nhiên ≈ 0,57–0,60):

| | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|
| p=1 | 0,878 | 0,842 | 0,809 | 0,784 |
| p=2 | 0,913 | 0,876 | 0,792 | 0,786 |
| p=3 | 0,926 | 0,859 | 0,823 | 0,795 |

Ratio giảm khi N tăng ở mọi p; tăng p chỉ cải thiện rõ ở N=6 (cùng kết luận với gap, lưu ý 3 và 6). Greedy và SA (một nghiệm cụ thể) đạt 0,987–1,000.

Approximation ratio của nghiệm cuối: Greedy 0,987–0,990; Simulated Annealing 0,991–1,000; QAOA p=3 best-of-2048 0,999–1,000 (xem lưu ý 1).

Hội tụ (N=10, p=2, 10 mặt bằng × 5 khởi tạo; nguồn: `optimizer_returned` trong `results/checks.json`). Gap tại **điểm thuật toán trả về**, trung bình mọi khởi tạo:

| Hàm mục tiêu | COBYLA | SPSA | Mặt bằng COBYLA tốt hơn / SPSA tốt hơn | Wilcoxon p |
|---|---|---|---|---|
| Chính xác | 0,62 | 0,79 | 9 / 1 | 0,004 |
| 1024 shot | 0,72 | 0,76 | 5 / 5 | 0,70 |

Với hàm mục tiêu chính xác, COBYLA tốt hơn SPSA. Với 1024 shot, chưa thấy khác biệt trên 10 mặt bằng; COBYLA dừng sớm sau trung bình 40 lần gọi hàm, SPSA dùng 210. Ưu thế chịu nhiễu đo của SPSA là lập luận lý thuyết, thí nghiệm này chưa xác nhận. Xem lưu ý 4 về đường "tốt nhất đã đánh giá" trong fig4.

## Thí nghiệm bổ sung
**Exp D, nhiễu depolarizing** (1 qubit 0,1%, 2 qubit 1%; N=8, 10; 20 mặt bằng; `results/fig5_noise.png`, `exp_d_derived` trong `checks.json`). Gap khi giữ nguyên góc đã tối ưu:

| N | p | Không nhiễu | Có nhiễu | Mức tăng (ghép cặp, ± sai số chuẩn) | P(tối ưu) không nhiễu | P(tối ưu) có nhiễu |
|---|---|---|---|---|---|---|
| 8 | 1 | 0,431 | 0,483 | 0,052 ± 0,004 | 3,36% | 3,02% |
| 8 | 2 | 0,352 | 0,480 | 0,128 ± 0,007 | 5,31% | 4,04% |
| 8 | 3 | 0,292 | 0,501 | 0,210 ± 0,009 | 5,46% | 3,62% |
| 10 | 1 | 0,478 | 0,544 | 0,066 ± 0,006 | 0,88% | 0,76% |
| 10 | 2 | 0,371 | 0,536 | 0,165 ± 0,010 | 1,43% | 0,96% |
| 10 | 3 | 0,482 | 0,683 | 0,200 ± 0,012 | 1,26% | 0,72% |

Nhiễu làm gap tăng ở cả 20/20 mặt bằng tại mọi ô, và mức tăng ở p=3 lớn hơn p=1 ở 20/20 mặt bằng (Wilcoxon p ≈ 2e-6). Nhiễu xóa lợi ích của p: ở N=8, không nhiễu thì p=3 tốt hơn p=1 (Wilcoxon p = 0,002), có nhiễu thì không còn khác biệt (p = 0,62); ở N=10, có nhiễu thì p=3 xấu hơn p=1 (16/20 mặt bằng, p = 0,015). Biến thể tối ưu lại (một lần, từ góc cũ, tối đa 100 vòng) chỉ chạy trên 5 mặt bằng đầu, giảm gap tối đa 0,015 so với giữ góc trên cùng 5 mặt bằng đó; chưa loại trừ được khả năng tối ưu từ đầu dưới nhiễu cho kết quả tốt hơn. Mỗi RZZ được tính là một cổng 2 qubit.

**Exp E và E2, ngân sách tối ưu** (N=10, 12; 20 mặt bằng; `results/exp_e_budget_table.md`, `results/exp_e2_depth_table.md`). Gap theo p ở cùng ngân sách:

| N | Ngân sách | p=1 | p=2 | p=3 | p=3 so với p=1: tốt hơn/xấu hơn, Wilcoxon p | p=3 so với p=2: tốt hơn/xấu hơn, Wilcoxon p |
|---|---|---|---|---|---|---|
| 10 | 5 khởi tạo, maxiter 100 | 0,382 | 0,395 | 0,453 | 10/10, 0,15 | 8/12, 0,17 |
| 10 | 20 khởi tạo, maxiter 300 | 0,342 | 0,252 | 0,244 | 19/1, 1,3e-4 | 12/8, 0,52 |
| 12 | 5 khởi tạo, maxiter 100 | 0,464 | 0,487 | 0,459 | 12/8, 0,90 | 11/9, 0,55 |
| 12 | 20 khởi tạo, maxiter 300 | 0,362 | 0,300 | 0,284 | 17/3, 0,0017 | 11/9, 0,41 |

Với 20 khởi tạo, p=2 tốt hơn p=1 ở mọi mức maxiter (18–19/20 mặt bằng, Wilcoxon p ≤ 0,003; `exp_e2_p2_vs_p1` trong `checks.json`), còn với 5 khởi tạo thì trung bình chưa khác biệt (p ≥ 0,22). p=3 và p=2 chưa phân biệt được (ngoại lệ: N=12, maxiter 1000, p=3 tốt hơn p=2 ở 16/20 mặt bằng, p=0,007). Các giá trị p chưa hiệu chỉnh đa so sánh.

**Exp F, độ nhạy** (α ∈ {2,5; 3,0; 3,7}, shadowing 0/4 dB; 6 cấu hình × 4 N × 20 mặt bằng, ngân sách như Exp A; `results/fig6_sensitivity.png`, `exp_f_derived` trong `checks.json`). Hai kết luận giữ nguyên trên mọi cấu hình. ⟨H_C⟩ của QAOA p=3 kém hơn chi phí Greedy ở 478/480 trường hợp và kém hơn SA ở 480/480. Gap giảm từ p=1 sang p=3 ở 22/24 ô, nhưng chỉ 7 ô giảm quá 2 sai số chuẩn, trong đó 5 ô là N=6. α lớn hơn cho gap thấp hơn: trung bình gap p=3 là 0,41 / 0,37 / 0,28 cho α = 2,5 / 3,0 / 3,7 khi không có shadowing.

## Lưu ý khi viết báo cáo (quan trọng)
1. **Chỉ số "best of 2048 mẫu" không phân biệt được các thuật toán ở N ≤ 12.** 2048 mẫu ngẫu nhiên đã phủ gần một nửa không gian 4096 cấu hình, nên Random best-of-2048 cũng đạt ≈ 1,0 (cột "Random (best of 2048)" trong `summary.csv`). Dùng G của ⟨H_C⟩ và xác suất đo trúng nghiệm tối ưu làm chỉ số chính, và nêu rõ điều này.
2. **QAOA không thắng baseline cổ điển** ở quy mô này: gap của Greedy là 0,027–0,033, của SA là 0,000–0,023, trong khi ⟨H_C⟩ của QAOA có gap 0,18–0,54. Greedy mất khoảng 0,1 ms, SA 18–27 ms, QAOA mô phỏng 0,28–1,09 s mỗi mặt bằng. Kết luận này giữ nguyên qua Exp F. ⟨H_C⟩ là kỳ vọng trên cả phân bố còn Greedy và SA là một nghiệm cụ thể, nên cần nêu rõ khi so sánh. Đây là kết quả trung thực, phù hợp với phần "tính khả thi và giới hạn" của đề tài.
3. Với 100 vòng lặp và 5 khởi tạo, tăng p từ 1 lên 3 cải thiện rõ ở N nhỏ (N=6: gap 0,29 → 0,18), còn ở N=10–12 đường cong gần như phẳng. Exp E và E2 cho thấy nguyên nhân có phần do tối ưu chưa đủ: với 20 khởi tạo và maxiter 300, p=2 và p=3 tốt hơn rõ so với p=1, nhưng p=3 và p=2 chưa phân biệt được. Không viết "p càng lớn càng tốt"; kết luận chỉ nói cho N=10, 12 và không nhiễu. Exp D cho thấy dưới nhiễu, lợi ích của p mất đi, và ở N=10 thì p=3 xấu hơn p=1.
4. Hình hội tụ (fig4) tính trên trung bình mọi khởi tạo; bảng Exp A lấy khởi tạo tốt nhất trong 5, nên hai con số gap không trùng nhau. Đường liền trong fig4 là min của năng lượng **chính xác** trên mọi điểm đã đánh giá, với SPSA gồm cả các điểm nhiễu loạn x ± c_k·Δ. Thuật toán không trả về các điểm đó và không biết giá trị này khi chỉ có shot, nên không dùng đường này để kết luận (ở đó SPSA 0,59 trông tốt hơn COBYLA 0,62, ngược với điểm trả về). Đường chấm là điểm đang đánh giá, không phải điểm lặp.
5. Kết quả chính là mô phỏng không nhiễu; mô hình nhiễu depolarizing chỉ có ở Exp D, là nhiễu giả định, chưa phải phần cứng thật. α = 3,0 và sàn 60×40 m là giả định của bản này; độ nhạy theo α và shadowing xem Exp F.
6. **Số ở ngân sách 5 khởi tạo, 100 vòng nhạy với seed.** Cùng mặt bằng, cùng giao thức, chỉ khác điểm khởi tạo, gap trung bình lệch nhau 0,04–0,14 (`seed_sensitivity` trong `checks.json`; lớn nhất ở N=10, p=2: 0,510 ở Exp A, 0,395 ở Exp E2, 0,371 ở Exp D). Chênh lệch giữa các p trong bảng kết quả chính có cùng cỡ, nên không đọc xu hướng từ một ô riêng lẻ của bảng đó, và không so từng con số với bài báo khác.
