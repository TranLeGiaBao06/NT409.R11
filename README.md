# QAOA cho bài toán phân bổ kênh Wi-Fi/5G, so sánh với thuật toán cổ điển

Đồ án môn NT409, đề tài *Project 10: QAOA for Combinatorial Optimisation with Classical Baselines*.

**Bài toán.** Có N điểm truy cập (AP) trong một tòa nhà và 2 kênh tần số. Hai AP dùng chung kênh sẽ gây nhiễu cho nhau, AP càng gần thì nhiễu càng mạnh. Cần chia các AP vào 2 kênh sao cho tổng nhiễu giữa các AP chung kênh là nhỏ nhất. Bài toán này tương đương **Max-Cut có trọng số** trên đồ thị nhiễu: mỗi AP là một đỉnh, trọng số cạnh là mức nhiễu giữa hai AP. Bài toán được giải bằng QAOA rồi so sánh với Greedy, Simulated Annealing (SA) và chia ngẫu nhiên. Duyệt cạn cho nghiệm tối ưu để làm thước đo.

**Kết luận chính.** Ở quy mô 6–12 AP và trong mô phỏng không nhiễu, QAOA (p ≤ 3) **tốt hơn rõ rệt so với chia ngẫu nhiên** nhưng **kém Greedy và SA**: ⟨H_C⟩ của QAOA p=3 kém nghiệm Greedy ở 80/80 mặt bằng và kém nghiệm SA ở 79/80 mặt bằng. Tăng p cải thiện QAOA, nhưng nhiễu cổng làm mất phần lớn lợi ích đó. Chi tiết ở mục 5 và 6.

## 1. Đối chiếu với yêu cầu đề tài

| # | Yêu cầu | Thực hiện trong đồ án | Kết quả ở đâu |
|---|---|---|---|
| 1 | Đồ thị nhỏ 6–12 đỉnh bằng networkx; max cut chính xác bằng duyệt cạn | Đồ thị nhiễu `networkx.Graph` với N = 6, 8, 10, 12; 20 mặt bằng ngẫu nhiên mỗi N. Duyệt cạn trên cả 2^N cách chia | `qaoa/core.py` (`interference_graph`, `brute_force`), `qaoa/instances.py`, `tests/test_graph.py` |
| 2 | Hamiltonian cost và mixer, mạch tham số hóa với p = 1, 2, 3 | H_C = Σ (w_ij/2) Z_i Z_j + W/2; mixer Σ X_i. Mạch Qiskit H → [RZZ, RX] × p, kèm bộ mô phỏng NumPy đã đối chiếu với Qiskit | `qaoa/qaoa_qiskit.py`, `qaoa/core.py`, `tests/test_qaoa_qiskit.py` |
| 3 | Tối ưu tham số bằng COBYLA hoặc SPSA, ghi lại toàn bộ quá trình tối ưu | Dùng cả hai: COBYLA (SciPy) cho mọi kết quả chính, SPSA (tự cài đặt) để so sánh | Kịch bản 5; quá trình từng lần chạy: `results/exp_b_traces.json`; đường hội tụ: `results/scenario5_optimizers/convergence.csv` |
| 4 | Approximation ratio theo độ sâu p và theo kích thước đồ thị | Bảng ratio theo p × N | Kịch bản 2, 3 (`summary.csv`); hình: `results/fig7_ratio.png` |
| 5 | So với Greedy, SA, chia ngẫu nhiên; nêu rõ QAOA có vượt trội hay không | So sánh trên từng mặt bằng | Kịch bản 1, 3, 6; mục 6 |

Thư viện sử dụng: Qiskit, Qiskit Aer, networkx, SciPy, NumPy, Matplotlib, pandas. Mạch và Hamiltonian được tự cài đặt bằng Qiskit, không dùng `qiskit-optimization`.

## 2. Cài đặt và chạy

Kết quả trong `results/` được tạo trên Windows với Python 3.12, numpy 2.5.4, qiskit 2.6.0, qiskit-aer 0.18.0 (ghi trong `config.txt` của từng kịch bản).

```
pip install -r requirements.txt
```

Chạy mọi lệnh từ thư mục gốc của dự án (thư mục chứa README này).

**Kiểm tra tính đúng** (mỗi lệnh mất dưới 1 phút):
```
python -m tests.test_graph          # đồ thị networkx: trọng số, giá trị cut, max cut bằng duyệt cạn
python -m tests.test_qaoa_qiskit    # mạch Qiskit khớp bộ mô phỏng NumPy (sai lệch < 1e-8)
```

**Sáu kịch bản thí nghiệm** (kết quả chính):
```
python experiments/scenario1_methods.py      # KB1: so sánh các phương pháp, N = 6
python experiments/scenario2_depth.py        # KB2: ảnh hưởng của độ sâu p, N = 10, 12
python experiments/scenario3_size.py         # KB3: ảnh hưởng của số AP, N = 6, 8, 10, 12
python experiments/scenario4_noise.py        # KB4: ảnh hưởng của nhiễu cổng (cần qiskit, qiskit-aer)
python experiments/scenario5_optimizers.py   # KB5: COBYLA so với SPSA, theo số lần đo
python experiments/scenario6_environment.py  # KB6: độ nhạy theo môi trường truyền sóng
```
- Kết quả của mỗi kịch bản được lưu trong thư mục tương ứng, từ `results/scenario1_methods/` đến `results/scenario6_environment/`, gồm: `config.txt` (tham số và seed), `summary.csv` (giá trị trung bình), `per_floor_plan.csv` (kết quả từng mặt bằng) và các hình `.png`.
- Lần chạy đầy đủ sẽ thay thế kết quả hiện có trong thư mục đó.
- Tùy chọn `--quick` (KB2–KB6) chạy cấu hình rút gọn với ít mặt bằng hơn và lưu vào thư mục riêng.
- Tùy chọn `--plot-only` (KB4–KB6) vẽ lại hình từ dữ liệu đã lưu, không mô phỏng lại.
- Tùy chọn `--workers K` quy định số tiến trình song song (mặc định bằng số lõi CPU trừ 1).

**Thí nghiệm ban đầu Exp A–F** (ngân sách tối ưu nhỏ hơn, xem mục 7):
```
python -m experiments.run_experiments               # Exp A, B, C và fig1–fig4, fig7
python -m experiments.run_experiments --ratio-only  # chỉ vẽ lại fig7 và bảng ratio từ exp_a_raw.csv
python -m experiments.run_noise                     # Exp D (sau đó: --reuse-only, rồi --merge-only)
python -m experiments.run_budget                    # Exp E (sau đó: --depth-compare cho Exp E2)
python -m experiments.run_sensitivity               # Exp F
python -m experiments.run_checks                    # results/checks.json (số tổng hợp, chạy cuối)
```
`report.ipynb` vẽ lại fig1–fig4 bằng tiếng Việt (`results/report_figs/`) và xuất bảng LaTeX (`results/report_tables/`).

## 3. Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `qaoa/core.py` | Sinh mặt bằng, đồ thị nhiễu networkx, hàm chi phí, duyệt cạn, Random/Greedy/SA, mô phỏng QAOA, COBYLA và SPSA, các chỉ số đánh giá |
| `qaoa/qaoa_qiskit.py` | Mạch QAOA bằng Qiskit; mô phỏng nhiễu bằng Qiskit Aer |
| `qaoa/instances.py` | `make_graph`, `make_instance`: sinh lại đúng mặt bằng từ seed |
| `experiments/scenario*.py` | Sáu kịch bản thí nghiệm chính |
| `experiments/run_*.py` | Thí nghiệm ban đầu Exp A–F và file số tổng hợp |
| `tests/` | Kiểm tra đồ thị và đối chiếu Qiskit với NumPy |
| `report.ipynb` | Hình tiếng Việt và bảng LaTeX cho báo cáo |
| `results/scenario*/` | Kết quả sáu kịch bản |
| `results/` (các file còn lại) | Kết quả Exp A–F: `fig1…fig7`, `summary.csv`, `exp_*`, `checks.json` |
| `results_archive/` | Kết quả lưu trữ để đối chiếu: lần chạy 20 mặt bằng đầu tiên và lần kiểm tra backend Qiskit với cấu hình rút gọn |

## 4. Mô hình và phương pháp

**Dữ liệu.** Dữ liệu là mô phỏng, không dùng dataset có sẵn.
- N AP được đặt ngẫu nhiên trên sàn 60 m × 40 m, cách nhau tối thiểu 4 m.
- Trọng số nhiễu w_ij = d_ij^(−α), với α = 3,0 (văn phòng). Trọng số được chuẩn hóa để trung bình bằng 1. Shadowing tắt, trừ ở KB6.
- Mặt bằng thứ `inst` với N AP dùng seed `1000·N + inst`, nhờ đó các đồ thị được tái tạo chính xác ở mọi lần chạy. Mọi kịch bản dùng chung các mặt bằng này.

**Bài toán.**
- Mỗi AP là một qubit; bit b_i cho biết AP i dùng kênh 0 hay kênh 1.
- Chi phí C(b) = Σ_{i<j} w_ij·[b_i = b_j], tức tổng nhiễu giữa các cặp AP chung kênh. Giá trị cut = W − C, với W = Σ w_ij.
- Hamiltonian cost H_C = Σ (w_ij/2) Z_i Z_j + W/2 có đường chéo đúng bằng C(b).

**QAOA.**
- Mạch: trạng thái đầu |+⟩^N, sau đó lặp p lần cặp exp(−iγ_k H_C) (cổng RZZ trên mọi cạnh) và mixer RX(2β_k) trên mọi qubit.
- Mạch có 2p tham số. Bộ tối ưu tìm các tham số làm ⟨H_C⟩ nhỏ nhất.

**Tối ưu.**
- KB1–KB4 và KB6: COBYLA, 20 khởi tạo ngẫu nhiên, tối đa 1000 vòng mỗi khởi tạo, dùng kỳ vọng chính xác; lấy khởi tạo tốt nhất.
- KB5: COBYLA và SPSA với cùng ngân sách 200 lần đánh giá mạch, hàm mục tiêu ước lượng từ 100, 1024 hoặc 4000 lần đo.

**Thuật toán so sánh.**
- Duyệt cạn: nghiệm tối ưu C_min.
- Chia ngẫu nhiên: chi phí kỳ vọng W/2.
- Greedy: xét các AP theo tổng trọng số giảm dần, gán mỗi AP vào kênh làm tăng nhiễu ít nhất với các AP đã gán.
- Simulated Annealing: 2000 bước, nhiệt độ giảm từ 1,0 xuống 0,01.

**Chỉ số đánh giá.** Các chỉ số của QAOA tính trên ⟨H_C⟩, tức trung bình trên cả phân bố kết quả đo, trong khi Greedy và SA trả về một nghiệm cụ thể.
- **Approximation ratio** = (W − C) / (W − C_min). Càng gần 1 càng tốt; 1 là tối ưu.
- **Gap G** = (⟨H_C⟩ − C_min) / (W/2 − C_min). 0 là tối ưu, 1 là ngang chia ngẫu nhiên. Gap dùng chung một thang cho mọi mặt bằng.
- **P_opt**: xác suất một lần đo ra đúng nghiệm tối ưu, so với mức đoán ngẫu nhiên 2/2^N.

## 5. Kết quả sáu kịch bản

Các số dưới đây là trung bình trên 20 mặt bằng, mô phỏng không nhiễu (trừ KB4).

### KB1. So sánh các phương pháp, N = 6
Hình: `results/scenario1_methods/approx_ratio.png`

| Phương pháp | Random | Greedy | SA | QAOA p=1 | QAOA p=2 | QAOA p=3 | Duyệt cạn |
|---|---|---|---|---|---|---|---|
| Approximation ratio | 0,566 | 0,987 | 0,998 | 0,902 | 0,939 | 0,955 | 1 |

### KB2 và KB3. Theo độ sâu p và số AP N
Hình: `results/scenario2_depth/gap_and_popt_vs_depth.png`, `results/scenario3_size/gap_and_popt_vs_size.png`

Approximation ratio của ⟨H_C⟩ (yêu cầu 4):

| | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|
| QAOA p=1 | 0,902 | 0,877 | 0,855 | 0,854 |
| QAOA p=2 | 0,939 | 0,914 | 0,894 | 0,885 |
| QAOA p=3 | 0,955 | 0,940 | 0,906 | 0,889 |
| Greedy | 0,987 | 0,988 | 0,988 | 0,990 |
| SA | 0,998 | 0,993 | 0,997 | 0,995 |
| Chia ngẫu nhiên | 0,566 | 0,578 | 0,593 | 0,596 |

Gap G và P_opt của QAOA p=3:

| | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|
| Gap G | 0,109 | 0,149 | 0,234 | 0,277 |
| P_opt | 20,1% | 9,7% | 3,5% | 1,2% |
| P_opt so với đoán ngẫu nhiên | 6,4× | 12,5× | 17,7× | 25,5× |

- **Theo p:** tăng p cải thiện QAOA ở mọi N. Kiểm định Wilcoxon ghép cặp trên 20 mặt bằng (`results/scenario2_depth/paired_tests.csv`):
  - p=2 tốt hơn p=1 ở 20/20 mặt bằng với N=10 (p-value 2e-6) và 18/20 với N=12 (p-value 0,001).
  - Giữa p=3 và p=2 chưa có khác biệt có ý nghĩa: 15/5 mặt bằng (p-value 0,08) với N=10, 11/9 (p-value 1,0) với N=12.
- **Theo N:** chất lượng của QAOA giảm khi N tăng. P_opt giảm nhanh nhưng vẫn cao hơn đoán ngẫu nhiên, và tỉ lệ này tăng theo N.
- **Ngân sách tối ưu:** với p=3, khoảng 27–29% số lần tối ưu chạm giới hạn 1000 vòng, nên kết quả p=3 có thể còn cải thiện được.

### KB4. Nhiễu cổng (N = 8, 10)
Hình: `results/scenario4_noise/noise_effect.png`

**Cách làm.** Góc được tối ưu không nhiễu rồi chạy trên mạch Qiskit Aer với nhiễu depolarizing ở hai mức:
- *kingston*: trung vị lỗi cổng của chip IBM Kingston (Heron r2). Khoảng 0,09% cho cổng 1 qubit và 0,49% cho mỗi RZZ.
- *literature*: 0,1% cho cổng 1 qubit, 1% cho cổng 2 qubit (arXiv:2204.00738). Mức nhiễu này cao hơn mức *kingston*, dùng để đánh giá trường hợp nhiễu lớn.

Gap G:

| N | p | Số cổng RZZ | Không nhiễu | kingston | literature |
|---|---|---|---|---|---|
| 8 | 1 | 28 | 0,301 | 0,334 | 0,366 |
| 8 | 2 | 56 | 0,211 | 0,292 | 0,365 |
| 8 | 3 | 84 | 0,149 | 0,284 | 0,400 |
| 10 | 1 | 45 | 0,362 | 0,402 | 0,440 |
| 10 | 2 | 90 | 0,264 | 0,361 | 0,446 |
| 10 | 3 | 135 | 0,234 | 0,387 | 0,513 |

- Mạch càng sâu thì càng nhiều cổng nên nhiễu càng làm tăng gap.
- Với mức *literature*, p=3 cho gap lớn nhất. Với mức *kingston* ở N=10, p=2 tốt nhất.
- Đo 4000 lần trên mạch nhiễu cho gap gần như trùng với giá trị chính xác (cột `*_shots` trong `summary.csv`).

### KB5. COBYLA so với SPSA (N = 10, p = 2)
Hình: `results/scenario5_optimizers/convergence.png`, `results/scenario5_optimizers/final_gap_vs_shots.png`

**Cách làm.** 20 mặt bằng × 10 điểm khởi tạo. Hai bộ tối ưu bắt đầu từ cùng góc và có cùng ngân sách 200 lần đánh giá mạch. Góc cuối được chấm bằng kỳ vọng chính xác.

Gap trung bình tại điểm bộ tối ưu trả về:

| Số lần đo mỗi lần đánh giá | COBYLA | SPSA | Mặt bằng COBYLA tốt hơn / SPSA tốt hơn | Wilcoxon p-value |
|---|---|---|---|---|
| 100 | 0,783 | 0,806 | 12 / 8 | 0,50 |
| 1024 | 0,733 | 0,809 | 14 / 6 | 0,08 |
| 4000 | 0,714 | 0,806 | 16 / 4 | 0,0007 |
| Chính xác | 0,599 | 0,802 | 19 / 1 | 4e-6 |

- Ở mọi mức số lần đo, gap trung bình của COBYLA không lớn hơn của SPSA. Chênh lệch giữa hai bộ tối ưu giảm dần khi số lần đo giảm, tức khi hàm mục tiêu nhiễu hơn.
- Khi có nhiễu đo, COBYLA dừng sớm sau khoảng 40 lần đánh giá; SPSA dùng hết 200.
- Gap ở đây cao hơn KB2 vì mỗi lần chạy chỉ có một khởi tạo và 200 lần đánh giá, thay vì lấy khởi tạo tốt nhất trong 20.

### KB6. Môi trường truyền sóng (N = 10)
Hình: `results/scenario6_environment/gap_by_environment.png`

**Cách làm.** Ba môi trường trong nhà theo ITU-R P.1238-3, mỗi môi trường chạy cả có và không có shadowing:

| Môi trường | α | Shadowing |
|---|---|---|
| Thương mại | 2,2 | 10 dB |
| Nhà ở | 2,8 | 8 dB |
| Văn phòng | 3,0 | 10 dB |

Gap G của QAOA p=3:

| Môi trường | Không shadowing | Có shadowing |
|---|---|---|
| Thương mại | 0,231 | 0,205 |
| Nhà ở | 0,245 | 0,202 |
| Văn phòng | 0,234 | 0,194 |

- Gap của Greedy và SA ở mọi cấu hình là 0,008–0,049.
- Thứ hạng các phương pháp không đổi theo môi trường (`qaoa_vs_classical.csv`). Gap của QAOA p=3 lớn hơn Greedy ở 120/120 trường hợp và lớn hơn SA ở 119/120 trường hợp.

## 6. So sánh QAOA với các thuật toán cổ điển

Số liệu: KB3, N = 6–12, 80 mặt bằng; so sánh ⟨H_C⟩ của QAOA p=3 với nghiệm của từng thuật toán.

| QAOA p=3 so với | Kết quả |
|---|---|
| Chia ngẫu nhiên | Tốt hơn ở 80/80 mặt bằng (ratio 0,889–0,955 so với 0,566–0,596) |
| Greedy | Kém hơn ở 80/80 mặt bằng |
| Simulated Annealing | Kém hơn ở 79/80 mặt bằng. Ngoại lệ duy nhất (N = 8, mặt bằng 6) là trường hợp SA hội tụ về nghiệm cục bộ (gap 0,29) |

Kết luận:
- QAOA cho kết quả tốt hơn mức tham chiếu chia ngẫu nhiên, nhưng không vượt được Greedy và SA ở quy mô này.
- Thời gian chạy của QAOA cũng lớn hơn nhiều. Ở ngân sách của Exp A, mô phỏng QAOA mất 0,3–1,1 s mỗi mặt bằng, trong khi Greedy mất khoảng 0,1 ms và SA 18–27 ms (cột `runtime_s` trong `results/summary.csv`).
- Ở N ≤ 12, duyệt cạn vẫn khả thi. Kết quả không cho thấy lợi thế của QAOA. Việc đánh giá khả năng mở rộng cần N lớn hơn hoặc thực nghiệm trên phần cứng lượng tử thật.

## 7. Thí nghiệm ban đầu Exp A–F

Đây là các thí nghiệm đầu tiên, dùng ngân sách tối ưu nhỏ hơn: 5 khởi tạo, COBYLA tối đa 100 vòng (riêng Exp E, E2 thử nhiều mức ngân sách). Sáu kịch bản ở mục 5 lặp lại các câu hỏi này với ngân sách lớn hơn. Vì vậy số liệu hai phần khác nhau (ví dụ gap của QAOA thấp hơn ở các kịch bản), nhưng kết luận định tính giống nhau.

| Thí nghiệm | Nội dung | Kết quả trong `results/` | Kịch bản tương ứng |
|---|---|---|---|
| Exp A | Chất lượng theo N và p; so với Random, Greedy, SA | `fig2`, `fig3`, `fig7`, `summary.csv`, `exp_a_ratio_table.md` | KB1, KB2, KB3 |
| Exp B | Hội tụ COBYLA và SPSA (N=10, p=2), lưu toàn bộ quá trình tối ưu | `fig4`, `exp_b_traces.json` | KB5 |
| Exp C | Minh họa một mặt bằng, đồ thị nhiễu và cách chia kênh | `fig1` | |
| Exp D | Nhiễu depolarizing (0,1% / 1%) | `fig5`, `exp_d_*` | KB4 |
| Exp E, E2 | Ảnh hưởng của ngân sách tối ưu (5 hoặc 20 khởi tạo; 100–1000 vòng) | `exp_e_*`, `exp_e2_*` | KB2 |
| Exp F | Độ nhạy theo α ∈ {2,5; 3,0; 3,7} và shadowing 0/4 dB | `fig6`, `exp_f_*` | KB6 |

Ghi chú về kết quả Exp A–F:
- `fig7_ratio.png` vẽ từ số liệu Exp A. Bảng ratio ở mục 5 là bản ngân sách lớn (KB2, KB3).
- `summary.csv` có cột "best of 2048 mẫu", nhưng chỉ số này **không dùng để so sánh thuật toán**. Ở N ≤ 12, với 2048 mẫu ngẫu nhiên thì xác suất lấy được nghiệm tối ưu đã rất cao, nên phương pháp chia ngẫu nhiên cũng đạt ratio ≈ 1.

## 8. Kiểm tra tính đúng

- **Bộ mô phỏng NumPy khớp Qiskit:** ⟨H_C⟩ sai lệch tối đa 2,8e-14 (`tests/test_qaoa_qiskit.py`). Bộ mô phỏng cũng khớp phép nhân ma trận unitary đầy đủ (`expm`) ở N = 4, sai lệch khoảng 1e-16.
- **Giá trị kiểm tra đã biết:** với γ = β = 0 thì ⟨H_C⟩ = W/2. Mỗi mặt bằng có đúng 2 nghiệm tối ưu, vì đổi tên hai kênh cho cùng một cách chia.
- **Đồ thị networkx:** trọng số trùng từng bit với công thức trực tiếp. Giá trị cut do networkx tính bằng W − C (`tests/test_graph.py`).
- **Tái lập:** mọi seed được ghi trong `config.txt` của từng kịch bản.

## 9. Hạn chế

- **Mô hình nhiễu sóng đơn giản:** chỉ phụ thuộc khoảng cách, cộng shadowing ở KB6. Chưa tính tường, nhiều tầng hay tải người dùng. Vị trí AP là ngẫu nhiên, không theo thiết kế mạng thực tế.
- **Mới mô phỏng:** chưa chạy trên máy lượng tử thật. Nhiễu ở KB4 là mô hình depolarizing, chưa gồm lỗi đo hay giới hạn kết nối giữa các qubit của chip.
- **Quy mô nhỏ:** N ≤ 12 để duyệt cạn được, nên chưa đánh giá được khả năng mở rộng.
- **Kiểm định thống kê:** p-value Wilcoxon chưa hiệu chỉnh cho nhiều phép so sánh.
