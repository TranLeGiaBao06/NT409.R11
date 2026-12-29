# QAOA cho bài toán phân bổ kênh Wi-Fi/5G, so sánh với thuật toán cổ điển

Đề tài *Project 10: QAOA for Combinatorial Optimisation with Classical Baselines*.

## 1. Giới thiệu

Có $N$ điểm truy cập (AP) trong một tòa nhà và 2 kênh tần số. Hai AP dùng chung kênh sẽ gây nhiễu cho nhau, AP càng gần thì nhiễu càng mạnh. Cần chia các AP vào 2 kênh sao cho tổng nhiễu giữa các AP chung kênh là nhỏ nhất.

Bài toán này tương đương **Max-Cut có trọng số** trên đồ thị nhiễu: mỗi AP là một đỉnh, trọng số cạnh là mức nhiễu giữa hai AP. Đồ án giải bài toán bằng thuật toán QAOA với độ sâu $p = 1, 2, 3$, sau đó so sánh với Greedy, Simulated Annealing và chia ngẫu nhiên. Nghiệm tối ưu được xác định bằng duyệt cạn để làm thước đo.

- Đồ thị có $N = 6, 8, 10, 12$ đỉnh, mở rộng thêm $N = 14, 16$; sinh từ mặt bằng mô phỏng với seed cố định.
- Tham số QAOA được tối ưu bằng COBYLA và SPSA.
- Thư viện sử dụng: Qiskit, Qiskit Aer, networkx, SciPy, NumPy, Matplotlib, pandas.

Phương pháp chi tiết, kết quả và phân tích được trình bày trong báo cáo.

## 2. Cài đặt và chạy

Kết quả trong `results/` được tạo trên Windows với Python 3.12, numpy 2.5.4, qiskit 2.6.0, qiskit-aer 0.18.0.

```
pip install -r requirements.txt
```

Chạy mọi lệnh từ thư mục gốc của dự án (thư mục chứa README này).

**Kiểm tra tính đúng** (mỗi lệnh mất dưới 1 phút):
```
python -m tests.test_graph          # đồ thị networkx: trọng số, giá trị cut, max cut bằng duyệt cạn
python -m tests.test_qaoa_qiskit    # mạch Qiskit khớp bộ mô phỏng NumPy
```

**Sáu kịch bản thí nghiệm:**
```
python experiments/scenario1_methods.py      # KB1: so sánh các phương pháp, N = 6
python experiments/scenario2_depth.py        # KB2: ảnh hưởng của độ sâu p, N = 10, 12
python experiments/scenario3_size.py         # KB3: ảnh hưởng của số AP, N = 6, 8, 10, 12
python experiments/scenario3_size_extended.py  # KB3 mở rộng: thêm N = 14, 16 (chạy sau KB3)
python experiments/scenario4_noise.py        # KB4: ảnh hưởng của nhiễu cổng
python experiments/scenario5_optimizers.py   # KB5: COBYLA so với SPSA, theo số lần đo
python experiments/scenario6_environment.py  # KB6: độ nhạy theo môi trường truyền sóng
```
- Kết quả của mỗi kịch bản được lưu trong thư mục tương ứng, từ `results/scenario1_methods/` đến `results/scenario6_environment/`, gồm: `config.txt` (tham số và seed), `summary.csv` (giá trị trung bình), `per_floor_plan.csv` (kết quả từng mặt bằng) và các hình `.png`.
- KB3 mở rộng chỉ tính $N = 14, 16$ và đọc kết quả $N = 6 – 12$ từ `results/scenario3_size/`, nên cần chạy KB3 trước. Kết quả lưu ở `results/scenario3_size_extended/`. Lần chạy này mất nhiều thời gian; có thể dừng bằng Ctrl+C và chạy lại cùng lệnh để tiếp tục từ phần đã xong.
- Lần chạy đầy đủ sẽ thay thế kết quả hiện có trong thư mục đó.
- Tùy chọn `--quick` (KB2–KB6) chạy cấu hình rút gọn với ít mặt bằng hơn và lưu vào thư mục riêng.
- Tùy chọn `--plot-only` (KB4–KB6) vẽ lại hình từ dữ liệu đã lưu, không mô phỏng lại.
- Tùy chọn `--workers K` quy định số tiến trình song song (mặc định bằng số lõi CPU trừ 1).

**Thí nghiệm ban đầu Exp A–F** (ngân sách tối ưu nhỏ hơn: 5 khởi tạo, COBYLA tối đa 100 vòng):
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
| `experiments/scenario*.py` | Sáu kịch bản thí nghiệm chính và KB3 mở rộng (`scenario3_size_extended.py`) |
| `experiments/run_*.py` | Thí nghiệm ban đầu Exp A–F và file số tổng hợp |
| `tests/` | Kiểm tra đồ thị và đối chiếu Qiskit với NumPy |
| `report.ipynb` | Hình tiếng Việt và bảng LaTeX cho báo cáo |
| `results/scenario*/` | Kết quả sáu kịch bản và KB3 mở rộng |
| `results/` (các file còn lại) | Kết quả Exp A–F: `fig1…fig7`, `summary.csv`, `exp_*`, `checks.json` |
| `results_archive/` | Kết quả lưu trữ để đối chiếu: lần chạy 20 mặt bằng đầu tiên và lần kiểm tra backend Qiskit với cấu hình rút gọn |

## 4. Hạn chế

- Dữ liệu là mô phỏng: vị trí AP được đặt ngẫu nhiên, nhiễu chỉ phụ thuộc khoảng cách (có thêm shadowing ở KB6), chưa tính tường, nhiều tầng hay tải người dùng.
- Kích thước đồ thị dừng ở $N = 16$ để vẫn xác định được nghiệm tối ưu bằng duyệt cạn và mô phỏng chính xác vectơ trạng thái.
- Chưa thực nghiệm trên máy lượng tử thật; mô hình nhiễu ở KB4 chưa có lỗi đo và giới hạn kết nối qubit.
- Các p-value chưa được hiệu chỉnh cho nhiều phép so sánh.
