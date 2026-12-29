# Mô tả chi tiết đồ án (tài liệu đầu vào để viết báo cáo)

Tài liệu này mô tả toàn bộ code, thiết lập thí nghiệm và kết quả của đồ án, để làm cơ sở viết báo cáo. Mọi con số dưới đây được lấy trực tiếp từ các file trong `results/`; khi viết báo cáo không được thay đổi, làm tròn khác đi hay tự bổ sung số liệu không có ở đây.

## 0. Hướng dẫn cho người viết báo cáo

- **Ngôn ngữ:** tiếng Việt học thuật, trang trọng. Không dùng từ suồng sã (ví dụ "thắng/thua", "bi quan", "mắc kẹt", "chạy thử"); dùng "tốt hơn/kém hơn", "trường hợp nhiễu lớn", "hội tụ về nghiệm cục bộ", "cấu hình rút gọn". Không để placeholder.
- **Số thập phân** viết bằng dấu phẩy (0,955). Ký hiệu toán viết bằng LaTeX.
- **Kết quả chính là sáu kịch bản KB1–KB6 và KB3 mở rộng** (mục 6). Các thí nghiệm Exp A–F (mục 7) là thí nghiệm ban đầu với ngân sách tối ưu nhỏ; không trộn số liệu Exp A–F với số liệu KB.
- **Kết luận phải trung thực:** QAOA tốt hơn chia ngẫu nhiên nhưng kém Greedy và SA ở mọi kích thước đã thử. Đề tài yêu cầu nêu rõ điều này; đây là câu trả lời hợp lệ, không phải điểm yếu.
- Hình trong `results/scenario*/` có nhãn tiếng Anh. Khi đưa vào báo cáo, chú thích hình bằng tiếng Việt.
- Báo cáo chưa có tên thành viên nhóm, giảng viên hướng dẫn; để người dùng tự điền, không tự đặt tên.

## 1. Đề tài và yêu cầu

**Tên đề tài:** Project 10 – *QAOA for Combinatorial Optimisation with Classical Baselines* (môn NT409). Đồ án áp dụng vào bài toán **phân bổ 2 kênh tần số cho các điểm truy cập (AP) Wi-Fi/5G**.

Năm yêu cầu của đề tài và cách đồ án đáp ứng:

| # | Yêu cầu | Đồ án thực hiện | Vị trí |
|---|---|---|---|
| 1 | Sinh đồ thị nhỏ 6–12 đỉnh bằng networkx; tìm max cut chính xác bằng duyệt cạn | Đồ thị nhiễu `networkx.Graph`, $N = 6, 8, 10, 12$ (mở rộng thêm 14, 16), 20 mặt bằng mỗi $N$; duyệt cạn trên cả $2^N$ cách chia | `qaoa/core.py`, `qaoa/instances.py` |
| 2 | Xây dựng Hamiltonian cost và mixer; mạch tham số hóa với $p = 1, 2, 3$ | $H_C$, $H_M = \sum_i X_i$; mạch Qiskit và bộ mô phỏng NumPy tương đương | `qaoa/qaoa_qiskit.py`, `qaoa/core.py` |
| 3 | Tối ưu tham số bằng COBYLA hoặc SPSA; ghi lại toàn bộ quá trình tối ưu | Dùng cả hai; mọi lần gọi hàm mục tiêu đều được ghi lại (lớp `Objective`) | KB5; `results/exp_b_traces.json`, `results/scenario5_optimizers/convergence.csv` |
| 4 | Approximation ratio theo độ sâu $p$ và kích thước đồ thị | Bảng và hình ratio theo $p$ và $N$ | KB2, KB3, KB3 mở rộng |
| 5 | So sánh với Greedy, Simulated Annealing, chia ngẫu nhiên; nêu rõ QAOA có vượt trội không | So sánh từng mặt bằng | KB1, KB3, KB6, mục 6.8 |

Công cụ được đề tài gợi ý: Qiskit, qiskit-optimization, networkx, Matplotlib. Đồ án dùng Qiskit, Qiskit Aer, networkx, SciPy, NumPy, Matplotlib, pandas. **Không dùng qiskit-optimization**: mạch QAOA và Hamiltonian được tự cài đặt bằng Qiskit để thể hiện rõ cấu trúc thuật toán.

## 2. Mô hình bài toán

### 2.1. Dữ liệu (mô phỏng, không dùng dataset có sẵn)
- Sàn hình chữ nhật 60 m × 40 m. $N$ AP được đặt ngẫu nhiên đều, hai AP cách nhau tối thiểu 4 m (`make_floorplan`).
- Trọng số nhiễu theo mô hình suy hao log-distance:

$$w_{ij} = \left(\frac{d_{ij}}{d_0}\right)^{-\alpha} \cdot 10^{X_{ij}/10}, \qquad d_0 = 1\ \text{m}, \quad X_{ij} \sim \mathcal{N}(0, \sigma^2).$$

  Mặc định $\alpha = 3{,}0$ (văn phòng) và $\sigma = 0$ (không shadowing); KB6 thay đổi $\alpha$ và $\sigma$. Sau đó các trọng số được chuẩn hóa để trung bình các cạnh bằng 1.
- Đồ thị là **đồ thị đầy đủ có trọng số**: mọi cặp AP đều có cạnh (nhiễu yếu đến đâu cũng tính).
- **Seed:** mặt bằng thứ `inst` với $N$ AP dùng seed `1000·N + inst`. Cùng $(N, \text{inst})$ luôn cho cùng một đồ thị, nên mọi kịch bản và mọi phương pháp giải cùng một bộ đồ thị.

### 2.2. Max-Cut
Bit $b_i \in \lbrace 0, 1 \rbrace$ là kênh của AP $i$. Chi phí là tổng nhiễu giữa các cặp chung kênh:

$$C(b) = \sum_{i<j} w_{ij}\,[\,b_i = b_j\,], \qquad W = \sum_{i<j} w_{ij}, \qquad \text{cut}(b) = W - C(b).$$

Cực tiểu $C$ tương đương cực đại cut, tức Max-Cut có trọng số. Mỗi bài toán có đúng 2 nghiệm tối ưu $b$ và $\bar b$ (đổi tên hai kênh).

### 2.3. Hamiltonian
Với ánh xạ $b_i \to Z_i$:

$$H_C = \sum_{i<j} \frac{w_{ij}}{2}\, Z_i Z_j + \frac{W}{2}, \qquad H_M = \sum_i X_i.$$

Đường chéo của $H_C$ đúng bằng $C(b)$ với mọi $b$.

### 2.4. QAOA

$$\lvert \boldsymbol\gamma, \boldsymbol\beta \rangle = \prod_{k=1}^{p} e^{-i\beta_k H_M}\, e^{-i\gamma_k H_C}\, \lvert + \rangle^{\otimes N}.$$

- Mạch: $H^{\otimes N}$, rồi lặp $p$ lần: cổng $R_{ZZ}(\gamma_k w_{ij})$ trên mọi cạnh, sau đó $R_X(2\beta_k)$ trên mọi qubit. Số hạng $W/2$ chỉ là pha toàn cục.
- Số cổng $R_{ZZ}$ là $p \cdot N(N-1)/2$.
- Bộ tối ưu cực tiểu $\langle H_C \rangle$ theo $2p$ tham số. Góc khởi tạo: $\gamma \sim U(0, 1)$, $\beta \sim U(0, \pi/2)$.
- Hàm mục tiêu đưa cho bộ tối ưu là $\langle H_C \rangle / W$ (thuộc $[0, 1]$, chia ngẫu nhiên ≈ 0,5).

### 2.5. Thuật toán so sánh
- **Duyệt cạn:** tính $C(b)$ cho cả $2^N$ cách chia (vector hóa NumPy), lấy $C_{\min}$.
- **Chia ngẫu nhiên:** chi phí kỳ vọng đúng bằng $W/2$; xác suất trúng nghiệm tối ưu $2/2^N$.
- **Greedy:** xét AP theo tổng trọng số giảm dần; gán mỗi AP vào kênh làm tăng nhiễu ít nhất với các AP đã gán (hòa thì chọn kênh 0).
- **Simulated Annealing:** lật một bit mỗi bước, tiêu chí Metropolis, 2000 bước, nhiệt độ giảm theo cấp số nhân từ 1,0 xuống 0,01, giữ nghiệm tốt nhất từng gặp.

### 2.6. Bộ tối ưu
- **COBYLA** (SciPy `minimize`, `rhobeg = 0,5`): dùng cho mọi kết quả chính.
- **SPSA** (tự cài đặt theo Spall): $a_k = a/(k+1+A)^{0{,}602}$, $c_k = 0{,}15/(k+1)^{0{,}101}$, $A = 0{,}1 \cdot \text{maxiter}$; hệ số $a$ được hiệu chỉnh từ 5 ước lượng gradient tại điểm đầu để bước đầu có độ lớn khoảng 0,15. Mỗi vòng lặp gọi hàm mục tiêu 2 lần.
- **Đa khởi tạo:** chạy bộ tối ưu từ nhiều góc khởi tạo, lấy kết quả có $\langle H_C \rangle$ chính xác nhỏ nhất.
- **Nhiễu đo (shots):** khi `shots = M`, bộ tối ưu chỉ thấy giá trị ước lượng từ $M$ mẫu lấy theo phân bố đo; giá trị chính xác vẫn được ghi lại để so sánh.

### 2.7. Chỉ số đánh giá
Chỉ số của QAOA tính trên $\langle H_C \rangle$ (trung bình trên cả phân bố đo), còn Greedy và SA trả về một nghiệm cụ thể có chi phí $C$.

$$r = \frac{W - C}{W - C_{\min}}, \qquad G = \frac{C - C_{\min}}{W/2 - C_{\min}}.$$

- **Approximation ratio** $r$: $r = 1$ là tối ưu, càng gần 1 càng tốt.
- **Optimality gap** $G$: $G = 0$ là tối ưu, $G = 1$ ngang chia ngẫu nhiên. Gap chuẩn hóa theo từng mặt bằng nên so sánh được giữa các mặt bằng và các $N$ khác nhau.
- **$P_{\text{opt}}$:** tổng xác suất đo ra một trong hai nghiệm tối ưu; so với mức ngẫu nhiên $2/2^N$.
- Chỉ số "tốt nhất trong 2048 lần đo" có trong code nhưng **không phân biệt được các phương pháp** ở $N \le 12$ (chọn ngẫu nhiên 2048 lần cũng gần tối ưu), nên không dùng làm chỉ số chính.

## 3. Cấu trúc code

| File | Nội dung |
|---|---|
| `qaoa/core.py` | Toàn bộ thuật toán: sinh mặt bằng, trọng số, đồ thị networkx, hàm chi phí, duyệt cạn, Random/Greedy/SA, bộ mô phỏng QAOA, COBYLA, SPSA, chỉ số |
| `qaoa/qaoa_qiskit.py` | Mạch QAOA Qiskit, Hamiltonian dạng `SparsePauliOp`, mô hình nhiễu depolarizing, mô phỏng nhiễu bằng Aer |
| `qaoa/instances.py` | `make_graph(n, inst)`, `make_instance(n, inst)`: sinh lại đúng mặt bằng từ seed; hằng số `ALPHA = 3.0`, `SHADOW_DB = 0.0` |
| `experiments/scenario1_methods.py` … `scenario6_environment.py` | Sáu kịch bản chính |
| `experiments/scenario3_size_extended.py` | KB3 mở rộng: $N = 14, 16$ |
| `experiments/run_experiments.py`, `run_noise.py`, `run_budget.py`, `run_sensitivity.py`, `run_checks.py` | Thí nghiệm ban đầu Exp A–F |
| `tests/test_graph.py` | Kiểm tra đồ thị networkx |
| `tests/test_qaoa_qiskit.py` | Đối chiếu mạch Qiskit với bộ mô phỏng NumPy |
| `report.ipynb` | Vẽ hình tiếng Việt và xuất bảng LaTeX từ số liệu **Exp A/B** (chưa cập nhật theo KB) |
| `results/` | Kết quả; `results_archive/` là kết quả cũ để đối chiếu |

### 3.1. Các hàm chính trong `qaoa/core.py`

| Hàm | Vai trò |
|---|---|
| `make_floorplan(n_ap, rng, area=(60, 40), min_dist=4)` | Đặt ngẫu nhiên AP, loại điểm quá gần |
| `interference_weights(pos, alpha, d0, shadow_sigma_db, rng)` | Ma trận trọng số $w$ (đối xứng, đường chéo 0, trung bình 1) |
| `interference_graph(...)` | Tạo `networkx.Graph`: thuộc tính đỉnh `pos`, thuộc tính cạnh `weight`, `distance` |
| `graph_to_weights(G)`, `graph_positions(G)` | Chuyển đồ thị về mảng NumPy cho bộ giải (nhanh hơn thao tác trên đối tượng đồ thị) |
| `cut_value(G, bits)` | Giá trị cut do `networkx.cut_size` tính, dùng để kiểm tra chéo |
| `bit_matrix(n)`, `cost_vector(w)` | Ma trận $2^n \times n$ các cách chia và vector $C(b)$ cho mọi $b$ (đường chéo $H_C$). Quy ước: AP 0 là bit có trọng số cao nhất |
| `brute_force(costs)` | $C_{\min}$ và chỉ số các nghiệm tối ưu |
| `random_sampling`, `greedy`, `simulated_annealing` | Ba thuật toán so sánh |
| `qaoa_state(costs, n, gammas, betas)` | Bộ mô phỏng vector trạng thái: pha chéo $e^{-i\gamma C}$, rồi $R_X$ trên từng trục của tensor $(2,\dots,2)$ |
| `qaoa_expectation` | $\langle H_C \rangle$ và phân bố xác suất |
| `Objective` | Bọc hàm mục tiêu, đếm và ghi lại mọi lần gọi (`trace`: số lần gọi, giá trị chính xác chuẩn hóa); hỗ trợ ước lượng bằng shots |
| `run_cobyla`, `run_spsa` | Hai bộ tối ưu |
| `run_qaoa(...)` | QAOA đa khởi tạo; trả về $\langle H_C \rangle$ tốt nhất, góc, $P_{\text{opt}}$, số lần gọi, thời gian, các trace. Tùy chọn backend `numpy` hoặc `qiskit` |
| `approx_ratio`, `optimality_gap` | Hai chỉ số |

### 3.2. `qaoa/qaoa_qiskit.py`
- `qaoa_circuit(w, p)`: mạch tham số hóa với `ParameterVector` γ, β. Qiskit đánh số qubit little-endian nên AP $i$ được ánh xạ vào qubit $n-1-i$, để thứ tự trạng thái trùng với `core.py`.
- `cost_hamiltonian(w)`: $H_C$ dạng `SparsePauliOp`, có số hạng $W/2$.
- `QiskitQAOA`: tính vector trạng thái, xác suất, $\langle H_C \rangle$ bằng `Statevector`.
- `depolarizing_noise_model(p1, p2)` và `NoisyQAOA`: nhiễu depolarizing sau mỗi cổng 1 qubit ($H$, $R_X$) với xác suất $p_1$ và sau mỗi cổng $R_{ZZ}$ với $p_2$; mô phỏng ma trận mật độ chính xác bằng `AerSimulator(method="density_matrix")`.

### 3.3. Hai bộ mô phỏng
Các kịch bản dùng bộ mô phỏng NumPy vì nhanh hơn nhiều. Bộ mô phỏng này đã được đối chiếu với mạch Qiskit (mục 5). KB4 dùng Qiskit Aer vì cần mô phỏng nhiễu.

## 4. Cách chạy

```
pip install -r requirements.txt
python -m tests.test_graph
python -m tests.test_qaoa_qiskit
python experiments/scenario1_methods.py
python experiments/scenario2_depth.py
python experiments/scenario3_size.py
python experiments/scenario3_size_extended.py   # chạy sau KB3
python experiments/scenario4_noise.py
python experiments/scenario5_optimizers.py
python experiments/scenario6_environment.py
```

Tùy chọn: `--quick` (cấu hình rút gọn, thư mục riêng), `--plot-only` (vẽ lại hình từ dữ liệu đã lưu), `--workers K` (số tiến trình song song). Môi trường tạo kết quả: Windows, Python 3.12, numpy 2.5.4, scipy 1.18.1, qiskit 2.6.0, qiskit-aer 0.18.0, networkx 3.7, pandas 3.1.0.

Mỗi thư mục kết quả chứa `config.txt` (tham số, seed, phiên bản), `summary.csv` (trung bình, độ lệch chuẩn), `per_floor_plan.csv` (từng mặt bằng) và hình `.png`.

## 5. Kiểm tra tính đúng

- Bộ mô phỏng NumPy khớp mạch Qiskit: $\langle H_C \rangle$ sai lệch tối đa $2{,}8 \cdot 10^{-14}$ (`tests/test_qaoa_qiskit.py`).
- Với $\boldsymbol\gamma = \boldsymbol\beta = 0$, $\langle H_C \rangle = W/2$ đúng như lý thuyết.
- Mỗi mặt bằng có đúng 2 nghiệm tối ưu $b$, $\bar b$.
- Đồ thị networkx: trọng số trùng công thức trực tiếp; `cut_value` bằng $W - C(b)$ (`tests/test_graph.py`).
- Kết quả trùng nhau giữa các kịch bản dùng cùng seed và ngân sách: KB1 = cột $N = 6$ của KB3; KB2 = KB3 ở $N = 10, 12$; KB6 "Văn phòng, không shadowing" = KB3 ở $N = 10$; KB4 cột "không nhiễu" = KB3 ở $N = 8, 10$.

## 6. Kết quả sáu kịch bản (kết quả chính)

Thiết lập chung (trừ KB5): 20 mặt bằng mỗi cấu hình; COBYLA, 20 khởi tạo, tối đa 1000 vòng mỗi khởi tạo; kỳ vọng chính xác (không nhiễu đo); SA 2000 bước. Seed QAOA `[2, N, inst, p]`, seed SA `[3, N, inst]`. Số liệu là trung bình trên 20 mặt bằng (độ lệch chuẩn trong `summary.csv`).

### 6.1. KB1 – So sánh các phương pháp, $N = 6$
File: `experiments/scenario1_methods.py`; hình `results/scenario1_methods/approx_ratio.png` (cột approximation ratio của từng phương pháp, có thanh độ lệch chuẩn, đường nét đứt tại $r = 1$).

| Phương pháp | $r$ trung bình | $G$ trung bình | $P_{\text{opt}}$ |
|---|---|---|---|
| Chia ngẫu nhiên | 0,566 | 1 | 3,1% ($2/2^6$) |
| Greedy | 0,987 | 0,029 | |
| SA | 0,998 | 0,004 | |
| QAOA $p = 1$ | 0,902 | 0,237 | 11,0% |
| QAOA $p = 2$ | 0,939 | 0,147 | 16,6% |
| QAOA $p = 3$ | 0,955 | 0,109 | 20,1% |
| Duyệt cạn | 1 | 0 | |

### 6.2. KB2 – Ảnh hưởng của độ sâu $p$, $N = 10, 12$
File: `experiments/scenario2_depth.py`; hình `results/scenario2_depth/gap_and_popt_vs_depth.png` (gap và $P_{\text{opt}}$ theo $p$, mỗi đường một $N$). Kiểm định ghép cặp: `paired_tests.csv`.

| $N$ | $p$ | $G$ | $r$ | $P_{\text{opt}}$ | Tỉ lệ lần tối ưu chạm 1000 vòng |
|---|---|---|---|---|---|
| 10 | 1 | 0,362 | 0,855 | 1,27% | 0% |
| 10 | 2 | 0,264 | 0,894 | 2,30% | 4,8% |
| 10 | 3 | 0,234 | 0,906 | 3,46% | 26,7% |
| 12 | 1 | 0,362 | 0,854 | 0,43% | 0% |
| 12 | 2 | 0,285 | 0,885 | 0,91% | 3,8% |
| 12 | 3 | 0,277 | 0,889 | 1,24% | 28,7% |

Kiểm định Wilcoxon ghép cặp trên 20 mặt bằng (số mặt bằng $p$ lớn hơn tốt hơn / kém hơn, p-value):

| $N$ | So sánh | Tốt hơn / kém hơn | Thay đổi gap trung bình | p-value |
|---|---|---|---|---|
| 10 | $p=2$ so với $p=1$ | 20 / 0 | −0,098 | $1{,}9 \cdot 10^{-6}$ |
| 10 | $p=3$ so với $p=1$ | 19 / 1 | −0,128 | $4{,}8 \cdot 10^{-4}$ |
| 10 | $p=3$ so với $p=2$ | 15 / 5 | −0,030 | 0,083 |
| 12 | $p=2$ so với $p=1$ | 18 / 2 | −0,077 | 0,0014 |
| 12 | $p=3$ so với $p=1$ | 18 / 2 | −0,086 | 0,0037 |
| 12 | $p=3$ so với $p=2$ | 11 / 9 | −0,009 | 1,0 |

Nhận xét: tăng $p$ từ 1 lên 2 cải thiện rõ rệt và có ý nghĩa thống kê; từ 2 lên 3 cải thiện ít và chưa có ý nghĩa thống kê. Ở $p = 3$ khoảng 27–29% số lần tối ưu chạm giới hạn 1000 vòng, nên kết quả $p = 3$ có thể còn cải thiện nếu tăng ngân sách.

### 6.3. KB3 – Ảnh hưởng của số AP, $N = 6, 8, 10, 12$
File: `experiments/scenario3_size.py`; hình `results/scenario3_size/gap_and_popt_vs_size.png` (trái: gap theo $N$ của Greedy, SA, QAOA $p = 1, 2, 3$; phải: $P_{\text{opt}}$ thang log). Cùng sàn 60 × 40 m nên $N$ lớn hơn là mạng dày hơn.

Approximation ratio $r$:

| | $N=6$ | $N=8$ | $N=10$ | $N=12$ |
|---|---|---|---|---|
| QAOA $p=1$ | 0,902 | 0,877 | 0,855 | 0,854 |
| QAOA $p=2$ | 0,939 | 0,914 | 0,894 | 0,885 |
| QAOA $p=3$ | 0,955 | 0,940 | 0,906 | 0,889 |
| Greedy | 0,987 | 0,988 | 0,988 | 0,990 |
| SA | 0,998 | 0,993 | 0,997 | 0,995 |
| Chia ngẫu nhiên | 0,566 | 0,578 | 0,593 | 0,596 |

Gap $G$:

| | $N=6$ | $N=8$ | $N=10$ | $N=12$ |
|---|---|---|---|---|
| QAOA $p=1$ | 0,237 | 0,301 | 0,362 | 0,362 |
| QAOA $p=2$ | 0,147 | 0,211 | 0,264 | 0,285 |
| QAOA $p=3$ | 0,109 | 0,149 | 0,234 | 0,277 |
| Greedy | 0,029 | 0,033 | 0,030 | 0,027 |
| SA | 0,004 | 0,017 | 0,008 | 0,014 |

$P_{\text{opt}}$ của QAOA $p = 3$: 20,1%, 9,7%, 3,5%, 1,2%; gấp mức ngẫu nhiên $2/2^N$ lần lượt 6,4×, 12,5×, 17,7×, 25,5×.

Nhận xét: chất lượng QAOA giảm khi $N$ tăng; Greedy và SA gần như không đổi. $P_{\text{opt}}$ giảm nhanh nhưng tỉ lệ so với mức ngẫu nhiên lại tăng.

### 6.4. KB3 mở rộng – $N = 14, 16$
File: `experiments/scenario3_size_extended.py`. Chỉ tính $N = 14, 16$ với cùng phương pháp, seed và ngân sách; số liệu $N = 6$–$12$ đọc lại từ KB3. Hình `results/scenario3_size_extended/gap_and_popt_vs_size_extended.png`; số liệu mới riêng trong `new_sizes.csv`, gộp trong `summary.csv`. Lần chạy lưu từng tác vụ ngay khi xong nên có thể dừng và chạy tiếp.

| | $N = 14$: $r$ | $N = 14$: $G$ | $N = 16$: $r$ | $N = 16$: $G$ |
|---|---|---|---|---|
| QAOA $p=1$ | 0,850 | 0,369 | 0,843 | 0,411 |
| QAOA $p=2$ | 0,885 | 0,281 | 0,851 | 0,387 |
| QAOA $p=3$ | 0,887 | 0,278 | 0,886 | 0,298 |
| Greedy | 0,990 | 0,026 | 0,988 | 0,031 |
| SA | 0,991 | 0,022 | 0,988 | 0,031 |

$P_{\text{opt}}$ của QAOA $p = 3$: 0,43% ($N = 14$) và 0,22% ($N = 16$), gấp mức ngẫu nhiên 35× và 72×.

Nhận xét: xu hướng của KB3 tiếp tục: ratio QAOA giảm chậm theo $N$ (khoảng 0,89 ở $p = 3$). Ở $N = 14$, $p = 3$ gần như không tốt hơn $p = 2$. Ở $N = 16$, $p = 2$ chỉ nhỉnh hơn $p = 1$ một chút, còn $p = 3$ cải thiện rõ hơn. Khoảng cách giữa SA và Greedy thu hẹp ở $N = 16$ (SA dùng cố định 2000 bước).

### 6.5. KB4 – Nhiễu cổng, $N = 8, 10$
File: `experiments/scenario4_noise.py`; hình `results/scenario4_noise/noise_effect.png`.

Cách làm:
1. Góc được tối ưu không nhiễu (cùng seed, ngân sách với KB2, KB3).
2. Chạy lại các góc đó trên mạch Qiskit Aer có nhiễu depolarizing, mô phỏng ma trận mật độ chính xác:
   - **kingston:** trung vị lỗi cổng của chip IBM Kingston (Heron r2), lấy từ `FakeKingston` (qiskit-ibm-runtime 0.50.0, hiệu chuẩn 2026-04-15): SX 0,000236, CZ 0,00183. Quy đổi: $R_{ZZ}$ = 2 CZ, $H$ và $R_X$ = 2 SX, cho $\lambda = 9{,}438 \cdot 10^{-4}$ (cổng 1 qubit) và $4{,}874 \cdot 10^{-3}$ (cổng $R_{ZZ}$).
   - **literature:** 0,1% cổng 1 qubit, 1% cổng 2 qubit (noise model I, arXiv:2204.00738). Mức nhiễu cao hơn, dùng để đánh giá trường hợp nhiễu lớn.
3. Đo thêm 4000 shots trên mạch nhiễu để kiểm tra; kết quả gần trùng giá trị chính xác.

Gap $G$:

| $N$ | $p$ | Số cổng $R_{ZZ}$ | Không nhiễu | kingston | literature |
|---|---|---|---|---|---|
| 8 | 1 | 28 | 0,301 | 0,334 | 0,366 |
| 8 | 2 | 56 | 0,211 | 0,292 | 0,365 |
| 8 | 3 | 84 | 0,149 | 0,284 | 0,400 |
| 10 | 1 | 45 | 0,362 | 0,402 | 0,440 |
| 10 | 2 | 90 | 0,264 | 0,361 | 0,446 |
| 10 | 3 | 135 | 0,234 | 0,387 | 0,513 |

Nhận xét: mạch càng sâu càng nhiều cổng nên nhiễu làm tăng gap càng nhiều, xóa phần lớn lợi ích của việc tăng $p$. Với mức *literature*, $p = 3$ cho gap lớn nhất ở cả hai $N$. Với mức *kingston* ở $N = 10$, $p = 2$ tốt nhất. Mô hình chưa có lỗi đo, giới hạn kết nối qubit và chưa transpile về cổng gốc của phần cứng.

### 6.6. KB5 – COBYLA so với SPSA, theo số lần đo ($N = 10$, $p = 2$)
File: `experiments/scenario5_optimizers.py`; hình `results/scenario5_optimizers/convergence.png` (gap theo số lần đánh giá mạch, mỗi ô một mức shots) và `final_gap_vs_shots.png` (gap cuối theo số shots). Dữ liệu: `convergence.csv`, `per_run.csv`, `paired_tests.csv`.

Cách làm: 20 mặt bằng × 10 điểm khởi tạo. Hai bộ tối ưu bắt đầu từ cùng góc, cùng ngân sách tối đa 200 lần đánh giá mạch (COBYLA `maxiter = 200`; SPSA 95 vòng × 2 lần gọi + 10 lần hiệu chỉnh). Hàm mục tiêu ước lượng từ 100, 1024, 4000 shots hoặc chính xác; góc cuối luôn được chấm bằng kỳ vọng chính xác. Đây là đánh giá **một khởi tạo**, khác KB2 (lấy tốt nhất trong 20), nên gap cao hơn.

| Shots | Gap COBYLA | Gap SPSA | Mặt bằng COBYLA tốt hơn / SPSA tốt hơn | Wilcoxon p-value | Số lần đánh giá COBYLA |
|---|---|---|---|---|---|
| 100 | 0,783 | 0,806 | 12 / 8 | 0,50 | 38 |
| 1024 | 0,733 | 0,809 | 14 / 6 | 0,08 | 40 |
| 4000 | 0,714 | 0,806 | 16 / 4 | $7 \cdot 10^{-4}$ | 42 |
| Chính xác | 0,599 | 0,802 | 19 / 1 | $4 \cdot 10^{-6}$ | 176 |

Gap tốt nhất trong 10 khởi tạo (COBYLA / SPSA): 0,510 / 0,551 (100 shots), 0,476 / 0,541 (1024), 0,439 / 0,585 (4000), 0,318 / 0,516 (chính xác).

Nhận xét: COBYLA có gap trung bình thấp hơn ở mọi mức shots, nhưng ưu thế giảm khi hàm mục tiêu nhiễu hơn: ở 100 và 1024 shots khác biệt chưa có ý nghĩa thống kê. Khi có nhiễu đo, COBYLA dừng sớm sau khoảng 40 lần đánh giá, còn SPSA dùng hết 200. SPSA được thiết kế cho hàm nhiễu và chỉ cần 2 lần đo mỗi vòng, nên vẫn đáng cân nhắc trên phần cứng thật. Không kết luận "SPSA kém hơn" mà không kèm điều kiện (ngân sách 200 lần, tham số bước đã chọn).

### 6.7. KB6 – Môi trường truyền sóng ($N = 10$)
File: `experiments/scenario6_environment.py`; hình `results/scenario6_environment/gap_by_environment.png` (cột gap từng phương pháp theo môi trường, hai ô: không và có shadowing). Bảng so sánh: `qaoa_vs_classical.csv`.

Thông số theo Khuyến nghị ITU-R P.1238-3 (băng 1,8–2 GHz, Bảng 2 và Bảng 4); vị trí AP giống nhau ở mọi môi trường:

| Môi trường | $\alpha$ | $\sigma$ |
|---|---|---|
| Thương mại | 2,2 | 10 dB |
| Nhà ở | 2,8 | 8 dB |
| Văn phòng | 3,0 | 10 dB |

Gap $G$:

| Môi trường | Shadowing | Greedy | SA | QAOA $p=1$ | QAOA $p=2$ | QAOA $p=3$ |
|---|---|---|---|---|---|---|
| Thương mại | không | 0,042 | 0,008 | 0,393 | 0,284 | 0,231 |
| Nhà ở | không | 0,032 | 0,008 | 0,355 | 0,289 | 0,245 |
| Văn phòng | không | 0,030 | 0,008 | 0,362 | 0,264 | 0,234 |
| Thương mại | có | 0,017 | 0,029 | 0,315 | 0,223 | 0,205 |
| Nhà ở | có | 0,012 | 0,049 | 0,315 | 0,275 | 0,202 |
| Văn phòng | có | 0,011 | 0,024 | 0,297 | 0,218 | 0,194 |

Nhận xét: thứ hạng các phương pháp không đổi theo môi trường. Gap của QAOA $p = 3$ lớn hơn Greedy ở 120/120 trường hợp và lớn hơn SA ở 119/120 trường hợp. Có shadowing, SA kém Greedy một chút (SA có lúc hội tụ về nghiệm cục bộ).

### 6.8. So sánh QAOA với các thuật toán cổ điển (yêu cầu 5)

So sánh $\langle H_C \rangle$ của QAOA $p = 3$ với nghiệm của từng thuật toán, từng mặt bằng:

| QAOA $p = 3$ so với | $N = 6$–$12$ (KB3, 80 mặt bằng) | $N = 14, 16$ (KB3 mở rộng, 40 mặt bằng) |
|---|---|---|
| Chia ngẫu nhiên | Tốt hơn ở 80/80 | Tốt hơn ở 40/40 |
| Greedy | Kém hơn ở 80/80 | Kém hơn ở 40/40 |
| Simulated Annealing | Kém hơn ở 79/80 | Kém hơn ở 40/40 |

Ngoại lệ duy nhất: $N = 8$, mặt bằng 6, SA hội tụ về nghiệm cục bộ với $G = 0{,}29$.

Thời gian chạy (đo ở ngân sách Exp A: 5 khởi tạo, 100 vòng): QAOA mô phỏng 0,3–1,1 s mỗi mặt bằng, Greedy khoảng 0,1 ms, SA 18–27 ms (cột `runtime_s` trong `results/summary.csv`).

**Kết luận:** QAOA ($p \le 3$) cho kết quả tốt hơn rõ rệt so với chia ngẫu nhiên, nhưng không vượt được Greedy và SA ở mọi kích thước đã thử ($N = 6$–$16$), đồng thời tốn thời gian hơn nhiều. Tăng $p$ cải thiện QAOA nhưng mức cải thiện giảm dần, và nhiễu cổng làm mất phần lớn lợi ích đó. Ở quy mô này duyệt cạn vẫn khả thi; kết quả không cho thấy lợi thế của QAOA. Đánh giá khả năng mở rộng cần $N$ lớn hơn hoặc thực nghiệm trên phần cứng lượng tử thật.

Câu hỏi thường gặp nên giải thích trong báo cáo: duyệt cạn giải được thì cần QAOA làm gì? Chi phí duyệt cạn tăng theo $2^N$ nên chỉ khả thi ở $N$ nhỏ; đồ án chọn $N$ nhỏ chính để có nghiệm tối ưu làm thước đo, từ đó đánh giá chính xác chất lượng QAOA.

## 7. Thí nghiệm ban đầu Exp A–F (phụ)

Ngân sách nhỏ hơn: 5 khởi tạo, COBYLA tối đa 100 vòng. Có thể nhắc ngắn trong báo cáo như giai đoạn thăm dò, hoặc đưa vào phụ lục; không dùng làm kết quả chính.

| Thí nghiệm | Nội dung | Kết quả trong `results/` | Kịch bản thay thế |
|---|---|---|---|
| Exp A | Chất lượng theo $N$, $p$; so với Random, Greedy, SA; COBYLA và SPSA | `fig2_quality_vs_N.png`, `fig3_gap_vs_p.png`, `fig7_ratio.png`, `summary.csv`, `exp_a_raw.csv`, `exp_a_ratio_table.*` | KB1–KB3 |
| Exp B | Hội tụ COBYLA và SPSA ($N = 10$, $p = 2$, 10 mặt bằng), lưu toàn bộ trace mỗi lần chạy | `fig4_convergence.png`, `exp_b_traces.json` | KB5 |
| Exp C | Minh họa một mặt bằng ($N = 10$), đồ thị nhiễu và cách chia kênh tối ưu | `fig1_floorplan_graph_split.png` | |
| Exp D | Nhiễu depolarizing 0,1% / 1% | `fig5_noise.png`, `exp_d_*` | KB4 |
| Exp E, E2 | Ảnh hưởng ngân sách tối ưu (5 hoặc 20 khởi tạo; 100–1000 vòng) | `exp_e_*`, `exp_e2_*` | KB2 |
| Exp F | Độ nhạy theo $\alpha \in \lbrace 2{,}5;\ 3{,}0;\ 3{,}7 \rbrace$, $\sigma \in \lbrace 0, 4 \rbrace$ dB | `fig6_sensitivity.png`, `exp_f_*` | KB6 |

Ratio của Exp A (COBYLA, để tham khảo; thấp hơn KB3 do ngân sách nhỏ):

| | $N=6$ | $N=8$ | $N=10$ | $N=12$ |
|---|---|---|---|---|
| $p=1$ | 0,878 | 0,842 | 0,809 | 0,784 |
| $p=2$ | 0,913 | 0,876 | 0,792 | 0,786 |
| $p=3$ | 0,926 | 0,859 | 0,823 | 0,795 |

So sánh Exp A với KB2/KB3 cho thấy một kết luận phụ: với ngân sách nhỏ, mạch sâu bị thiệt vì bộ tối ưu chưa hội tụ (ở Exp A, $p = 3$ có lúc không tốt hơn $p = 2$); tăng ngân sách (KB) thì $p$ lớn hơn cho kết quả tốt hơn.

**Hình nên dùng trong báo cáo:** `fig1_floorplan_graph_split.png` (hoặc bản tiếng Việt `results/report_figs/fig1_mat_bang_do_thi_chia_kenh.png`) để minh họa bài toán; các hình còn lại lấy từ `results/scenario*/`.

## 8. Hạn chế

- Dữ liệu mô phỏng: vị trí AP ngẫu nhiên; nhiễu chỉ phụ thuộc khoảng cách (thêm shadowing ở KB6); chưa tính tường, nhiều tầng, tải người dùng; chưa kiểm chứng bằng đo đạc thực tế.
- Kích thước dừng ở $N = 16$ để vẫn duyệt cạn và mô phỏng chính xác vector trạng thái.
- Chưa chạy trên máy lượng tử thật; mô hình nhiễu KB4 chưa có lỗi đo, giới hạn kết nối qubit và phân rã cổng thực tế.
- Ở $p = 3$ khoảng 27–29% số lần tối ưu chạm giới hạn vòng lặp; kết quả $p = 3$ có thể còn cải thiện.
- Chỉ xét $p \le 3$ và hai bộ tối ưu; SA dùng số bước cố định cho mọi $N$.
- Các p-value chưa hiệu chỉnh cho nhiều phép so sánh.
- Không dùng qiskit-optimization (đề tài có gợi ý); mạch được tự cài đặt.

## 9. Gợi ý bố cục báo cáo

1. Giới thiệu: bài toán phân bổ kênh, động cơ dùng QAOA, mục tiêu đồ án.
2. Cơ sở lý thuyết: Max-Cut, QAOA, Hamiltonian, COBYLA, SPSA, các thuật toán cổ điển.
3. Mô hình hóa: mô hình nhiễu, đồ thị, ánh xạ sang Max-Cut và Hamiltonian (mục 2).
4. Cài đặt: cấu trúc code, hai bộ mô phỏng, kiểm tra tính đúng (mục 3, 5).
5. Thiết lập thí nghiệm và chỉ số đánh giá (mục 2.7, 6).
6. Kết quả và thảo luận: KB1–KB6, KB3 mở rộng; trả lời yêu cầu 4 và 5.
7. Kết luận, hạn chế và hướng phát triển (chạy trên phần cứng thật, $N$ lớn hơn, warm-start, $p$ lớn hơn, so sánh với Goemans–Williamson).
