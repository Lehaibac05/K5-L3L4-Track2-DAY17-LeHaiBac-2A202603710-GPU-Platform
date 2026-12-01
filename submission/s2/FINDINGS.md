# S2 · Findings

Máy đo: laptop Windows 10/11, Python 3.11.9, `cpu_count` 16, start method `spawn`.

Dự đoán ([predictions.yaml](predictions.yaml)) được lưu và commit tại `760d78d` trước khi chạy benchmark. `predictions_sha`: `ef84d5ff372833d3` (ghi trong [matrix.json](../../results/s2/matrix.json)). Tổng hợp kết quả: [results/s2.json](../../results/s2.json).

## 1. Dự đoán so với số đo (matrix, n = 8)

Speed-up = thời gian tuần tự / thời gian theo cách chạy.

Thời gian tuần tự:
- W1: 2.62 s
- W2: 1.34 s
- W3: 7.27 s

| Workload | Cách chạy | Dự đoán | Đo được | Thời gian | Đánh giá |
|---|---|---:|---:|---:|---|
| W1 route cost | threads | 1.0× | 1.06× | 2.46 s | Gần đúng |
| W1 route cost | processes | 3.0× | 2.18× | 1.20 s | Lệch mức độ |
| W1 route cost | async | 1.0× | 1.06× | 2.46 s | Gần đúng |
| W2 checksum | threads | 5.0× | 6.13× | 0.22 s | Đúng xu hướng |
| W2 checksum | processes | 4.0× | 1.53× | 0.88 s | Sai đáng kể |
| W2 checksum | async | 1.0× | 0.99× | 1.35 s | Gần đúng |
| W3 remote call | threads | 7.0× | 8.66× | 0.84 s | Đúng xu hướng |
| W3 remote call | processes | 5.0× | 5.24× | 1.39 s | Gần đúng |
| W3 remote call | async | 7.5× | 8.47× | 0.86 s | Đúng xu hướng |

### Giải thích các ô dự đoán chưa chính xác

**W1 – Processes (dự đoán 3.0×, thực tế 2.18×)**

Processes có thể chạy song song thực sự vì mỗi process có GIL riêng. Tuy nhiên, việc khởi động 8 process bằng `spawn`, import lại module, pickle dữ liệu và tổng hợp kết quả tạo ra chi phí đáng kể. Ngoài ra, chỉ có 16 task nên mỗi worker xử lý trung bình 2 task. Vì vậy, tốc độ thực tế thấp hơn dự đoán. Kết quả này cũng cho thấy số worker tăng không đồng nghĩa với speed-up tăng tuyến tính.

**W2 – Processes (dự đoán 4.0×, thực tế 1.53×)**

Ban đầu tôi cho rằng processes sẽ tận dụng nhiều lõi CPU để xử lý SHA-256 song song. Tuy nhiên, toàn bộ workload tuần tự chỉ mất khoảng 1.34 giây, nên chi phí spawn 8 process trên Windows chiếm tỷ lệ đáng kể so với thời gian tính toán. Trong khi đó, threads đạt 6.13× vì `hashlib.sha256` thực hiện phần lớn công việc trong C và nhả GIL khi băm các khối dữ liệu lớn. Các thread có thể tận dụng nhiều lõi mà không cần khởi động thêm process. Đây là lý do threads nhanh hơn processes đáng kể trong workload này.

**W3 – Threads và async (dự đoán 7.0× và 7.5×, thực tế 8.66× và 8.47×)**

Tôi đã dự đoán hai phương pháp này có hiệu quả cao vì workload chủ yếu chờ phản hồi mạng. Kết quả thực tế còn tốt hơn dự đoán. Việc chồng lấp thời gian chờ chỉ giải thích được speed-up **tới** 8×: nếu mỗi request tốn c ms thì 96 request với 8 request đồng thời cần 12 lượt × c, tức tối đa đúng 8×. Muốn vượt 8×, mỗi request phải rẻ hơn khi chạy đồng thời. Số đo cho thấy đúng điều đó: tuần tự tốn 7.27 s / 96 = **75.7 ms mỗi request**, trong khi threads chỉ tốn 0.84 s / 12 lượt = **69.9 ms mỗi lượt** (async 71.5 ms). Phần chênh khoảng 6 ms mỗi request có thể đến từ độ phân giải timer của Windows với `asyncio.sleep(0.06)` trên server, chi phí kết nối localhost, hoặc nhiễu đo. Mức chênh khoảng 8% này nằm trong độ dao động giữa các lần chạy, nên kết luận an toàn là threads và async đạt xấp xỉ trần 8× chứ không thực sự "siêu tuyến tính".

### Các dự đoán còn lại

- **W1 – Threads:** Speed-up chỉ đạt 1.06× vì vòng lặp Python thuần giữ GIL, khiến các thread không thể thực thi bytecode Python song song thực sự.
- **W1 – Async:** Speed-up cũng chỉ đạt 1.06× vì hàm CPU chạy bên trong coroutine không có `await`, nên event loop không thể chuyển sang coroutine khác trong lúc tính toán.
- **W2 – Threads:** Đạt 6.13×, cao hơn dự đoán 5.0× vì SHA-256 nhả GIL, cho phép các thread tận dụng nhiều lõi CPU.
- **W2 – Async:** Đạt 0.99×, gần bằng tuần tự vì coroutine không có điểm `await` để nhường quyền thực thi.
- **W3 – Processes:** Đạt 5.24×, nhưng thấp hơn threads và async do chi phí khởi động process, truyền dữ liệu và quản lý worker. Với workload chủ yếu chờ I/O, những chi phí này không mang lại lợi ích tương xứng.

## 2. Amdahl · W1 với processes

Số liệu từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json):

| n | Thời gian | S(n) | Hiệu suất S(n)/n |
|---:|---:|---:|---:|
| 1 | 3.39 s | 1.00× | 100% |
| 2 | 1.95 s | 1.74× | 87% |
| 4 | 1.43 s | 2.38× | 59% |
| 8 | 1.26 s | 2.69× | 34% |

Fit theo mô hình Amdahl:

`S(n) = 1 / (s + (1-s)/n)`

Kết quả ước lượng: **s ≈ 0.242**, do đó trần speed-up lý thuyết là:

`1/s ≈ 4.1×`

Giá trị s ≈ 0.24 cho thấy khoảng 24% thời gian hiệu dụng không được cải thiện theo số process. Phần này có thể bao gồm các chi phí tuần tự và chi phí quản lý process như spawn, import lại module, pickle tham số, gom kết quả và điều phối công việc.

Tuy nhiên, s suy ra từ từng điểm đo tăng dần từ khoảng 0.15 lên 0.23 rồi 0.28. Điều này cho thấy giả định s không đổi của mô hình Amdahl không hoàn toàn phù hợp với thực nghiệm. Khi tăng số process, chi phí khởi động và quản lý nhiều process cũng tăng lên. Ngoài ra, việc chỉ có 16 task khiến lợi ích từ việc tăng worker bị giới hạn, vì mỗi worker chỉ xử lý một lượng công việc tương đối nhỏ. Sai số đo và tranh chấp tài nguyên CPU cũng có thể ảnh hưởng đến kết quả.

Một điểm cần lưu ý là thời gian tại n = 1 trong benchmark scale là 3.39 giây, khác với 2.62 giây của sequential trong matrix. Nguyên nhân là n = 1 vẫn sử dụng process pool, nên vẫn phải chịu chi phí spawn, khởi tạo process và truyền dữ liệu. Sequential chạy trực tiếp trong process hiện tại nên không có những chi phí này.

Như vậy, tăng số process giúp cải thiện hiệu suất nhưng không thể đạt speed-up tuyến tính. Việc lựa chọn số worker cần cân nhắc cả lượng công việc và chi phí quản lý song song.

## 3. Autoscale · Policy CPU (A) so với Policy Queue (B)

Hai policy sử dụng cùng trace với seed 1631 và cùng thời gian khởi động worker `T_cold = 0.30 s` (lấy từ `results/s1.json`). Số liệu từ [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) và [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).

| Chỉ số | A · CPU (kiểu HPA) | B · Queue |
|---|---:|---:|
| p95 thời gian chờ | 253 s | 3 s |
| Tỷ lệ vượt SLO 2 s | 96.9% | 8.3% |
| Worker-giây | 340 | 550 |
| Task-giây trễ vượt SLO | 346,476 | 241 |
| Chi phí | 69,635.2 | 598.2 |
| Số lần đổi quy mô | 0 | 7 |
| Số task đã phục vụ | 2,700 | 2,700 |

Công thức tính chi phí:

`Cost = worker_seconds + 0.2 × late_task_seconds`

### Cách Policy B quyết định

Policy B ([lab/s2/policy.py](../../lab/s2/policy.py)) dùng hàng đợi thay vì CPU. Mỗi 5 giây nó làm các bước sau:

1. Ước lượng tốc độ task đến: `λ ≈ served + Δwaiting / Δt`, tức số task vừa phục vụ trong giây gần nhất cộng với tốc độ hàng đợi tăng kể từ lần quyết định trước.
2. Tính số worker mong muốn: `desired = ceil((λ + waiting / 10) / capacity)`, tức đủ cho tải hiện tại và xả hết backlog trong khoảng 10 giây.
3. `desired` là **tổng** worker ready + starting (controller so nó với `ready + starting`). Vì vậy worker đang khởi động được tính là sẽ giúp sớm, không bị đếm thiếu, và cũng không bị yêu cầu thêm lần nữa.
4. Khi `desired` thấp hơn số hiện có, policy chỉ giảm xuống mức đề xuất **cao nhất trong 15 giây gần nhất**. Một lúc hàng đợi tạm vắng không làm nó tắt worker rồi lại phải trả cold start ngay sau đó.

Điểm quan trọng của cách tiếp cận này là hàng đợi phản ánh trực tiếp lượng công việc chưa được xử lý, phù hợp hơn với workload I/O-bound khi CPU có thể không sử dụng nhiều dù vẫn còn rất nhiều request đang chờ.

### Vì sao Policy A không scale lần nào?

Policy A dựa vào mức sử dụng CPU để quyết định scale. Tuy nhiên, workload chủ yếu chờ I/O nên mỗi worker chỉ sử dụng khoảng 0.15 CPU khi bận, thấp hơn nhiều so với ngưỡng mục tiêu 0.60. Do đó, dù hàng đợi dài và thời gian chờ tăng cao, CPU vẫn không đạt điều kiện scale-up.

Kết quả là `scale_changes = 0`, p95 wait lên tới 253 giây và 96.9% task vi phạm SLO 2 giây. Điều này cho thấy CPU utilization không phải lúc nào cũng là chỉ số phù hợp để autoscale, đặc biệt đối với workload I/O-bound.

### Đánh đổi giữa hai policy

Policy B sử dụng 550 worker-giây, nhiều hơn 210 worker-giây so với Policy A (340 worker-giây). Tuy nhiên, số task-giây trễ vượt SLO giảm từ 346,476 xuống chỉ còn 241 giây.

Chi phí tổng thể giảm từ 69,635.2 xuống 598.2, tức thấp hơn khoảng 116 lần. Điều này cho thấy việc sử dụng thêm worker có thể làm tăng chi phí tài nguyên trực tiếp nhưng lại giảm mạnh chi phí do task bị trễ.

Policy B cũng đạt p95 wait chỉ 3 giây và giảm tỷ lệ vi phạm SLO từ 96.9% xuống 8.3%. Như vậy, đối với workload này, ưu tiên xử lý backlog để đảm bảo thời gian phản hồi hiệu quả hơn việc cố gắng giữ mức sử dụng CPU ở một ngưỡng nhất định.

### Ảnh hưởng của starting workers và thời gian cold start

Khi scale-up, worker mới không thể xử lý task ngay lập tức vì cần thời gian khởi động. Vì vậy, policy cần tính đến cả worker đang ở trạng thái starting khi đánh giá năng lực xử lý, tránh liên tục tạo thêm worker chỉ vì những worker vừa được yêu cầu khởi động chưa kịp hoạt động.

Khi scale-down, Policy B tránh giảm quy mô quá nhanh nhờ cửa sổ 15 giây ở bước 4. Việc chọn worker nào để bỏ là việc của controller, không phải của policy: bộ mô phỏng (`sim.py`) bỏ worker đang starting trước rồi mới tới worker ready. Việc điều chỉnh quy mô cần cân bằng giữa khả năng đáp ứng backlog và chi phí duy trì worker.

Nếu `T_cold` tăng từ 0.30 giây lên 40 giây, worker mới sẽ mất nhiều thời gian hơn để sẵn sàng xử lý task. Do đó, policy cần nhận biết backlog sớm và scale-up trước khi thời gian chờ vượt SLO. Nếu chỉ phản ứng khi hàng đợi đã quá lớn thì worker mới có thể khởi động quá muộn để xử lý lượng công việc đang tồn đọng.

Trên các seed công khai của grader (`python run.py grade`), tỷ lệ chi phí của Policy B so với policy tham chiếu là 0.93, 0.68 và 0.93 với `T_cold = 10 s`, và 0.91, 0.95 và 0.91 với `T_cold = 40 s` (seed 11, 12, 13). Ở cả hai mức, B đều rẻ hơn policy CPU. Điều này cho thấy cách scale dựa trên queue vẫn có hiệu quả khi cold start dài. Tuy vậy, cold start dài vẫn có giá: worker gọi lúc burst chỉ sẵn sàng sau 40 giây, nên backlog trong khoảng đó buộc phải chờ.

## Kết luận

Qua các thí nghiệm, tôi nhận thấy không có một phương pháp concurrency hay autoscaling nào tốt nhất cho mọi workload.

- Với CPU-bound Python thuần, processes có lợi thế nhờ nhiều GIL độc lập.
- Với CPU-bound chạy trong C và nhả GIL như SHA-256, threads có thể đạt hiệu suất rất tốt mà không phải chịu chi phí spawn.
- Với I/O-bound, threads và async có thể tận dụng thời gian chờ để xử lý nhiều request đồng thời.
- Với autoscaling, queue length phản ánh nhu cầu xử lý thực tế tốt hơn CPU utilization đối với workload chủ yếu chờ I/O.

Bài học quan trọng nhất là cần hiểu bản chất workload trước khi lựa chọn cách chạy song song hoặc chính sách autoscaling. Số worker lớn hơn không đồng nghĩa với hiệu suất tốt hơn, vì chi phí khởi tạo, điều phối và tài nguyên luôn ảnh hưởng đến kết quả thực tế.