# DESIGN — Phân loại ảnh kiện hàng LogiX-VN

## 1. Ứng dụng và tải (Application & Workload)

### 1.1. Mục tiêu ứng dụng

LogiX-VN là hệ thống AI tự động phân loại ảnh kiện hàng tại các trạm logistics. Hệ thống tiếp nhận ảnh từ camera, tiền xử lý và sử dụng mô hình Deep Learning để dự đoán nhóm hàng.

Kết quả phân loại được chuyển đến hệ thống quản lý logistics nhằm hỗ trợ định tuyến, sắp xếp và xử lý kiện hàng.

**Đối tượng sử dụng:**
- Nhân viên vận hành tại các trạm logistics.
- Hệ thống quản lý kho và điều phối vận chuyển.
- Bộ phận quản lý giám sát hoạt động phân loại.

### 1.2. Giả định tải

Giả định LogiX-VN vận hành 50 trạm logistics, mỗi trạm có 10 camera hoặc thiết bị chụp ảnh. Mỗi thiết bị gửi tối đa 1 ảnh/giây.

| Thông số | Giá trị |
|---|---:|
| Số trạm logistics | 50 |
| Thiết bị mỗi trạm | 10 |
| Tốc độ mỗi thiết bị | 1 ảnh/s |
| Peak throughput | 500 ảnh/s |
| Peak-to-average ratio | 3 |
| Average throughput | ~167 ảnh/s |
| SLO p95 | 200 ms |

Tải cực đại:

`50 × 10 × 1 = 500 ảnh/s`

Tải trung bình:

`500 / 3 ≈ 167 ảnh/s`

Peak-to-average ratio bằng 3 phản ánh tình trạng nhiều trạm đồng thời xử lý lượng lớn kiện hàng trong các khung giờ cao điểm.

SLO p95 = 200 ms có nghĩa là 95% request cần hoàn thành trong vòng 200 ms. Đây là mục tiêu đầu cuối, không chỉ riêng thời gian inference.

---

## 2. Nút thắt nằm ở đâu và bạn biết bằng cách nào?

### 2.1. Phân tích throughput

Hệ thống gồm hai tầng chính:

1. CPU ingest-preprocess: tiếp nhận và xử lý dữ liệu đầu vào.
2. GPU classifier: thực hiện tiền xử lý ảnh trên GPU và inference bằng mô hình AI.

Kết quả benchmark S1:

| Thành phần | Throughput |
|---|---:|
| CPU preprocessing, 2 vCPU | ~1.900 ảnh/s |
| GPU pipeline, Tesla T4 | 11.791,25 ảnh/s |

Ở peak load 500 ảnh/s:

**CPU utilization tương đối:**

`500 / 1900 × 100 ≈ 26,32%`

**GPU utilization tương đối:**

`500 / 11791,25 × 100 ≈ 4,24%`

Như vậy, CPU là tầng có headroom thấp hơn GPU.

GPU có throughput cao hơn CPU khoảng 6,2 lần. Vì vậy, khi tăng tải, CPU preprocessing sẽ tiến đến giới hạn năng lực trước GPU classifier nếu các điều kiện benchmark được giữ nguyên.

Điều này không có nghĩa CPU đang quá tải ở mức 500 ảnh/s. Cả hai tầng vẫn đáp ứng được peak load, nhưng CPU có mức dự phòng thấp hơn.

### 2.2. Phân tích kết quả S2

S2 so sánh hai chính sách autoscaling:

| Chính sách | p95 queue wait |
|---|---:|
| Queue-based policy | 3 giây |
| CPU-utilization-based policy | 253 giây |

CPU policy ở đây là chính sách autoscaling dựa trên CPU utilization, không phải mô hình inference chạy bằng CPU.

Nguyên nhân là worker có thể bị giới hạn bởi I/O hoặc queue nhưng mức CPU utilization vẫn thấp. Khi đó, hệ thống không nhận diện được nhu cầu mở rộng và không scale thêm worker.

Ngược lại, queue-based policy sử dụng độ sâu hàng đợi để nhận diện tình trạng tích tụ công việc.

Tỷ lệ giảm p95 queue wait:

`(253 - 3) / 253 × 100 ≈ 98,81%`

**Kết luận:** S2 chứng minh queue_depth là tín hiệu autoscaling phù hợp hơn CPU utilization đối với workload này.

Vì vậy, hệ thống sử dụng KEDA để scale dựa trên queue thay vì chỉ dựa vào CPU utilization.

Lưu ý: 3 giây vẫn lớn hơn SLO 200 ms. Kết quả S2 chứng minh lợi ích tương đối giữa hai chính sách, chưa chứng minh hệ thống đáp ứng SLO đầu cuối.

---

## 3. Sizing — Tính toán tài nguyên và headroom

### 3.1. Công thức sizing

Số replica cần thiết:

`replicas = ceil(λ × load_share / (throughput × target_util))`

Trong đó:
- λ: peak throughput.
- load_share: tỷ lệ tải được phân bổ cho tier.
- throughput: năng lực xử lý mỗi replica.
- target_util: mức sử dụng tài nguyên mục tiêu.

Sử dụng target utilization 60% để giữ lại headroom cho biến động tải.

### 3.2. CPU ingest-preprocess

Thông số:
- Peak load: 500 ảnh/s.
- Throughput: 1.900 ảnh/s.
- Target utilization: 60%.
- Latency: 0,02 giây.

Số replica:

`ceil(500 / (1900 × 0,6)) = 1`

Theo Little's Law:

`L = λ × W = 500 × 0,02 = 10 ảnh`

Kết quả:
- Peak replicas: 1.
- Minimum replicas: 1.
- Tài nguyên: 2 vCPU.
- In-flight: 10 ảnh.

### 3.3. GPU classifier

Thông số:
- Peak load: 500 ảnh/s.
- Throughput: 11.791,25 ảnh/s.
- Target utilization: 60%.
- Latency: 0,05 giây.

Số replica:

`ceil(500 / (11791,25 × 0,6)) = 1`

Theo Little's Law:

`L = 500 × 0,05 = 25 ảnh`

Kết quả:
- Peak replicas: 1.
- Minimum replicas: 1.
- GPU: 1 NVIDIA Tesla T4.
- In-flight: 25 ảnh.

### 3.4. Cold-start headroom

Cold start của GPU pod được giả định là 60 giây, bao gồm:
- Pull container image.
- Khởi tạo Python runtime.
- Khởi tạo CUDA.
- Load model.
- Khởi động các thành phần inference.

Trong thời gian pod mới khởi động, hệ thống vẫn tiếp tục tiếp nhận ảnh.

Headroom cần thiết:

`λ × T_cold = 500 × 60 = 30.000 ảnh`

Như vậy, nếu phải chờ 60 giây để GPU pod mới sẵn sàng, queue có thể tích tụ thêm 30.000 ảnh ở peak load.

S1 đo được `T_cold_s = 0,301872 giây`, tương ứng:

`500 × 0,301872 ≈ 151 ảnh`

Hai con số không mâu thuẫn vì chúng đại diện cho hai phạm vi đo khác nhau:

- 0,302 giây: thời gian load model và batch đầu tiên được benchmark trong S1.
- 60 giây: thời gian cold start dự kiến của toàn bộ GPU pod trong môi trường triển khai, bao gồm pull image và khởi tạo runtime.

Do đó, thiết kế sử dụng 60 giây để tính toán headroom an toàn thay vì dùng riêng thời gian load model.

Queue cần có khả năng lưu trữ đủ lớn, có cơ chế backpressure và cảnh báo khi backlog tăng nhanh.

### 3.5. Tổng hợp sizing

| Thành phần | Peak replicas | Min replicas | Tài nguyên |
|---|---:|---:|---|
| Ingest-preprocess | 1 | 1 | 2 vCPU |
| GPU-classifier | 1 | 1 | 1 Tesla T4 |
| Tổng | 2 | 2 | 2 vCPU + 1 GPU |

Cấu hình này đáp ứng peak throughput 500 ảnh/s theo benchmark S1.

---

## 4. Kiến trúc hệ thống

### 4.1. Sơ đồ kiến trúc

```mermaid
flowchart TD
    A["50 Logistics Stations<br/>500 images/s peak"]
    B["API Gateway"]
    C["CPU Ingest & Decode<br/>2 vCPU"]
    D[("Message Queue")]
    E["GPU Preprocessing<br/>Resize on GPU"]
    F["Batch Scheduler<br/>MAX_BATCH_WAIT_MS = 20"]
    G["Tesla T4<br/>ResNet-18 Inference"]
    H["Classification Results"]
    I["Logistics Management System"]

    J["KEDA"]
    K["Queue Depth Metrics"]
    L["Kueue<br/>GPU Resource Quota"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I

    D -.-> K
    K --> J
    J -.-> C
    J -.-> G
    L -.-> G
```

### 4.2. Luồng xử lý

**Bước 1 — Image ingestion**

Các trạm logistics gửi ảnh đến API Gateway. Hệ thống tiếp nhận request và kiểm tra dữ liệu đầu vào.

**Bước 2 — CPU preprocessing**

CPU thực hiện các công việc:
- Decode ảnh.
- Kiểm tra dữ liệu.
- Đóng gói dữ liệu uint8.
- Chuyển dữ liệu đến GPU pipeline thông qua queue.

**Bước 3 — GPU preprocessing**

Việc resize ảnh được thực hiện trên GPU thay vì CPU.

Theo kết quả thử nghiệm S1:
- Tensor truyền qua PCIe nhỏ hơn 16 lần.
- Tốc độ inference tăng khoảng 2 lần.

Việc resize trên GPU giúp giảm lượng dữ liệu cần truyền qua PCIe và tận dụng năng lực xử lý song song của GPU.

**Bước 4 — Batch scheduling**

GPU classifier gom ảnh thành batch để tối ưu throughput.

Tuy nhiên, hệ thống không bắt buộc phải đợi đủ 256 ảnh mới chạy inference.

Cơ chế `MAX_BATCH_WAIT_MS=20` giới hạn thời gian chờ gom batch ở mức tối đa 20 ms. Khi hết thời gian, hệ thống chạy inference với batch hiện có.

**Bước 5 — GPU inference**

Tesla T4 chạy mô hình ResNet-18 để dự đoán nhóm hàng.

**Bước 6 — Return results**

Kết quả được gửi về hệ thống logistics để tiếp tục xử lý kiện hàng.

### 4.3. Đánh đổi giữa throughput và latency

Batch size 256 được sử dụng trong benchmark S1 để đạt throughput cao.

Tuy nhiên, nếu hệ thống cần chờ đủ 256 ảnh ở tốc độ 500 ảnh/s:

`256 / 500 = 0,512 giây = 512 ms`

Thời gian này đã vượt SLO 200 ms, chưa tính thời gian inference và truyền dữ liệu.

Vì vậy, triển khai thực tế sử dụng:
- Maximum batch size: 256.
- Maximum batch wait: 20 ms.

Ở peak 500 ảnh/s, số ảnh trung bình đến trong 20 ms là:

`500 × 0,02 = 10 ảnh`

Do đó, hệ thống có thể thực hiện inference với batch nhỏ hơn 256 thay vì phải chờ đủ batch.

Đây là sự đánh đổi:

- Batch lớn: throughput cao, tận dụng GPU tốt hơn nhưng có thể tăng latency do phải chờ gom ảnh.
- Batch nhỏ: giảm thời gian chờ, phản hồi nhanh hơn nhưng hiệu suất GPU có thể thấp hơn.

Thiết kế ưu tiên giới hạn latency bằng thời gian chờ tối đa 20 ms, đồng thời vẫn cho phép batch lớn khi lượng ảnh đến đủ nhanh.

Cần benchmark thêm throughput và p95 inference ở các batch nhỏ để xác nhận SLO đầu cuối 200 ms.

### 4.4. Autoscaling

KEDA theo dõi queue depth và kích hoạt việc scale các worker khi lượng công việc tích tụ.

Lý do:
- CPU utilization thấp không đồng nghĩa hệ thống không quá tải.
- Queue depth phản ánh trực tiếp lượng công việc chưa được xử lý.
- Worker có thể bị giới hạn bởi I/O hoặc tốc độ xử lý downstream.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào?

### 5.1. Lựa chọn GPU

Sử dụng NVIDIA Tesla T4.

Kết quả S1:

| Thông số | Giá trị |
|---|---:|
| GPU | Tesla T4 |
| Batch size benchmark | 256 |
| Throughput | 11.791,25 ảnh/s |
| Cold load + batch đầu | 0,302 giây |

GPU T4 được lựa chọn vì đã có kết quả benchmark thực tế và đáp ứng tốt throughput mục tiêu.

### 5.2. Số lượng GPU

Số GPU cần thiết:

`ceil(500 / (11791,25 × 0,6)) = 1`

Sử dụng một GPU T4 cho GPU classifier.

Ở peak 500 ảnh/s, GPU chỉ sử dụng khoảng 4,24% năng lực throughput benchmark.

Điều này cho thấy GPU còn nhiều headroom và chưa cần bổ sung GPU chỉ để đáp ứng tải hiện tại.

### 5.3. GPU Time-Slicing

Sử dụng NVIDIA GPU Time-Slicing để nhiều workload có thể chia sẻ thời gian sử dụng một GPU vật lý.

Lý do:
- GPU classifier chỉ sử dụng khoảng 4,24% năng lực throughput benchmark ở peak.
- Một GPU T4 còn nhiều tài nguyên chưa được khai thác.
- Việc chia sẻ GPU giúp tận dụng tài nguyên tốt hơn thay vì để GPU nhàn rỗi.

Time-slicing không tạo thêm năng lực tính toán vật lý. Nếu nhiều workload đồng thời sử dụng GPU, throughput và latency của từng workload có thể suy giảm.

Do đó, cần giám sát GPU utilization, GPU memory và inference latency.

### 5.4. Chia sẻ GPU giữa các team và Kueue quota

Trong môi trường nhiều team, GPU được quản lý như một tài nguyên dùng chung.

Sử dụng Kueue để quản lý quota và điều phối workload.

Mô hình tổ chức:

- Mỗi team có một LocalQueue để gửi workload.
- ClusterQueue quản lý quota tài nguyên GPU chung.
- ResourceFlavor đại diện cho loại GPU, trong trường hợp này là Tesla T4.
- Workload được cấp tài nguyên theo quota và chính sách scheduling.
- Có thể cấu hình borrowing để team có nhu cầu cao tạm thời sử dụng phần quota chưa được team khác dùng.

Đối với LogiX-VN:
- Cần ưu tiên tài nguyên cho GPU classifier vì đây là workload phục vụ xử lý ảnh trực tuyến.
- Các workload training hoặc batch processing có thể sử dụng phần GPU capacity còn dư.
- Cần giới hạn workload chia sẻ để tránh ảnh hưởng SLO của dịch vụ phân loại.

Kueue quản lý quyền sử dụng tài nguyên và lịch chạy workload; NVIDIA Time-Slicing thực hiện chia sẻ thời gian sử dụng GPU ở tầng thiết bị. Hai cơ chế này có vai trò khác nhau và cần được cấu hình phối hợp.

Quota cụ thể cần được xác định theo tổng số GPU vật lý và chính sách phân bổ của cluster, không mặc định rằng một GPU T4 có thể cung cấp thêm một GPU vật lý cho mỗi team.

---

## 6. Kubernetes Manifest

Thiết kế sử dụng ba manifest thực tế trong thư mục `manifests/`:

```text
manifests/
├── ingest-preprocess.yaml
├── gpu-classifier.yaml
└── gpu-classifier-scaler.yaml
```

### 6.1. ingest-preprocess.yaml

Định nghĩa Deployment cho tầng CPU ingest-preprocess.

Vai trò:
- Tiếp nhận ảnh.
- Decode và đóng gói dữ liệu.
- Chuyển dữ liệu vào queue.
- Cung cấp endpoint phục vụ các thành phần tiếp theo.

Cấu hình tài nguyên:
- 2 vCPU.
- Peak replicas: 1.
- Minimum replicas: 1.

Manifest đã cấu hình startup probe và readiness probe để Kubernetes xác định trạng thái khởi động và khả năng nhận traffic của pod.

### 6.2. gpu-classifier.yaml

Định nghĩa Deployment cho tầng GPU classifier.

Vai trò:
- Tiếp nhận dữ liệu ảnh từ queue.
- Resize ảnh trên GPU.
- Gom batch và chạy ResNet-18 inference.
- Trả kết quả phân loại.

Cấu hình chính:
- NVIDIA Tesla T4.
- 1 GPU.
- Batch size tối đa: 256.
- `MAX_BATCH_WAIT_MS=20`.

Manifest đã có startup probe và readiness probe để kiểm tra trạng thái khởi động và khả năng phục vụ của GPU classifier.

### 6.3. gpu-classifier-scaler.yaml

Định nghĩa cơ chế autoscaling cho GPU classifier bằng KEDA.

Thay vì chỉ theo dõi CPU utilization, KEDA sử dụng queue depth làm tín hiệu scale.

Điều này phù hợp với kết quả benchmark S2:

| Policy | p95 queue wait |
|---|---:|
| Queue-based | 3 giây |
| CPU-based | 253 giây |

Queue-based scaling giúp hệ thống phản ứng với lượng công việc tồn đọng ngay cả khi CPU utilization vẫn thấp.

### 6.4. Vai trò của các cơ chế bảo vệ

| Cơ chế | Mục đích |
|---|---|
| Startup probe | Xác định pod đã khởi động thành công |
| Readiness probe | Chỉ nhận traffic khi pod sẵn sàng |
| KEDA | Autoscale dựa trên queue depth |
| Kueue | Quản lý quota và scheduling GPU |
| GPU Time-Slicing | Chia sẻ GPU giữa nhiều workload |

Các manifest trên là cấu hình thực tế của thiết kế. Việc quản lý quota dùng chung qua Kueue cần được cấu hình tại cluster-level, không đồng nghĩa ba file trên tự tạo ra toàn bộ hạ tầng GPU sharing.

---

## 7. Khi hệ thống gặp sự cố (Failure Modes)

### 7.1. Ảnh đầu vào không hợp lệ

**What:**

Ảnh kiện hàng bị mờ, thiếu sáng, che khuất hoặc sai định dạng khiến hệ thống không thể phân loại chính xác.

**Detect:**
- Kiểm tra định dạng và kích thước ảnh.
- Theo dõi độ sáng và độ sắc nét.
- Theo dõi tỷ lệ ảnh bị từ chối.
- Kiểm tra confidence score.

**Respond:**
- Không đưa ảnh lỗi vào inference.
- Yêu cầu thiết bị chụp lại.
- Chuyển ảnh không đủ điều kiện phân loại sang hàng đợi kiểm tra thủ công.

### 7.2. GPU classifier bị lỗi

**What:**

GPU T4 gặp sự cố, GPU memory không đủ hoặc pod classifier bị crash.

Với `replicas_min: 1`, hệ thống hiện tại chỉ có một GPU classifier replica tối thiểu. Đây là Single Point of Failure (SPOF).

Nếu GPU gặp sự cố, hệ thống có thể tạm thời mất khả năng phân loại ảnh tự động cho đến khi pod được khôi phục hoặc GPU node hoạt động trở lại.

**Detect:**
- Theo dõi pod status.
- Theo dõi startup và readiness probe.
- Theo dõi GPU health và GPU memory.
- Theo dõi queue depth và queue waiting time.

**Respond:**
- Kubernetes restart pod khi phát hiện lỗi container.
- Giữ ảnh trong durable queue để tránh thất thoát.
- Cảnh báo đội vận hành khi GPU node không hoạt động.
- Chuyển các kiện hàng chưa phân loại sang quy trình xử lý thủ công trong thời gian khắc phục.
- Khởi động lại classifier trên GPU node hoạt động khi có tài nguyên thay thế.

**Hạn chế và hướng cải thiện:**

Một replica không bảo đảm high availability. Nếu yêu cầu tính sẵn sàng cao hơn, cần tăng `replicas_min` lên 2 và bố trí hai GPU trên các node khác nhau.

Phương án này tăng khả năng chịu lỗi nhưng làm tăng chi phí GPU và cần cập nhật lại sizing cũng như cost model.

### 7.3. Mất kết nối mạng giữa trạm và hệ thống trung tâm

**What:**

Kết nối mạng không ổn định khiến ảnh không thể được gửi đến API hoặc queue.

**Detect:**
- Theo dõi heartbeat của từng trạm.
- Theo dõi request timeout.
- Theo dõi tỷ lệ upload thất bại.

**Respond:**
- Lưu ảnh tạm thời tại trạm.
- Retry với exponential backoff.
- Sử dụng request ID để tránh xử lý trùng.
- Đồng bộ ảnh khi kết nối phục hồi.

### 7.4. Mô hình phân loại sai

**What:**

Bao bì mới hoặc điều kiện chụp ảnh khác biệt khiến mô hình dự đoán sai nhóm kiện hàng.

**Detect:**
- Theo dõi confidence score.
- Theo dõi tỷ lệ dự đoán không chắc chắn.
- So sánh dự đoán với kết quả kiểm tra thủ công.
- Theo dõi sự thay đổi phân phối dữ liệu đầu vào.

**Respond:**
- Chuyển ảnh confidence thấp sang human-in-the-loop.
- Thu thập dữ liệu thực tế đã được xác nhận.
- Cập nhật training dataset.
- Đánh giá lại mô hình trước khi triển khai phiên bản mới.

---

## 8. Chi phí và một phương án rẻ hơn

### 8.1. Chi phí cấu hình hiện tại

Giả định giá thuê GPU Tesla T4 on-demand là 0,35 USD/giờ.

| Thông số | Giá trị |
|---|---:|
| GPU replicas | 1 |
| GPU hourly cost | $0,35 |
| GPU hours/day | 24 |
| Daily GPU cost | $8,40 |
| Monthly GPU cost (30 ngày) | $252 |

Chi phí mỗi 1.000 ảnh, sử dụng tải trung bình 167 ảnh/s:

`(24 × 0,35) / (167 × 86400) × 1000`

`≈ $0,00058 / 1.000 ảnh`

Đây là chi phí GPU, chưa bao gồm CPU, storage, network, queue, monitoring và chi phí quản lý cluster.

### 8.2. Phương án rẻ hơn: chia sẻ GPU giữa nhiều team

Thay vì cấp riêng một GPU T4 cho LogiX-VN, có thể sử dụng GPU pool dùng chung.

Cơ chế:
- Nhiều team sử dụng chung GPU thông qua NVIDIA Time-Slicing.
- Kueue quản lý quota và scheduling.
- LogiX-VN được ưu tiên tài nguyên cho workload inference trực tuyến.
- Các workload training hoặc batch processing sử dụng phần tài nguyên còn dư.

Ưu điểm:
- Tăng mức độ khai thác GPU.
- Giảm tình trạng GPU nhàn rỗi.
- Chia sẻ chi phí hạ tầng giữa nhiều team.
- Không cần cấp riêng một GPU vật lý cho từng workload nhỏ.

Nhược điểm:
- Các workload có thể tranh chấp GPU.
- Inference latency có thể tăng khi GPU bị sử dụng đồng thời.
- Time-slicing không bảo đảm memory isolation.
- Cần chính sách quota và ưu tiên rõ ràng.

Phương án này giúp giảm chi phí phân bổ cho từng team, nhưng không nhất thiết làm giảm tổng hóa đơn thuê GPU của toàn cluster.

### 8.3. Kết luận về chi phí

Giữ một GPU T4 là cấu hình phù hợp với benchmark hiện tại.

Tuy nhiên, GPU chỉ sử dụng khoảng 4,24% năng lực throughput benchmark ở peak. Do đó, chia sẻ GPU qua Time-Slicing và Kueue là phương án đáng cân nhắc để tận dụng tài nguyên và giảm chi phí phân bổ.

Không nên chuyển sang CPU-only chỉ dựa trên kết quả S2, vì S2 đo chính sách autoscaling chứ không so sánh trực tiếp tốc độ CPU inference và GPU inference. Muốn đánh giá phương án CPU-only cần benchmark inference trên CPU với cùng mô hình, dữ liệu và điều kiện tải.

**Kết luận cuối cùng:** LogiX-VN sử dụng kiến trúc tách biệt CPU preprocessing và GPU inference, autoscaling dựa trên queue depth, GPU Time-Slicing để chia sẻ tài nguyên và Kueue để quản lý quota. Thiết kế ưu tiên throughput, khả năng mở rộng và tối ưu chi phí, đồng thời cần tiếp tục kiểm chứng SLO p95 200 ms trong điều kiện tải thực tế.