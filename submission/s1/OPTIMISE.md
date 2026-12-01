# S1 · Tối ưu pipeline trên một GPU

GPU: Tesla T4, Colab, 2 vCPU. Số liệu lấy từ `results/s1/bench_<tag>.json` và `results/s1/profile_<tag>_summary.json`. Mỗi tag là **một** thay đổi, cộng dồn lên tag trước, ứng với **một** commit. Tag được export: **`train-bs64`**, xem [results/s1.json](../../results/s1.json).

## Tổng hợp

| Tag | Commit | Train img/s | ×base | Infer img/s | ×base | p50 / p95 (ms) | Cold (s) | Agreement | Loss tail |
|---|---|---|---|---|---|---|---|---|---|
| baseline | `0e3f49c`* | 837 | 1.00 | 1911 | 1.00 | 3.31 / 3.80 | 0.18 | 1.000 | 1.923 |
| workers2 | `c76fbe4` | 885 | 1.06 | 1778 | 0.93 | 6.47 / 12.01 | 0.40 | 1.000 | 1.873 |
| infer-bs256 | `3cb8a05` | 851 | 1.02 | 2835 | 1.48 | 23.09 / 24.40 | 0.56 | 1.000 | 1.845 |
| gpu-preproc | `eff0a20` | 1011 | 1.21 | 5721 | 2.99 | 25.44 / 25.77 | 0.43 | 0.995 | 1.842 |
| amp | `720b65a` | 902 | 1.08 | 12008 | 6.28 | 9.13 / 12.55 | 0.33 | 0.997 | 1.905 |
| no-item | `d48dad1` | 981 | 1.17 | 12140 | 6.35 | 9.42 / 12.60 | 0.31 | 0.997 | 1.905 |
| workers8 | `f99d2e9` | 958 | 1.15 | 5656 | 2.96 | 9.22 / 17.71 | 0.43 | 0.997 | 1.905 |
| **train-bs64** | `1c79a2d` | **3113** | **3.72** | **11791** | **6.17** | 9.14 / 14.74 | 0.30 | 0.997 | **1.706** |

\* Baseline chạy trên `pipeline.py` gốc (sha `39106c29…`, giống nhau ở `0e3f49c` và `e86c240`). p50/p95 là latency của **một batch**: batch 16 cho baseline và workers2, batch 256 từ infer-bs256 trở đi.

**Độ nhiễu đo:** chạy cùng một code baseline nhiều lần trên Colab cho train từ 757 đến 849 img/s và infer từ 1496 đến 1936 img/s, tức dao động khoảng ±20%. Vì vậy mình chỉ kết luận một thay đổi "có tác dụng" khi chênh lệch vượt rõ mức này.

## Chẩn đoán trước khi sửa (baseline)

- Profile `baseline`: **chờ dữ liệu 5.8 ms**, **move+compute 17.0 ms** mỗi step (median). Data chiếm khoảng 25% thời gian một step.
- Bảng profiler, 35 step: CPU tốn **khoảng 23.7 ms mỗi step**, còn GPU chỉ bận **khoảng 6.9 ms mỗi step**. GPU đứng chờ khoảng 70% thời gian. Với batch 16, mỗi kernel làm rất ít việc, nên chi phí Python, autograd và việc phát kernel (launch) trên CPU lớn hơn thời gian tính.
- Kernel GEMM là `volta_sgemm_64x64_nt`, tức fp32, chưa dùng tensor core.
- Infer: p50 = 3.31 ms cho 16 ảnh, nên riêng GPU có thể đạt khoảng 4800 img/s, nhưng thực tế chỉ được 1911 img/s. Phần lớn thời gian nằm ngoài GPU, ở bước PIL resize từng ảnh trên một luồng (`NUM_WORKERS=0`).

**Kết luận:** train bị chặn bởi **overhead CPU/launch** (vì batch nhỏ) và một phần bởi data. Infer bị chặn bởi **data loading** trên CPU.

## Từng lượt

### 1. `workers2`: 2 worker cho DataLoader, `pin_memory`, `non_blocking`
- **Nút thắt:** chờ dữ liệu 5.8 ms mỗi step, do một luồng vừa phải chuẩn bị ảnh vừa phải train.
- **Thay đổi:** `NUM_WORKERS=2` (Colab có 2 vCPU), `pin_memory=True`, `.to(device, non_blocking=True)`.
- **Trước → sau:** chờ dữ liệu **5.8 → 0.2 ms** mỗi step (profile `workers2`). Train 837 → 885 img/s (1.06×). Infer 1911 → 1778 img/s (0.93×), p95 3.8 → 12.0 ms.
- **Vì sao:** thay đổi này **không giúp gì đáng kể**. Chờ dữ liệu gần như biến mất, nhưng train chỉ nhanh hơn 6%, nằm trong mức nhiễu, vì data chưa bao giờ là nút thắt chính: step vẫn bị giới hạn bởi khoảng 17–22 ms tính toán và launch overhead. Với infer, 2 worker giành 2 vCPU với luồng chính đang phát kernel. Batch đến không đều, nên p95 tăng vọt và throughput không tăng. Bài học: xóa được thời gian chờ không đồng nghĩa với tăng throughput, nếu thời gian chờ đó không nằm trên đường găng.

### 2. `infer-bs256`: batch inference 16 → 256
- **Nút thắt:** batch infer 16 chỉ dùng một phần rất nhỏ của GPU 16 GB, nên chi phí cố định mỗi batch (launch kernel, đồng bộ) lặp lại 625 lần.
- **Thay đổi:** `INFER_BATCH = 256`.
- **Trước → sau:** infer 1778 → 2835 img/s (×1.59 so với lượt trước). p50 của mỗi batch 6.5 → 23.1 ms, p95 12.0 → 24.4 ms. Train không đổi (851 img/s), đúng như dự kiến.
- **Vì sao:** chi phí cố định được chia cho nhiều ảnh hơn. Cái giá là **latency của một yêu cầu tăng** vì phải chờ cả batch 256. Đây là đánh đổi throughput ↔ latency. Throughput vẫn còn thấp so với khả năng của GPU, vì PIL resize vẫn chạy trên CPU.

### 3. `gpu-preproc`: gửi uint8 32×32, resize và normalize trên GPU
- **Nút thắt:** CPU làm PIL resize 32→64, `ToTensor` và `Normalize` cho từng ảnh, rồi gửi float32 64×64 qua PCIe. Lượng dữ liệu đó lớn gấp 16 lần mức cần thiết (gấp 4 vì float32 thay cho uint8, gấp 4 nữa vì 64×64 thay cho 32×32).
- **Thay đổi:** `Dataset` chỉ trả về tensor uint8 CHW 32×32. Hàm `preprocess()` chạy trên GPU: `x/255`, `F.interpolate(bilinear, align_corners=False)`, normalize. Hàm này được gọi trong cả `train_one_epoch` và `infer_step`.
- **Trước → sau:** train 851 → 1011 img/s (×1.19). Infer 2835 → 5721 img/s (×2.02). Agreement 1.000 → 0.995.
- **Vì sao:** CPU, vốn là tài nguyên khan hiếm nhất với 2 vCPU, không còn phải xử lý từng ảnh. PCIe chỉ phải truyền 1/16 lượng dữ liệu. Agreement giảm nhẹ vì PIL làm tròn về uint8 sau khi resize, còn GPU giữ nguyên float. Mình đã kiểm tra trên CPU: sai lệch lớn nhất bằng 0.016, đúng một bước lượng tử 1/255/std, vẫn trên ngưỡng 0.98.
- **Ghi chú profile:** `python run.py s1 profile --tag gpu-preproc` **bị lỗi** `Input type (torch.cuda.ByteTensor) and weight type (torch.cuda.FloatTensor)`. Vòng profile trong `bench.py` (file bị khóa) đưa thẳng output của loader vào model fp32 mà không gọi `infer_step`/`train_one_epoch`. Vì vậy tag này không có profile summary hợp lệ. Bench chính vẫn chạy và đạt agreement 0.995.

### 4. `amp`: fp16 autocast + GradScaler cho train, `model.half()` cho infer
- **Nút thắt:** kernel `volta_sgemm` chạy fp32, nên tensor core fp16 của T4 không được dùng.
- **Thay đổi:** train dùng `torch.autocast("cuda", float16)` + `GradScaler`. Infer dùng `model.half()` và cast input sang `half`.
- **Trước → sau:** infer 5721 → **12008 img/s (×2.10)**, p50 25.4 → 9.1 ms, agreement 0.997. **Train 1011 → 902 img/s (×0.89, chậm đi).**
- **Vì sao:** thay đổi này **có hiệu quả với infer nhưng không giúp gì với train**.
  - Với infer ở batch 256, GPU thực sự là nút thắt, nên tensor core fp16 giúp rõ rệt.
  - Với train ở batch 16, chẩn đoán ban đầu cho thấy GPU chỉ bận khoảng 30% thời gian, phần còn lại là CPU phát kernel. Tăng tốc tính toán không rút ngắn được đường găng. Autocast còn thêm các phép cast và kernel, GradScaler thêm bước `unscale`/kiểm tra inf mỗi step, nên CPU có thêm việc. Lượt này giữ lại vì nó cần cho infer.

### 5. `no-item`: bỏ `.item()` ở mỗi step
- **Nút thắt:** `loss.item()` ở mỗi step buộc CPU chờ GPU tính xong (đồng bộ ẩn). Vì vậy CPU không thể xếp trước các kernel của step tiếp theo, đúng lúc train đang bị giới hạn bởi CPU.
- **Thay đổi:** giữ `loss.detach()` trên GPU, chỉ đồng bộ khi in log (mỗi 100 step) và một lần ở cuối epoch (`torch.stack(losses).tolist()`).
- **Trước → sau:** train 902 → 981 img/s (×1.09). Infer không đổi (12140 img/s). Loss từng step **giống hệt** `amp` (loss tail 1.905), chứng tỏ kết quả số không thay đổi.
- **Vì sao:** khi bỏ đồng bộ ở mỗi step, CPU có thể chạy trước GPU và phát kernel của step sau trong lúc GPU còn đang tính step trước. Chi phí launch được che bớt. Tag này từng được export trước khi có `train-bs64`.

### 6. `workers8`: 8 worker DataLoader trên 2 vCPU (thử nghiệm phủ định)
- **Giả thuyết kiểm tra:** thêm worker thì nhanh hơn?
- **Thay đổi:** `NUM_WORKERS = 8`.
- **Trước → sau:** train 981 → 958 img/s (nằm trong mức nhiễu). **Infer 12140 → 5656 img/s (×0.47)**, p95 12.6 → 17.7 ms. PyTorch còn cảnh báo *"suggested max number of worker in current system is 2"*.
- **Vì sao:** thay đổi này **có hại**. Sau `gpu-preproc`, mỗi worker chỉ còn việc cắt mảng uint8, rất rẻ, nên không có gì để song song hóa thêm. Tám tiến trình trên 2 vCPU chỉ giành CPU với luồng chính, mà luồng chính là thứ phát kernel và đang là nút thắt. Thêm vào đó là chi phí spawn và chuyển đổi ngữ cảnh. Commit `b158cf3` đã revert lượt này, đưa `main` về đúng code `no-item`.

### 7. `train-bs64`: batch train 16 → 64
- **Nút thắt:** <!-- TODO: tự viết, dựa vào chẩn đoán baseline (CPU ~23.7 ms/step, GPU bận ~6.9 ms/step) -->
- **Thay đổi:** `BATCH_SIZE = 64`, các tham số khác giữ nguyên (lr 0.05). Số step mỗi epoch giảm từ 625 xuống 157. Lượt này nằm sau commit revert `b158cf3`, nên được so với `no-item`.
- **Trước → sau:** train 981 → **3113 img/s** (×3.17; 3.72× so với baseline). Loss tail 1.905 → **1.706** (baseline 1.923). Infer 12140 → 11791 img/s: code infer không đổi, chênh lệch này là nhiễu. Agreement 0.997.
- **Vì sao:** <!-- TODO: tự viết -->

## Tổng kết

- Tag export: `train-bs64`. Train **3.72×** (837 → 3113 img/s), infer **6.17×** (1911 → 11791 img/s), agreement 0.997, loss tail 1.706, thấp hơn baseline 1.923.
- Các thay đổi **không giúp gì**:
  - `workers2`: xóa được thời gian chờ dữ liệu nhưng train không nhanh hơn.
  - `amp` với train: tính nhanh hơn nhưng train chậm đi, vì GPU vốn đang rảnh.
  - `workers8`: infer giảm một nửa.
- **Nếu chỉ được sửa một thứ:** chuyển tiền xử lý sang GPU (`gpu-preproc`). Đây là thay đổi đơn lẻ giúp cả train lẫn infer, và nó xử lý đúng nút thắt mà profile baseline chỉ ra (CPU quá tải với 2 vCPU).
- **Hướng còn lại cho train:** <!-- TODO: tự viết, sau khi đã thử `train-bs64` -->
- **Cold start** của tag export là **0.30 s**, gồm: dựng model và load weights, `.to(device)` + `.half()`, khởi tạo DataLoader và worker, rồi batch đầu tiên (khởi tạo cuDNN/cuBLAS handle). Con số này là đầu vào cho S2/S3.
