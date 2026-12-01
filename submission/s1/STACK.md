# S1 · Stack phần cứng → framework

Máy đo: Google Colab, runtime T4 (nguồn: [results/env.json](../../results/env.json)).

```
┌──────────────────────────────────────────────────────────────┐
│ Ứng dụng      lab/s1/pipeline.py (ResNet-18, train + infer)  │
├──────────────────────────────────────────────────────────────┤
│ Framework     PyTorch 2.14.1+cu130 · torchvision             │
│               Python 3.13.16                                 │
├──────────────────────────────────────────────────────────────┤
│ Thư viện GPU  cuDNN 9.28.0 (92800) · cuBLAS                  │
│               (đóng gói trong wheel PyTorch)                 │
├──────────────────────────────────────────────────────────────┤
│ CUDA runtime  13.0 (libcudart đi kèm wheel "+cu130")         │
├──────────────────────────────────────────────────────────────┤
│ Driver        NVIDIA 580.82.07 (kernel module + libcuda,     │
│               do máy chủ cài; nhánh 580 hỗ trợ CUDA ≤ 13.0)  │
├──────────────────────────────────────────────────────────────┤
│ OS            Linux 6.6 x86_64 · 2 vCPU                      │
├──────────────────────────────────────────────────────────────┤
│ Phần cứng     Tesla T4 · Turing · compute capability 7.5     │
│               (sm_75) · 15360 MiB · tensor core fp16,        │
│               không có tensor core bf16                      │
└──────────────────────────────────────────────────────────────┘
```

Wheel PyTorch tự mang theo CUDA runtime, cuDNN và cuBLAS. Driver là phần duy nhất của stack CUDA nằm ngoài wheel: máy chủ cài nó cùng kernel module. Vì vậy hai tầng có thể lệch phiên bản là **driver** (máy) và **runtime** (wheel).

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: một wheel `+cu131` hoặc mới hơn chạy trên driver 580, vốn chỉ hỗ trợ tối đa CUDA 13.0.

- **Biểu hiện:** `torch.cuda.is_available()` trả về `False`, kèm cảnh báo *"The NVIDIA driver on your system is too old"*. Nếu gọi CUDA trực tiếp sẽ gặp `CUDA error: CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`).
- **Tầng:** ranh giới **CUDA runtime ↔ driver**. Runtime trong wheel cần một phiên bản driver API mà `libcuda` của driver cũ không có. GPU và code của mình không có lỗi.
- **Cách sửa:** cài wheel build cho CUDA cũ hơn, khớp với driver (ví dụ `+cu126`), hoặc nâng driver. Driver mới chạy được runtime cũ, chiều ngược lại thì không. Riêng trong cùng một major version, CUDA có cơ chế minor-version compatibility, nhưng cơ chế đó không vượt qua được ranh giới major.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4 (`sm_75`)

- **Biểu hiện:** import và `torch.cuda.is_available()` vẫn thành công, vì driver và runtime vẫn khớp nhau. Lỗi chỉ xuất hiện khi kernel đầu tiên được gọi: `CUDA error: no kernel image is available for execution on the device`. PyTorch còn cảnh báo GPU có capability `sm_75` không nằm trong danh sách kiến trúc mà bản build hỗ trợ.
- **Lý do:** mã máy SASS build cho `sm_90` (Hopper) chỉ chạy trên kiến trúc đó. PTX đi kèm (nếu có) chỉ JIT được **lên** kiến trúc mới hơn, không **xuống** kiến trúc cũ hơn được.
- **Tầng:** **mã kernel đã biên dịch** trong framework và thư viện, tức danh sách `TORCH_CUDA_ARCH_LIST` lúc build. Driver và phần cứng không có lỗi. Cách sửa là build lại với `sm_75` trong danh sách kiến trúc, hoặc dùng image đa kiến trúc chính thức.
