# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: [điền tên, 1–3 người] · Máy: Apple M1 Max, RAM 64 GB, macOS 15.8.3 (arm64) · Engine: llama.cpp 1.1.1, build b12977 (`1579b0254`)
Model: Qwen3-8B · Ngày đo quant: 08/12/2026

## Chuẩn bị môi trường và model

Nhóm dùng Python 3.12.16 và chọn tier `16gb` theo đề để tải hai bản GGUF `Qwen3-8B-Q4_K_M` và `Qwen3-8B-Q8_0` từ Qwen. Nhóm dùng checkpoint `Qwen3-8B-BF16.gguf` của Unsloth để tự tạo file đối chứng `models/Qwen3-8B-base.kld` từ `data/logix/kld_text.txt`, với context 512 token và 8 chunk. File thu được khoảng 620 MB. Cả hai bản quant được so với cùng file này. [Qwen3-8B GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/main) · [Checkpoint BF16](https://huggingface.co/unsloth/Qwen3-8B-GGUF/blob/main/Qwen3-8B-BF16.gguf)

```bash
llama-server --version
python tools/get_models.py --tier 16gb
# Đầu vào là checkpoint BF16 đã tải vào models/.
llama-perplexity \
  -m models/Qwen3-8B-BF16.gguf \
  -f data/logix/kld_text.txt \
  -c 512 --chunks 8 \
  --kl-divergence-base models/Qwen3-8B-base.kld
```

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2,0 s · ITL ≤ 100 ms | Mặc định của lab |

## 1 · KV calculator

[điền: bytes/token của ba config, công thức đã dùng, và so sánh với số llama-server báo ở cùng -c. Lệch bao nhiêu, vì sao.]

## 2 · Thứ tự prompt

**Dự đoán trước khi đo**

- **A (`--cache-reuse 0`).** Nhóm dự đoán A có TTFT trung vị thấp nhất sau warm-up. Khối system và tool schema đứng đầu và giữ nguyên giữa các lượt, nên `cache_n` sẽ cao và `prompt_n` sẽ thấp.
- **B (`--cache-reuse 0`).** Nhóm dự đoán B có TTFT trung vị cao hơn A. Giờ thay đổi ở đầu prompt làm đoạn đầu giống nhau ngắn đi, nên `cache_n` sẽ thấp hơn và `prompt_n` sẽ cao hơn.
- **B (`--cache-reuse 256`).** Nhóm dự đoán TTFT trung vị, `cache_n` và `prompt_n` gần với B ở mức reuse 0. Phần giờ ở đầu vẫn thay đổi mỗi lượt, nên khối cố định sau đó có thể vẫn phải tính lại.

[điền TTFT, `cache_n` và `prompt_n` trung vị của cả ba biến thể sau khi đo, rồi đối chiếu với dự đoán]

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Nhóm chốt trong `submission/gate.json` trước khi đo ba điều kiện qua gate gồm mean KLD ≤ 0,05, tỷ lệ trùng top-1 ≥ 90% và điểm tiếng Việt giảm tối đa 5 điểm phần trăm so với bản tham chiếu.

Nhóm ưu tiên giữ độ chính xác cho các câu hỏi vận hành. Trên bộ 30 câu tiếng Việt, mức giảm 5 điểm phần trăm cho phép mất tối đa một câu đúng so với bản tham chiếu. Hai ngưỡng KLD và top-1 giúp giới hạn sai lệch trong dự đoán token sau khi quant.

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

Nhóm dùng ngưỡng TTFT p95 để xác định knee ở các mức tải ổn định. Goodput tính các request thành công đạt cả ngưỡng TTFT và ngưỡng ITL trung bình.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
