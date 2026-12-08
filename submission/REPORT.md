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

Mỗi token lưu một vector K và một vector V cho mỗi KV head ở mỗi layer. Nhóm tính `bytes/token = 2 × số layer × số KV head × head_dim × bytes/phần tử`. Dung lượng KV tính bằng `bytes/token × số ô cache ÷ 2^20` MiB.

| Config | Số layer | Số KV head | `head_dim` | KV `f16` (B/token) |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 |

Nhóm đo trên `Qwen3-8B-Q4_K_M.gguf` với `llama-server` build b12977, `-c 4096` và `-np 1`. Với `f16`, mỗi phần tử dùng 2 byte. Với `q8_0`, một block 32 phần tử dùng 32 byte cho các giá trị và thêm 2 byte cho hệ số scale, nên Qwen3-8B dùng `2 × 36 × 8 × 128 × (34/32) = 78.336` B/token. [Kết quả đo](../results/kv.json)

| Kiểu KV | Tính từ config (MiB) | Server báo (MiB) | Độ lệch |
|---|---:|---:|---:|
| `f16` | 576,00 | 576,00 | 0,00% |
| `q8_0` | 306,00 | 306,00 | 0,00% |

Log cấp phát thực tế ghi 4.096 ô cho cả hai lượt. Hai phép tính khớp số server báo ở cùng số ô và kiểu lưu K/V. Đổi kiểu KV từ `f16` sang `q8_0` giảm 270 MiB, tương đương 46,9% ở context này.

```bash
python steps/1_kv.py \
  --model models/Qwen3-8B-Q4_K_M.gguf \
  --config data/configs/Qwen3-8B.json \
  --ctx 4096 \
  --cache-types f16 q8_0
```

Đoạn Python dưới đây tính lại số byte mỗi token và dung lượng KV lý thuyết cho Qwen3-8B bằng các hàm trong `servekit`.

```python
from servekit.kv import kv_bytes_per_token, kv_mib, load_config

config = load_config("data/configs/Qwen3-8B.json")
for cache_type in ("f16", "q8_0"):
    bytes_per_token = kv_bytes_per_token(config, cache_type)
    total_mib = kv_mib(config, 4096, cache_type)
    print(f"{cache_type}: {bytes_per_token:.0f} B/token, {total_mib:.2f} MiB")
```

## 2 · Thứ tự prompt

**Dự đoán trước khi đo**

- **A (`--cache-reuse 0`).** Nhóm dự đoán A có TTFT trung vị thấp nhất sau warm-up. Khối system và tool schema đứng đầu và giữ nguyên giữa các lượt, nên `cache_n` sẽ cao và `prompt_n` sẽ thấp.
- **B (`--cache-reuse 0`).** Nhóm dự đoán B có TTFT trung vị cao hơn A. Giờ thay đổi ở đầu prompt làm đoạn đầu giống nhau ngắn đi, nên `cache_n` sẽ thấp hơn và `prompt_n` sẽ cao hơn.
- **B (`--cache-reuse 256`).** Nhóm dự đoán TTFT trung vị, `cache_n` và `prompt_n` gần với B ở mức reuse 0. Phần giờ ở đầu vẫn thay đổi mỗi lượt, nên khối cố định sau đó có thể vẫn phải tính lại.

**Cách đo**

Nhóm đo ngày 08/12/2026 với `Qwen3-8B-Q4_K_M.gguf` trên `llama-server` build b12977, dùng một slot, context 8.192 token và tối đa 8 token đầu ra mỗi lượt. Nhóm giữ cùng thứ tự câu hỏi, đặt `temperature=0` và bật prompt cache cho cả ba biến thể. Mỗi biến thể chạy trên một tiến trình server riêng, gồm một lượt warm-up và 20 lượt lấy số liệu.

```bash
python -u steps/2_prompt_order.py \
  --model models/Qwen3-8B-Q4_K_M.gguf \
  --turns 20 --variants A:0 B:0 B:256 --n-predict 8
```

**Kết quả và đối chiếu**

| Biến thể | Số lượt | TTFT trung vị (ms) | `cache_n` trung vị (token) | `prompt_n` trung vị (token) |
|---|---:|---:|---:|---:|
| `A:0` | 20 | 165 | 2990 | 42,5 |
| `B:0` | 20 | 6563 | 14 | 3018,5 |
| `B:256` | 20 | 6763 | 14 | 3018,5 |

Đúng như nhóm dự đoán, A trả token đầu tiên sớm hơn. TTFT trung vị của `B:0` gấp khoảng 39,9 lần `A:0`. Khi khối system và tool schema giữ nguyên ở đầu, A lấy lại được khoảng 2.990 token từ cache và chỉ tính lại 42,5 token ở trung vị. Khi giờ đứng đầu và thay đổi mỗi lượt, B chỉ lấy lại được 14 token và phải tính lại gần như toàn bộ prompt.

Với bố cục B, tăng `--cache-reuse` từ 0 lên 256 vẫn cho cùng hai trung vị `cache_n` và `prompt_n`. Kết quả phù hợp với dự đoán của nhóm. Trên build b12977, cơ chế dịch KV có thể bỏ qua token thừa đã lưu trong cache, còn token giờ mới vẫn đứng đầu prompt B và chặn khớp phần cố định phía sau. TTFT trung vị của `B:256` cao hơn `B:0` khoảng 200 ms (3,0%) trong lần đo này. Nhóm chạy một đợt cho mỗi biến thể, nên mức chênh đó chỉ mô tả lần đo này.

![TTFT theo lượt](../results/prompt_order.svg)

Đoạn Python dưới đây tính lại các trung vị từ [dữ liệu từng lượt](../results/prompt_order.json).

```python
import json
from pathlib import Path
from statistics import median

result = json.loads(Path("results/prompt_order.json").read_text(encoding="utf-8"))
for run in result["runs"]:
    turns = run["turns"]
    ttft_ms = 1000 * median(turn["ttft_s"] for turn in turns)
    cached = median(turn["cache_n"] for turn in turns)
    computed = median(turn["prompt_n"] for turn in turns)
    variant = f"{run['layout']}:{run['cache_reuse']}"
    print(f"{variant} | {len(turns)} lượt | {ttft_ms:.0f} ms | cache_n={cached:g} | prompt_n={computed:g}")
```

## 3 · Quant ladder và gate

Nhóm chốt ba điều kiện trước khi đo. Mean KLD phải ≤ 0,05, tỷ lệ trùng top-1 phải ≥ 90% và điểm tiếng Việt được giảm tối đa 5 điểm phần trăm so với Q8_0. Với 30 câu, ngưỡng 5 điểm phần trăm tương ứng với mức giảm tối đa một câu đúng. Nhóm dùng hai ngưỡng KLD và top-1 để giới hạn mức thay đổi trong dự đoán token sau khi quant. [Ngưỡng gate](gate.json)

**Cách đo**

Nhóm đo Q4_K_M và Q8_0 trên Apple M1 Max với llama.cpp b12977. `llama-bench` chạy 3 lần mỗi bản. `pp512` đo tốc độ xử lý prompt 512 token, còn `tg128` đo tốc độ sinh 128 token. Hai tốc độ được ghi theo trung bình ± độ lệch chuẩn.

Ở cửa 1, nhóm so cả hai bản với cùng logits BF16 trên 8 chunk × 512 token. Cột PPL ghi tỷ lệ `PPL(quant) / PPL(BF16)`. Ở cửa 3, nhóm chấm cùng 30 câu LogiX tiếng Việt với `temperature=0` và tối đa 32 token đầu ra. Mức giảm tính bằng điểm Q8_0 trừ điểm bản đang xét, theo điểm phần trăm.

```bash
python -u steps/3_quant.py \
  --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf \
  --kld-base models/Qwen3-8B-base.kld \
  --ctx 512 --chunks 8 --repeats 3 \
  --reference models/Qwen3-8B-Q8_0.gguf
```

**Kết quả và nhận xét**

| Bản quant | Kích thước (GiB) | `pp512` (token/s) | `tg128` (token/s) | Mean KLD | Top-1 trùng | PPL quant/BF16 | Điểm tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-8B-Q4_K_M.gguf` | 4,68 | 512,0 ± 2,5 | 46,7 ± 0,7 | 0,012082 | 91,422% | 1,010968 | 24/30 (80%) | Qua |
| `Qwen3-8B-Q8_0.gguf` | 8,11 | 564,2 ± 17,3 | 37,6 ± 1,0 | 0,000197 | 98,725% | 1,001531 | 24/30 (80%) | Qua |

Cả hai bản qua cửa 1. Q8_0 có KLD thấp hơn, tỷ lệ trùng top-1 cao hơn và tỷ lệ PPL gần 1 hơn. Ở cửa 3, hai bản trả lời đúng cùng 24 câu, nên Q4_K_M giảm 0 điểm phần trăm so với Q8_0. Kết quả này phản ánh bộ 30 câu LogiX đã đo.

So với Q8_0, Q4_K_M cho tốc độ decode cao hơn 24,2%, tốc độ prefill thấp hơn 9,2% và file nhỏ hơn 3,43 GiB. Nhóm chọn Q4_K_M để chạy sweep ở Task 4 vì bản này qua cả hai cửa, decode nhanh hơn và chiếm ít dung lượng hơn trên đĩa. [Số liệu gốc](../results/quant.json)

![Quant ladder](../results/quant.svg)

Đoạn Python dưới đây xuất lại các dòng của bảng từ kết quả đo.

```python
import json
from pathlib import Path


def decimal(value, places):
    return f"{value:.{places}f}".replace(".", ",")


result = json.loads(Path("results/quant.json").read_text(encoding="utf-8"))
for row in result["rows"]:
    kld = row["kld"]
    vi = row["vi"]
    columns = [
        f"`{row['model']}`",
        decimal(row["size_gib"], 2),
        f"{decimal(row['pp512_tok_s'], 1)} ± {decimal(row['pp512_std'], 1)}",
        f"{decimal(row['tg128_tok_s'], 1)} ± {decimal(row['tg128_std'], 1)}",
        decimal(kld["mean_kld"], 6),
        f"{decimal(kld['same_top_pct'], 3)}%",
        decimal(kld["ppl_ratio"], 6),
        f"{vi['correct']}/{vi['n']} ({decimal(vi['score_pct'], 0)}%)",
        "Qua" if row["gate"]["pass"] else "Trượt",
    ]
    print("| " + " | ".join(columns) + " |")
```

## 4 · Knee

Nhóm dùng ngưỡng TTFT p95 để xác định knee ở các mức tải ổn định. Goodput tính các request thành công đạt cả ngưỡng TTFT và ngưỡng ITL trung bình.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
