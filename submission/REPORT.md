# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: **Researcholic**

- Nguyễn Hữu An · `2A202604024`
- Trần Cảnh Hưng · `2A202603759`
- Bùi Ngọc Hùng · `2A202603770`

Máy: Apple M1 Max, RAM 64 GB, macOS 15.8.3 (arm64) · Engine: llama.cpp 1.1.1, build b12977 (`1579b0254`)
Model: Qwen3-8B · Ngày đo: 08/12/2026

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

Nhóm chọn `llama.cpp` build b12977, `Qwen3-8B-Q4_K_M.gguf` và `-np 4` cho workload có prefix chung. Q4_K_M qua cửa KLD và cửa tiếng Việt. Bản này trả lời đúng 24/30 câu, bằng Q8_0, và sinh token nhanh hơn 24,2% trong phép đo `tg128`.

Trong lượt đo khởi động và warm-up riêng ở mỗi mức tải, bốn slot có knee cao nhất trong ba cấu hình đã thử, **1,660 req/s**. Tại knee, TTFT p95 là **1,30 giây**, ITL p50/p95 là **55,8/63,5 ms** và goodput là **1,422 req/s**. Cả 20 request đạt hai ngưỡng TTFT và ITL. Ở mức tải kế tiếp 2,214 req/s, TTFT p95 lên 3,02 giây, vượt ngưỡng 2 giây.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-8B-Q4_K_M.gguf` | [quant.json](../results/quant.json) |
| Số slot (-np) | 4 | [sweep.json](../results/sweep.json) |
| Knee dưới SLO (req/s) | 1,660 | [sweep.json](../results/sweep.json) |
| Goodput tại knee (req/s) | 1,422 | [sweep.json](../results/sweep.json) |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2,0 s · ITL ≤ 100 ms | [sweep.json](../results/sweep.json) |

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

**Cách đo**

Ngày 08/12/2026, nhóm chạy `Qwen3-8B-Q4_K_M.gguf` với `llama-server` build b12977, dùng cùng tám mức tải cho `-np 1`, `-np 2` và `-np 4`. Ở từng mức tải, nhóm khởi động một tiến trình mới, warm-up hai đợt với số request đồng thời bằng số slot, rồi cho một request chạy riêng trước khi lấy số. Cách này đưa prefix chung vào cache của mọi slot và loại bỏ khả năng dùng lại nguyên prompt từ mức tải trước. Mỗi slot có 4.096 token context. Mọi lượt dùng bố cục A và sinh 32 token với `ignore_eos`.

Ở mỗi mức tải, nhóm gửi 20 request theo lịch Poisson open-loop, chuẩn hóa thời điểm đến cuối về `20 / rate`. Các request đến theo lịch ngay cả khi server còn đang xử lý request trước. Nhóm giữ seed 22, cùng bộ prompt và cùng dãy rate của lượt đo đầu. Các ngưỡng TTFT p95 ≤ 2,0 giây và ITL ≤ 100 ms đã được chốt ở commit `9b609b6` trước khi đo.

```bash
python -u steps/4_sweep.py \
  --model models/Qwen3-8B-Q4_K_M.gguf \
  --np 1 2 4 --rates 0.553 0.830 1.107 1.384 1.660 2.214 2.767 3.321 \
  --restart-per-rate --n 20 --n-predict 32 --prefix shared --seed 22 \
  --slo-ttft 2.0 --slo-itl 0.1 --timeout 30
```

Nhóm đọc knee theo chiều tăng của rate. Knee là mức cuối cùng trước khi TTFT p95 vượt 2,0 giây, có request lỗi hoặc script đánh dấu hàng chờ không ổn định. ITL p50/p95 lấy trên phân bố ITL trung bình của từng request. Goodput lấy số request thành công có TTFT ≤ 2,0 giây và ITL trung bình ≤ 100 ms chia cho toàn bộ thời gian đo, kể cả thời gian đợi các request cuối hoàn tất.

**Kết quả và nhận xét**

| Slot | Rate (req/s) | TTFT p95 (s) | ITL p50 / p95 (ms) | Goodput (req/s) | Ổn định | Lỗi | Mốc |
|---:|---:|---:|---:|---:|:---:|---:|:---:|
| 1 | 0,553 | 1,77 | 24,4 / 26,2 | 0,539 | Có | 0 | Knee |
| 1 | 0,830 | 2,15 | 24,2 / 26,0 | 0,707 | Có | 0 |  |
| 1 | 1,107 | 3,06 | 24,1 / 26,0 | 0,275 | Có | 0 |  |
| 1 | 1,384 | 4,94 | 24,2 / 25,6 | 0,293 | Không | 0 |  |
| 1 | 1,660 | 6,20 | 24,1 / 24,3 | 0,307 | Không | 0 |  |
| 1 | 2,214 | 8,92 | 24,4 / 24,4 | 0,258 | Không | 0 |  |
| 1 | 2,767 | 10,56 | 24,4 / 25,2 | 0,156 | Không | 0 |  |
| 1 | 3,321 | 11,69 | 24,4 / 26,8 | 0,156 | Không | 0 |  |
| 2 | 0,553 | 1,54 | 43,1 / 48,7 | 0,539 | Có | 0 |  |
| 2 | 0,830 | 1,95 | 48,1 / 56,2 | 0,753 | Có | 0 | Knee |
| 2 | 1,107 | 2,52 | 48,4 / 48,7 | 0,823 | Có | 0 |  |
| 2 | 1,384 | 3,99 | 48,4 / 48,7 | 0,463 | Có | 0 |  |
| 2 | 1,660 | 5,69 | 48,7 / 55,1 | 0,365 | Không | 0 |  |
| 2 | 2,214 | 8,41 | 50,4 / 54,8 | 0,316 | Không | 0 |  |
| 2 | 2,767 | 9,95 | 50,6 / 54,7 | 0,268 | Không | 0 |  |
| 2 | 3,321 | 11,20 | 51,2 / 54,4 | 0,214 | Không | 0 |  |
| 4 | 0,553 | 0,33 | 42,9 / 53,7 | 0,538 | Có | 0 |  |
| 4 | 0,830 | 0,46 | 44,1 / 53,6 | 0,792 | Có | 0 |  |
| 4 | 1,107 | 0,51 | 48,4 / 58,4 | 1,026 | Có | 0 |  |
| 4 | 1,384 | 0,73 | 54,5 / 75,2 | 1,241 | Có | 0 |  |
| 4 | 1,660 | 1,30 | 55,8 / 63,5 | 1,422 | Có | 0 | Knee |
| 4 | 2,214 | 3,02 | 62,2 / 76,9 | 0,940 | Có | 0 |  |
| 4 | 2,767 | 4,49 | 65,1 / 79,4 | 0,647 | Không | 0 |  |
| 4 | 3,321 | 6,17 | 68,4 / 87,5 | 0,493 | Không | 0 |  |

Knee lần lượt là 0,553, 0,830 và 1,660 req/s cho một, hai và bốn slot. Với bốn slot, ở mức 2,214 req/s, script vẫn đánh dấu hàng chờ ổn định nhưng TTFT p95 đã vượt 2 giây. Goodput giảm còn 0,940 req/s và chỉ 13/20 request đạt cả hai ngưỡng.

Ở cùng mức 0,830 req/s, TTFT p95 giảm từ 2,15 giây với một slot xuống 1,95 giây với hai slot và 0,46 giây với bốn slot. ITL p95 tương ứng là 26,0, 56,2 và 53,6 ms. Hai và bốn slot có ITL p95 khoảng gấp đôi một slot ở mức tải này. Bốn slot giữ được TTFT thấp hơn và làm tăng knee trong dãy tải đã đo.

![Knee](../results/sweep.svg)

**Đối chiếu với lượt đo ban đầu**

Ở lượt đầu, nhóm giữ một tiến trình cho mỗi cấu hình slot và gửi lại cùng 20 prompt ở các mức tải liên tiếp. Tại 2,214 req/s với `-np 4`, 16/20 request chỉ tính lại một token (`prompt_n = 1`). Cache đã giữ được gần như toàn bộ prompt, kể cả phần câu hỏi. Số liệu của lượt này nằm trong commit `e967f21` và có thể đọc bằng `git show e967f21:results/sweep.json`.

Ở lượt đối chứng, 0/20 request tại cùng điểm chỉ tính lại một token và `prompt_n` trung vị tăng từ 1 lên 44,5. TTFT p95 tăng từ 1,28 lên 3,02 giây, goodput giảm từ 1,782 xuống 0,940 req/s. Knee của bốn slot giảm từ 2,214 xuống 1,660 req/s, còn hai cấu hình kia giữ nguyên knee. Nhóm lấy lượt đối chứng làm căn cứ khuyến nghị cho workload dùng chung prefix nhưng có câu hỏi mới. Chênh lệch giữa hai lượt còn có thể chịu ảnh hưởng của biến thiên thời điểm đo trên laptop.

Đoạn Python dưới đây đọc [kết quả sweep](../results/sweep.json) và xuất các dòng của bảng. Dấu `Knee` lấy từ `knee_rate` của từng cấu hình slot.

```python
import json
from pathlib import Path


def decimal(value, places, scale=1):
    return "—" if value is None else f"{value * scale:.{places}f}".replace(".", ",")


result = json.loads(Path("results/sweep.json").read_text(encoding="utf-8"))
for curve in result["curves"]:
    for point in curve["points"]:
        itl = " / ".join(decimal(point[key], 1, 1_000) for key in ("itl_p50_s", "itl_p95_s"))
        columns = [
            str(curve["np"]),
            decimal(point["rate"], 3),
            decimal(point["ttft_p95_s"], 2),
            itl,
            decimal(point["goodput_rps"], 3),
            "Có" if point["stable"] else "Không",
            str(point["n_err"]),
            "Knee" if point["rate"] == curve["knee_rate"] else "",
        ]
        print("| " + " | ".join(columns) + " |")
```

## Giới hạn

Sweep đối chứng dùng 20 request cho mỗi mức tải với cùng seed 22. Khi cả 20 request thành công, TTFT p95 là giá trị lớn thứ hai, nên chỉ vài lượt chậm cũng có thể làm knee đổi sang mức tải kế bên. Knee là một điểm trên dãy rate đã thử. Các slot đã được warm-up với prefix chung và đầu ra cố định ở 32 token. Khi prefix thường xuyên thay đổi hoặc câu trả lời dài hơn, TTFT và goodput có thể khác.

Gate chỉ dựa trên 30 câu LogiX tiếng Việt và 8 đoạn văn bản KLD, mỗi đoạn 512 token. Nhóm chưa thử khả năng trả lời đúng ở context dài. Phép đo tải dùng Q4_K_M với `-np 1`, `-np 2` và `-np 4`. Nhóm chưa chạy sweep cho Q8_0, `-np 8` hoặc KV cache `q8_0`.

## Kiểm tra gói nộp

Nhóm dựng lại ba biểu đồ từ các JSON tương ứng và đối chiếu với `prompt_order.svg`, `quant.svg` và `sweep.svg`. Đoạn Python dưới đây kiểm tra ngưỡng gate, tên model và trích số từ đúng điểm knee của cấu hình khuyến nghị. Chạy từ thư mục gốc repo.

```python
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


model, slots = "Qwen3-8B-Q4_K_M.gguf", 4
gate = read_json("submission/gate.json")
quant = read_json("results/quant.json")
sweep = read_json("results/sweep.json")

if any(quant["gate_thresholds"].get(key) != value for key, value in gate.items()):
    raise SystemExit("Ngưỡng gate trong gói nộp khác ngưỡng đã dùng khi đo.")

if not sweep["load"]["restart_per_rate"] or any(
    [point["rate"] for point in curve["points"]] != sweep["rates"] for curve in sweep["curves"]
):
    raise SystemExit("Sweep đối chứng cần khởi động lại ở từng mức và dùng cùng dãy tải cho mọi cấu hình.")

row = next((r for r in quant["rows"] if r["model"] == model), None)
if row is None or row["gate"]["pass"] is not True or sweep["model"] != model:
    raise SystemExit("Cấu hình khuyến nghị cần qua gate và có kết quả sweep tương ứng.")

curve = next((c for c in sweep["curves"] if c["np"] == slots), None)
if curve is None or curve["knee_rate"] is None:
    raise SystemExit(f"Chưa có knee cho -np {slots}.")

point = next(p for p in curve["points"] if p["rate"] == curve["knee_rate"])
print(f"{model} | -np {slots} | Gate: qua | Tiếng Việt: {row['vi']['correct']}/{row['vi']['n']}")
print(f"Knee: {point['rate']:.3f} req/s | TTFT p95: {point['ttft_p95_s']:.2f} s")
print(f"ITL p50/p95: {point['itl_p50_s'] * 1000:.1f}/{point['itl_p95_s'] * 1000:.1f} ms")
print(f"Goodput: {point['goodput_rps']:.3f} req/s | Tỷ lệ đạt SLO: {point['slo_ok_frac']:.0%}")
```

Gói nộp gồm bốn JSON và ba SVG trong `results/`, cùng `gate.json` và `REPORT.md` trong `submission/`. Nhóm kiểm tra gói bằng lệnh sau.

```bash
python verify.py
```
