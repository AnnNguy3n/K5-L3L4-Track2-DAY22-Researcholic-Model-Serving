#!/usr/bin/env python3
"""Task 4 · Open-loop sweep (25′): where is the knee, and does adding slots move it?

For each -np (number of server slots) the script starts llama-server, warms all slots, then fires --n
requests at Poisson times per offered rate. With --restart-per-rate it starts and warms a fresh server
at each rate to keep complete prompts cached at earlier rates out of the next run.

  python steps/4_sweep.py --model models/Qwen3-8B-Q4_K_M.gguf                       # auto rates, -np 1 2 4
  python steps/4_sweep.py --model ... --np 1 2 4 8                                  # còn giờ: thêm -np 8
  python steps/4_sweep.py --model ... --np 1 2 4 --rates 0.1 0.2 0.4 0.8 --n 16
  python steps/4_sweep.py --model ... --rates 0.5 0.8 1.1 1.4 --restart-per-rate
  python steps/4_sweep.py --model ... --prefix unique     # every request a different 3k prefix (no cache help)

Auto rates are 0.5–3 × what one slot serves alone, with 20 requests each (p95 of 20 = 19th value).
The default sweep can stop early after overload. --restart-per-rate measures every explicit rate.

Write the SLO before you look (--slo-ttft, --slo-itl, defaults 2 s and 0.1 s). Same input and output length at
every level: --n-predict tokens with ignore_eos, so a "fast" level is not just one that answered shorter.
-c is sized so every slot holds a whole request: with an explicit -np each slot gets -c / -np.
Output: results/sweep.json, results/sweep.svg
"""
from __future__ import annotations

import argparse
import asyncio
import math
from contextlib import contextmanager

from _common import ROOT, find_model, save, stamp, table

from servekit import svgplot
from servekit.client import complete_sync
from servekit.load import knee, run_open_loop, summarize
from servekit.prompts import load_prompt
from servekit.server import llama_server, version


def payload_fn(prefix: str, n_predict: int):
    def make(i: int) -> dict:
        p = load_prompt(i)
        if prefix == "unique":  # a different first line per request = a different 3k-token prefix
            p = p.replace("<|im_start|>system\n", f"<|im_start|>system\nPhiên #{i:05d}.\n", 1)
        return {"prompt": p, "n_predict": n_predict, "ignore_eos": True, "temperature": 0.7, "seed": i, "cache_prompt": True}
    return make


async def warm_up(url, make, np_):
    from servekit.client import complete
    out = []
    for rnd in range(2):
        out += await asyncio.gather(*(complete(url, make(10_000 + rnd * 100 + k), 600) for k in range(np_)))
    return out


@contextmanager
def warmed_server(model, port, ctx, np_, make, log):
    with llama_server(model, port, ctx, np_, log=log) as (url, argv):
        warm = asyncio.run(warm_up(url, make, np_))
        alone = complete_sync(url, make(19_999))
        errors = [r.error for r in [*warm, alone] if not r.ok]
        if errors:
            raise SystemExit(f"Warm-up lỗi: {errors[:2]}")
        print(f"-np {np_}: warm-up {len(warm)} request, 1 request một mình: TTFT {alone.ttft:.2f}s, cả request {alone.e2e:.2f}s, "
              f"cache_n {alone.timings.get('cache_n')}")
        yield url, argv, alone.e2e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--np", nargs="+", type=int, default=[1, 2, 4], help="thêm 8 nếu còn giờ (Qwen3-8B: +8–10 phút)")
    ap.add_argument("--rates", nargs="*", type=float, help="req/s; bỏ trống = tự chọn theo thời gian phục vụ đo được")
    ap.add_argument("--restart-per-rate", action="store_true",
                    help="khởi động và warm-up lại ở từng rate; đo đủ các mức đã truyền qua --rates")
    ap.add_argument("--n", type=int, default=20, help="số request mỗi mức rate (không tính warm-up)")
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--prefix", choices=["shared", "unique"], default="shared")
    ap.add_argument("--slo-ttft", type=float, default=2.0)
    ap.add_argument("--slo-itl", type=float, default=0.1)
    ap.add_argument("--burstiness", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--stop-factor", type=float, default=2.5, help="bỏ các rate cao hơn khi p95 TTFT > factor × SLO")
    ap.add_argument("--timeout", type=float, default=30.0, help="request lâu hơn thế bị tính là lỗi (đã vỡ SLO)")
    ap.add_argument("--port", type=int, default=8792)
    a = ap.parse_args()
    if a.restart_per_rate and not a.rates:
        ap.error("--restart-per-rate cần các mức tải cố định qua --rates")
    model = find_model(a.model, "*Q4_K_M*.gguf")
    make = payload_fn(a.prefix, a.n_predict)
    per_slot = 4096 if a.n_predict <= 512 else 8192  # 3k-token prompt + output must fit in one slot

    rates, curves = a.rates, []
    request_fields = ("ok", "ttft_s", "e2e_s", "itl_mean_s", "n_out", "prompt_n", "cache_n")
    for np_ in a.np:
        pts = []
        rate_groups = [[rate] for rate in rates] if a.restart_per_rate else [rates]
        for group in rate_groups:
            log_name = f"sweep-np{np_}"
            if a.restart_per_rate:
                log_name += f"-rate{group[0]:g}"
                print(f"-np {np_}, {group[0]:g} req/s: khởi động server và warm-up")
            log = ROOT / "results" / "logs" / f"{log_name}.log"
            with warmed_server(model, a.port, per_slot * np_, np_, make, log) as (url, argv, alone_s):
                if not rates:
                    mu = 1 / alone_s
                    rates = sorted({round(mu * f, 3) for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)})
                    print(f"rate tự chọn: {rates}")
                for rate in group or rates:
                    # Reuse the same arrival pattern at every rate and slot count.
                    res, wall = asyncio.run(run_open_loop(url, make, rate, a.n, seed=a.seed, burstiness=a.burstiness, timeout=a.timeout))
                    s = summarize(res, wall, a.slo_ttft, a.slo_itl, offered_rps=rate)
                    requests = [{key: row[key] for key in request_fields} for row in (r.row() for r in res)]
                    pts.append({"rate": rate, **s, "requests": requests})
                    print(f"  -np {np_}  rate {rate:6.3f}/s  p95 TTFT {s['ttft_p95_s'] or math.nan:7.2f}s  ITL p50 "
                          f"{(s['itl_p50_s'] or math.nan) * 1000:5.0f}ms  xong {s['achieved_rps']:.2f}/s  goodput {s['goodput_rps'] or 0:.3f}/s"
                          f"{'' if s['stable'] else '  ⚠ hàng chờ đang dài ra'}{'  lỗi ' + str(s['n_err']) if s['n_err'] else ''}")
                    over_limit = s["ttft_p95_s"] is not None and s["ttft_p95_s"] > a.stop_factor * a.slo_ttft
                    unstable_twice = len(pts) >= 2 and s["stable"] is False and pts[-2]["stable"] is False
                    if not a.restart_per_rate and (over_limit or unstable_twice):
                        break
        k = knee(pts, a.slo_ttft)
        curves.append({"np": np_, "ctx": per_slot * np_, "argv": [argv[0].split("/")[-1]] + argv[1:], "points": pts, "knee_rate": k})

    print(table([[c["np"], c["knee_rate"], max((p["goodput_rps"] or 0) for p in c["points"]),
                  next((f"{p['itl_p50_s'] * 1000:.0f}" for p in c["points"] if p["itl_p50_s"]), None)] for c in curves],
                ["-np", "knee (req/s)", "goodput max (req/s)", "ITL p50 lúc tải nhẹ (ms)"]))
    marks = []
    for c in curves:
        if c["knee_rate"] is not None:
            y = next(p["ttft_p95_s"] for p in c["points"] if p["rate"] == c["knee_rate"])
            marks.append((c["knee_rate"], y, f"knee np{c['np']}"))
    svgplot.lines(ROOT / "results" / "sweep.svg",
                  [{"name": f"-np {c['np']}", "pts": [(p["rate"], p["ttft_p95_s"]) for p in c["points"]]} for c in curves],
                  title="TTFT p95 với warm-up riêng từng mức tải" if a.restart_per_rate else f"p95 TTFT theo tốc độ đến (open-loop, {a.prefix} prefix)",
                  xlabel="request/giây", ylabel="p95 TTFT (s)", hline=(a.slo_ttft, f"SLO {a.slo_ttft:g} s"), marks=marks,
                  ymax=None if a.restart_per_rate else max(a.slo_ttft * a.stop_factor, a.slo_ttft * 1.5))
    save("sweep.json", stamp(f"llama.cpp {version()}", model=model.split("/")[-1], slo={"ttft_p95_s": a.slo_ttft, "itl_s": a.slo_itl},
                             load={"kind": "open-loop poisson", "burstiness": a.burstiness, "n_per_rate": a.n, "n_predict": a.n_predict,
                                   "ignore_eos": True, "prefix": a.prefix, "seed": a.seed, "restart_per_rate": a.restart_per_rate},
                             rates=rates, curves=curves))


if __name__ == "__main__":
    main()
