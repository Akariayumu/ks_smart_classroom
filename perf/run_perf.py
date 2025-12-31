"""perf/run_perf.py

独立性能测试脚本（不改动业务源代码）。

输出：
- perf/out/requests_*.csv    每次请求记录（status/elapsed/错误/后端 perf_ms）
- perf/out/system_*.csv      系统采样（CPU/内存/进程 RSS）
- perf/out/summary_*.md      汇总报告（延迟分位、吞吐量、错误率、资源使用等）

示例：
  python perf\\run_perf.py --url http://127.0.0.1:5000/api/test_attendance --profile typical

说明：
- 默认只跑“一轮”（一次 profile），满足 6.2 的统计需求。
- profile=typical / stress 两套参数，用于对比典型/压力环境。

"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests
import psutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


OUT_DIR = os.path.join("perf", "out")
DEFAULT_TIMEOUT_S = 120


@dataclass
class Profile:
    name: str
    total_requests: int
    concurrency: int
    warmup_requests: int = 3
    think_time_s: float = 0.0  # 每个 worker 请求间隔（模拟用户操作间隙）


PROFILES: Dict[str, Profile] = {
    "typical": Profile(name="typical", total_requests=50, concurrency=5, warmup_requests=3, think_time_s=0.1),
    "stress": Profile(name="stress", total_requests=200, concurrency=40, warmup_requests=5, think_time_s=0.0),
}


def ensure_out_dir() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)


def now_ts() -> float:
    return time.time()


def percentile(sorted_vals: List[float], p: float) -> Optional[float]:
    """p: 0~100"""
    if not sorted_vals:
        return None
    if p <= 0:
        return sorted_vals[0]
    if p >= 100:
        return sorted_vals[-1]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def sample_system(stop_event: threading.Event, out_samples: List[Dict[str, Any]], server_pid: Optional[int], interval_s: float) -> None:
    """后台采样 CPU/内存/进程 RSS。

    - server_pid: 如指定则采样服务进程；否则采样当前脚本进程（用于记录测试端压力，依然可用但不代表服务端资源）。
    """
    proc = None
    if server_pid is not None:
        try:
            proc = psutil.Process(server_pid)
        except Exception:
            proc = None

    if proc is None:
        proc = psutil.Process()

    # 预热一次 cpu_percent
    psutil.cpu_percent(interval=None)

    while not stop_event.is_set():
        ts = now_ts()
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        try:
            rss = proc.memory_info().rss
        except Exception:
            rss = None
        out_samples.append(
            {
                "ts": ts,
                "cpu_percent": cpu,
                "mem_percent": mem.percent,
                "mem_used_bytes": mem.used,
                "proc_rss_bytes": rss,
            }
        )
        time.sleep(interval_s)


def parse_backend_perf_ms(payload: Any) -> Optional[Dict[str, float]]:
    if not isinstance(payload, dict):
        return None
    perf = payload.get("perf_ms")
    if not isinstance(perf, dict):
        return None
    out: Dict[str, float] = {}
    for k, v in perf.items():
        try:
            out[str(k)] = float(v)
        except Exception:
            continue
    return out if out else None


def one_request(session: requests.Session, url: str, timeout_s: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        r = session.post(url, timeout=timeout_s)
        elapsed_s = time.perf_counter() - t0
        status = r.status_code
        try:
            payload = r.json()
        except Exception:
            payload = None
        return {
            "ts": now_ts(),
            "elapsed_ms": round(elapsed_s * 1000.0, 3),
            "status": status,
            "error": "",
            "backend_perf_ms": parse_backend_perf_ms(payload),
        }
    except Exception as e:
        elapsed_s = time.perf_counter() - t0
        return {
            "ts": now_ts(),
            "elapsed_ms": round(elapsed_s * 1000.0, 3),
            "status": 0,
            "error": str(e),
            "backend_perf_ms": None,
        }


def run_load(url: str, profile: Profile, timeout_s: int) -> Tuple[List[Dict[str, Any]], float]:
    """执行一轮压测，返回 requests 结果列表 和 总耗时（秒）"""
    results: List[Dict[str, Any]] = []
    session = requests.Session()

    # warmup（串行）
    for _ in range(profile.warmup_requests):
        _ = one_request(session, url, timeout_s)
        time.sleep(0.05)

    t_start = time.perf_counter()

    # 用并发线程提交 total_requests 个任务
    with ThreadPoolExecutor(max_workers=profile.concurrency) as pool:
        futures = [pool.submit(one_request, session, url, timeout_s) for _ in range(profile.total_requests)]
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"load({profile.name})"):
            res = f.result()
            results.append(res)
            # think time: 这里是提交完成后的节流（更严格需改为 worker 循环；本项目接口比较重，简单控制足够）
            if profile.think_time_s > 0:
                time.sleep(profile.think_time_s)

    wall_s = time.perf_counter() - t_start
    return results, wall_s


def aggregate_backend_perf(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """聚合后端 perf_ms：avg/min/max"""
    buckets: Dict[str, List[float]] = {}
    for r in results:
        perf = r.get("backend_perf_ms")
        if not isinstance(perf, dict):
            continue
        for k, v in perf.items():
            buckets.setdefault(k, []).append(float(v))

    out: Dict[str, Dict[str, float]] = {}
    for k, vals in buckets.items():
        if not vals:
            continue
        out[k] = {
            "avg": round(sum(vals) / len(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }
    return out


def summarize(results: List[Dict[str, Any]], wall_s: float, sys_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    statuses: Dict[str, int] = {}
    ok = 0
    err = 0
    latency = []

    for r in results:
        st = str(r.get("status", 0))
        statuses[st] = statuses.get(st, 0) + 1
        if 200 <= int(r.get("status", 0)) < 400:
            ok += 1
        else:
            err += 1
        if r.get("elapsed_ms") is not None:
            latency.append(float(r["elapsed_ms"]))

    latency_sorted = sorted(latency)

    # system samples
    cpu_vals = [float(s["cpu_percent"]) for s in sys_samples if s.get("cpu_percent") is not None]
    mem_vals = [float(s["mem_percent"]) for s in sys_samples if s.get("mem_percent") is not None]
    rss_vals = [int(s["proc_rss_bytes"]) for s in sys_samples if s.get("proc_rss_bytes") is not None]

    return {
        "requests_total": len(results),
        "requests_ok": ok,
        "requests_err": err,
        "error_rate": round(err / len(results), 4) if results else 0.0,
        "wall_time_s": round(wall_s, 3),
        "throughput_rps": round(len(results) / wall_s, 3) if wall_s > 0 else None,
        "latency_ms": {
            "mean": round(statistics.mean(latency_sorted), 2) if latency_sorted else None,
            "median": round(statistics.median(latency_sorted), 2) if latency_sorted else None,
            "p95": round(percentile(latency_sorted, 95) or 0.0, 2) if latency_sorted else None,
            "p99": round(percentile(latency_sorted, 99) or 0.0, 2) if latency_sorted else None,
            "min": round(latency_sorted[0], 2) if latency_sorted else None,
            "max": round(latency_sorted[-1], 2) if latency_sorted else None,
        },
        "statuses": statuses,
        "system": {
            "cpu_avg": round(sum(cpu_vals) / len(cpu_vals), 2) if cpu_vals else None,
            "cpu_max": round(max(cpu_vals), 2) if cpu_vals else None,
            "mem_avg": round(sum(mem_vals) / len(mem_vals), 2) if mem_vals else None,
            "mem_max": round(max(mem_vals), 2) if mem_vals else None,
            "proc_rss_max_mb": round(max(rss_vals) / (1024 * 1024), 2) if rss_vals else None,
        },
        "backend_perf_ms": aggregate_backend_perf(results),
    }


def write_requests_csv(path: str, results: List[Dict[str, Any]]) -> None:
    fields = ["ts", "elapsed_ms", "status", "error", "backend_perf_ms"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in fields}
            if isinstance(row.get("backend_perf_ms"), dict):
                row["backend_perf_ms"] = json.dumps(row["backend_perf_ms"], ensure_ascii=False)
            w.writerow(row)


def write_system_csv(path: str, samples: List[Dict[str, Any]]) -> None:
    if not samples:
        return
    fields = ["ts", "cpu_percent", "mem_percent", "mem_used_bytes", "proc_rss_bytes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in samples:
            w.writerow({k: s.get(k) for k in fields})


def write_summary_md(path: str, meta: Dict[str, Any], summary: Dict[str, Any]) -> None:
    def line(s: str = ""):
        f.write(s + "\n")

    with open(path, "w", encoding="utf-8") as f:
        line("# 6.2 性能测试统计报告")
        line("")
        line("## 6.2.1 测试所采用的技术")
        line("- **测试原理**：在服务启动后，由测试端对目标接口发起并发 HTTP 请求，测量端到端响应时间；并行采样系统 CPU/内存/进程 RSS，统计吞吐量、错误率与延迟分位。")
        line("- **工具与库**：Python（requests 并发压测、psutil 系统采样、tqdm 进度显示），输出 CSV/Markdown 便于复盘与制图。")
        line("- **策略**：提供 typical（典型业务：小并发+少量请求）与 stress（峰值压力：高并发+较多请求）两种 profile；每次运行只执行一轮，并输出完整报告。")
        line("- **数据集**：接口 `/api/test_attendance` 使用仓库内 `classroom/41.jpg` 作为固定测试样本；接口返回中携带 `perf_ms` 字段时，将自动聚合后端阶段耗时（infer/unknown_embed/db 等）。")
        line("")

        line("## 6.2.2 关键测试代码及测试数据集")
        line(f"- **测试脚本**：`perf/run_perf.py`")
        line(f"- **目标接口**：`{meta['url']}`")
        line(f"- **测试模式**：`{meta['profile']}`")
        line(f"- **请求数 / 并发**：{meta['total_requests']} / {meta['concurrency']}")
        line(f"- **输出目录**：`perf/out/`")
        line("")

        line("## 6.2.3 测试统计报告")
        line("")
        line("### 端到端性能")
        line(f"- 总请求: {summary['requests_total']}")
        line(f"- 成功: {summary['requests_ok']} 失败: {summary['requests_err']} 错误率: {summary['error_rate']}")
        line(f"- 总耗时: {summary['wall_time_s']} s")
        line(f"- 吞吐量: {summary['throughput_rps']} req/s")
        lat = summary.get("latency_ms", {})
        line(f"- 延迟(ms): mean={lat.get('mean')} median={lat.get('median')} p95={lat.get('p95')} p99={lat.get('p99')} min={lat.get('min')} max={lat.get('max')}")
        line("")

        line("### 系统资源")
        sysm = summary.get("system", {})
        line(f"- CPU% avg/max: {sysm.get('cpu_avg')} / {sysm.get('cpu_max')}")
        line(f"- 内存% avg/max: {sysm.get('mem_avg')} / {sysm.get('mem_max')}")
        line(f"- 进程 RSS 峰值: {sysm.get('proc_rss_max_mb')} MB")
        line("")

        line("### HTTP 状态分布")
        for k, v in sorted(summary.get("statuses", {}).items(), key=lambda x: int(x[0]) if x[0].isdigit() else 999999):
            line(f"- {k}: {v}")
        line("")

        if summary.get("backend_perf_ms"):
            line("### 后端阶段耗时（来自 JSON perf_ms 的聚合，单位 ms）")
            line("| stage | avg | min | max |")
            line("|---|---:|---:|---:|")
            for stage, agg in sorted(summary["backend_perf_ms"].items()):
                line(f"| {stage} | {agg.get('avg')} | {agg.get('min')} | {agg.get('max')} |")
            line("")

        line("---")
        line("生成时间: " + meta["generated_at"])


def main() -> None:
    ensure_out_dir()

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="目标接口，例如 http://127.0.0.1:5000/api/test_attendance")
    parser.add_argument("--profile", choices=sorted(PROFILES.keys()), default="typical")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--server-pid", type=int, default=None, help="可选：服务进程 PID，用于采样服务端 RSS")
    parser.add_argument("--sys-interval", type=float, default=0.5, help="系统采样间隔（秒）")
    args = parser.parse_args()

    profile = PROFILES[args.profile]

    sys_samples: List[Dict[str, Any]] = []
    stop = threading.Event()
    sampler_t = threading.Thread(
        target=sample_system,
        args=(stop, sys_samples, args.server_pid, args.sys_interval),
        daemon=True,
    )
    sampler_t.start()

    try:
        results, wall_s = run_load(args.url, profile, args.timeout)
    finally:
        stop.set()
        sampler_t.join(timeout=2)

    summary = summarize(results, wall_s, sys_samples)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    req_csv = os.path.join(OUT_DIR, f"requests_{profile.name}_{stamp}.csv")
    sys_csv = os.path.join(OUT_DIR, f"system_{profile.name}_{stamp}.csv")
    md = os.path.join(OUT_DIR, f"summary_{profile.name}_{stamp}.md")

    write_requests_csv(req_csv, results)
    write_system_csv(sys_csv, sys_samples)
    meta = {
        "url": args.url,
        "profile": profile.name,
        "total_requests": profile.total_requests,
        "concurrency": profile.concurrency,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_summary_md(md, meta, summary)

    print("[OK] output:", OUT_DIR)
    print("- requests csv:", req_csv)
    print("- system csv:  ", sys_csv)
    print("- summary.md:  ", md)
    print("- throughput_rps:", summary.get("throughput_rps"))
    print("- latency_ms:", summary.get("latency_ms"))
    print("- error_rate:", summary.get("error_rate"), "statuses:", summary.get("statuses"))


if __name__ == "__main__":
    main()

