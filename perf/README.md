# perf

本目录提供**独立于业务代码**的性能测试脚本（不改动 `web_app.py` 等源代码）。

## 目标
- 在“典型业务环境”和“压力环境”下，测试接口的：
  - 端到端响应时间（平均/中位/P95/P99）
  - 吞吐量（req/s）
  - 错误率（HTTP 5xx / 连接错误）
  - 系统资源（CPU%、内存%、本测试进程 RSS；如需采样服务进程，可用 `--server-pid` 指定）
  - 后端各阶段耗时（从接口返回 JSON 的 `perf_ms` 字段聚合）

## 安装依赖
优先使用仓库已有的 Python 环境，然后安装/补齐依赖：

```bat
pip install -r requirements.txt
pip install requests psutil tqdm
```

（如果你希望把依赖写入 `requirements.txt`，我也可以补上。）

## 运行
确保服务已启动（如 `python web_app.py`），然后：

典型负载：
```bat
python perf\run_perf.py --url http://127.0.0.1:5000/api/test_attendance --profile typical
```

压力负载：
```bat
python perf\run_perf.py --url http://127.0.0.1:5000/api/test_attendance --profile stress
```

输出在 `perf/out/`：
- `requests_*.csv`：每次请求的明细
- `system_*.csv`：资源采样
- `summary_*.md`：统计报告（用于文档 6.2.3）

## 常见问题
- 如果出现少量 500：通常是服务端在高并发下资源不足/内部异常。报告会记录错误率和状态码分布。
- 如果要采样服务进程资源：
  - Windows 下可在任务管理器找到服务进程的 PID，运行时加 `--server-pid 12345`。

