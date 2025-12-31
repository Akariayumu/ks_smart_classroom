# 第六章 测试实施

> 注意：许多同学把“界面实现与试运行”当成测试，这是不对的。界面演示、运行截图、手工点击验证等内容应列入“第七章 安装、使用说明”。本章测试强调：**按计划、有目的地检查**需求/设计实现情况，并产生可复现的证据（用例、日志、统计）。

---

## 6.1 功能测试

### 6.1.1 测试所采用的技术

**(1) 测试框架与组织方式**

- **测试框架**：`pytest`
  - 以函数级用例实现；统一通过 `python -m pytest` 执行，输出可追溯。
- **层次化策略**：将测试分为“轻量单元测试（默认）/重型模型测试（可选）/网络集成测试（可选）”。
  - 轻量单元测试：不依赖摄像头、不依赖外部网络，保证本地与 CI 的稳定性。
  - 重型模型测试：依赖 InsightFace/模型文件，运行成本高，默认跳过。
  - 网络集成测试：依赖外部大模型服务（Ark/OpenAI），默认跳过。

**(2) 模块隔离与可重复性**

- **模块隔离**：
  - 测试数据库模块时，不依赖 AI 引擎；通过随机向量验证二进制存取与反序列化。
  - 测试 AI 引擎时，不依赖摄像头硬件；用静态图片与构造图片作为输入。
  - 测试大模型接口时，默认 mock 掉外部调用，避免网络波动。
- **幂等性/可重复性**：
  - 默认测试不依赖外部网络、不依赖实时视频流；同一用例多次运行结论一致。

**(3) 环境变量开关（用于控制重依赖测试）**

- `SKIP_INIT_SYSTEM=1`：导入 `web_app.py` 时跳过摄像头与模型初始化（避免创建后台线程/占用硬件）。
- `RUN_FACE_TESTS=1`：启用 `face_engine.py` 的重型人脸检测测试。
- `RUN_LLM_TESTS=1`：启用 `/api/generate_question` 的真实网络集成测试。

PowerShell 示例：

```powershell
$env:RUN_FACE_TESTS='1'
python -m pytest -k face_engine -vv

$env:RUN_LLM_TESTS='1'
python -m pytest -k generate_question -vv
```

cmd.exe 示例：

```bat
set RUN_FACE_TESTS=1 && python -m pytest -k face_engine -vv
set RUN_LLM_TESTS=1 && python -m pytest -k generate_question -vv
```

---

### 6.1.2 关键测试代码及测试数据集

> 本项目涉及计算机视觉与人物识别，测试数据主要来自：**日本国会（参议院/众议院）议员公开照片** 与 **国会质询公开视频片段切片**。

#### (1) 数据库模块测试（`database_manager.py`）

- **测试文件**：`tests/test_database_manager.py`
- **测试项**：CRUD 操作完整性（embedding 序列化/反序列化）
- **测试数据**：
  - 生成一条 **512 维随机向量**作为 embedding，插入学生记录并读取校验。
  - 该数据为随机生成，不涉及隐私与版权素材。

#### (2) AI 引擎测试（`face_engine.py`）

- **测试文件**：`tests/test_face_engine.py`
- **测试项**：人脸检测与特征提取（正例/反例）
- **测试数据集来源**：
  - 参议院议员照片：通过脚本 `get_sanginn.py` 抓取/整理（项目目录中对应 `sangiin_member_photos/` 等）。
  - 众议院议员照片：通过脚本 `get_shuginn.py` 抓取/整理（项目目录中对应 `shugiin_members_photos/` 等）。
- **正/反例构造**：
  - 正例：仓库内静态图（如 `classroom/41.jpg`，清晰人脸）。
  - 反例：测试用例运行时构造纯黑 `numpy` 图像（无脸）。

#### (3) 业务逻辑测试（`web_app.py` 随机点名加权）

- **测试文件**：`tests/test_web_app_random_call.py`
- **测试项**：随机点名算法加权逻辑
- **测试数据**：构造两名学生并重复调用 100 次，验证缺勤高、GPA 低者更易被抽中。

#### (4) 接口测试与集成测试（`/api/generate_question`）

- **测试文件**：`tests/test_web_app_generate_question.py`
- **策略**：
  - 默认执行：mock 掉 `web_app.client.chat.completions.create`（不访问网络，稳定、快速、幂等）。
  - 可选执行（`RUN_LLM_TESTS=1`）：真实访问 Ark/OpenAI 服务，验证接口可用性与返回格式。

#### (5) 视频流测试数据说明（用于系统演示/回归验证，非单元测试依赖）

- 项目中的测试视频流来自：**国会质询公开视频的切片片段**（例如 `classroom/test.mp4`）。
- 单元测试阶段不依赖该视频流；在系统级联调/回归时，可用其替代真实摄像头输入进行重复验证。

**数据使用与合规说明（写作建议）**

- 议员照片与质询视频属于公开来源素材；本项目仅用于课程设计/教学实验目的。
- 报告中建议注明：数据来源、用途范围、是否二次分发、是否包含敏感个人信息（本项目使用公开人物素材，且主要用于算法流程验证）。

---

### 6.1.3 测试统计报告

#### (1) 功能测试执行情况（示例）

- 默认测试（不启用重型/网络）：`4 passed, 2 skipped`
  - 跳过项：`face_engine` 重型测试（未设置 `RUN_FACE_TESTS=1`）
- 启用人脸重型测试：`2 passed`（face_engine 相关）
- 启用网络集成测试：通过 `RUN_LLM_TESTS=1` 控制；耗时受网络与服务端负载影响。

> 注：实际报告中可贴出一次完整 `pytest -vv` 的摘要，并保存 CI/本地的运行日志作为附件。

---

## 6.2 性能测试

本节在“典型业务环境”和“压力环境”下，测试系统关键环节的：

- 耗时（Latency：avg/p50/p95/p99/max）
- 资源占用（CPU%、RSS 内存）
- 吞吐量（RPS/QPS）与错误率

测试对象覆盖：

- 轻量接口：`/api/get_current_attendance`（读内存集合 + JSON 返回）
- 数据库/逻辑接口：`/api/random_call`（DB 读 + 逻辑计算 + DB 写 last_called）
- AI 推理接口：`/api/test_attendance`（静态图推理）与 `/api/take_attendance`（视频帧推理 + DB 写入）

> 说明：AI 推理属于重负载环节，受硬件（CPU/GPU）、模型、输入分辨率影响大；因此报告中建议把“轻量接口基线”与“推理端到端”分别统计。

---

### 6.2.1 测试所采用的技术

**(1) 指标口径**

- **端到端耗时（E2E Latency）**：客户端发起 HTTP 请求到收到响应的总耗时。
- **吞吐量（Throughput）**：单位时间完成请求数（RPS）。
- **错误率**：非 2xx 或返回 `status!=success` 的比例。
- **资源占用**：服务进程 CPU%、RSS 内存（MB）；可选包含子进程内存。

**(2) 工具与原理**

- **HTTP 压测**：`locust`（基于协程模拟并发用户，自动统计 RPS/响应时间分布/错误率）。
  - 脚本：`perf/locustfile.py`
  - 覆盖接口：`/api/test_attendance`、`/api/take_attendance`、`/api/get_current_attendance`、`/api/toggle_inference`
- **资源采样**：`psutil`（进程级 CPU%、RSS 内存采集，输出 CSV 用于统计）。
  - 采样脚本：`perf/perf_sampler.py`
  - 统计脚本：`perf/perf_report.py`（对 CSV 计算 avg/p95/p99 等）

**(3) 测试策略**

- **典型业务环境**：低并发（1~5 users）、持续 1~3 分钟，观察平均与 P95 延迟是否稳定。
- **压力环境**：逐级升压（10 → 50 → 100 users 或更高），观察：
  - P95/P99 是否出现明显长尾
  - 错误率/超时是否上升
  - CPU/RSS 是否到达平台上限
- **可复现性**：使用固定数据源：
  - `classroom/41.jpg`（静态图推理基线）
  - `classroom/test.mp4`（固定视频流，替代摄像头输入，便于复现实验）

---

### 6.2.2 关键测试代码及测试数据集

**(1) 压测脚本**：`perf/locustfile.py`

- 通过任务权重模拟业务访问比例：
  - `test_attendance`（权重高）：主要测推理 + DB 写入链路的常规吞吐
  - `take_attendance`（权重低）：更重，受摄像头帧与推理线程影响更大
  - `get_current`（中等）：读内存集合，提供框架/网络的基线
  - `toggle_inference`（低）：切换推理线程开关

**(2) 资源采样脚本**：

- `perf/perf_sampler.py`：按固定间隔采样 CPU%、RSS，输出 `perf_report.csv`
- `perf/perf_report.py`：对采样 CSV 输出汇总（avg/p50/p95/p99/max）

**(3) 测试数据集（本项目内）**

- `classroom/41.jpg`：静态测试图片（用于 `/api/test_attendance`）
- `classroom/test.mp4`：课堂视频片段（用于实时推理线程与 `/api/take_attendance`）
- `person_face/*.jpg|png`：注册人脸库（库规模越大，匹配耗时越长）

---

### 6.2.3 测试统计报告

#### (1) 执行方式（Windows cmd.exe 示例）

1）安装依赖：

```bat
pip install -r requirements.txt
```

2）启动服务（建议单独一个窗口）：

```bat
python web_app.py
```

3）运行 Locust（另开窗口）：

```bat
python -m locust -f perf\locustfile.py --host http://127.0.0.1:5000
```

在浏览器打开 Locust 控制台（默认会提示地址），设置 users/Spawn rate，运行 1~3 分钟后导出统计。

4）（可选）采样资源占用：先在任务管理器中找到 Flask 服务的 Python PID，然后运行：

```bat
python perf\perf_sampler.py --pid 12345 --out perf_report.csv --seconds 180 --interval 1
python perf\perf_report.py --csv perf_report.csv
```

#### (2) 统计结果表（填写实测值）

| 场景 | 并发用户 | 接口 | RPS | avg(ms) | p50(ms) | p95(ms) | p99(ms) | 错误率 | CPU(avg/max) | RSS MB(avg/max) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 典型业务 | 5 | /api/get_current_attendance |  |  |  |  |  |  |  |  |
| 典型业务 | 5 | /api/test_attendance |  |  |  |  |  |  |  |  |
| 压力环境 | 50 | /api/test_attendance |  |  |  |  |  |  |  |  |
| 压力环境 | 100 | /api/random_call |  |  |  |  |  |  |  |  |

#### (3) 现象与结论（写作要点）

- 当并发升高时，如果 p95/p99 增长显著而平均值变化不大，说明存在锁竞争/队列阻塞导致的长尾。
- `/api/take_attendance` 同时包含推理 + DB 写入，是重接口；在压力下更容易成为瓶颈。
- 实时推理线程采用 `Queue(maxsize=1)` 丢帧策略，有利于稳定 CPU，但会降低推理覆盖率；可在结论中说明“稳定性与覆盖率”权衡。
