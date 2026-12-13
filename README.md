# Strata IQ3

面向 **Qwen3.8 Flash Next GSQ-RCO-IQ3_S** 的非官方 Strata 源码分支，重点是 Windows 单卡 CUDA 推理、专家缓存调度和流式工具调用。

[快速上手](#快速上手) · [性能实测](#性能实测) · [如何复测](#如何复测) · [配置说明](IQ3.md) · [上游项目](https://github.com/Niko1221/Strata)

在 RTX 3080 Ti 12 GiB 上，推荐配置以 High 思考强度、256K 上下文容量完成 7 项检查，**综合解码 40.27 token/s，含预填和流式返回为 32.37 token/s**。最长实测输入为 21,653 token。未测试填满 256K，未达到稳定 50 token/s。

| 读者关心的问题 | 测量结果 | 适用范围 |
|---|---:|---|
| 比官方安装版快多少？ | 34.29 → 39.23 token/s，**+14.4%** | 同机五项共同任务的历史数据。引擎版本、运行参数和采样种子均有变化 |
| 只切换到 2 MiB 大页有用吗？ | 40.08 → 42.04 token/s，**+4.9%** | 固定 PCIe 份额时的三轮中位数。自动分配时低了 2.9% |
| 代码本身有哪些可复测的收益？ | 256.38 → 42.96 ms，**耗时减少 83.2%** | 长 JSON 工具参数的流式解析，不含模型生成时间 |

## 相对上游的改动

源码基于 [Niko1221/Strata 的 68d642db5](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d)，引擎标识为 **0.1.79**。下文的官方安装版指测试时该平台使用的签名引擎 **0.1.73**。源码基线和安装版是两个不同的比较对象。

| 改动 | 解决的问题 | 推荐配置中的状态 |
|---|---|---|
| [流式工具参数解析](terminal/serve/frontend.py) | JSON 对象尚未闭合时，只扫描新到的片段。出现新的右花括号后才重试解码，减少反复复制和解析长参数 | 使用本仓库的 Python 服务即生效 |
| [Token ID 序列化](terminal/serve/server.py) | 统一引擎命令的整数转换与拼接，减少长输入转成命令文本的时间 | 使用本仓库的 Python 服务即生效 |
| [请求计数](engine/src/program/generate.cpp) 与 [层间计时](engine/src/core/verify.cpp) | 记录专家准入、CPU 与 PCIe 分工、草稿和生成窗口。拆解 48 层之间的 47 段耗时，单列与 GPU 重叠的主机工作 | 开启请求统计，关闭逐层探针 |
| [CPU 专家内核](engine/src/kernels/cpu/) 与 [缓存调度](engine/src/core/expert_source.cpp) | 提供 AVX2 行调度、BMI2 索引、固定槽候选筛选和按层分配实验 | 可选，未计入推荐配置的收益 |
| [CUDA 专家传输](engine/src/kernels/cuda/verify_kernels.cu) | 试验将权重读取与显存内专家计算重叠，减少结果收集的额外工作 | 可选，未确认稳定的端到端收益 |

**Windows 大页和 `STRATA_ADAPT_FETCH=2` 已存在于上游。** 本项目测量了这些功能与线程数、PCIe 分工、KV 驻留及显存预留的组合。推荐方案保留全部专家路由，关闭 MTP、后缀草稿、速度投影和实验性 `STRATA_IQ3_*` 开关。

## 快速上手

### 1. 准备模型并构建引擎

按 [上游源码安装指南](docs/SOURCE_INSTALL.md) 准备两片 GGUF、匹配的专家包、分词器和可用的 Strata 运行配置。仓库不含完整模型权重或定制安装包。使用官方安装器时，请确认实际启动的引擎路径。

在已配置 C++20 编译器、CUDA Toolkit、CMake 和 Ninja 的开发终端中，从仓库根目录执行。示例目标为 sm_86，使用其他 GPU 时请修改架构参数。

```powershell
Push-Location engine
cmake --preset cuda-compile -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_IQ2S_BMI2=OFF -DSTRATA_IQ3S_BMI2=OFF -DSTRATA_CACHE_SCAN_X64=OFF
cmake --build build/cuda-compile --target strata --parallel 4
Pop-Location
```

### 2. 创建独立运行配置

在仓库之外复制一份已有的 IQ3_S 运行配置，命名为 `run.json`。保留模型、专家包、分词器、运行库和日志路径。将 `exe` 改为新编译的 `engine/build/cuda-compile/strata.exe` 的绝对路径，`host` 设为 `127.0.0.1`，`port` 设为 `8080`。

按 [IQ3 配置说明](IQ3.md) 合并 `env` 和 `mtp` 字段，更新已有的 `args` 参数，避免重复传参。若配置中有 `args_written`，同步更新。以下为这组测试的主要选项。

```text
--max-context 262144 --kv int8 --kv-resident 8192
--expert-cache 1184 --vram-reserve-mib 1664
--pool-workers 10 --pcie-frac 0.40 --ple-io ram
--suffix-draft 0
```

在同目录的 `run.shared-settings.json` 设置 `{"reasoning_budget_tokens": 32768}`。Windows 大页需要“锁定内存页”权限和足够可用的物理内存。不同设备请按实际显存余量调整专家缓存。

### 3. 启动并连接客户端

在仓库根目录运行以下 PowerShell 命令。首次使用时创建命名配置，以后直接启动即可。若 8080 已被占用，请使用空闲端口并同步修改客户端地址。

```powershell
$config = Read-Host '请输入 run.json 的完整路径'
python terminal/strata.py profile create iq3-high --from-config "$config"
python terminal/strata.py profile validate iq3-high
python terminal/strata.py runtime start --profile iq3-high --plan
python terminal/strata.py runtime start --profile iq3-high --wait 300
Invoke-RestMethod http://127.0.0.1:8080/health
```

| 客户端字段 | 测试值 |
|---|---|
| OpenAI 兼容 API | `http://127.0.0.1:8080/v1` |
| 模型 ID | `qwen3.8-flash-next-iq3_s`，以 `/v1/models` 为准 |
| 思考强度 / 温度 | `high` / `1.0` |
| 上下文容量 / 最大输出 | `262144` / `65536` |

检查 `/health` 的模型和上下文上限。在本次启动日志中查找 `large pages (2097152 B)`、`STRATA_ADAPT_FETCH=2` 和实际专家槽数。样机在 `--expert-cache 1184` 下分配到 1,523 槽。8192 为显存常驻窗口，超出部分通过流式 KV 管理。可以用下面的请求检查服务能否返回正文。PowerShell 中的模型名如有不同，请按 `/v1/models` 的结果调整。

```powershell
$body = @{
    model = 'qwen3.8-flash-next-iq3_s'
    messages = @(@{ role = 'user'; content = 'Compute 137 * 29. Reply with digits only.' })
    reasoning_effort = 'high'
    temperature = 1.0
    max_completion_tokens = 65536
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/v1/chat/completions' -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

预期答案为 `3973`。使用完毕后，可单独停止服务。

```powershell
python terminal/strata.py runtime stop --profile iq3-high --wait 100
```

## 性能实测

**平台**　Windows 11 x64 · Ryzen 9 5900X · 128 GiB DDR4-3200 · RTX 3080 Ti 12 GiB · CUDA 13 · 单卡、单请求。模型为 Qwen3.8 Flash Next GSQ-RCO-IQ3_S。以下解码速度均含思考 token。合并速度按总生成 token 数除以总解码秒数计算。

### 官方安装版与推荐配置

两组均为 High、温度 1.0、256K 上限、INT8 KV、32,768 思考预算和 65,536 最大输出。使用相同的五道合成题，均未复用输入。下表单位为 token/s。

| 任务 | 输入 token | 官方 0.1.73 | IQ3 0.1.79 | 解码速度变化 |
|---|---:|---:|---:|---:|
| 算术 | 70 | 31.89 | 36.81 | +15.4% |
| Python 输出 | 83 | 34.17 | 37.28 | +9.1% |
| 工具调用 | 310 | 35.62 | 36.83 | +3.4% |
| 文本检索 | 5,308 | 34.12 | 39.65 | +16.2% |
| 分组统计 | 178 | 34.58 | 41.17 | +19.1% |
| **五项合并** | | **34.29** | **39.23** | **+14.4%** |

- 官方组每题 3 次，种子 101、202、303，合计 2,214 token / 64.571 秒。使用 8 个工作线程、自动 PCIe 分配、32,768 常驻 KV、1,536 MiB 显存预留及 `ADAPT_FETCH=0`。
- 推荐组每题 1 次，依次使用种子 10401–10405，合计 622 token / 15.857 秒。使用上方的 10 线程配置。两组的答案或工具参数检查均通过。
- **14.4% 是两次历史测试的差距。** 采样、输出长度、引擎和调度配置同时变化，无法从这组数据分离升级或单项代码改动的贡献。

推荐组另外完成了跨窗口检索和几何推理。两项均无官方配对数据，单独列出。

| 任务 | 输入 token | 生成 token | 其中思考 | 解码 token/s | 请求总秒数 |
|---|---:|---:|---:|---:|---:|
| 跨窗口检索 | 21,653 | 269 | 262 | 42.36 | 16.298 |
| 几何推理 | 188 | 2,020 | 1,993 | 40.34 | 50.889 |

七项共生成 **2,911 token**，解码 72.282 秒，请求总计 89.938 秒。最低采样空闲显存 1,187 MiB。工具题检查调用次数、函数名、参数和结束标记，未执行外部操作。几何题大部分输出为思考，长篇正文速度需另测。七项通过仅说明这些样例符合预期。

[逐请求数据 high.csv](docs/bench-results/iq3-cuda/high.csv) · [查看合成题与检查逻辑](specs/002-iq3-exact/bench.py)

### 大页对照

同一 0.1.79 引擎，10 个工作线程，专家区 46.84 GiB，实际 1,701 槽，显存预留 1,344 MiB。每个配置冷启动一次，预热 64 token，随后以相同提示词、温度 0、种子 42 连续生成 3 次，每次 512 token。表中为解码速度中位数，单位 token/s。

| PCIe 分工 | 4 KiB 普通页 | 2 MiB 大页 | 变化 |
|---|---:|---:|---:|
| 固定 40% | 40.08 | 42.04 | **+4.9%** |
| 自动分配 | 44.77 | 43.47 | **−2.9%** |

固定组按次序配对，三对生成 ID 摘要、显存命中和 CPU / PCIe 专家数全部一致。自动组输出有差异。结果只支持在对应条件下评估大页。另一次 1,701 槽对照的空闲显存最低为 925 MiB，因此日常配置调低了缓存，给桌面负载留出余量。

[逐轮数据 pages.csv](docs/bench-results/iq3-cuda/pages.csv) · `pair_output_identical` 为 1 表示该轮两个页大小的生成 ID 摘要相同。

### 服务端代码对照

使用 Python 3.10.9，直接比较上游 `68d642db5` 和本项目的服务端实现。下表为交替运行的中位耗时，单位 ms。无需加载模型。

| 操作 | 次数 / 版本 | 上游 | 本项目 | 耗时减少 |
|---|---:|---:|---:|---:|
| 流式解析裸 JSON | 5 | 256.376 | 42.959 | 83.2% |
| 流式解析带 arguments 标签的 JSON | 5 | 247.291 | 42.055 | 83.0% |
| 序列化 8,192 个 token ID | 11 | 0.931 | 0.688 | 26.1% |
| 序列化 221,184 个 token ID | 11 | 32.726 | 26.256 | 19.8% |

工具参数值长 41,007 个字符，每次送入 4 个字符。脚本检查事件、正文、调用名和解析参数一致，忽略随机工具 ID。序列化对照检查命令文本一致。**这些数字只描述 Python 处理耗时**，不代表模型解码提速或长上下文推理吞吐。

[逐轮数据 server.csv](docs/bench-results/iq3-cuda/server.csv) · [查看微基准](specs/001-iq3-zen3/bench_server.py)

## 如何复测

从仓库根目录执行。服务端性能脚本需要读取指定的上游提交，首次执行前先获取它。单元测试使用模拟引擎。

```powershell
git fetch --no-tags --depth=1 https://github.com/Niko1221/Strata.git 68d642db54d4e41054f74ff09d9d173dbcaa446d
python specs/001-iq3-zen3/bench_server.py
Push-Location terminal
python -m unittest serve.test_parser_json_args serve.test_server
Pop-Location
```

<details>
<summary>复测 High 和大页时如何控制变量</summary>

- 启动本地兼容服务，确认只有测试脚本发送请求。以下脚本读取推理日志核对计时，要求模型 ID、上下文和共享设置与脚本预期一致。输出文件采用追加写入，请为每组选择新文件。参数 `10401` 表示五项共用一个种子，适合两版配对复测。历史表中每题的种子见 CSV。
- `--svg` 可额外检查几何题。历史上的跨窗口题另用 1,360 行记录，依次为 `record_{i:04d} has value {(i*179+911)%99991}.`，每行以换行结束，i 从 0 开始。末尾追加 `Give the value of record_0137. Reply only with digits.`，预期值为 `25434`。

```powershell
$log = Read-Host '请输入当前引擎日志的完整路径'
python specs/002-iq3-exact/bench.py 8080 "$log" high high-run.jsonl 10401 --share 0.4 --svg
```

- 大页基准使用 `--expert-cache 1320`、`--vram-reserve-mib 1344` 和 `--pcie-frac 0.40`。普通页组设 `STRATA_NO_LARGEPAGES=1`，大页组移除该变量，重启后核对日志。关闭逐层探针，按相同轮次比较。原测试使用引擎直接生成，聊天模板与复用策略不同会影响结果。提示词如下。

> Write a complete Python implementation of a B-tree with insertion, deletion, traversal and randomized tests. Include detailed comments and at least 200 lines of code.

</details>

更多内容见 [逐层计时说明](IQ3.md#验证与测量)、[引擎测试](engine/tests/core/) 和 [上游使用说明](README.upstream.md)。保留 [MIT 许可证](LICENSE) 和 [第三方声明](notices/)。
