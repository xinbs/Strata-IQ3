# IQ3_S 单卡运行参考

以下参数用于已准备好模型的 Windows CUDA 环境。使用已有配置的副本，先在本机回环地址验证。不要将含有本机路径、口令或会话内容的运行文件提交到仓库。

## 运行参数

保留已有模型的权重、专家包、分词器和视觉组件路径。合并下列选项，已有同名参数直接替换。显存容量、桌面占用和专家布局会影响可用槽数。

```text
--max-context 262144 --kv int8 --kv-resident 8192
--expert-cache 1184 --vram-reserve-mib 1664
--pool-workers 10 --pcie-frac 0.40 --ple-io ram
--suffix-draft 0
```

关闭 MTP，移除 `--mtp` 模型路径和 `--spec-min-p`。不启用速度投影、路由裁剪或实验性 `STRATA_IQ3_*` 开关。以下字段可合并到本地运行 JSON。它仅展示开关和环境变量，完整配置需包含对应模型和引擎的路径。

```json
{
  "mtp": false,
  "env": {
    "STRATA_NV_CHUNK": "0",
    "STRATA_ADAPT_FETCH": "2",
    "STRATA_ADAPT_ASYNC": "0",
    "STRATA_ADAPT_OVERLAP": "0",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_SPEC_DEPTH": "1",
    "STRATA_SPEC_COUPLED": "0",
    "STRATA_DECODE_TIMING": "1"
  }
}
```

服务共享设置使用 `reasoning_budget_tokens` 32768。客户端使用 `reasoning_effort` 为 `high`、温度 1.0、最大输出 65536。256K 为上下文容量，8192 为显存驻留窗口。请确保系统内存足以容纳权重和缓存。

## 验证与测量

1. 从启动日志确认实际使用的引擎和模型，检查 `STRATA_ADAPT_FETCH=2`、专家槽数和剩余显存。Windows 大页依赖“锁定内存页”权限和可用内存，日志出现 `large pages (2097152 B)` 才说明分配成功。检查长输入预填阶段的显存余量。
2. 单点测试采用固定提示词、温度 0、64 token 预热和 512 token 生成。记录 token ID 摘要、命中数和耗时。对比时固定 PCIe 分工。再用 High 请求核验回答和工具调用。脚本 [bench.py](specs/002-iq3-exact/bench.py) 面向本机兼容 API，运行前查看其参数与模型名。
3. 单独分析 48 层模型的 47 段层间时间时，使用单卡、单 token、主机规划和未融合的等待路径。设置 `STRATA_GAP_PROFILE=1` 读取两个等待边界，或设置为 `2` 记录详细阶段。不要同时设置 `STRATA_VERIFY_PROFILE`。用 [gap_report.py](specs/005-iq3-overlap/gap_report.py) 读取每种模式的独立日志。主机工作与设备并行，不能再次加到总时间。测速前关闭诊断开关。
4. 分析脚本使用各自的输入格式，原始请求和日志需自行生成。早期脚本 [bench_server.py](specs/001-iq3-zen3/bench_server.py) 通过 Git 读取上游基准。仅在需要该脚本时，从上游取回指定提交。

```sh
git fetch --no-tags --depth=1 https://github.com/Niko1221/Strata.git 68d642db54d4e41054f74ff09d9d173dbcaa446d
```
