# Strata IQ3

Unofficial Strata source snapshot for Qwen3.8 Flash Next IQ3_S on Windows and CUDA. Includes experimental expert scheduling, CPU kernels, GPU timing and streaming tool parser changes.

这是基于 [Strata](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) 的独立源码项目，针对 Qwen3.8 Flash Next GSQ-RCO-IQ3_S 的单卡推理。上游基线为 `68d642db5`，引擎版本为 0.1.79。仓库不提供模型权重包或定制版安装包。上游安装器和自动更新可能会使用官方引擎，体验这里的改动需要自行编译并选用本次构建的可执行文件。

## 从哪里开始

- [IQ3 参数和验证步骤](IQ3.md) 给出 High、256K、大页和无草稿模式的配置示例。
- [上游使用说明](README.upstream.md) 和 [源码安装文档](docs/SOURCE_INSTALL.md) 介绍模型准备和运行环境。
- [上游许可证](LICENSE) 和 [第三方声明](notices/) 随源码保留。项目未沿用上游的发布工作流。

## 主要改动

| 位置 | 内容 |
|---|---|
| [专家调度](engine/src/core/expert_source.cpp) | 缓存候选筛选、按层统计和 CPU / GPU 分工实验 |
| [CPU 内核](engine/src/kernels/cpu/) | AVX2 专家行调度、可选的 IQ2_S 和 IQ3_S 索引实现 |
| [CUDA 内核](engine/src/kernels/cuda/verify_kernels.cu) | 专家传输、行收集与计算重叠实验 |
| [逐层计时](engine/src/core/verify.cpp) | 区分层间耗时、主机计划和 GPU 可见等待 |
| [生成统计](engine/src/program/generate.cpp) | 每请求的专家准入、草稿和路由计数 |
| [兼容服务](terminal/serve/) | 流式工具参数解析及 token 序列化改动 |
| [验证工具](specs/) | 合成请求、算子微基准和日志分析脚本 |

大页和 `STRATA_ADAPT_FETCH=2` 是上游已有能力。下方构建示例保留原生路径，实验内核按需启用。未确证任何通用加速比例。请在相同模型、输入、采样、生成长度和缓存条件下复测。

## 编译 CUDA 引擎

示例针对 CUDA 架构 sm_86。先按源码安装文档准备支持 C++20 的编译器、CUDA Toolkit、CMake 和 Ninja。在可调用编译器的终端，从仓库根目录运行以下命令。

```sh
cd engine
cmake --preset cuda-compile -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_IQ2S_BMI2=OFF -DSTRATA_IQ3S_BMI2=OFF -DSTRATA_CACHE_SCAN_X64=OFF
cmake --build build/cuda-compile --target strata --parallel 4
```

Windows 构建产物通常为 `engine/build/cuda-compile/strata.exe`。其他显卡请修改架构参数。设置本地运行配置的 `exe` 指向刚编译的引擎，保留已有模型和分词器路径。源码中的其他后端沿用上游实现，本项目的 IQ3 运行示例只针对 CUDA。

## 检查

服务测试使用模拟引擎。在仓库根目录运行以下命令。

```sh
cd terminal
python -m unittest serve.test_parser_json_args serve.test_server
```

引擎的独立测试在 [engine/tests/core](engine/tests/core/)。在 CUDA 测试构建中启用 `STRATA_BUILD_TESTS` 可运行 `iq3_dynamic_test`、`iq3_schedule_test` 和 `iq3_fetch_test`。扫描测试另需启用 `STRATA_CACHE_SCAN_X64` 并使用固定槽布局。
