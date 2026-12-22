# NOTICE

本仓库的实验工作基于以下开源项目与模型：

- **MobiInfer Android** `v0.5.7`（versionCode 25，commit `9e44f47`）
  来源：https://github.com/IPADS-SAI/Mobiinfer-Android
  许可：Apache License 2.0（见根目录 `LICENSE`）

- **Qwen4-35B-A3B Q2_K（Hexagon 适配版）**
  来源：https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k
  模型权重不包含在本仓库中；仅提供 SHA256 校验清单。

本仓库新增的实验脚本、报告与测量数据由实验作者整理，同样以 Apache License 2.0 发布。
`experiments/make_prompts_v2.py` 中内联的段落文本取自上游基准脚本
`bench/kv_first_pressure_bench.py`（Apache-2.0），用于保证提示词构造可独立复现。
