# 第一轮预实验数据（v1 提示词）

这些文件是正式实验前用 v1 提示词测得的数据，**未用于最终报告和汇总表**，仅作实验过程留档：

- `baseline_v1.jsonl` / `baseline_spec.jsonl`：v1 基线请求的原始 timings（两者内容相同，后者是早期命名）。
- `ttft.jsonl`：v1 流式首字延迟，存在首块仅为换行符 `"\n\n"` 的判定伪影。

v1 提示由上游 `bench/kv_first_pressure_bench.py` 的 `build_long_prompt` 生成，不同长度文本内容与结尾问题不同，
导致 DFlash2 接受率在 33%–52% 之间大幅变化、无法公平比较。正式实验改用固定开头/结尾问题、只改变中间段落数的 v2 提示集。
