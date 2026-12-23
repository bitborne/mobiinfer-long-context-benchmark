# QSA 稀疏 FA 实测进展（2026-12-23）

## 已完成
- 代码修改（见 code_changes.patch）：
  1) src/models/qwen4exp.cpp: 图级按 query 行拆分 FA，开关 LLAMA_Q4_QSA_ROW_FA=1（默认关）。
  2) ggml/src/ggml-hexagon/htp/flash-attn-ops.c: HMX FA 内核内多行 mask 压缩失败时逐行 retry（<=8 行）。
- 实验版运行包：/root/mobiinfer_cache/mobi_pkg_sparse.tgz（包含图级拆分版 host 库；HTP v85 新内核单独在 build-sparse/ggml/src/ggml-hexagon/libggml-htp-v85.so）
- 新会话 QDC id sa1143615（已按用户要求关闭）。

## 结果（32K，Qwen4 Q2_K，SM8975）
- 基线关闭：FA 15.47 ms/step，DSP 合计 68.3 ms/step；端到端 warm 95.3 / 112.5 ms/step（28.0 / 23.7 tok/s）。
- 图级 6 次独立 FA（LLAMA_Q4_QSA_ROW_FA=1）：FA 10.52 ms/step，DSP 63.3 ms/step；端到端 98.4 / 106.8 ms/step（27.1 / 25.0 tok/s），输出 md5 与基线完全一致。结论：FA 阶段 −32%，但多 50 次 HTP 调用开销吃掉收益，端到端基本持平。
- HTP 内核内逐行回退（旧 host + 新 v85 skel，16 步 profile）：FA 8.63 ms/step，DSP 61.4 ms/step；端到端 warm 91.3 / 90.8 ms/step（29.2 / 29.4 tok/s，约 +4~5%）；但设备 load average≈48，重复波动大；32K 输出 md5 有 1 次为基线、2 次为另一哈希（4K 对照旧内核也存在自适应草稿宽度导致输出变化），尚需固定草稿宽度做严格等价性验证。
- 设备当时负载很高（load avg 48），绝对时间波动 10-15ms，需要更严格控制后再下结论。

## 原始文件
- bench32k.log / results.jsonl：图级拆分 32K off/on 重复测量
- prof_sparse_off.txt / prof_sparse_on.txt：图级拆分 off/on 逐算子 trace
- prof_kernel.txt：HTP 内核逐行回退 32K profile
- code_changes.patch：两处源码修改（未提交进公开仓库）

## 明天继续
1. 固定草稿长度（关闭 io-adaptive 或固定 SPEC_DRAFT_N_MAX），在 32K/16K 做 old skel vs new skel 严格 A/B（各 3~5 次，交错）并比较 token 序列一致性。
2. 若内核版稳定 +4~5%：评估是否值得继续优化共享 union gather；若只有 4~5%，如实写入报告，不改 15.7% 原测算（注明实测仅 +x%）。
3. 注意 QDC 会话关闭后手机缓存丢失；本地模型 /root/models/qwen4-q2k 完整，运行包缓存完整。

---

# 2026-12-23 新会话（sa1145106）续测结果

## A. 稀疏 FA 严格 A/B（固定 n_max=5、自适应关闭、32K）
- 设备基线负载更高（load≈48，prefill 370–640 tok/s 波动 1.7x）。
- 旧内核：94.34 / 95.37 ms/step；新内核：101.47 / 88.87 ms/step（各 2 次，交错）。**无稳定端到端收益**，噪声主导。
- 输出：旧内核始终 md5 004f…（len 521，draft_n 228）；新内核始终 md5 b56f…（len 526，draft_n 231）。
- 首处分歧在第 400 字符：旧 “two themes” vs 新 “two recurring texts”。
- **2K 对照**（不触发稀疏路径）：新旧内核输出完全一致（md5 eabb…），说明差异仅来自稀疏路径的浮点归约顺序，greedy 在接近相等处翻 1 个 token；非内存写坏。
- 结论：机制已证（上次 FA 15.5→8.6 ms），端到端收益不具备统计显著性，不纳入主改进。

## B. 投机验证策略（本轮真正有效的方向）
4K n_max 链式扫描（n_max=3..8）：
- n=3: 2.29 tok/step, 44% accept, 74.9 ms/step, 30.8 tok/s
- n=4: 2.29, 33%, 86.5 ms, 26.8 tok/s
- n=5: 2.25, 25%, 83.4 ms, 26.9 tok/s
- n=6: 2.17, 20%, 154 ms, 14.1 tok/s
- n=8: 2.29, 19%, 197 ms, 11.6 tok/s
→ 验证行数超过 6（即 n_max≥6）步耗翻倍以上，**6 行是快路径上限**，不应再加大 n_max。

DDTree（每步仍在 6–8 行预算内，树状分配）：
- 4K：DDTree n8 2.78 tok/step（链 2.25–2.29），85.7/99.3 ms/step，28.0–32.5 tok/s
- 16K 交错 A/B：链 n5 2.03 tok/step，90.9 ms，22.4 tok/s；DDTree n8 2.0 tok/step，87.9 ms，22.8 tok/s → **基本持平**
- **32K 交错 A/B（3 轮，自适应关）**：链 n5 2.67 tok/step、89.7 ms、**29.7 tok/s**；DDTree n8 4.00 tok/step、97.6 ms、**41.0 tok/s**（每轮 40.7/41.0/41.4），**+38%**
- 32K 自适应开（App 默认）：adapt_chain 28.7 tok/s（93.0 ms）；adapt_ddtree 40.8 tok/s（98.1 ms），**+42%**
- 32K DDTree 日志：acceptance 0.623 (96/154)，ddtree calls=62，chain_fastpath=40 (64.5%)，tree_steps=22，branch_wins=6。
- 注意：DDTree 与链式在该 greedy 任务上 content 长度不同（526 vs 551），接受率从 35% 升到 62%，是分支覆盖提高了至少一条路径被接受的概率；不同验证批形状本身也会带来浮点差异，需报告注明。

## 本轮文件
- ab_kernel_results.jsonl / ab_32k.log / ab_2k.log：稀疏 FA 严格 A/B
- check_text.py / text_old.txt / text_new.txt：32K 文本分歧定位
- spec_sweep_results.jsonl（各阶段原始）、ddtree_summary.csv（汇总）
- sweep_4k_ddtree.jsonl / ab_ddtree_16k.jsonl / ab_ddtree_32k.jsonl / ab_adapt_32k.jsonl
- spec_sweep.py / ab_ddtree.py / ab_adapt.py / ab_kernel.py
- 运行脚本更新：run_qwen4_server.sh 支持 ${EXTRA_ARGS:-} 透传（--spec-ddtree）

---

# 补测（14:10–14:20）：接受率自适应草稿宽度 `LLAMA_SPEC_ADAPTIVE=1`

- 更正：此前“App 默认 = 自适应开”仅指 io-adaptive（`LLAMA_SPEC_ADAPTIVE` 缺省为 false）。本轮用 `ab_adaptwidth.py` 4 配置交错 × 2 轮，32K/4K。
- 32K：io-only 2.72 tok/step, 36.0%, 95.4 ms, 28.6 tok/s；adw 2.42, 45.5%, **81.6 ms, 29.6 tok/s (+3.4%)**；adw_ioff 2.51, 46.1%, 105.0 ms, 25.1（波动大）；DDTree n8+adw 4.00, 62.3%, 100.3 ms, **39.9 tok/s (+39% vs io-only)**。
- 4K：io-only 2.27, 26.4%, 84.3 ms, 26.9 tok/s；adw 2.25, 38.6%, **73.6 ms, 30.6 tok/s (+13.7%)**；adw_ioff 2.13, 35.2%, 85.6 ms, 24.9；DDTree+adw 2.33, 37.8%, 78.5 ms, 29.7。
- 日志确认 adw 生效：`adaptive spec enabled: n_min=3, n_base=5, n_max_cap=5`；`io-adaptive plans=51 avg_k=3.61`。
- 文件：ab_adaptwidth_32k.jsonl（=ab_adaptwidth_32k 前的 spec_sweep_results）、ab_adaptwidth_4k.jsonl、ab_adaptwidth_32k.log、ab_adaptwidth_4k.log、adaptwidth_summary.csv（在公开仓库 results/followup_2026-12-23/）
- 已更新公开仓库：report.md/html/pdf §7.4、experiment-method.md/html/pdf E14b、README、adaptwidth_summary.csv，待推送。
