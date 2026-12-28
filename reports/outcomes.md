# 最终成果：DDTree 树状验证 + lookahead 预取判据修复

本页汇总项目中**两个经过严格交错 A/B、可复现的正收益成果**：DDTree 树状验证与 lookahead 预取判据修复。另外两个稀疏化方向（FA 对半重试、QSA 块级 top-k）在第 8 次真机上的验证结果见 [FA 与块级 top-k 验证专页](fa-retry-2026-12-24.html) 与[实验记录第 8 次](sessions.html#s8)。 第 9 次转到上游 `dev` 后完成的 **QSA 32K+ 整 mask 常驻**（PR #567）已被维护者合并：四架构仿真 32K mask 压实约 4.6×（v81 710,517→154,032 pcycles），SM8850 真机目标 FA 4.06→3.77 ms/步（−7.1%）、输出 md5 18/18 一致，9 轮端到端点估计 −5.2% 但 CI 跨 0；维护者 v79 补测约 −12%。详见 [QSA 32K+ 验证专页](qsa32k-pr-2026-12-25.html)，其 64K+ prefill 仿真深化见 [第 10 次专页](qsa64k-followup-2026-12-27.html)。该深化原型已在 SM8850 真机验证（[第 11 次专页](qsa64k-device-2026-12-28.html)）：v2 修正数值顺序后 32K/16K/4K md5 与 stock 全一致，但 32K prefill 端到端仅 −0.3%（噪声）、op 级 FA 时间持平，**未转化为真机收益**。

| 成果 | 实现方式 / 是否改代码 | 32K Decode 变化 | 是否无损（输出是否完全一致） | 适用边界与代价 |
|---|---|---:|---|---|
| **① DDTree 树状验证**（`--spec-ddtree`，`n_max=8`） | **调用引擎原生开关，0 行代码改动**，不换任何 `.so` | 29.7 → **41.0 tok/s（+38%）**；保留默认 io-adaptive 时 28.7 → 40.8（+42%） | **非逐 token 等价**：输出文本与链式不同（526 → 551 字符），但每步仍由目标模型精确验证 | 16K 该提示上持平（22.4 → 22.8 tok/s）；4K 小幅提升；用于生产前需质量评估 |
| **② lookahead 预取判据修复**（C3 PR 补丁） | **改源码**：`src/llama-moe-adaptive-prefetch.h` 等 3 文件（源码 +42/−4 含注释，测试 +50/−13），重编替换 `libllama.so` + `libllama-common.so` | 81.94 → **79.32 ms/步**（对应 **32.55 → 33.62 tok/s，+3.3%**） | **完全无损**：输出 md5、接受率、每步 token 数、总步数与 stock 完全一致 | 4K +2.4%；16K 样本少且输出分叉仅作参考；保留其它自适应保护逻辑，未提上游 PR（patch 已就绪） |

两个成果的机制**正交**：成果①改“**每一步产出多少 token**”，成果②改“**每一步等闪存读专家的时间**”。但要注意二者**不能直接拿各自表里的步耗相减**来估算合并效果（见文末“两者叠加估算”的专门说明）。

---

<a id="outcome1"></a>
## 成果 ①：DDTree 树状验证（32K +38%，不改代码）

### 问题：为什么不能直接把链式草稿加宽

投机解码（speculative decoding）的工作方式是：小模型（这里是 DFlash2，5 层、328 MB）每步先快速猜 `n_max` 个候选 token，主模型（Qwen4-35B）一次前向同时验证 `1 + n_max` 行 query（下面加粗验证行数是为了区分 `n_max` 与行数：链式 `n_max=5` → 验证 **6 行**）。

我们在第 3 次用 4K 提示扫描了链式 `n_max = 3/4/5/6/8`（`LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_IO_ADAPTIVE=0`，其它开关不动）：

| `n_max`（验证行数 = `n_max+1`） | 每步产出 tokens | 草稿接受率 | 每步耗时 ms/步 | Decode tok/s |
|---|---:|---:|---:|---:|
| 3（4 行） | 2.29 | 44.4% | 74.9 | 30.8 |
| 4（5 行） | 2.29 | 33.0% | 86.5 | 26.8 |
| **5（6 行，基线）** | 2.25 | 25.4% | **83.4** | **26.9** |
| 6（7 行） | 2.17 | 20.5% | **154.2** | **14.1** |
| 8（9 行） | 2.29 | 18.8% | **197.0** | **11.6** |

> **表注**：横轴只变了 `SPEC_DRAFT_N_MAX` 一个环境变量（`run_qwen4_server.sh` 把它同时传给 `--spec-draft-n-max` 和 `LLAMA_QWEN4_RS`）。看粗体两行对比：`n_max` 从 5 加到 6（验证行数 6 → 7）时，每步 token 数几乎没变（2.25→2.17），但**每步耗时从 83.4 ms 翻倍到 154.2 ms**。原因是 6 行是 HTP 该 verify 形状快路径的上限，超过 6 行内核 tiling/执行路径落入慢路径；加上链式越往后猜得越偏（接受率从 25% 掉到 20%），所以“加宽链式”彻底走不通。原始数据：`results/followup_2026-12-23/sweep_4k_nmax.jsonl`。

### 做法与开关（对比了什么场景）

DDTree 的思路是：**不增加单条链的深度，而是把同样有限的验证行预算分配成一棵带分支的候选树**。当主链某个位置有两个可能的候选 token 时，树把两条分支都放进 verify 批里一次验证；目标模型只要认可其中某条前缀，下一步就能沿着这条前缀多接受 token。引擎日志显示 32K 下 64.5% 的调用走了链式快路径（`chain_fastpath=40/62`），22 次展开成树步，其中 6 次由非主链分支获胜（`branch_wins=6`）——**大部分步仍然是普通链式快路径，只在链式把握不足时才展开树**。

**本次 A/B 具体开关与环境变量清单**（脚本 [`ab_ddtree.py`](../experiments/ab_ddtree.py) 和 `spec_sweep.py`）：

| 项目 | 对照组：`chain_n5`（链式） | 实验组：`ddtree_n8`（DDTree） | 是否相同 |
|---|---|---|---|
| 可执行文件与所有 `.so` | stock v0.5.7（同一份构建） | stock v0.5.7（同一份构建，未重编未换库） | **完全相同** |
| 草稿宽度 `SPEC_DRAFT_N_MAX` | `5`（6 行 verify） | **`8`** | **不同（主动改的变量）** |
| DDTree 开关 `EXTRA_ARGS` | `""`（不传 `--spec-ddtree`） | **`"--spec-ddtree"`** | **不同（主动改的变量）** |
| 草稿长度自适应 `LLAMA_SPEC_ADAPTIVE` | `0`（关） | `0`（关） | 相同（显式关，排除干扰） |
| IO 草稿自适应 `LLAMA_SPEC_IO_ADAPTIVE` | `0`（关） | `0`（关） | 相同（显式关） |
| KV Cache 量化 `CTK / CTV` | `q8_0 / q8_0` | `q8_0 / q8_0` | 相同 |
| `CTX_SIZE` | 32K=`34048`、16K=`16896`、4K=`8192` | 与对应档位完全相同 | 相同 |
| 提示与采样 | `req2_{32k,16k,4k}_128.json`：`n_predict=128, temp=0, seed=42, cache_prompt=false, ignore_eos=true` | 同一文件 | 相同 |
| 重复与预热 | 32K 交错 **3 轮**（每轮先 A 后 B），每轮先 1 次 warmup（`rep=-1` 不计入统计）再 1 次正式测量 | 同左 | 相同 |
| 保留默认 io-adaptive 的补充实验 | `ab_adapt.py`：`extra_env=""`（不设上面两个自适应变量，`LLAMA_SPEC_IO_ADAPTIVE` 按源码默认开 1） | 仅 `SPEC_DRAFT_N_MAX=8` + `EXTRA_ARGS="--spec-ddtree"`，其余 `extra_env=""` | 见表中“App 默认自适应”两行 |

### 数据与图 5 解读

![DDTree vs 链式](../results/figures/fig5_ddtree.png)

> **图注（图 5 怎么看）**：**左子图**比较 Decode 吞吐（tok/s，越高越好）：灰柱是链式 `n_max=5`，蓝柱是 DDTree `n_max=8`；柱顶百分比按**各组中位数之比**计算（32K `41.0/29.7 ≈ +38%`，16K `22.8/22.4 ≈ +2%`，4K 中位约 `30.2/26.9 ≈ +12%`）。**右子图**比较每 verify 步实际输出的 token 数：32K 从 2.67 涨到 4.00（+50%），4K 从 2.25 涨到 2.78（+24%），16K 基本持平（2.03→2.00）。右图显示每步产出 token 明显增加，结合步数减少抵消单步约 8 ms 的增量后，左图 32K 端到端 decode 净提升 38%。

| 上下文（轮数与开关） | 配置 | 每步 tokens | 接受率 | 每步 ms | Decode tok/s | 相对链式 |
|---|---|---:|---:|---:|---:|---:|
| **32K**（两个自适应关，3 轮交错） | 链式 n5 | 2.67 | 34.6% | 89.7 | 29.7 | — |
| **32K**（两个自适应关，3 轮交错） | **DDTree n8** | **4.00** | **62.3%** | 97.6 | **41.0** | **+38%** |
| 32K（保留默认 io-adaptive，2 轮交错） | 链式 n5 | 2.67 | 34.6% | 93.0 | 28.7 | — |
| 32K（保留默认 io-adaptive，2 轮交错） | **DDTree n8** | **4.00** | **62.3%** | 98.1 | **40.8** | **+42%** |
| 16K（两个自适应关，2 轮交错） | 链式 n5 → DDTree n8 | 2.03 → 2.00 | 21.2% → 21.2% | 90.9 → 87.9 | 22.4 → 22.8 | 约 +2%（持平） |
| 4K（两个自适应关） | 链式 n5 → DDTree n8 | 2.25 → 2.78 | 约 25% → 37% | 83.8 → 85.7–99.3 | 26.9 → 28.0–32.5 | 逐次 +4~21%（图中中位比 +12%） |

> **表注（怎么读与注意什么）**：
> - **三轮逐次数值（32K，自适应关）**：链式三轮 Decode 为 `30.89 / 29.72 / 23.24 tok/s`，DDTree 三轮为 `40.72 / 40.98 / 41.36 tok/s`。链式第 3 轮掉到 23.24 是设备负载波动所致；DDTree 三轮非常集中。即便用链式最好的 30.89 比 DDTree 最低的 40.72，也高出 32%。
> - **步数与 token 守恒关系**：验证步数 = `predicted_n − accepted`。链式接受率 34.6% 时每步出 2.67 token（例如 128 token 约 48 步）；DDTree 接受率 62.3% 时每步出 4.00 token（128 token 只需 32 步），步数减少约 1/3，抵消每步多花约 8 ms 后净提速 38%。
> - **4K 的区间为什么比 +12% 宽**：4K 步耗只有 80–99 ms，对负载噪声敏感，DDTree 各次落在 28.0–32.5 tok/s，所以对链式 26.9 tok/s 的比值范围是 +4% 到 +21%；因此 4K 的整体结论是“有小幅提升但逐轮波动较大”。
> - **接受率与每步 tokens 的关系**：`accept` 是 `accepted / draft_n`（分母是发出的草稿数，n_max=8 发出的草稿总数比 n_max=5 多）；每步 tokens 用 `predicted_n / steps` 实测，两者口径都已核对原始 `ab_ddtree_32k.jsonl`。

### 为什么 DDTree 输出与链式不同（代价与适用边界）

DDTree 每一步的目标模型验证本身是精确的：对树里的每条候选前缀，目标模型都算出真实的 logits，只有等于目标贪心选择的草稿 token 才被接受。**但它允许“非主链分支获胜”**：假设链式草稿在主位置押注 token A（结果目标模型想选的是另一条分支里的 token B），链式只能拒绝 A、退回目标模型给的那个 token；DDTree 因为树里恰好包含 B 所在的分支，就能直接接受 B 并继续往后走。由于两条路径在中间某步接受的前缀 token 不同，后续上下文历史不同，**整条 128-token 序列自然不再是链式那一条序列**（本例长度从 526 字符变成 551 字符）。

- 这不等于“输出错了”——每个被接受的 token 都是目标模型在当时上下文下的高概率贪心结果；但它确实**改变了生成的具体回答**，所以不能像 lookahead 补丁那样宣称“逐 token 无损”。上线前需要按业务标准做质量/一致性评测。
- **原始数据**：`results/followup_2026-12-23/ab_ddtree_32k.jsonl`、`ab_ddtree_16k.jsonl`、`sweep_4k_ddtree.jsonl`、`sweep_4k_nmax.jsonl`、`ab_adapt_32k.jsonl`、`ddtree_summary.csv`；脚本 [`experiments/ab_ddtree.py`](../experiments/ab_ddtree.py)、[`spec_sweep.py`](../experiments/spec_sweep.py)、[`ab_adapt.py`](../experiments/ab_adapt.py)。

---

<a id="outcome2"></a>
## 成果 ②：lookahead 预取判据修复（PR 补丁，32K +3.3%，输出无损）

### 问题：预取明明在工作，控制器却把它关了

MoE 专家槽位有“预读池”（lookahead prefetch，基线深度 `K=4`）：在算当前层的同时，预读未来窗口可能用到的专家，把读闪存的延迟藏到 NPU 计算后面。自适应控制器在“窗口自命中率（不算预取命中）很高”时，会把深度从 4 降到 0（关闭预读，省掉同步与图切换开销）。

它的降档判据之一是 `pf_share = pf_used / unique_experts < 1.5%`（`pf_share_pct < zero_pf_share_cap_pct(1.5)`，在源码里与 `pf_hit < 35` 用 `||` 连接）。问题在于**分母错了**：

- 深度 K=4 的预取器每层最多只能提前准备 **4 个槽位**，而每层实际路由涉及约 **29 个 unique 专家**（窗口统计 unique≈1200 分摊到 40 层）；
- 因此 `pf_used / unique` 的**理论结构上限只有 4/29 ≈ 13.8%，真机实测稳态只有约 1%**——无论预取是闲着还是正在积极干活，`< 1.5%` 几乎恒成立；
- 而且判据用 `||`（或）连接，意味着只要这一个条件成立，哪怕预取命中率 `pf_hit` 高达 35–56% 也会触发降档。

设备日志里的实际降档记录（`reason=warm_self_sufficient`，即控制器自认为“不靠预取也自给了”）：

```text
32K: hit=95.2% self=94.2% pf_hit=55.6% res=75.0% → depth 4→0   （此处 pf_saved ≈ 17.7%）
16K: hit=94.8% self=93.5% pf_hit=53.1% res=75.0% → depth 4→0   （此处 pf_saved ≈ 20.0%）
4K : hit=95.2% self=94.3% pf_hit=55.8% res=75.0% → depth 4→0   （此处 pf_saved ≈ 17.0%）
```

> **怎么看这三行**：`self`（不含预取的自命中率）刚超过 93.5% 门槛，`pf_hit` 还有 53–56%（预取发布的专家超过一半被用上了），但控制器还是把 depth 从 4 砍到 0。砍到 0 之后 `pfread/pfpub` 掉到接近 0（32K 每步 `pfread` 只剩 0.4 次），专家访问退回同步 miss；而回升回 depth 4 要求 miss 率超过 8%（`up_from_zero_miss_pct`），降档后整体命中率本来就高，miss 率很难冲过 8%，于是**一旦降下去就基本躺平到请求结束**。

### 改了哪些代码（精确到文件与 diff）

| 文件 | 增加 / 删除 | 改了什么 |
|---|---|---|
| `src/llama-moe-adaptive-prefetch.h` | **+40 / −2** | 新增配置 `zero_pf_saved_cap_pct = 3.0`（1 行）；计算 `pf_saved_pct = 100 * sum_pf_use / (sum_pf_use + sum_misses)`（4 行）；`adaptive_lookahead_decision` 新增 `win_pf_saved_pct` 字段（1 行）并赋值（1 行）；`pf_dispensable` 判据改写（3 行替换原 2 行）；其余约 30 行是解释根因与阈值的注释 |
| `src/llama-moe-slot.cpp` | **+2 / −2** | 只改一条 `moe_log` 的格式串和参数：降档日志多打印一个 `pf_saved=%.1f%%` 字段，方便真机核对 |
| `tests/test-moe-adaptive-prefetch.cpp` | **+50 / −13** | 新增回归测试 `test_useful_prefetch_not_disabled_by_small_unique_share`；把 5 处旧夹具改成“预取器真正空闲（`pf_used=0`）后再断言降到 depth 0”；1 处 Q2_K 夹具改为“预取仍活跃则保持 depth 4” |
| **合计** | **+92 / −17** | **源码 +42/−4（纯逻辑改动约 10 行）+ 测试 +50/−13** |

核心判据 diff 原文（完整 patch 见 [`adaptive-lookahead-saved-share.patch`](../results/lookahead_pr_2026-12-23/adaptive-lookahead-saved-share.patch)）：

```cpp
 const bool pf_dispensable = (sum_pf_pub == 0) ||
-                            (pf_hit_pct < cfg_.zero_pf_hit_cap_pct) ||
-                            (pf_share_pct < cfg_.zero_pf_share_cap_pct);
+                            (pf_saved_pct < cfg_.zero_pf_saved_cap_pct &&
+                             (pf_hit_pct < cfg_.zero_pf_hit_cap_pct ||
+                              pf_share_pct < cfg_.zero_pf_share_cap_pct));
```

- **新指标 `pf_saved_pct`**：分母是 `预取命中 + 仍然发生的同步 miss`（即“如果没有预取，本来要发生的 miss 总数”），分子是预取省掉的部分。它与 K 能占几个槽位无关，直接回答“预取到底替我们挡掉了百分之几的读盘”。
- **判据逻辑变化**：旧逻辑是“低命中 **或** 低份额就关”（份额项恒真 → 低命中也成了摆设之外的独立通路，实际上份额项把整条 OR 恒拉成真）；新逻辑是“**只有预取省掉的 miss 少于 3%，并且同时满足（命中低或份额低）才可关**”。如果预取正在省掉超过 3% 的潜在 miss，就保留它。
- **其它保护原封不动**：只有 `residency_ok && self_hit_pct >= 93.5%`（窗口常驻率足够、非预取自命中率 ≥93.5%）这个外层条件成立时才可能走到这里；预取完全没发布（`sum_pf_pub == 0`）时照样允许关到 0。
- **阈值定 3% 的实验依据**：第一版设 10%，4K 真机仍在降档（触发点实测 `pf_saved ≈ 9.3–9.7%`），降到 3% 后 32K/4K/16K 全程深度转换次数为 **0**；而空闲预取器的 `pf_saved` 在 0–5% 区间，且 `sum_pf_pub==0` 的兜底仍在。中间两版 A/B 数据存在 `results/lookahead_pr_2026-12-23/ab_final_v1_10pct.jsonl` 与 `ab_final_v2_3pct.jsonl`。

**验证闭环（三项都做全）**：
1. **主机单元测试**：在 x86_64 上用 `g++` 编译 `tests/test-moe-adaptive-prefetch.cpp`，输出 `ALL test-moe-adaptive-prefetch checks PASSED`；对干净 `9e44f47` 源码 `git apply` 本补丁后重跑单测同样通过。
2. **交叉编译与 md5 锁库**：在 v0.8 容器内重编 `llama` 目标，同时更新 `libllama.so` 与 `libllama-common.so` 两个 host 共享库；A/B 脚本每次切换复制 `pkg/lib_orig/` 与 `pkg/lib_pr/` 里的文件并检查 `md5sum`，不匹配直接报错停止。
3. **PR 材料就绪**：PR 标题 `moe: do not disable lookahead prefetch on a small unique-share`，完整说明见 [`PR_DESCRIPTION.md`](../results/lookahead_pr_2026-12-23/PR_DESCRIPTION.md)。**尚未正式提交上游 Pull Request**（上游为 `IPADS-SAI/Mobiinfer-Android`，本环境未配置 fork 远端分支推送凭据，fork 分支列表当前为空）。

### 开关与换库清单（对比了什么场景）

| 项目 | 对照组 `base`（stock） | 实验组 `pr`（补丁） | 是否相同 |
|---|---|---|---|
| 替换的 `libllama.so` | 手机 `pkg/lib_orig/libllama.so`（md5 **`ab877b11…`**） | 手机 `pkg/lib_pr/libllama.so`（md5 **`893d66df…`**） | **不同（补丁生效处）** |
| 替换的 `libllama-common.so` | `pkg/lib_orig/` 内（md5 **`40b769d5…`**） | `pkg/lib_pr/` 内（md5 **`cc2066b5…`**） | 随重链更新（两组均整对替换） |
| HTP skel `libggml-htp-v85.so` | stock v85 | **同一份 stock v85（不换）** | 相同 |
| MoE lookahead 预取开关 | `LLAMA_MOE_LOOKAHEAD_PREFETCH=1`、深度 `4`、horizon `2`、**自适应开（默认）** | 与 stock **完全相同**（没有关自适应，只改代码判据） | **相同** |
| 投机设置 | `SPEC_DRAFT_N_MAX=5`（链式）、`EXTRA_ARGS=""`（无 DDTree）、`LLAMA_Q4_QSA_ROW_FA=0` | 完全相同 | 相同 |
| KV 精度 / 上下文 | `CTK=q8_0 CTV=q8_0`；`CTX_SIZE`：32K=`34048`、4K=`8192`、16K=`16896` | 完全相同 | 相同 |
| 提示与输出 | `req2_{32k,4k,16k}_128.json`（128 token，`temp=0`、`cache_prompt=false`） | 同一文件 | 相同 |
| 轮数与顺序 | 每轮先 base 后 pr 交错（32K/4K 各 3 轮，16K 2 轮），每轮先 warmup 一次 | 同左 | 相同 |
| 统计窗口 | 端到端 `predicted_ms`（128 token）；MoE 分项另取每请求最后 48 步均值 | 同左 | 相同 |

### 数据与图 6 解读

![lookahead 修复](../results/figures/fig6_lookahead.png)

> **图注（图 6 怎么看）**：图由三个面板组成，读图顺序建议“从左看到右”——
> - **左面板（结果）**：纵轴是 ms/步（越低越好），左右两组分别是 32K 和 4K。每组里每一根细竖线连接同一轮的一对测量（灰点 = stock，蓝点 = 补丁），水平粗线是三/两轮的均值（32K `81.94→79.32`，4K `71.89→70.16`）。可以看到 32K 三条竖线和 4K 三条竖线**全部是蓝点低于灰点**。图右上标的 `+3.3%` 是吞吐提升（tok/s 口径），`+2.5%` 是 4K 的吞吐提升四舍五入（正表写 +2.4%，差别见表注）。
> - **中面板（原因 1：少 miss）**：每步专家同步 miss 次数，32K `27.3→17.4`，4K `25.0→20.9`。
> - **右面板（原因 2：少等待）**：每步槽位管理耗时 `pmgmt`（前面已证约等于等读盘的墙钟时间），32K `11.1→7.3 ms`，4K `10.2→9.0 ms`。
> 三组面板结合起来说明：左图各轮配对一致提速；中图和右图给出原因——并非算子本身变快，而是保留预读后每步少同步读了约 10 次专家、少等了约 3.8 ms 读盘。

| 上下文 | 版本 | ms/步（各轮） | ms/步均值 | Decode tok/s | 步数 | 输出 md5 |
|---|---|---|---:|---:|---:|---|
| **32K** | stock v0.5.7 | 81.47 / 82.01 / 82.34 | 81.94 | 32.55 | 48 / 48 / 48 | `004f6ce8…` |
| **32K** | **补丁** | 79.12 / 79.21 / 79.62 | **79.32** | **33.62（+3.3%）** | 48 / 48 / 48 | `004f6ce8…` |
| **4K** | stock v0.5.7 | 70.77 / 72.24 / 72.67 | 71.89 | 32.38 | 55 / 55 / 55 | `72901548…` |
| **4K** | **补丁** | 70.35 / 70.05 / 70.09 | **70.16** | **33.17（+2.4%）** | 55 / 55 / 55 | `72901548…` |
| 16K（仅 2 轮，参考） | stock → 补丁 | 78.69/78.84 → 74.15/75.06 | 78.77 → 74.61 | — | 54–62（接受率不同） | 两边不同（`8f813fb4…` 为补丁） |

> **表注（口径核对）**：
> - **ms/步降低 3.20% 与 tok/s 提升 3.3% 是一回事**：因为两边生成的 token 数（128）、步数（48）、每步 token（2.67）完全一样，tok/s 与 ms/步互为倒数。`81.94/79.32 − 1 = +3.30%`，而 `(81.94−79.32)/81.94 = 3.20%`。同理 4K `71.89/70.16 − 1 = +2.46%`（图上标 +2.5%），按 tok/s 均值 `33.17/32.38 − 1 = +2.44%`（表上写 +2.4%）。
> - **32K 的 `predicted_ms` 变化**：48 步 × 2.62 ms/步 ≈ 126 ms（每请求纯 decode 从约 3.93 s 降到约 3.81 s）。
> - **为什么每步 `pmgmt` 省 3.8 ms、整步只省 2.62 ms**：`pmgmt` 里有一部分原本能与计算或其它 IO 重叠，把同步等待消掉后只能回收端到端可见的部分；因此以端到端 `predicted_ms` 为准，MoE 日志用来解释机制。
> - **16K 为什么不放进“无损”证据**：16K 的 stock 两次重复本身输出 md5 就不一样（`predicted_n` 都是 128，但接受草稿数不同导致步数 54–62 不等），补丁两次又是另一套输出（接受率变了）。它没有 md5 一致的前提，所以只列作趋势参考，不声称 16K 收益。

### 为什么不直接把“预取自适应关掉”当成果推上线

第 4 次实验中直接把 `LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0`（关闭 MoE lookahead 自适应）曾测得 32K +4.4%、4K 最高 +17%。为什么仍然要改代码修复判据而不是直接关掉自适应？这是工程安全性与收益之间的取舍：

| 方案 | 改了什么 | 32K 收益 | 4K 收益 | 风险 / 为什么更推荐后者 |
|---|---|---:|---:|---|
| 粗暴方案：`LLAMA_MOE_LOOKAHEAD_ADAPTIVE=0` | 整个关掉 MoE lookahead 自适应控制器，强制预取深度恒为 4 | +4.4%（92.2→88.4 ms/步） | 最高 +17%（91.9→78.5 ms，均值未按同口径配对） | 连“预取真闲着时关掉”的能力也一起关了；在低内存/低驻留（W<192）或真的不需要预读的场景失去保护，且只是 env 覆盖，App 默认不会走这条路 |
| **本成果 C3 补丁** | 保留自适应控制器和全部外层保护，只把分母错误的 `pf_share` 判据改成 `pf_saved < 3%` | **+3.3%**（同批交错配对） | **+2.4%**（3 轮稳定配对） | **最小侵入（净逻辑约 10 行）、有单测、输出完全不变、不影响 `pub==0` 空闲降档**，是适合合入上游的正规修复 |

---

## 两个成果能否叠加？（诚实的估算口径）

早期汇总中曾粗略写过“同时启用约 79–80 ms/步”，核对口径后需作如下修正：

- **79.32 ms/步是 6 行链式（`n_max=5`）加上 lookahead 补丁后的步耗**，不是 DDTree `n_max=8`（8 行树 verify）下的步耗——DDTree 单独开启时的步耗约为 **97.6–98.1 ms/步**（因为一次验证更多行、且要处理分支 mask）。
- lookahead 补丁省的约 **2.6 ms/步** 来自 MoE 专家读盘等待减少，这部分开销在 DDTree 验证步里同样存在（但树形状对槽位窗口和专家路由行数有少量影响，未必一比一减少 2.6 ms）。
- 因此如果只做粗略估算，合理的基数是 DDTree 的约 **97.6–98.1 ms/步** 减去约 2–2.6 ms/步，得到约 **95–96 ms/步**、每步产出约 **4.00 token** → 理论估算 **约 41–42 tok/s**。**这是未经合并实测的纸面推算**，我们尚未在真机上对“`--spec-ddtree n_max=8` + C3 补丁库”做合并 A/B，该数字属于**估算、未实测合并**的纸面推算，不能作为已实测数据引用。

---

## 想复核 / 复现

1. 按 [实验方法与原理](experiment-method.html) 或 `experiments/README.md` 构建 v0.5.7，并用 [`run_qwen4_server.sh`](../experiments/run_qwen4_server.sh) 启动服务。
2. **成果 ①（DDTree）**：手机上有 `req2_32k_128.json` 且环境变量 `QADB`/`DEVICE_DIR` 配好后，运行 `python3 experiments/ab_ddtree.py 32k 34048 3`（脚本路径：`experiments/ab_ddtree.py`，内部调 `spec_sweep.py`）。
3. **成果 ②（lookahead）**：把 stock 与补丁的 `libllama.so`、`libllama-common.so` 分别放到手机 `pkg/lib_orig/` 与 `pkg/lib_pr/`，运行 `python3 results/lookahead_pr_2026-12-23/ab_final.py 32k 34048 3`（或 `experiments/ab_lookahead_pr.py`），输出记录在 `results/lookahead_pr_2026-12-23/`。
4. 源码补丁与单测文件：
   - [`adaptive-lookahead-saved-share.patch`](../results/lookahead_pr_2026-12-23/adaptive-lookahead-saved-share.patch)（可直接 `git apply` 到 `9e44f47`）
   - [`PR_DESCRIPTION.md`](../results/lookahead_pr_2026-12-23/PR_DESCRIPTION.md)
   - 原始 A/B 数据：[`ab_final_32k.jsonl`](../results/lookahead_pr_2026-12-23/ab_final_32k.jsonl)、[`ab_final_4k.jsonl`](../results/lookahead_pr_2026-12-23/ab_final_4k.jsonl)、[`ab_final_16k.jsonl`](../results/lookahead_pr_2026-12-23/ab_final_16k.jsonl)
5. 每次实验的详细背景、开关与踩坑记录见[实验记录（第 1–11 次）](sessions.html)。
