# Phase 2 设计文档:内存感知的 Agent 任务准入、调度与上下文保留

> **状态更新(真机验证完成后)**:本文是 Phase 2 **开始真机验证之前**写的设计文档,第 7 节的所有数字来自仿真。真机探针已确认关键假设(池耗尽 = HTTP 500、空闲槽 KV 不回收、`erase` 需 `--slot-save-path`、`id_slot`+`cache_prompt` 可复用前缀);仿真常数重标定**未通过**(`decode_r2=0.750`,K=8 drain 偏差 +31.7%)。真机结果与修订后的结论以 `docs/phase2-real-report.md` 为准;两份文档数字冲突时,以 `scripts/verify_report_numbers.py` 能复现的为准。第 8、9 节的"局限/验证步骤"已被执行,见真机报告。


> **先读这一段(数据可信度声明)**
> 本文所有**性能数字来自离散事件仿真器 `src/kvsim.py`**,不是 llama.cpp 真机测量。仿真器常数由 Phase 1 CPU 数据(Table 3)和硬件算术标定,其中 K=2 的 drain/TTFT 是**拟合点**,不能算独立验证;K 依赖性是**预测**,必须用真机验证。调度器本体(`src/policies.py`、`src/runner_p2.py`)是真机可用的,但**只用 mock sender 做过单元测试,没有对真实 llama-server 跑过**。真机验证步骤见第 8 节。

## 1. 从 Phase 1 到 Phase 2 的问题定义

Phase 1 的结论是:GPU + per-slot 预分配 KV 时,**准入控制没有内存杠杆**(设备显存恒定 1,622 MiB),prefix 复用只占 1.6%,瓶颈是 CUDA Graph 与 FIFO 续步排队(续步等待 34–92 s,而服务时间只有 0.11–0.51 s)。Phase 1 报告已经指出 Phase 2 要先**构造一个准入真正控制内存的区间**:CPU-only、Qwen2.5-Coder-3B Q4_K_M、**共享 KV 池**(`--kv-unified`)小于最坏需求。

该区间里的物理量(均可由 Phase 1 数据推出):

| 量 | 值 | 来源 |
|---|---|---|
| KV 每 token | 36 KiB | 36 层 × 2 KV 头 × 128 × 2(K,V) × 2 B |
| 非 KV 静态占用 | ≈2310 MiB | 3750 MiB(最小通过 cap) − 1440 MiB(40960 tok KV) |
| 主评估池 | 12,288 tok ≈ 432 MiB(进程总计 ≈2.7 GiB) | 本阶段设定 |

在这个区间里,"内存受限"表现为两件事:(a) **KV 耗尽 → 请求失败**;(b) **工具等待期间保留的上下文占池**,保留得好则省掉整段重新 prefill(CPU prefill 仅 ≈170 tok/s,一段 1.2k token 上下文重算 ≈7 s)。

## 2. 核心思想:一个价格信号,三个决策

稀缺资源是 KV 池的 **token·秒**。三个决策都由"谁占多少池、占多久"推出,而不是三个互不相干的启发式:

1. **准入(admission)**:只有当 *所有运行中请求的承诺终态上下文* + *新请求的预测终态上下文* ≤ `pool·(1−headroom)` 才准入。
   - 预测输出长度 = 该步类型 `(task_type, step)` 最近 32 次完成的 p90;冷启动用 `max_tokens`。
   - 运行中请求超出预测(overrun)→ 立刻改按 `max_tokens` 记账。
   - `headroom` 做 AIMD:发生 KV 失败则 `h←2h+0.05`(上限 0.4),每连续 25 次成功 `h−=0.01`(下限 `headroom0`)。
   - backfill:队首放不下时允许后面更小的请求插队,但队首最多被越过 `bypass_limit=8` 次,之后停止插队等待队首。
2. **排序(ready-step priority)**:队列键 `ready_time − bonus·[是续步]`。续步已持有历史(可能还有常驻 KV),最接近释放内存,因此优先;新任务最多比续步多等 `bonus` 秒,无饥饿。
3. **保留(retention)**:工具等待期间默认**保留**上下文(`cache_prompt` + `id_slot` 钉槽);保留的上下文**可驱逐**,所以不计入准入预算;池/槽位不足时按 **Belady 式**顺序驱逐:预测恢复时间最远的先走,已过期(overdue)的更先走。

**最终策略 `mas:core` = 1 + 2 + 3(常驻保留 + Belady 驱逐)**。开发集冻结参数:`kmax=5, headroom0=0.1, continuation_bonus_s=200, evict=belady`。

### 为什么不是"压力感知保留"?(负结果)
最初的设计里保留由"预测空闲时间 < 盈亏平衡时间 `T*(u)`"决定(收益与成本都与上下文长度线性成正比,所以与上下文长度无关)。开发集调参**两次都把 `T*` 推到网格上界**(≈永不丢弃),且最优自适应变体(dev 326)明显劣于常驻保留(dev 209)。原因:保留的上下文本来就能被驱逐,丢弃它只是白白放弃省重算的机会。该规则保留在代码里(`mas:full`)作为**负结果消融**,不是最终策略。

## 3. 实现细节

```
src/policies.py     策略层(纯逻辑,无 I/O,仿真器与真机 runner 共用)
  FifoPolicy        Phase 1 基线:FIFO + 固定 K;retention ∈ {never, always, ttl<秒>}
  MemoryAwarePolicy MAS;MASConfig 的开关可单独消融
  make_policy(str)  "fifo:4:always" / "mas:core@kmax=5@continuation_bonus_s=200"
src/kvsim.py        仿真器:continuous batching、共享 KV 池、保留/驱逐、KV 耗尽失败
src/runner_p2.py    真机 runner:策略驱动、槽位管理、保留/驱逐、决策日志、开销统计
```

**真机运行时控制(均为 llama-server 暴露的接口,需用 `scripts/probe_kv_exhaustion.py` 在你们 pin 的 b11960 上确认)**

| 需求 | 机制 |
|---|---|
| 共享池 | `--kv-unified`、`-c <pool>`、`-np ≥ 在途+保留`(见 `phase2-cpu.yml`) |
| 保留 | 请求带 `id_slot` + `cache_prompt:true`,下一步同槽位按公共前缀复用 KV |
| 驱逐 | `POST /slots/<id>?action=erase` |
| 不保留(=Phase 1) | 丢弃时 erase 该槽位,下一步全量 prefill |
| 池占用 | **客户端记账**(已准入预留 + 保留上下文),不假设运行时计数器 |

已知限制:流式客户端没有中途进度,`gen_done` 恒为 0,overrun 只能在请求完成后发现(靠 AIMD headroom 兜底);token 数用 `/tokenize`(失败回退 `字符数/3.6`)。

**公平性/有界性**:`bonus` 给出新任务相对续步的最大额外等待;`bypass_limit` 给出队首被越过的次数上限。

**策略开销**:仿真中实测约 2 µs/次决策,整个 run 共 ~1500 次,占 makespan 的 1.7×10⁻⁶。**注意这只是策略计算本身**;真机上每个新步骤还有一次 `/tokenize` HTTP 调用(未测量)。

## 4. 仿真器(`src/kvsim.py`)

- 迭代级 continuous batching:一次迭代 = 至多一个 256-token prefill 块 + 所有解码序列各一个 token。
- 解码时间 `t0 + t1·b + t_kv·Σctx`(t0=45 ms 权重流式读取,被 batch 摊薄;t1=18 ms;t_kv=0.9 µs/token);prefill 170 tok/s。
- 池满:先按策略顺序驱逐保留上下文;仍不足则**该请求失败且不重试**(与 Phase 1 runner 一致)。这是对"池耗尽"的**假设模型**。
- 事件跳跃:纯解码阶段一次推进 n 个 token,速度约 0.05 s/次 run。

**标定(`results/phase2/calibration.json`)**

| 指标 | Phase 1 CPU 实测(K=2) | 仿真 K=2 | 性质 |
|---|---|---|---|
| drain | 237.0–239.3 s | 245.5 s (+3%) | 拟合 |
| TTFT P50 | 1.28–1.31 s | 1.02 s | 拟合(偏差 −20%) |
| TTFT P95 | 7.57–7.68 s | 7.79 s | 拟合 |
| 生成 token | 3937 | 3889 | — |
| K=1/4/8 drain | **无实测** | 331 / 202 / 182 s | **预测,待真机验证** |

## 5. 工作负载(`make_workload`)

Phase 1 的四类任务(short / long_ctx / long_out / chain3,base 混合按 Phase 1 的固定轮转),外加新增的 **agent**:4–7 步、首步 ≈300 token、每步追加 100–450 token 的观察、每步生成 40–220 token、工具延迟对数正态(均值可控)。混合:`base`、`agent`(50% agent)、`ctxheavy`、`light`(应当几乎无收益)。到达:Poisson(负载因子 ρ = 到达率 / 参考容量)或 Phase 1 式突发。任务内容与到达过程用独立随机流,同种子在所有 ρ 下任务相同。

## 6. 实验方法

- **种子分离**:开发种子 {1..4} 只用于选最佳固定 K 与 MAS 超参;留出种子 {101..110} 只用于最终评估。
- **基线**(都在开发集上调好):`FIFO-K* never`(Phase 1 行为)、`FIFO-K* ttl5`、`FIFO-K* always`(简单固定缓存策略)。另报告 **`FIFO-oracleK`**:在留出种子上事后挑最优 K,是任何固定 K 方案的乐观上界。
- **代价函数**(调参用):`cost_p95` = 把失败任务按 3600 s 计入的 P95 延迟,几何平均;防止靠失败"变快"。
- **质量保护**:每个 run 断言——每个任务恰有一个终态;"完成"必须执行全部步骤且生成 token 数与预采样值逐字相同(不跳任务、不缩短输出)。共 ≈3×10⁴–5×10⁴ 个任务/策略通过。
- 公平性:按类型的平均 slowdown(延迟/无争用理想延迟)、P99、续步等待。
- **指标注意**:`goodput = 完成数/makespan`,**有失败时会虚高**(失败任务提前结束使 makespan 变短),必须与 `completed` 一起读;`p95` 仅含完成任务,故对比含失败的配置要看 `cost_p95`。

## 7. 结果(留出集,仿真;完整数据见 `results/phase2/`)

**开发集冻结的配置**:最佳固定 K 为 `fifo:4:always`(dev 代价 288;`never` 最优 665;`ttl5` 最优 524);MAS core dev 代价 209。

**(a) 负载扫描(池 12,288,tool delay 2 s)** — P95 延迟(s),全部 120/120 完成:

| 混合 | ρ | Phase 1 式 FIFO | FIFO-K* always | oracleK | **MAS core** |
|---|---|---|---|---|---|
| agent | 1.1 | 1329 | 309 | 299 | **194** |
| agent | 1.5 | 1924 | 876 | 876 | **307** |
| ctxheavy | 1.1 | 1006 | 300 | 282 | **196** |
| base | 1.1 | 250 | 209 | 155 | **149** |
| light | 0.5 | 53 | 47 | 46 | 46 |

配对 bootstrap(10 个留出种子)显示 MAS 相对 `FIFO-K* always` 的 P95 改善在 11/12 个(混合×ρ)格子里 95% CI 不含 0;`base ρ=0.8` 不显著;`light ρ=0.5` 差异≈1.5 s,基本无收益(符合预期)。agent ρ=1.1 区间很宽([−316,−5.6] s)。

**(b) 机制证据(agent,ρ=1.1)**:重新 prefill 的 token 数 17,766 → 1,316(13.5×);续步等待 P95 39 s → 8.9 s;强制驱逐次数 17 → 1.5。去掉优先级后 P95 回到 265 s。结论:**优先级与保留是协同的**——续步被及时调度,保留的 KV 才赶得上在被驱逐前被用上。

**(c) 内存预算(agent,ρ=1.1,开发集在 12,288 调的固定 K)**:

| 池 (tok) | FIFO-K* always 失败 | MAS 失败 | cost_p95: FIFO-K* | oracleK | MAS |
|---|---|---|---|---|---|
| 6144 | 18.4 | **0** | 3259 | 1120 | **895** |
| 8192 | 2.9 | **0** | 1003 | 695 | **415** |
| 12288 | 0 | 0 | 309 | 299 | **194** |

上下文放大到 2×(池 12,288):FIFO-K* 失败 4.3 个,MAS 0 个,P95 672 → 596 s。**全部 ≈5×10⁴ 个提交任务中,MAS core 失败 0 个;FIFO-K* always 259 个、Phase 1 式 498 个、去掉准入的 MAS 439 个**——准入的价值体现在**偏离调参点**(更小的池、更大的上下文、突发)时,而不是在调参点本身(消融:`MAS −admission` 在调参点几乎等同于 core)。

**(d) 工具延迟 0.1–60 s**:MAS core 全程 ≤ 所有基线;60 s 时 P95 846 vs 1147 s(FIFO-K* always)。常驻保留 + 可驱逐在长延迟下依然成立,仿真中没有出现需要"丢弃"的区间。

**(e) 对仿真常数的敏感性(prefill ×0.5/×2、t0 ×0.5/×2、t1 ×2)**:6 种变体下 MAS core 的 P95 均最优或并列最优(例如 prefill×0.5:504 s vs FIFO-K* always 1650 s)。

## 8. 局限与负结果(请原样写进最终报告)

1. **没有真机数据**。K 依赖性、prefill 速度、KV 耗尽行为都是假设,第 9 节给验证步骤。若真机上 KV 耗尽会触发 llama.cpp 内部排队/回退而不是失败,则"失败率"差异会变成"延迟"差异,结论的量级会变。
2. **MAS 在 light/base 上吞吐低于 oracleK**:`kmax=5` 在以 agent 为主的开发集上调出,对轻负载偏保守。ρ=1.1 时 base 0.164 vs 0.171,light 0.408 vs 0.427(均约 −4%),差异统计显著。MAS 在这两类上相对**开发集调好的** FIFO-K* 有优势,但相对**事后最优 K** 没有。
3. **公平性代价真实存在**:agent 混合 ρ=1.1 时,short 任务平均 slowdown 7.65 → 10.89(+42%),long_ctx 2.56 → 3.02;ctxheavy ρ=1.5 时 short 44 → 54、slowdown P95 47 → 63。收益集中在多步任务(chain3 6.0 → 4.0,agent 3.1 → 2.3)和尾延迟(P99 348 → 224 s)。`bonus=200` 贴着调参网格上界,近乎严格优先,若需更强公平保证应降低 bonus 并重新评估。
4. **"自适应并发"只做了一半**:`kmax` 是在开发集上调好的静态值,只有 `headroom` 在线自适应。真正按观测压力调节 `kmax` 未实现。
5. **自适应保留规则被数据否定**(第 2 节);并且仿真中驱逐是瞬时且免费的,真机上 `erase` 的延迟与记账误差未测。
6. 未验证"调参点之外的混合"之外的工作负载漂移(如任务类型比例随时间变化)、多模型、量化精度变化。
7. 真机 workload 目前只有 Phase 1 的任务类型;仿真里的 **agent** 类型(上下文逐步增长)还没有对应的真机任务生成器。

## 9. 真机验证步骤(建议顺序)

> 逐条可执行的清单、通过标准和报告对照见 `docs/phase2-todo.md`;批量运行用 `experiments/run_phase2_matrix.py`,真机任务生成器是 `workloads/agent_chain.py`,标定用 `scripts/fit_hw.py`,汇总用 `experiments/p2_analyze_real.py`。下面是原始概要。

1. **探针**:`python scripts/probe_kv_exhaustion.py --url ... --n 6 --prompt-tokens 600`(服务器用 `-c 2048` 起)。确认:池耗尽时是 HTTP 错误、排队还是静默回退;空闲槽位的 KV 是否自动回收;`/slots/<id>?action=erase` 是否可用。
2. **重新标定**:在 `phase2-cpu.yml` 上跑 K=1,2,4,8 与 `cache_prompt` 开/关,拟合 `t0,t1,prefill_tps`,更新 `HW`,重跑 `p2_calibrate.py`,检查 K 依赖性预测是否成立。
3. **压力确认**:真机上扫描(池大小 × 固定 K),复现类似 `fig1_pressure_map.png` 的失败边界。
4. **策略对比**:
   ```bash
   python -m experiments.run_phase2_real --policy fifo:4:always --output results/p2-real/fifo4-always --tool-delay 2 --arrival-rate 0.2
   python -m experiments.run_phase2_real --policy "mas:core@kmax=5@headroom0=0.1@continuation_bonus_s=200" --output results/p2-real/mas --tool-delay 2 --arrival-rate 0.2
   ```
   每个配置用留出种子重复;仿真预测的**方向**(MAS 零失败、续步等待下降、重算 token 大幅下降)是可证伪的检验点。
5. 补 `agent` 任务的真机生成器(带 distractor 的多步求和链即可),并保持 Phase 1 的程序化校验以保证质量不变。

## 10. 文件清单与复现

```
src/policies.py  src/kvsim.py  src/runner_p2.py
experiments/p2_lib.py  p2_tune.py  p2_eval.py  p2_analyze.py  p2_calibrate.py  run_phase2_real.py
scripts/probe_kv_exhaustion.py     phase2-cpu.yml     tests/test_phase2.py
results/phase2/  dev_tuning.csv  dev_selection.json  eval_{load,delay,pool,ctx,hw}.csv
                 calibration.json  pressure_map.csv  tables/  figures/
```
复现:`bash scripts/reproduce_phase2.sh`(单核约 15 分钟)。
