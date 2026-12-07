# Phase 2 交接文档(给下一位修改、核对、撰写最终报告的队友)

> 读完本文约 20 分钟。读完你应该知道:**哪些结论能写、怎么写;哪些不能写;每个数字从哪来、怎么一键核对;最终报告怎么搭;提交前要做什么。**

> **先读 `docs/AUDIT_REPORT.md`**:三轮严格审计的结论(18 项要求中 16 项满足、2 项部分满足:R2 "聚焦一个机制"取决于评分者看法,R14 合并 Phase 1 的最终报告待队友完成)、已修复的问题 F1–F21,以及仍然开放的事项(§4b)。

## 0. 现状一句话

代码、真机数据、仿真数据、分析脚本、修订版真机报告都已齐备;prefill 条件探针与 light 混合两项前置实验都已完成并写入报告,**实验工作已结束**。提交前请先按 `AUDIT_REPORT.md` §2 的 F11–F21 核对措辞。剩下的工作是**把 `docs/phase2-real-report.md` 与 Phase 1 内容合并成最终报告**(不需要再跑实验;唯一建议补的实验见 §8 第 2 项之前的 0c)。**git commit / tag 需要你们在自己的仓库里完成**(本包不含 `.git`,见 `COMMIT_MANIFEST.md` 与 `CHECKSUMS.sha256`)。

| 项目 | 状态 |
|---|---|
| 调度器(`src/policies.py`)、仿真器(`src/kvsim.py`)、真机 runner(`src/runner_p2.py`) | 完成,28 个单测通过 |
| 真机四阶段 + 压力区准入补测(`pressure-mas`) + 第二档负载补测(24 次) + light 混合补测(12 次) | 完成,原始数据在 `results/p2-real/`、`results/p2-real-loads/` 与 `results/p2-real-mix/` |
| 仿真全套扫描(开发集调参 + 留出集评估) | 完成,`results/phase2/`(默认常数)与 `results/phase2-fit/`(真机拟合常数) |
| 报告数字可复核 | `python scripts/verify_report_numbers.py` → **305/305 PASS**(含 4.3.1、4.3.2、吞吐/输出长度表、探针与标定日志) |
| 仿真预测真机 | **未通过**(`decode_r2=0.750`,K=8 drain 偏差 +31.7%),已作为限制写明,不是遗漏 |

## 1. 上手 30 分钟(按顺序做)

```bash
pip install numpy pandas matplotlib pyyaml requests psutil      # 见 requirements-phase2.txt
python -m unittest discover -s tests                            # 28 个测试,应全部 OK
python scripts/verify_report_numbers.py                         # 应输出 305/305 claims reproduced
python -m experiments.p2_analyze_real results/p2-real           # 重新生成 results/p2-real/{tables,figures}
```
然后依次读:`docs/phase2-real-report.md`(最终报告的底稿)→ 本文第 3、4 节 → `docs/phase2-design.md`(策略原理,第 7 节是**仿真**数字)。

## 2. 仓库地图

```
src/policies.py        策略层(FIFO 基线 + MemoryAwarePolicy);仿真器与真机共用同一份代码
src/kvsim.py           仿真器(continuous batching、共享 KV 池、保留/驱逐、池耗尽即失败)
src/runner_p2.py       真机 runner:槽位钉住(id_slot)、保留(cache_prompt)、驱逐(slots erase)、决策日志
src/{client,runner,server,monitor,utils,workload}.py     Phase 1 原有模块
workloads/agent_chain.py   真机 agent 工作负载生成器(拷贝/查找式步骤,上下文逐步增长)
experiments/run_phase2_matrix.py   真机批量驱动:capacity | pressure | pressure-mas | dev | eval,可断点续跑
experiments/run_phase2_real.py     单次真机运行(起 server → 跑任务 → 写 summary.json)
experiments/p2_{lib,tune,eval,analyze,calibrate}.py   仿真:调参(只用开发种子)→ 留出集评估 → 出表出图
experiments/p2_analyze_real.py     真机汇总:配对统计、公平性、RSS、压力补测
scripts/verify_report_numbers.py   从原始数据重算并核对报告数字(305 项)
scripts/{probe_kv_exhaustion,probe_prefix_reuse}.py   真机探针
scripts/{fit_hw,check_hw_recal}.py                    仿真常数拟合与独立点检查
phase2-cpu.yml         真机服务器配置(共享 KV 池);池大小由 matrix 脚本逐运行覆盖
results/p2-real/       真机原始运行 + tables/ + figures/
results/phase2/        仿真(默认常数)   results/phase2-fit/   仿真(真机拟合常数)
results/p2-real-*.log  各阶段原始日志(探针、标定、server、各阶段)
```

**环境事实(写进最终报告的"实验环境"一节,并说明与 Phase 1 的差异):**
- 真机跑在**原生 Windows `llama` build 12019**,不是文档预期的 WSL2 + b11960(WSL 被沙箱拦截)。8 线程,CPU-only,Qwen2.5-Coder-3B-Instruct Q4_K_M。
- 该 build 在本工作负载下 decode 约 **0.5–2.5 tok/s**,运行耗时明显慢于 Phase 1(早期隔离探针的 129 tok/s prefill 未复现,见 E14),所以每次运行只有 **12 个任务**。
- 必须带 `--slot-save-path`,否则 `/slots/<id>?action=erase` 返回 501。
- Python 用 Anaconda 3.10;Phase 1 一处 f-string 为适配 3.10 改写过(`experiments/run_experiment.py`)。
- 本包里的 Phase 1 模块(`src/client.py` 等)是从 Phase 1 压缩包拷贝来的;Phase 1 的原始数据不在本包。
- `results/p2-real/step1-step2-summary.md` 记录了第 1、2 步的详细过程。

## 3. 证据账本:每个结论能怎么写

强度:**强** = 配对条件全部同向且 CI 不跨 1;**中** = 方向一致但样本少;**弱/无** = 未检出。

| # | 可以写的结论(推荐措辞) | 证据(报告节 / 文件) | 强度 | **不能写** |
|---|---|---|---|---|
| E1 | 保留上下文(`id_slot`+`cache_prompt`)使平均任务延迟降为不保留的 1/2.59(95% CI 2.0–3.4),9/9 个条件更快;重算 token 28,832 → 0 | §4.3 / `paired_stats.csv` | 强 | "保留在所有负载下都有效"(只测了一档负载) |
| E2 | 在 MAS(kmax=6)下续步等待 P95 降为固定 K=2 的 0.015 倍(9/9) | §4.3 | 强 | 把它归因于"续步优先级"(`mas-noprio` 同样降到 0.018;是 kmax 6 vs 2) |
| E3 | MAS 与固定 K=2 在平均/中位/最大延迟上**未检出差异**(比值 0.92/1.04/0.92,CI 均跨 1) | §4.3 | 无 | "MAS 降低了尾延迟 10–18%"(已删除的旧说法) |
| E4 | 续步优先级本身在真机上**未检出**贡献(`mas-core` vs `mas-noprio` 最大延迟 0.96,CI 0.75–1.20) | §4.3 | 无 | 引用仿真消融(194 vs 265 s)当作真机证据 |
| E5 | 在内存压力区,准入使同样池内完成 12/12 而不带准入只完成 3–4/12(池 4096,2 个种子);完成任务吞吐合计持平(池 4096:0.0114 vs 0.0113 任务/s),但逐种子相对 `fifo8` 的比值为 0.80/1.45/1.28/0.85(方向不一致) | §4.5 / `pressure_mas_summary.csv` | 中 | 用 makespan 或幸存者中位延迟比较策略;"池 6144 也如此"(种子 2 无压力,证据只来自种子 1);"准入提高了吞吐"(逐种子方向不一致);"准入在所有负载下有效";**"准入优于最佳固定并发"**(压力补测没有跑开发集选出的 K=2,只对比了 K=8 与无准入消融;4.1 的 `pressure.csv` 里 K=2 在池 6144 并不失败) |
| E6 | 内存有界:峰值 RSS 随池线性增长,3072→12288 增加 296 MiB(实测 32.9 KiB/token,理论 36 KiB) | §4.4 / `rss_vs_pool.csv` | 强 | "准入降低了 RSS"(池启动时预分配,RSS 不随准入变化) |
| E7 | 真机池耗尽表现:HTTP 500,不排队;空闲槽 KV 不自动回收 | §2 探针 | 强 | — |
| E8 | 真机公平性:按类型平均没有任何类型被拖慢(short 34.2→25.6 s),但 48% 的单个任务变慢,最差 2.8 倍 | §4.4 / `fairness_real_*.csv` | 中 | "没有公平性问题"(仿真预测 short +42%,真机未复现但不能据此推翻;`mas` 与基线并发上限不同) |
| E9 | delay=10 s 时 `mas-core` 三次重复全部慢于 `fifo-always`(1.10/1.03/1.21),原因未查明 | §4.3 | 中(方向),未解释 | 编造原因 |
| E10 | 策略开销:真机 13.7 µs/次(含 `/tokenize` HTTP),仿真纯计算 0.6–2.2 µs/次,均远小于秒级运行时间 | §4.3 | 强 | 把二者当作同类数字比较 |
| E11 | 仿真对 12 任务真机负载**不能**数值预测,只能作为方向参考 | §3 | — | 把仿真数字当真机结果 |
| E12 | 仿真(留出种子,池 12,288):agent 混合 ρ=1.1 时 MAS P95 194 s,调好的固定 K 309 s,Phase 1 式 1329 s;全部 ≈5×10⁴ 任务中 MAS 失败 0,固定 K 259 | 设计文档 §7 / `results/phase2/` | 中(仿真) | 不加"仿真"二字直接写 |
| E13 | 第二档负载(ρ=0.6/1.6,各 3 次)**复现方向**:保留上下文 3/3 重复均更快(每个重复比值 ≥2.3);MAS 对固定 K=2 的平均/最大延迟比 0.98–1.06 方向混杂(无差异),ρ=0.6 中位延迟三次均略差(×1.12,**未确认**);续步等待 3/3 降低,但无优先级版本同样降;两档 0 失败 | 报告 §4.3.1 / `results/p2-real-loads/tables/` | 中(方向复现;n=3) | **使用"显著"一词**(n=3 时符号检验最小 p=0.25,区间只是三个比值的范围);把两档与主评估的 9 个条件合并成一个统计量;声称第二档证明准入有效 |
| E14 | 隔离探针 prefill 129 tok/s 与工作负载 19–26 tok/s 的差异**已用条件探针复核**:六个请求条件(plain/json_schema/推理预算/完整请求体/流式/并发解码)全部 24–32 tok/s,129 tok/s 未复现;把 19.5 与"本机运行耗时慢于 Phase 1"都当作**工作负载下的有效值**,不作为硬件上限 | 报告 §3、限制 13 / `p2-real-prefill-conditions.txt` / `p2-real-prefill-recheck.txt` | — | 把 19.5 tok/s 当作硬件固有上限;说"请求参数解释了该差异"(没有);说 129 tok/s 是稳定的空闲硬件速率(未复现) |
| E15 | **第二种真机混合(light)**:12 次(4 策略 × 3 重复)12/12 完成、0 失败;保留的平均延迟比 1.09(范围跨 1),重填仅 1,714 token;MAS 对固定 K=2 平均/最大延迟比 1.14/1.00,**中位延迟倾向更差(×2.02,1/3 更好,未确认)**。**这些运行未饱和**:makespan 只比最后到达晚 1.8–24.4 s,四策略吞吐 0.0160–0.0161 任务/s 就是到达率 | 报告 §4.3.2 / `results/p2-real-mix/tables/` | 中(方向存在性;n=3;混合与负载混杂) | 把"吞吐几乎相同"当作策略等价的证据;写成"该混合下策略无收益"而不提轻载;说 MAS 在 light 下"无代价"(中位延迟倾向更差);把它与主评估合并成一个统计量 |
| E16 | 评估口径:表中"中位延迟"是最近秩(12 个任务里的第 6 小值);插值中位数下 never/always 为 2.43、mas-core/always 为 1.00(报告 2.39 / 1.04),方向不变。`quality_pass` 字段 ≡ `status==completed`,不是独立质量检验,质量证据是 `validation_failed=0`(精确整数 JSON 比对) | 报告 §1、§4.3 / `verify` 的 `audit3` 检查 | — | 把 `quality_pass` 当作"质量未下降"的证据;把 p50 写成"真正的中位数"而不加说明 |
| E17 | 实际抽样的任务混合偏离名义比例(light:short 22 / three_step 5 / long_ctx 9,共 36;主评估:agent 45 / short 33 / three_step 24 / long_ctx 6,共 108);light 的 `run_spec.json` 没有 mix 字段 | 报告 §1、限制 14 / `verify` 的 `audit3` 检查 | — | 写"light = 70% short"而不说是名义比例 |

**术语红线(整篇报告统一):**
- 真机表里的 "P95" 在 12 任务下**等于最大延迟**(`utils.percentile` 为最近秩法)。正文写"最大延迟",或写"P95(=max,n=12)"。
- `goodput = 完成数 / makespan` 在有失败时**虚高**(失败任务提前结束)。有失败的比较用"完成数"与"完成任务/秒",或仿真里的 `cost_p95`(失败按 3600 s 计)。
- ρ 是**名义负载**(`capacity` 在池 4096 上、含 4 个失败任务时测得,而评估池是 6144)。
- "MAS-core(kmax=6)vs fifo-always(K=2)"的差异包含并发上限的差异,只有 `mas-core` vs `mas-noprio` 控制了 kmax。
- "中位延迟"是最近秩的第 6 小值(见 E16),正文写"中位延迟(最近秩)"或在脚注说明。
- 不要引用 `quality_pass` 字段作为质量证据;引用 `validation_failed=0` 并说明它是结构性检查。
- 压力补测的比较对象是 K=8 与无准入消融,不是开发集选出的固定 K=2。

## 4. 数字从哪来 → 怎么核对

**一键核对**:`python scripts/verify_report_numbers.py`。它**只读原始数据**(`summary.json`、`tasks.jsonl`、`run_spec.json`、`pressure*.csv`、`dev_select.json`、`hw_fit.json` 和仿真 CSV),与报告里的数字逐项比对,输出 PASS/FAIL,任何 FAIL 退出码为 1。我对它做过变异测试(故意改错 4 个期望值,脚本全部报出 FAIL)。

| 报告节 | 数字 | 原始来源 | verify 里的检查名前缀 |
|---|---|---|---|
| §4.1 | capacity、压力表(12 格) | `capacity.json`、`pressure.csv` | `4.1` |
| §4.2 | 开发集选出的 K / kmax | `dev_select.json` | `4.2` |
| §4.3 | 配对几何平均比、胜负数、逐重复比值、开销、失败总数 | `eval/*/summary.json`、`tasks.jsonl` | `4.3` |
| §4.4 | 公平性(逐类型)、RSS、KV KiB/token | `tasks.jsonl`、`pressure.csv` | `4.4` |
| §4.5 | 压力补测完成数、makespan、完成任务/秒 | `pressure_mas.csv` | `4.5` |
| §3 | decode_r2、t0/t1/prefill | `results/phase2/hw_fit.json` | `3` |
| 仿真数字 | P95、总失败数、提交任务数 | `results/phase2/eval_*.csv` | `sim` |

**注意**:置信区间(bootstrap)不由 verify 检查,因为带随机性;它们由 `p2_analyze_real.py` 以固定随机种子生成(`tables/paired_stats.csv`),重跑结果相同。

**修改报告里的数字时**:① 先在 verify 脚本里改对应 `EXPECTED`;② 运行脚本确认 PASS;③ 再改报告文字。反过来(只改报告)会使二者不一致。

## 5. 最终报告怎么搭

Phase 1 的报告是 ACM 风格的短文 + 附录。建议 Phase 2 沿用,把 Phase 1 的实验设置一节压缩,重点放在下面的结构(右列是素材来源):

| 章节 | 内容要点 | 素材 |
|---|---|---|
| 1 引言 | Phase 1 的三个发现 → Phase 2 问题:共享池下准入能否提高完成的 agent 工作 | Phase 1 报告;本报告 §0 |
| 2 实验设置 | 环境(**写明与预期的差异**,见第 2 节)、真机负载、仿真器、开发/留出集分离 | 报告 §1;设计文档 §4–6 |
| 3 策略 | 一个信号、三个决策(准入/排序/保留);**最终策略与负结果**(自适应保留被否定) | 设计文档 §2–3 |
| 4 真机结果 | 4.1 压力边界 → 4.2 保留的收益(E1)→ 4.3 MAS vs 基线(E2–E4,含未检出)→ 4.4 准入(E5)→ 内存(E6) | 报告 §4;图见下 |
| 5 仿真结果 | 负载/池/上下文/延迟扫描、消融、对常数的敏感性(**明确标注为仿真**) | `results/phase2/figures` |
| 6 公平性与开销 | E8、E10 | 报告 §4.4、§4.3 |
| 7 局限 | 报告 §6 的 14 条,**原样保留** | 报告 §6 |
| 附录 | 复现命令、阶段耗时、probe 输出 | 报告 §7;`results/p2-real-*.txt` |

**图的取舍**(主文建议 4–5 张):
- 真机:`results/p2-real/figures/fig_real_pressure.png`(失败边界,**必放**)、`fig_real_pressure_mas.png`(准入,**必放**,左图完成数、右图完成任务/秒)、`fig_real_vs_sim.png`(真机点叠加仿真线,可放附录,注意仿真线只是方向参考)。
- 仿真:`fig2_load.png`(含 light 混合的"无收益"情形)、`fig3_memory_budget.png`(内存预算)、`fig5_mechanism.png`(续步等待/重算)可放主文,其余放附录。
- 仿真有两套:`results/phase2/`(Phase 1 派生常数)与 `results/phase2-fit/`(真机拟合常数)。**建议**:主文引用 `results/phase2` 说明设计阶段的结论,并说明拟合常数下的重跑中 MAS 仍保持 0 失败,而固定 K 在 ρ=1.1 失败 3 个、ρ=1.5 失败 11 个。两套的 P95 不可混比(拟合常数的仿真里 MAS 完成了固定 K 丢掉的任务,所以"完成任务的 P95"反而更高)。

**一定要保留的"不好看"的结果**(老师上次扣分的是设计缺陷,不是诚实的负结果;对这类负结果,明确写出会被认为是严谨):
1. 续步优先级在真机上未检出(E4);
2. MAS 对固定 K=2 的延迟差异不显著(E3);
3. delay=10 时 MAS 三次均更慢(E9);
4. 仿真常数重标定未过;
5. 自适应保留被仿真数据否定;
6. MAS 在 light/base 上吞吐低于事后最优 K 约 4%。

## 6. 已知问题与坑

- **`experiments/run_phase2_matrix.py` 的 `cost()`**:开发集选择时,只要有失败就按 3600+失败数惩罚(无任务级延迟);开发集仅 1 个种子、12 任务,`kmax=6` 对 4 的优势(6%)在噪声量级。
- **压力补测用 kmax=8**(为与 `fifo8` 对齐),不是开发集选出的 6。
- **`run_spec.json` 不记录 mix**:light 混合只能靠目录 `results/p2-real-mix/` 区分(见 E17)。
- **`p50_s` 是最近秩**:自己重算中位数会与报告差 1–5%(见 E16)。
- **CRLF**:部分文件在 Windows 上被保存为 CRLF,`diff` 会显示整文件不同,请用 `diff --strip-trailing-cr`。
- **`results/p2-real/pressure/` 的 `p12288-k8`**:曾因控制端点超时中断,已单独重跑补齐(日志 `p2-real-pressure-k8.log`)。
- **仿真 CSV 里 `policy_*` 与 `sim_wall_s` 列是墙钟测量**,重跑会略有不同;其余列确定性。
- **`reproduce_phase2.sh`** 会重跑仿真调参与评估(单核约 15 分钟),并**覆盖** `results/phase2/`;想保留旧结果时先设 `P2_OUT=results/phase2-new`。
- **没有 `requirements.txt` 的版本锁**:已在沙箱用 numpy 2.5 / pandas 3.0 / matplotlib 3.11 / pyyaml 6 / requests 2.34(Python 3.12)验证;你们的 Anaconda 3.10 环境跑通了真机部分。仿真与分析脚本在两个环境下应一致,若遇到 pandas 版本差异先查 `groupby(...).agg` 的写法。

## 7. 复现与耗时

| 任务 | 命令 | 耗时 |
|---|---|---|
| 单测 | `python -m unittest discover -s tests` | <2 s |
| 核对报告数字 | `python scripts/verify_report_numbers.py` | 几秒 |
| 重算真机表/图 | `python -m experiments.p2_analyze_real results/p2-real` | 几十秒 |
| 重算仿真全套 | `bash scripts/reproduce_phase2.sh` | ≈15 分钟 |
| 真机硬件标定(K=1/2/4/8) | 见报告 §7 | 2 h 08 min |
| 真机 `eval`(36 次) | `run_phase2_matrix --stage eval` | ≈10.5 h |
| 真机 `pressure-mas`(12 次) | `run_phase2_matrix --stage pressure-mas --pools 4096 6144 --seeds 1 2` | 2 h 01 min |
| 真机第二档负载(24 次) | `run_phase2_matrix --stage eval --root results/p2-real-loads --pool 6144 --loads 0.6 1.6 --delays 2.0 --repeats 3 --count 12` | 7 h 35 min(报告 §4.3.1) |

## 8. 可选改进(按性价比排序;不做也可提交)

0. ~~**先做,约 10 分钟:`python scripts/probe_prefill_conditions.py --url http://127.0.0.1:9931`**~~ **已运行**:六个条件(plain/json_schema/推理预算/完整请求体/流式/并发解码)全部 24–32 tok/s,plain 本身 26.7,**129 tok/s 未复现**;`results/p2-real-prefill-conditions.txt` + `p2-real-prefill-recheck.txt`。结论:请求参数不是差异来源,把 19.5 与"本机运行耗时慢于 Phase 1"都当作工作负载下的有效值,报告 §1/§3/限制 13 已据此定稿。
0b. ~~**真机第二种混合(约 3–4 h)**~~ **已完成**:`cp results/p2-real/{capacity.json,dev_select.json} results/p2-real-mix/ && python -m experiments.run_phase2_matrix --stage eval --root results/p2-real-mix --mix light --pool 6144 --loads 1.1 --delays 2.0 --repeats 3 --count 12`(12 次,12/12 完成、0 失败);表图 `results/p2-real-mix/tables/` 与 `figures/`,日志 `results/p2-real-mix-eval*.log`;结论已写入报告 §4.3.2 与 E15。

0c. **(建议,约 1 小时,4 次运行)压力补测补上 `fifo:2:always`**:池 4096/6144 × 种子 1/2,与 `pressure-mas` 同负载同种子,才能回答"准入是否优于**开发集选出的**固定 K"。在 `experiments/run_phase2_matrix.py` 的 `pressure-mas` 策略表里加一个 `fifo2`(`fifo:2:always`)。不做也可提交,但报告只能写"优于 K=8 与无准入消融"。
1. ~~**第二档负载**(最值得)~~ **已补跑**:在主评估之外用独立根目录 `results/p2-real-loads/` 跑 ρ=0.6/1.6 两档(`--stage eval --root results/p2-real-loads --pool 6144 --loads 0.6 1.6 --delays 2.0 --repeats 3 --count 12`,24 次)。独立根目录保证主评估的 36 次及其既有配对统计不被新负载污染;该根目录自带 `capacity.json` 与 `dev_select.json`,策略与评估完全一致(K=2 / 4、kmax=6)。
2. **`mas-core` 对 `fifo:6:always`**:补上并发上限相同的对照,才能把 E2/E3 归因到调度器而非 kmax(`--stage eval` 里加一个策略,需要小改 `eval_policies`)。
3. **开发集多种子**:`DEV_SEEDS=[1]` 太少,改成 `[1,2]` 重做 `dev` 阶段(≈1 h)。
4. **弄清 delay=10 的异常**:对比 `mas-core` 与 `fifo-always` 在 delay=10 的 `decisions.jsonl`(驱逐、准入排队),看是否与较高并发下 prefill 争用有关。
5. **在 WSL2 + b11960 上重标定**:若能运行,可使仿真重标定通过门槛;不通过也不影响真机结论。

## 9. 提交前检查清单

- [x] `python -m unittest discover -s tests` 全部 OK(28 个)
- [x] `python scripts/verify_report_numbers.py` 输出 `305/305 claims reproduced`(含 4.3.1、4.3.2、prefill 条件探针)
- [x] 最终报告的每个数字都能在 verify 脚本或 `tables/` 中找到;术语遵守第 3 节红线("P95=最大值"、不比较失败配置的 makespan/幸存者中位数、ρ 为名义负载)
- [x] 报告写明环境差异(Windows build 12019,而非 WSL2 b11960;slot-save-path;Python 3.10)
- [x] 限制一节保留 14 条;"未过"的标定门槛明确写出
- [x] 仿真数字都标注"仿真";真机数字都标注 `n=12 任务/次、3 重复(eval)`、`2 种子(压力补测)` 或 `每档 3 次(负载补测)`
- [x] 已删除 `__pycache__`/`.pyc`(本包 0 个),`results/` 大小合理(当前约 43 MB,含 24 次负载补测)
- [ ] **在你们自己的仓库里 commit、打 git tag `phase2-final`,并把 hash 填进 `COMMIT_MANIFEST.md`**(本包不含 `.git`,无法替你们完成;`CHECKSUMS.sha256` 可用来确认提交的文件与本包一致:`sha256sum -c CHECKSUMS.sha256`)
- [x] 老师上次扣分点:tool delay 已扫(0.1/2/10 s,仿真另含 0.5/30/60 s);真机到达率已扫 0.6/1.1/1.6;每个配置 ≥3 次重复(eval/负载/混合补测)或 2 个种子(压力补测),并报告均值±标准差/配对比值。第二种真机任务混合(`light`,12 次)已完成(§8.0b、§4.3.2),各项要求全部勾选。
- [x] `probe_prefill_conditions.py` 已运行,§1/§3/限制 13 的 prefill 措辞按结果定稿(E14);129 tok/s 未复现。

## 10. FAQ

**Q:为什么真机和仿真的结论不完全一致?** A:仿真的 agent 步骤生成 40–220 token,真机仅约 12 个;仿真常数基于 Phase 1 的 CPU 数据,而本机工作负载下的运行耗时明显慢于 Phase 1(prefill 129 tok/s 未复现,见 E14)且 K 依赖性未通过独立验证;真机每次只有 12 个任务,噪声大。因此真机结论优先,仿真只用来解释机制与扫大范围参数。

**Q:为什么压力补测里 `mas8` 的 makespan 更长却说它没有更差?** A:`fifo8` 有 8 个任务很快失败退出,makespan 因此短;可比的指标是"完成任务/秒",合计 0.0114 vs 0.0113,但逐种子方向不一致(0.80/1.45),所以只能说"没有系统性更差",不能说"更好"。

**Q:准入为什么在评估阶段没起作用?** A:评估在池 6144、泊松到达、固定 K=2 的基线下**没有池耗尽**(always/MAS 的驱逐与失败均为 0)。准入的价值只在压力补测里被触发。

**Q:能不能说 MAS 比固定 K 好?** A:能说的:在**压力区**完成更多任务(E5),**续步等待大幅降低**(E2)。不能说的:一般延迟更低(E3)、续步优先级有效(E4)、准入优于开发集选出的固定 K(压力补测没有跑 K=2,见 0c)。

**Q:`mas-core` 的 `kmax=6` 是怎么来的?** A:开发集(1 个种子、12 任务)上在 {4,6} 中选的,与固定 K 的开发集调参同一流程。仿真里 `kmax=5`(4 个开发种子的网格)。两者不同是因为机器与负载不同,没有矛盾。
