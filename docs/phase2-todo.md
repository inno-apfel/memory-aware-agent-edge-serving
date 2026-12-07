# Phase 2 执行清单(你们要做的事)

> **已执行完毕。** 本清单的步骤 1–4 已完成并新增 `pressure-mas` 阶段;结果与结论见 `docs/phase2-real-report.md`,交接与核对见 `docs/HANDOFF.md`。保留此文件仅作为复现步骤参考。

仿真部分(设计、调参、留出集评估、图表)已经完成,在 `results/phase2/`。**剩下的是真机验证**。按顺序做,每一步都有"通过标准"和"出问题怎么办"。

环境:同 Phase 1 的 Windows+WSL2 笔记本,CPU-only,`llama-server` b11960,模型 Qwen2.5-Coder-3B Q4_K_M。下文 `$BIN` 是 llama-server 路径。

## 0. 准备(10 分钟)
```bash
unzip -o phase2-additions.zip            # 覆盖到仓库根目录
pip install pyyaml                       # 若尚未安装
python -m unittest discover -s tests     # 应该 52 个测试通过
```

## 1. 探针:确认 llama.cpp 的真实行为(≈30 分钟,必须先做)
用一个很小的池启动服务器(例如把 `phase2-cpu.yml` 的 `context_size` 临时改成 2048),然后:
```bash
python scripts/probe_kv_exhaustion.py --url http://127.0.0.1:9931 --n 6 --prompt-tokens 600 | tee results/p2-real-probe.txt
```
要回答四个问题,把输出贴给我:
1. 池耗尽时,请求是 **HTTP 错误**、**排队等待**、还是**静默变慢**?(仿真假设"失败")
2. 空闲槽位里残留的 KV 会不会被**自动回收**?(仿真假设"不会")
3. `POST /slots/<id>?action=erase` 能否成功?
4. 带 `id_slot` + `cache_prompt:true` 的第二步请求是否真的**复用**了前缀(看响应的 usage/timings,或第二步 TTFT 是否明显变短)?

通过标准:第 3、4 条为"是"。**任一条为"否",请先停下来找我**,保留机制需要改,后面的数据会白跑。若第 1 条不是"失败",报告里的"失败率"要换成"延迟/排队"来讲。

## 2. 重新标定仿真常数(≈40 分钟)
用 Phase 1 的入口在 `phase2-cpu.yml` 配置下跑 K=1,2,4,8 的 FIFO(`cache_prompt` 关),得到各 K 的 `requests.jsonl`,然后:
```bash
python scripts/fit_hw.py results/<k1目录> results/<k2目录> results/<k4目录> results/<k8目录>
python -m experiments.p2_calibrate        # 对照仿真预测的 K=1/4/8 drain 与真机实测
```
通过标准:`decode_r2 ≥ 0.8`;仿真 K=1/4/8 的 drain 与真机偏差在 ±20% 内(这是**独立检验**,因为这三个点没有参与拟合)。偏差大就如实写进报告,并用拟合值重跑仿真:
```bash
P2_HW_JSON=results/phase2/hw_fit.json P2_OUT=results/phase2-fit bash scripts/reproduce_phase2.sh
```

## 3. 真机四阶段(核心,≈3–5 小时,可断点续跑)
```bash
M="python -m experiments.run_phase2_matrix --binary $BIN"
$M --stage capacity                         # 1 次,测容量,决定到达率
$M --stage pressure --pools 3072 4096 6144 12288 --ks 2 4 8
cat results/p2-real/pressure.csv            # 选一个"K=8 有失败、K=2 没失败"的池,记为 POOL
$M --stage dev  --pool POOL                 # 只用开发种子选固定 K 和 MAS 的 kmax
$M --stage eval --pool POOL --repeats 3     # 4 个策略 × 3 个 tool delay × 3 次重复 = 36 次
```
- `--dry-run` 可先看运行数量。先看 `capacity` 的耗时再估算总时长;如果单次太久,把 `--count` 从 32 降到 24。
- 如果 `pressure` 里所有池都没有失败(真机的池耗尽表现不同,见第 1 步),把池再调小(2048、3072)直到出现压力。
- 评估的重复数 3 是下限;时间够就 `--repeats 5`,直接回应 Phase 1 "每个 K 只有一次运行"的扣分点。
- tool delay 取 0.1/2/10 s,直接回应 "tool delay 固定 0.1 s" 的扣分点;需要更多点用 `--delays`。

## 4. 汇总与出图(几分钟)
```bash
python -m experiments.p2_analyze_real
```
产物:`results/p2-real/tables/eval_summary.md`(均值±标准差)、`paired_ratios.csv`、`figures/fig_real_vs_sim.png`(真机点叠加在仿真线上)、`fig_real_pressure.png`。

## 5. 报告怎么写(对应课程评分点)
| 评分点 | 对应材料 |
|---|---|
| 解释内存瓶颈 | `fig_real_pressure.png`(真机失败边界)+ 仿真 `fig1_pressure_map.png`;Phase 1 的"预分配使内存不随准入变化"→ Phase 2 共享池 |
| 策略来自测量 | Phase 1 的 470× 续步排队 → 续步优先;CPU 上 prefill 慢 → 保留上下文;`fig5_mechanism.png` |
| 对比调好的简单基线 | `FIFO-K*`(开发集选 K)+ 简单固定缓存策略(always / ttl5)+ `FIFO-oracleK` 上界 |
| 变化的到达率和混合,含无收益情形 | 仿真 `fig2_load.png`(light 混合几乎无收益);真机补两档负载 |
| 性能提升不来自跳过任务/缩短输出 | 每个 run 的不变量断言;真机用 Phase 1 的程序化校验,`validation_failed` 计数 |
| 策略开销 | `tables/overhead.csv`(≈2 µs/次)+ 真机 `policy_us_per_call`;另加一句 `/tokenize` 的 HTTP 开销 |
| 长任务是否被不公平延迟 | `tables/fairness.csv`、`fig6_fairness.png`;**必须写明 short 任务 slowdown +42%** |
| 可复现 | `scripts/reproduce_phase2.sh` + `run_phase2_matrix.py` 的 `run_spec.json`/`workload.jsonl` |

**必须在报告里如实写的限制**:仿真与真机的差异(第 2 步结果)、`kmax` 是静态调参值、自适应保留被数据否定(负结果)、MAS 在 light/base 上吞吐低于事后最优 K 约 4%、真机 agent 步骤是拷贝/查找式,生成 token 很短。

## 6. 如果时间不够,最低可交付集合
第 1 步 + 第 3 步的 `pressure` 与 `eval`(`--repeats 3`,只留 `--delays 0.1 2.0`,`--count 24`)。这样仍有:真机的失败边界、真机上 MAS 对 FIFO 的配对对比、重复运行和 tool delay 变化。
