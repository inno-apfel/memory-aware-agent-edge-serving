# Phase 2 final commit manifest

- **Tag:** `phase2-final` — **to be (re)created by the team in their own repository.** This package contains no `.git`, so no tag or commit hash can be verified from it.
- **Last commit recorded before the third audit:** `ff357b8b9974c3e7ca113cb60506206313a6e91d` (`Final: prefill condition probe + light-mix real evaluation; report/HANDOFF/verifier updated`). The files in this package are **newer** than that commit (text/verifier changes of the second and third strict audits), so that hash does **not** describe this snapshot.
- **Snapshot identity:** `CHECKSUMS.sha256` (SHA-256 of every file in the package except itself). After committing, run `sha256sum -c CHECKSUMS.sha256` in the repo root to confirm the committed files are exactly this package.
- **Hash of the commit that adds this snapshot:** `<fill after commit>`
- **Date:** 2026-12-04 (PST)

## What this snapshot contains

- `src/policies.py`, `src/kvsim.py`, `src/runner_p2.py`: the scheduler, simulator and real-server runner.
- `experiments/`: simulation sweep, real four-stage matrix (including `pressure-mas`), analysis and report-number verification scripts.
- `results/p2-real/`: 36 eval runs (ρ=1.1), 12 `pressure-mas` runs, 12 pressure runs, 8 dev runs and 1 capacity run, with raw `summary.json` / `requests.jsonl` / `tasks.jsonl` / `decisions.jsonl` per run, plus tables and figures.
- `results/p2-real-loads/`: 24 second-load runs (ρ=0.6 / 1.6, tool delay 2.0 s, 3 repeats), separate root so the main evaluation and its checked claims are unchanged; includes its own `capacity.json`, `dev_select.json`, tables and figures.
- `results/p2-real-mix/`: **12 light-mix runs** (4 policies × 3 repeats, ρ=1.1, tool delay 2.0 s, 12 tasks each), separate root; includes its own `capacity.json`, `dev_select.json`, tables and figures. This is the real-hardware evidence for "varied workload mix" and the "little/no benefit" case.
- `results/p2-real-prefill-conditions.txt` and `results/p2-real-prefill-recheck.txt`: output of `scripts/probe_prefill_conditions.py` and the config cross-check resolving limitation 13 (129 tok/s not reproduced; all six request conditions 24–32 tok/s).
- `results/phase2/` and `results/phase2-fit/`: simulation outputs under Phase 1-derived and real-fitted constants.
- `docs/phase2-real-report.md`: final Phase 2 report (14 limitations; 4.3.1 second load, **4.3.2 second mix**, 4.5 admission, §3 prefill resolution).
- `scripts/verify_report_numbers.py`: recomputes **305 claims** from raw data (incl. 4.3.1, 4.3.2, throughput/output-length table, prefill condition probe and calibration logs).

## Verification at this commit

```
python -m unittest discover -s tests                # 28 tests OK
python scripts/verify_report_numbers.py             # 305/305 claims reproduced
python -m experiments.p2_analyze_real results/p2-real
python -m experiments.p2_analyze_real results/p2-real-loads
python -m experiments.p2_analyze_real results/p2-real-mix
```

- 36/36 main eval runs, 24/24 second-load runs and **12/12 light-mix runs** have `summary.json`; every eval run completed 12/12 tasks.
- `validation_failed = 0` in all three evaluation sets; the 4 failed tasks are confined to one `p1-fifo-never` run at delay 10 s in the main eval.
- Workloads are byte-identical across policies within every (delay, repeat), (rho, repeat) or (mix, repeat) pair.
- Known, disclosed limitation: simulator recalibration did not pass (`decode_r2 = 0.750`, worst K=8 drain deviation +31.7%); the light-mix *direction* ("little benefit") is nonetheless reproduced on real hardware.

## Reproducing the tag

```bash
git show phase2-final --stat
git checkout phase2-final
```

## History

- `phase2-final` was first created after the second-load runs (commit `30e3c27f`), then re-pointed after the strict-audit fixes. This final re-point adds the prefill condition probe and the light-mix experiment, closing the last two experimental gaps. The first (failed) light-mix attempt left `results/p2-real-mix-eval*.log`; the successful run is `results/p2-real-mix-eval-3.log`.

## Second strict-audit follow-up

Text/verifier-only changes after the snapshot above (no new experiments): report 4.3.2/§0/§5/limitations 5, 13, 14 corrected (light-mix runs are not saturated; median latency added; 129 tok/s was 3 consistent early observations, not 1), README_ASSESSMENT stale claims removed, verifier extended to 287 claims. **Re-commit and re-point the tag**, then update the hash below.

## Third strict-audit follow-up

Text/verifier-only changes (no new experiments, no raw data touched): report §0/§1/§4.3/§4.5/§5 and limitations 2, 4, 5, 8, 9, 14 corrected or clarified (nearest-rank median definition; `quality_pass` is not an independent check; pressure-mas does not include the dev-selected fixed K=2; realised vs nominal task mix; delay=10 tuning-condition hypothesis; limit-5 wording). Verifier extended from 287 to **305** claims. HANDOFF/AUDIT_REPORT/README_ASSESSMENT synchronised (16 requirements met, 2 partial: R2, R14). `.pyc` files removed. Open, recommended (not done): add `fifo:2:always` to the pressure-mas stage (4 runs, ~1 h) — see HANDOFF §8 item 0c.
