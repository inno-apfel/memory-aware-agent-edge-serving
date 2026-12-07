"""Compare simulated drain times with the real K=1/2/4/8 sweep.

K=2 is a fit point; K=1/4/8 are independent checks. Pass requires |deviation| <= 20%.

Usage:
    python scripts/check_hw_recal.py --real-root results/p2-real/hw-recal-20261130 \
        --sim results/phase2/calibration-baseline.json results/phase2/calibration.json
"""
import argparse
import json
from pathlib import Path

KS = (1, 2, 4, 8)


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-root", default="results/p2-real/hw-recal-20261130")
    ap.add_argument("--sim", nargs="+", default=["results/phase2/calibration.json"])
    ap.add_argument("--tol", type=float, default=20.0)
    a = ap.parse_args()

    real = {}
    for k in KS:
        p = Path(a.real_root) / f"k{k}" / "summary.json"
        if p.exists():
            s = load(p)
            real[k] = dict(drain=s["drain_s"], completed=s["completed"], tasks=s["tasks"],
                           p50=s.get("p50_s"), p95=s.get("p95_s"))
    print("REAL:")
    for k, v in real.items():
        print(f"  K={k}: drain={v['drain']:.1f}s  completed={v['completed']}/{v['tasks']}  "
              f"p50={v['p50']} p95={v['p95']}")
    if not real:
        raise SystemExit("no real runs found")

    for sim_path in a.sim:
        sim = load(sim_path)
        if not sim:
            print(f"\nSIM {sim_path}: missing")
            continue
        print(f"\nSIM {sim_path}  hw={sim.get('hw')}")
        worst_independent = 0.0
        for k in KS:
            if k not in real:
                continue
            entry = sim.get("sim", {}).get(f"K={k}")
            if not entry:
                continue
            s = entry["drain"]
            r = real[k]["drain"]
            dev = 100.0 * (s - r) / r
            tag = "fit point" if k == 2 else "INDEPENDENT"
            ok = abs(dev) <= a.tol
            if k != 2:
                worst_independent = max(worst_independent, abs(dev))
            print(f"  K={k} [{tag:11s}] real={r:7.1f}s sim={s:7.1f}s dev={dev:+6.1f}% "
                  f"{'PASS' if ok else 'FAIL'}")
        print(f"  worst independent deviation: {worst_independent:.1f}% "
              f"({'PASS' if worst_independent <= a.tol else 'FAIL'} at +/-{a.tol:g}%)")


if __name__ == "__main__":
    main()
