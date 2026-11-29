#!/usr/bin/env python
"""One-command pipeline: runs src/01..10 in order with per-step timing and exit status.

Usage (project root):
  python run_pipeline.py --stage all      # core + advanced + expert
  python run_pipeline.py --stage core     # 01..05
  python run_pipeline.py --stage advanced # 06..09
  python run_pipeline.py --stage expert   # 10
  add --raw-dir raw (default) and --dry-run to print the plan without executing.
Heavy LightGBM stages take several minutes each on a 2-core machine; the full run is long.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

CORE = [
    ("01 EDA profile", "01_eda_profile.py", []),
    ("02 clean (Core)", "02_clean_core.py", []),
    ("03 anomalies (Core)", "03_anomalies_core.py", []),
    ("04 features (Core)", "04_features_core.py", []),
    ("05 forecast (Core)", "05_forecast_core.py", []),
]
ADVANCED = [
    ("06 clean (Advanced)", "06_clean_advanced.py", []),
    ("07 anomalies (Advanced)", "07_anomalies_advanced.py", []),
    ("08 macro lead/lag + features", "08_features_advanced.py", []),
]
ADV_09 = ["features", "baselines"] + [f"fit:{f}:{o}" for f in ["fold1", "fold2", "fold3"]
                                       for o in ["regression_l1", "tweedie"]] + \
         ["refit:regression_l1", "refit:tweedie", "assemble"]
EXPERT_10 = ["q-fold3:0.1", "q-fold3:0.5", "q-fold3:0.9", "q-refit:0.1", "q-refit:0.5", "q-refit:0.9",
             "assemble", "modules23", "modules3"]


def steps_for(stage: str, raw_dir: str):
    plan = []
    if stage in ("all", "core"):
        plan += [(n, s, a + ["--raw-dir", raw_dir]) for n, s, a in CORE]
    if stage in ("all", "advanced"):
        plan += [(n, s, a + ["--raw-dir", raw_dir]) for n, s, a in ADVANCED]
        plan += [(f"09 forecast (Advanced) stage={st}", "09_forecast_advanced.py",
                  ["--stage", st, "--raw-dir", raw_dir]) for st in ADV_09]
    if stage in ("all", "expert"):
        plan += [(f"10 expert stage={st}", "10_expert_bundle.py", ["--stage", st, "--raw-dir", raw_dir])
                 for st in EXPERT_10]
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description="Celeris one-command pipeline")
    ap.add_argument("--stage", choices=["all", "core", "advanced", "expert"], default="all")
    ap.add_argument("--raw-dir", default="raw")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    args = ap.parse_args()
    plan = steps_for(args.stage, args.raw_dir)
    print(f"Pipeline stage={args.stage} raw-dir={args.raw_dir} steps={len(plan)}")
    log = []
    t_all = time.time()
    for name, script, extra in plan:
        cmd = [PY, str(ROOT / "src" / script)] + extra
        if args.dry_run:
            print(f"  [plan] {name}: {' '.join(cmd[1:])}")
            continue
        t0 = time.time()
        print(f"\n== {name}\n   $ {' '.join(Path(c).name if i == 1 else c for i, c in enumerate(cmd))}", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT)
        dt = time.time() - t0
        log.append((name, dt, proc.returncode))
        print(f"   -> exit {proc.returncode} in {dt:.1f} s", flush=True)
        if proc.returncode != 0 and not args.keep_going:
            print("Stopping: step failed.")
            break
    if not args.dry_run:
        print("\n== Summary")
        for name, dt, rc in log:
            print(f"  exit={rc}  {dt:8.1f} s  {name}")
        print(f"  total {time.time() - t_all:.1f} s")
        return 0 if log and all(rc == 0 for _, _, rc in log) and len(log) == len(plan) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
