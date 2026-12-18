#!/usr/bin/env python3
"""Run the released Case-1 Priority-STKG-QMIX training profiles."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = (2, 4, 6, 8, 10)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, choices=SUPPORTED, default=6)
    parser.add_argument("--episodes", type=int, help="Override the published 1000 episodes.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    tag = f"{args.agents:02d}"
    profile = ROOT / "configs" / f"priority_stkg_qmix_{tag}.json"
    config = json.loads(profile.read_text(encoding="utf-8"))
    config.update(
        {
            "scenario": f"experiments/qmix_aligned/tasks_per_aircraft__{tag}/scenario.json",
            "expert_schedule": f"artifacts/priority_experts/agents_{tag}/priority_expert_schedule.json",
            "priority_orders": f"artifacts/priority_experts/agents_{tag}/priority_orders.json",
            "output_dir": str(args.output_dir or Path(f"output/training/agents_{tag}")),
            "tensorboard_log_dir": "output/tensorboard",
            # The comparison baseline is deliberately not included in this release.
            "greedy_summary": "artifacts/not_included.json",
        }
    )
    if args.episodes is not None:
        config["episodes"] = args.episodes

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        temp_config = Path(handle.name)
    try:
        command = [
            sys.executable,
            str(ROOT / "scripts" / "train_priority_stkg_qmix.py"),
            "--config",
            str(temp_config),
        ]
        return subprocess.run(command, cwd=ROOT, check=False).returncode
    finally:
        temp_config.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
