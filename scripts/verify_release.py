#!/usr/bin/env python3
"""Verify that the release is self-contained and Case-1 only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
AGENTS = (2, 4, 6, 8, 10)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    dependency = load(ROOT / "configs" / "aviation_support_task_dependencies.json")
    ids = [row["case_id"] for row in dependency["dependency_cases"]]
    assert ids == ["case_1"], f"unexpected dependency cases: {ids}"

    scenario_count = 0
    for path in (ROOT / "experiments").rglob("scenario.json"):
        scenario_count += 1
        scenario = load(path)
        wave_path = ROOT / scenario["wave_data"]
        with wave_path.open("r", encoding="utf-8-sig", newline="") as handle:
            cases = {row["dependency_case_id"] for row in csv.DictReader(handle, delimiter="\t")}
        assert cases == {"case_1"}, f"{path}: {sorted(cases)}"

    for agents in AGENTS:
        tag = f"{agents:02d}"
        checkpoint = (
            ROOT
            / "artifacts"
            / "checkpoints"
            / f"agents_{tag}"
            / "stkg_qmix_checkpoint.pt"
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert int(payload["agent_count"]) == agents
        assert (ROOT / "configs" / f"priority_stkg_qmix_{tag}.json").exists()
        assert (
            ROOT
            / "artifacts"
            / "priority_experts"
            / f"agents_{tag}"
            / "priority_orders.json"
        ).exists()

    print(
        f"release verification passed: dependency=case_1, "
        f"scenarios={scenario_count}, checkpoints={len(AGENTS)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
