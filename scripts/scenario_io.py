"""Case-1 scenario readers used by the Priority-STKG-QMIX implementation."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Task:
    task_id: int
    task_type: str
    duration_s: int
    demand: dict[str, int]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_tasks(path: Path) -> dict[int, Task]:
    tasks: dict[int, Task] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            resources = json.loads(row["resource_types"])
            quantities = [int(value) for value in json.loads(row["resource_quantities"])]
            if len(resources) != len(quantities):
                raise ValueError(f"Task {row['task_id']}: resource lengths differ")
            task = Task(
                task_id=int(row["task_id"]),
                task_type=row["task_type"],
                duration_s=int(row["duration_minutes"]) * 60,
                demand=dict(zip(resources, quantities)),
            )
            tasks[task.task_id] = task
    return tasks


def load_waves(path: Path) -> list[dict[str, Any]]:
    waves: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            waves.append(
                {
                    "wave_id": int(row["wave_id"]),
                    "aircraft": json.loads(row["aircraft_set"]),
                    "release_s": int(row["support_window_start_s"]),
                    "deadline_s": int(row["latest_takeoff_time_s"]),
                    "dependency_case_id": row["dependency_case_id"],
                    "takeoff_node_id": row["takeoff_node_id"],
                }
            )
    return waves


def load_scenario(root: Path, path: Path) -> dict[str, Any]:
    resolved = path if path.is_absolute() else root / path
    scenario = load_json(resolved)
    scenario["_path"] = str(resolved.resolve())
    for incident in scenario.get("incidents", []):
        incident["start_slot"] = int(incident["start_s"])
        incident["end_slot"] = int(incident["end_s"])
    return scenario


def apply_station_overrides(
    stations: list[dict[str, Any]], scenario: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = copy.deepcopy(stations)
    by_node = {row["deck_node_id"]: row for row in rows}
    for node, override in scenario.get("station_capacity_overrides", {}).items():
        if node not in by_node:
            raise ValueError(f"Scenario references unknown station {node}")
        row = by_node[node]
        if "max_concurrent_aircraft" in override:
            row["max_concurrent_aircraft"] = int(override["max_concurrent_aircraft"])
        row["resource_capacity"].update(
            {
                resource: int(capacity)
                for resource, capacity in override.get("resource_capacity", {}).items()
            }
        )
    return rows
