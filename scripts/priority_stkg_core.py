#!/usr/bin/env python3
"""Shared scheduling and value-decomposition core for Priority-STKG-QMIX."""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from scenario_io import (
    Task,
    apply_station_overrides,
    load_json,
    load_scenario,
    load_tasks,
    load_waves,
)


TASK_TYPES = tuple(f"r{index}" for index in range(1, 11))
TASK_INDEX = {name: index for index, name in enumerate(TASK_TYPES)}
RESOURCE_TYPES = (
    "crew",
    "avionics_loader",
    "fuel_port",
    "lubricant_unit",
    "hydraulic_unit",
    "oxygen_port",
    "nitrogen_port",
    "ordnance_unit",
)


@dataclass(frozen=True)
class BatchProblem:
    batch_id: int
    wave_id: int
    release_s: int
    deadline_s: int
    takeoff_node: str
    sortie_id: str
    aircraft_id: str
    initial_node: str
    tasks: tuple[Task, ...]
    predecessors: tuple[tuple[int, ...], ...]


@dataclass
class CalendarItem:
    batch_id: int
    agent_index: int
    station_index: int
    start_s: int
    end_s: int
    demand: dict[str, int]


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def build_problem(root: Path, scenario_path: Path) -> dict[str, Any]:
    scenario = load_scenario(root, scenario_path)
    tasks = load_tasks(root / "data" / "aviation_support_task.data")
    waves = load_waves(root / scenario["wave_data"])
    station_config = load_json(
        root / "configs" / "aviation_support_station_constraints.json"
    )
    dependency_config = load_json(
        root / "configs" / "aviation_support_task_dependencies.json"
    )
    transfer_config = load_json(root / "configs" / "transfer_time_matrix.json")
    station_rows = apply_station_overrides(station_config["stations"], scenario)
    station_nodes = tuple(row["deck_node_id"] for row in station_rows)
    station_by_node = {row["deck_node_id"]: row for row in station_rows}
    enabled = set(scenario.get("enabled_stations", station_nodes))
    enabled -= set(scenario.get("disabled_stations", []))
    dependency_cases = {
        row["case_id"]: row for row in dependency_config["dependency_cases"]
    }
    node_index = transfer_config["node_index"]
    matrix = transfer_config["matrix_seconds"]

    def travel(from_node: str, to_node: str) -> int:
        return int(matrix[node_index[from_node]][node_index[to_node]])

    batches: list[BatchProblem] = []
    batch_id = 0
    for wave in sorted(waves, key=lambda row: (row["release_s"], row["wave_id"])):
        graph = dependency_cases[wave["dependency_case_id"]]["predecessors"]
        for aircraft in wave["aircraft"]:
            batch_id += 1
            selected = [tasks[int(task_id)] for task_id in aircraft["task_ids"]]
            selected.sort(key=lambda task: TASK_INDEX[task.task_type])
            if len({task.task_type for task in selected}) != len(selected):
                raise ValueError(f"{aircraft['sortie_id']}: duplicate task type")
            position = {task.task_type: index for index, task in enumerate(selected)}
            predecessors: list[tuple[int, ...]] = []
            for task in selected:
                required = graph.get(task.task_type, [])
                missing = set(required) - set(position)
                if missing:
                    raise ValueError(
                        f"{aircraft['sortie_id']}: missing predecessors {sorted(missing)}"
                    )
                predecessors.append(tuple(position[name] for name in required))
            batches.append(
                BatchProblem(
                    batch_id=batch_id,
                    wave_id=wave["wave_id"],
                    release_s=wave["release_s"],
                    deadline_s=wave["deadline_s"],
                    takeoff_node=wave["takeoff_node_id"],
                    sortie_id=aircraft["sortie_id"],
                    aircraft_id=aircraft["aircraft_id"],
                    initial_node=aircraft["initial_position"],
                    tasks=tuple(selected),
                    predecessors=tuple(predecessors),
                )
            )
    counts = {len(batch.tasks) for batch in batches}
    if len(counts) != 1:
        raise ValueError(f"One QMIX run requires one agent count; found {sorted(counts)}")
    return {
        "scenario": scenario,
        "batches": batches,
        "agent_count": counts.pop(),
        "operation_count": sum(len(batch.tasks) for batch in batches),
        "station_rows": station_rows,
        "station_nodes": station_nodes,
        "station_by_node": station_by_node,
        "station_by_node": station_by_node,
        "enabled": enabled,
        "incidents": scenario.get("incidents", []),
        "travel": travel,
    }


class TaskAgentSchedulingEnv:
    """One episode schedules every aircraft batch in the shared global calendar."""

    WAIT = 0

    def __init__(
        self,
        problem: dict[str, Any],
        waiting_weight: float,
        reward_constant_seconds: float,
        step_budget_seconds: float,
        terminal_success_bonus_seconds: float,
        lookahead_batches: int = 0,
    ):
        self.problem = problem
        self.batches: list[BatchProblem] = problem["batches"]
        self.n_agents = int(problem["agent_count"])
        self.station_nodes: tuple[str, ...] = problem["station_nodes"]
        self.station_rows: list[dict[str, Any]] = problem["station_rows"]
        self.enabled: set[str] = problem["enabled"]
        self.incidents: list[dict[str, Any]] = problem["incidents"]
        self.travel = problem["travel"]
        self.n_stations = len(self.station_nodes)
        self.n_actions = self.n_stations + 1
        self.waiting_weight = waiting_weight
        self.reward_constant_seconds = reward_constant_seconds
        self.step_budget_seconds = step_budget_seconds
        self.terminal_success_bonus_seconds = terminal_success_bonus_seconds
        self.lookahead_batches = int(lookahead_batches)
        if abs(
            reward_constant_seconds
            - step_budget_seconds
            - terminal_success_bonus_seconds
        ) > 1e-9:
            raise ValueError(
                "reward_constant_seconds must equal step_budget_seconds plus "
                "terminal_success_bonus_seconds"
            )
        self.resource_count = len(RESOURCE_TYPES)
        self.station_feature_count = 6
        self.context_dim = 4
        self.lookahead_dim = len(TASK_TYPES) + 2 if self.lookahead_batches else 0
        self.obs_dim = (
            len(TASK_TYPES)
            + 1
            + self.resource_count
            + len(TASK_TYPES)
            + self.station_feature_count * self.n_stations
            + self.context_dim
            + self.lookahead_dim
            + self.n_agents
            + 1
        )
        self.state_dim = self.n_agents * self.obs_dim
        self.calendar: list[CalendarItem] = []
        self.by_station: list[list[CalendarItem]] = []
        self.schedule: list[dict[str, Any]] = []
        self.batch_metrics: list[dict[str, Any]] = []
        self.batch_index = 0
        self.relative_cmax_s = 0
        self.total_wait_s = 0
        self.total_travel_s = 0
        self.failed_batches: list[dict[str, Any]] = []

    @property
    def batch(self) -> BatchProblem:
        return self.batches[self.batch_index]

    def reset(self):
        self.calendar = []
        self.by_station = [[] for _ in range(self.n_stations)]
        self.schedule = []
        self.batch_metrics = []
        self.batch_index = 0
        self.relative_cmax_s = 0
        self.total_wait_s = 0
        self.total_travel_s = 0
        self.failed_batches = []
        return self.observe()

    def incident_block_until(
        self, task: Task, station_index: int, start: int, end: int
    ) -> int | None:
        node = self.station_nodes[station_index]
        blocked_until = None
        for incident in self.incidents:
            if node not in incident["affected_stations"]:
                continue
            affected = incident.get("affected_task_types")
            if affected and task.task_type not in affected:
                continue
            if start < incident["end_slot"] and end > incident["start_slot"]:
                blocked_until = max(blocked_until or 0, int(incident["end_slot"]))
        return blocked_until

    def capacity_block_until(
        self, task: Task, station_index: int, start: int, end: int
    ) -> int | None:
        row = self.station_rows[station_index]
        overlapping = [
            item
            for item in self.by_station[station_index]
            if item.start_s < end and item.end_s > start
        ]
        if not overlapping:
            return None
        points = {start}
        for item in overlapping:
            if start < item.start_s < end:
                points.add(item.start_s)
            if start < item.end_s < end:
                points.add(item.end_s)
        for point in sorted(points):
            active = [
                item for item in overlapping if item.start_s <= point < item.end_s
            ]
            violated = len(active) + 1 > int(row["max_concurrent_aircraft"])
            if not violated:
                for resource, demand in task.demand.items():
                    used = sum(item.demand.get(resource, 0) for item in active)
                    capacity = int(row["resource_capacity"].get(resource, 0))
                    if used + demand > capacity:
                        violated = True
                        break
            if violated:
                return min(item.end_s for item in active)
        return None

    def find_earliest(
        self,
        task: Task,
        station_index: int,
        earliest: int,
        latest: int,
    ) -> int | None:
        start = int(earliest)
        while start <= latest:
            end = start + task.duration_s
            incident_end = self.incident_block_until(
                task, station_index, start, end
            )
            capacity_end = self.capacity_block_until(
                task, station_index, start, end
            )
            blocked_until = max(
                value for value in (incident_end, capacity_end, start) if value is not None
            )
            if incident_end is None and capacity_end is None:
                return start
            start = max(start + 1, blocked_until)
        return None

    def station_supports(self, task: Task, station_index: int) -> bool:
        row = self.station_rows[station_index]
        node = self.station_nodes[station_index]
        return (
            node in self.enabled
            and task.task_type in row["supported_task_ids"]
            and all(
                int(row["resource_capacity"].get(resource, 0)) >= demand
                for resource, demand in task.demand.items()
            )
        )

    def station_load(self, station_index: int, at_time: int) -> float:
        row = self.station_rows[station_index]
        active = sum(
            item.start_s <= at_time < item.end_s
            for item in self.by_station[station_index]
        )
        return min(1.0, active / max(1, int(row["max_concurrent_aircraft"])))

    def station_reservation(self, station_index: int, at_time: int, scale: int) -> float:
        ends = [
            item.end_s
            for item in self.by_station[station_index]
            if item.end_s > at_time
        ]
        return min(1.0, (max(ends) - at_time) / scale) if ends else 0.0

    def station_resource_slack(self, task: Task, station_index: int) -> float:
        row = self.station_rows[station_index]
        values = []
        for resource, demand in task.demand.items():
            capacity = int(row["resource_capacity"].get(resource, 0))
            values.append((capacity - demand) / max(1, capacity))
        return max(0.0, min(values)) if values else 1.0

    def task_priority(self, batch: BatchProblem, agent_index: int) -> float:
        """Normalized scheduling priority; baseline keeps all tasks equal."""
        return 1.0

    def observe(self):
        batch = self.batch
        window = max(1, batch.deadline_s - batch.release_s)
        lookahead = np.zeros(self.lookahead_dim, dtype=np.float32)
        if self.lookahead_batches:
            future = self.batches[
                self.batch_index + 1 : self.batch_index + 1 + self.lookahead_batches
            ]
            denominator = max(1, len(future) * self.n_agents)
            for future_batch in future:
                for future_task in future_batch.tasks:
                    lookahead[TASK_INDEX[future_task.task_type]] += 1.0 / denominator
            if future:
                lookahead[-2] = min(
                    1.0,
                    max(0, future[0].release_s - batch.release_s) / 12000.0,
                )
                lookahead[-1] = min(
                    1.0,
                    np.mean(
                        [item.deadline_s - item.release_s for item in future]
                    )
                    / 12000.0,
                )
        observations = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        available = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        for agent_index, task in enumerate(batch.tasks):
            task_type = np.zeros(len(TASK_TYPES), dtype=np.float32)
            task_type[TASK_INDEX[task.task_type]] = 1.0
            demand = np.array(
                [task.demand.get(name, 0) / 4.0 for name in RESOURCE_TYPES],
                dtype=np.float32,
            )
            predecessor_types = np.zeros(len(TASK_TYPES), dtype=np.float32)
            for predecessor in batch.predecessors[agent_index]:
                predecessor_types[TASK_INDEX[batch.tasks[predecessor].task_type]] = 1.0
            candidate = np.zeros(self.n_stations, dtype=np.float32)
            transfer = np.ones(self.n_stations, dtype=np.float32)
            estimated_wait = np.ones(self.n_stations, dtype=np.float32)
            resource_slack = np.zeros(self.n_stations, dtype=np.float32)
            load = np.zeros(self.n_stations, dtype=np.float32)
            reservation = np.zeros(self.n_stations, dtype=np.float32)
            for station_index, station in enumerate(self.station_nodes):
                transfer_s = self.travel(batch.initial_node, station)
                transfer[station_index] = min(1.0, transfer_s / 300.0)
                load[station_index] = self.station_load(
                    station_index, batch.release_s
                )
                reservation[station_index] = self.station_reservation(
                    station_index, batch.release_s, window
                )
                if not self.station_supports(task, station_index):
                    continue
                earliest = batch.release_s + transfer_s
                latest = (
                    batch.deadline_s
                    - task.duration_s
                    - self.travel(station, batch.takeoff_node)
                )
                start = self.find_earliest(
                    task, station_index, earliest, latest
                )
                if start is None:
                    continue
                candidate[station_index] = 1.0
                available[agent_index, station_index + 1] = 1.0
                estimated_wait[station_index] = min(
                    1.0, max(0, start - earliest) / window
                )
                resource_slack[station_index] = self.station_resource_slack(
                    task, station_index
                )
            if not available[agent_index, 1:].any():
                available[agent_index, self.WAIT] = 1.0
            context = np.array(
                [
                    batch.release_s / max(1, self.batches[-1].deadline_s),
                    min(1.0, window / 12000.0),
                    self.batch_index / max(1, len(self.batches) - 1),
                    batch.wave_id / max(item.wave_id for item in self.batches),
                ],
                dtype=np.float32,
            )
            identity = np.zeros(self.n_agents, dtype=np.float32)
            identity[agent_index] = 1.0
            observations[agent_index] = np.concatenate(
                [
                    task_type,
                    np.array([task.duration_s / 1200.0], dtype=np.float32),
                    demand,
                    predecessor_types,
                    candidate,
                    transfer,
                    estimated_wait,
                    resource_slack,
                    load,
                    reservation,
                    context,
                    lookahead,
                    identity,
                    np.array(
                        [self.task_priority(batch, agent_index)], dtype=np.float32
                    ),
                ]
            )
        return observations, observations.reshape(-1), available

    def decode_batch(self, station_choices: list[int]):
        batch = self.batch
        pending = set(range(self.n_agents))
        placed: dict[int, tuple[int, int, int]] = {}
        temporary: list[CalendarItem] = []
        current_node = batch.initial_node
        current_time = batch.release_s
        total_wait = 0
        total_travel = 0
        sequence = 0
        rows: list[dict[str, Any]] = []
        while pending:
            ready = [
                index
                for index in pending
                if all(pred in placed for pred in batch.predecessors[index])
            ]
            choices = []
            for agent_index in ready:
                task = batch.tasks[agent_index]
                station_index = station_choices[agent_index]
                station = self.station_nodes[station_index]
                route_ready = current_time + self.travel(current_node, station)
                dependency_ready = max(
                    [batch.release_s]
                    + [
                        placed[pred][2]
                        + self.travel(
                            self.station_nodes[placed[pred][0]], station
                        )
                        for pred in batch.predecessors[agent_index]
                    ]
                )
                ready_time = max(route_ready, dependency_ready)
                latest = (
                    batch.deadline_s
                    - task.duration_s
                    - self.travel(station, batch.takeoff_node)
                )
                start = self.find_earliest(
                    task, station_index, ready_time, latest
                )
                if start is not None:
                    choices.append(
                        (
                            -self.task_priority(batch, agent_index),
                            start,
                            latest - start,
                            task.task_type,
                            agent_index,
                            station_index,
                            ready_time,
                            start + task.duration_s,
                        )
                    )
            if not choices:
                for item in temporary:
                    self.by_station[item.station_index].remove(item)
                return None
            _, start, _, _, agent_index, station_index, ready_time, end = min(
                choices
            )
            task = batch.tasks[agent_index]
            station = self.station_nodes[station_index]
            sequence += 1
            item = CalendarItem(
                batch_id=batch.batch_id,
                agent_index=agent_index,
                station_index=station_index,
                start_s=start,
                end_s=end,
                demand=task.demand,
            )
            temporary.append(item)
            self.by_station[station_index].append(item)
            transfer_s = self.travel(current_node, station)
            wait_s = start - ready_time
            total_wait += wait_s
            total_travel += transfer_s
            placed[agent_index] = (station_index, start, end)
            rows.append(
                {
                    "batch_id": batch.batch_id,
                    "batch_sequence": sequence,
                    "wave_id": batch.wave_id,
                    "sortie_id": batch.sortie_id,
                    "aircraft_id": batch.aircraft_id,
                    "agent_index": agent_index,
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "station_node_id": station,
                    "ready_s": ready_time,
                    "start_s": start,
                    "end_s": end,
                    "waiting_s": wait_s,
                    "transfer_s": transfer_s,
                    "duration_s": task.duration_s,
                }
            )
            current_node = station
            current_time = end
            pending.remove(agent_index)
        final_transfer = self.travel(current_node, batch.takeoff_node)
        total_travel += final_transfer
        takeoff_completion = current_time + final_transfer
        if takeoff_completion > batch.deadline_s:
            for item in temporary:
                self.by_station[item.station_index].remove(item)
            return None
        return {
            "items": temporary,
            "rows": rows,
            "support_completion_s": current_time,
            "takeoff_completion_s": takeoff_completion,
            "relative_takeoff_completion_s": takeoff_completion - batch.release_s,
            "total_wait_s": total_wait,
            "total_travel_s": total_travel,
        }

    def step(self, actions: np.ndarray):
        batch = self.batch
        observations, state, available = self.observe()
        station_choices: list[int] = []
        for agent_index, action_value in enumerate(actions.tolist()):
            action = int(action_value)
            if (
                action <= self.WAIT
                or action >= self.n_actions
                or available[agent_index, action] == 0
            ):
                return self.failed_transition("invalid_or_masked_action")
            station_choices.append(action - 1)
        plan = self.decode_batch(station_choices)
        if plan is None:
            return self.failed_transition("joint_assignment_infeasible")

        old_cmax = self.relative_cmax_s
        self.relative_cmax_s = max(
            self.relative_cmax_s, plan["relative_takeoff_completion_s"]
        )
        self.total_wait_s += plan["total_wait_s"]
        self.total_travel_s += plan["total_travel_s"]
        self.calendar.extend(plan["items"])
        self.schedule.extend(plan["rows"])
        self.batch_metrics.append(
            {
                "batch_id": batch.batch_id,
                "wave_id": batch.wave_id,
                "release_s": batch.release_s,
                "support_completion_s": plan["support_completion_s"],
                "takeoff_completion_s": plan["takeoff_completion_s"],
                "relative_takeoff_completion_s": plan[
                    "relative_takeoff_completion_s"
                ],
                "total_wait_s": plan["total_wait_s"],
                "total_travel_s": plan["total_travel_s"],
            }
        )
        delta_cmax_seconds = self.relative_cmax_s - old_cmax
        wait_contribution_seconds = (
            self.waiting_weight
            * plan["total_wait_s"]
            / self.problem["operation_count"]
        )
        reward = (
            self.step_budget_seconds / len(self.batches)
            - delta_cmax_seconds
            - wait_contribution_seconds
        )
        self.batch_index += 1
        terminated = self.batch_index == len(self.batches)
        if terminated and not self.failed_batches:
            reward += self.terminal_success_bonus_seconds
        if terminated:
            next_observation = np.zeros_like(observations)
            next_state = np.zeros_like(state)
            next_available = np.zeros_like(available)
            next_available[:, self.WAIT] = 1.0
        else:
            next_observation, next_state, next_available = self.observe()
        return (
            next_observation,
            next_state,
            next_available,
            float(reward),
            terminated,
            self.info(not self.failed_batches, None),
        )

    def failed_transition(self, reason: str):
        failed_batch = self.batch
        self.failed_batches.append(
            {"batch_id": failed_batch.batch_id, "reason": reason}
        )
        self.batch_index += 1
        terminated = self.batch_index == len(self.batches)
        if terminated:
            observation = np.zeros(
                (self.n_agents, self.obs_dim), dtype=np.float32
            )
            state = np.zeros(self.state_dim, dtype=np.float32)
            available = np.zeros(
                (self.n_agents, self.n_actions), dtype=np.float32
            )
            available[:, self.WAIT] = 1.0
        else:
            observation, state, available = self.observe()
        return (
            observation,
            state,
            available,
            0.0,
            terminated,
            self.info(False, reason),
        )

    def info(self, success: bool, failure_reason: str | None):
        operation_count = len(self.schedule)
        average_wait = self.total_wait_s / max(1, operation_count)
        episode_return_expected = (
            self.reward_constant_seconds
            - self.relative_cmax_s
            - self.waiting_weight * average_wait
            if not self.failed_batches
            else None
        )
        support_relative_cmax = max(
            (
                row["support_completion_s"] - row["release_s"]
                for row in self.batch_metrics
            ),
            default=0,
        )
        return {
            "success": success,
            "failure_reason": failure_reason,
            "failed_batches": copy.deepcopy(self.failed_batches),
            "failed_batch_count": len(self.failed_batches),
            "completed_batches": len(self.batch_metrics),
            "operation_count": operation_count,
            "takeoff_relative_cmax_s": self.relative_cmax_s,
            "support_relative_cmax_s": support_relative_cmax,
            "average_wait_s": average_wait,
            "total_wait_s": self.total_wait_s,
            "total_travel_s": self.total_travel_s,
            "expected_episode_return": episode_return_expected,
            "schedule": copy.deepcopy(self.schedule),
            "batch_metrics": copy.deepcopy(self.batch_metrics),
        }


class AgentNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, n_actions: int):
        super().__init__()
        self.fc = nn.Linear(obs_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, n_actions)

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor):
        features = torch.relu(self.fc(obs))
        hidden = self.gru(features, hidden)
        return self.out(hidden), hidden


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1)
        )

    def forward(self, agent_q: torch.Tensor, states: torch.Tensor):
        batch, steps, _ = agent_q.shape
        flat_state = states.reshape(-1, states.shape[-1])
        flat_q = agent_q.reshape(-1, 1, self.n_agents)
        w1 = torch.abs(self.hyper_w1(flat_state)).view(
            -1, self.n_agents, self.embed_dim
        )
        b1 = self.hyper_b1(flat_state).view(-1, 1, self.embed_dim)
        hidden = torch.nn.functional.elu(torch.bmm(flat_q, w1) + b1)
        w2 = torch.abs(self.hyper_w2(flat_state)).view(-1, self.embed_dim, 1)
        b2 = self.hyper_b2(flat_state).view(-1, 1, 1)
        return (torch.bmm(hidden, w2) + b2).view(batch, steps, 1)


class ReplayBuffer:
    def __init__(self, capacity: int, rng: random.Random):
        self.data: deque[list[dict[str, Any]]] = deque(maxlen=capacity)
        self.rng = rng

    def add(self, episode: list[dict[str, Any]]):
        self.data.append(episode)

    def sample(self, size: int):
        return self.rng.sample(list(self.data), size)

    def __len__(self):
        return len(self.data)


def pad_episodes(episodes: list[list[dict[str, Any]]], device: torch.device):
    batch_size = len(episodes)
    steps = max(len(episode) for episode in episodes)
    first = episodes[0][0]
    n_agents, obs_dim = first["obs"].shape
    state_dim = first["state"].shape[0]
    n_actions = first["next_available"].shape[1]
    arrays = {
        "obs": np.zeros((batch_size, steps, n_agents, obs_dim), np.float32),
        "state": np.zeros((batch_size, steps, state_dim), np.float32),
        "actions": np.zeros((batch_size, steps, n_agents), np.int64),
        "reward": np.zeros((batch_size, steps, 1), np.float32),
        "next_obs": np.zeros((batch_size, steps, n_agents, obs_dim), np.float32),
        "next_state": np.zeros((batch_size, steps, state_dim), np.float32),
        "next_available": np.zeros(
            (batch_size, steps, n_agents, n_actions), np.float32
        ),
        "terminated": np.zeros((batch_size, steps, 1), np.float32),
        "filled": np.zeros((batch_size, steps, 1), np.float32),
    }
    for batch_index, episode in enumerate(episodes):
        for step_index, transition in enumerate(episode):
            for key in arrays:
                if key == "filled":
                    arrays[key][batch_index, step_index] = 1.0
                else:
                    arrays[key][batch_index, step_index] = transition[key]
    return {
        key: torch.as_tensor(value, device=device) for key, value in arrays.items()
    }


def train_step(
    episodes,
    agent,
    mixer,
    target_agent,
    target_mixer,
    optimizer,
    gamma,
    td_reward_scale,
    gradient_clip,
    hidden_dim,
    device,
):
    data = pad_episodes(episodes, device)
    batch_size, steps, n_agents, obs_dim = data["obs"].shape
    hidden = torch.zeros(batch_size * n_agents, hidden_dim, device=device)
    selector_hidden = torch.zeros_like(hidden)
    target_hidden = torch.zeros_like(hidden)
    chosen_values = []
    target_values = []
    for step_index in range(steps):
        obs = data["obs"][:, step_index].reshape(
            batch_size * n_agents, obs_dim
        )
        q_values, hidden = agent(obs, hidden)
        q_values = q_values.view(batch_size, n_agents, -1)
        chosen_values.append(
            q_values.gather(
                -1, data["actions"][:, step_index].unsqueeze(-1)
            ).squeeze(-1)
        )
        next_obs = data["next_obs"][:, step_index].reshape(
            batch_size * n_agents, obs_dim
        )
        with torch.no_grad():
            selector_q, selector_hidden = agent(next_obs, selector_hidden)
            selector_q = selector_q.view(batch_size, n_agents, -1)
            selector_q[data["next_available"][:, step_index] == 0] = -1e9
            selected = selector_q.argmax(dim=-1, keepdim=True)
            target_q, target_hidden = target_agent(next_obs, target_hidden)
            target_q = target_q.view(batch_size, n_agents, -1)
            target_values.append(target_q.gather(-1, selected).squeeze(-1))
    chosen_total = mixer(torch.stack(chosen_values, dim=1), data["state"])
    with torch.no_grad():
        target_total = target_mixer(
            torch.stack(target_values, dim=1), data["next_state"]
        )
        targets = data["reward"] / td_reward_scale + gamma * (
            1.0 - data["terminated"]
        ) * target_total
    element_loss = torch.nn.functional.smooth_l1_loss(
        chosen_total, targets, reduction="none"
    )
    loss = (element_loss * data["filled"]).sum() / data["filled"].sum()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(agent.parameters()) + list(mixer.parameters()), gradient_clip
    )
    optimizer.step()
    return float(loss.item())


def choose_actions(
    agent,
    obs,
    available,
    hidden,
    epsilon,
    rng,
    device,
    max_exploration_agents=None,
):
    with torch.no_grad():
        q_values, next_hidden = agent(
            torch.as_tensor(obs, device=device), hidden
        )
        q_values = q_values.cpu().numpy()
    actions = np.zeros(obs.shape[0], dtype=np.int64)
    for agent_index in range(obs.shape[0]):
        valid = np.flatnonzero(available[agent_index] > 0)
        masked = np.full(q_values.shape[1], -np.inf, dtype=np.float32)
        masked[valid] = q_values[agent_index, valid]
        actions[agent_index] = int(np.argmax(masked))
    if max_exploration_agents is None:
        for agent_index in range(obs.shape[0]):
            if rng.random() < epsilon:
                valid = np.flatnonzero(available[agent_index] > 0)
                actions[agent_index] = int(rng.choice(valid.tolist()))
    elif epsilon > 0 and rng.random() < epsilon:
        count = min(int(max_exploration_agents), obs.shape[0])
        for agent_index in rng.sample(range(obs.shape[0]), count):
            valid = np.flatnonzero(available[agent_index] > 0)
            alternatives = valid[valid != actions[agent_index]]
            if len(alternatives):
                actions[agent_index] = int(rng.choice(alternatives.tolist()))
    return actions, next_hidden


def run_episode(
    env,
    agent,
    hidden_dim,
    epsilon,
    rng,
    device,
    max_exploration_agents=None,
):
    obs, state, available = env.reset()
    hidden = torch.zeros(env.n_agents, hidden_dim, device=device)
    transitions = []
    episode_return = 0.0
    terminated = False
    info = None
    while not terminated:
        actions, hidden = choose_actions(
            agent,
            obs,
            available,
            hidden,
            epsilon,
            rng,
            device,
            max_exploration_agents,
        )
        next_obs, next_state, next_available, reward, terminated, info = env.step(
            actions
        )
        transitions.append(
            {
                "obs": obs,
                "state": state,
                "actions": actions,
                "reward": np.array([reward], dtype=np.float32),
                "next_obs": next_obs,
                "next_state": next_state,
                "next_available": next_available,
                "terminated": np.array([float(terminated)], dtype=np.float32),
            }
        )
        episode_return += reward
        obs, state, available = next_obs, next_state, next_available
    return transitions, episode_return, info


def load_expert_actions(
    problem: dict[str, Any], env: TaskAgentSchedulingEnv, path: Path
):
    payload = load_json(path)
    rows = payload["operations"] if isinstance(payload, dict) else payload
    by_batch: dict[int, dict[str, str]] = {}
    for row in rows:
        by_batch.setdefault(int(row["batch_id"]), {})[row["task_type"]] = row[
            "station_node_id"
        ]
    actions = []
    for batch in problem["batches"]:
        mapping = by_batch.get(batch.batch_id, {})
        if set(mapping) != {task.task_type for task in batch.tasks}:
            raise ValueError(f"Expert schedule missing batch {batch.batch_id}")
        actions.append(
            np.array(
                [
                    env.station_nodes.index(mapping[task.task_type]) + 1
                    for task in batch.tasks
                ],
                dtype=np.int64,
            )
        )
    return actions


def run_fixed_episode(env: TaskAgentSchedulingEnv, action_sequence):
    obs, state, available = env.reset()
    transitions = []
    episode_return = 0.0
    info = None
    for actions in action_sequence:
        if any(available[index, int(action)] == 0 for index, action in enumerate(actions)):
            raise ValueError("Expert action is masked")
        next_obs, next_state, next_available, reward, terminated, info = env.step(
            actions
        )
        transitions.append(
            {
                "obs": obs,
                "state": state,
                "actions": actions,
                "reward": np.array([reward], dtype=np.float32),
                "next_obs": next_obs,
                "next_state": next_state,
                "next_available": next_available,
                "terminated": np.array([float(terminated)], dtype=np.float32),
            }
        )
        episode_return += reward
        obs, state, available = next_obs, next_state, next_available
    if info is None or not info["success"]:
        raise ValueError("Expert schedule is not feasible in QMIX environment")
    return transitions, episode_return, info


def behavior_cloning_step(
    agent,
    expert_episode,
    hidden_dim,
    optimizer,
    device,
):
    n_agents = expert_episode[0]["obs"].shape[0]
    hidden = torch.zeros(n_agents, hidden_dim, device=device)
    losses = []
    for transition in expert_episode:
        observations = torch.as_tensor(transition["obs"], device=device)
        targets = torch.as_tensor(
            transition["actions"], device=device, dtype=torch.long
        )
        logits, hidden = agent(observations, hidden)
        losses.append(torch.nn.functional.cross_entropy(logits, targets))
    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


def validate_schedule(problem: dict[str, Any], schedule: list[dict[str, Any]]):
    violations = []
    batches = {batch.batch_id: batch for batch in problem["batches"]}
    by_batch: dict[int, list[dict[str, Any]]] = {}
    for row in schedule:
        by_batch.setdefault(int(row["batch_id"]), []).append(row)
    if len(schedule) != problem["operation_count"]:
        violations.append("operation coverage")
    for batch_id, batch in batches.items():
        rows = sorted(
            by_batch.get(batch_id, []), key=lambda row: row["batch_sequence"]
        )
        if len(rows) != len(batch.tasks):
            violations.append(f"batch {batch_id}: task coverage")
            continue
        by_agent = {int(row["agent_index"]): row for row in rows}
        previous_node = batch.initial_node
        previous_end = batch.release_s
        for row in rows:
            station = row["station_node_id"]
            if row["start_s"] < previous_end + problem["travel"](
                previous_node, station
            ):
                violations.append(f"batch {batch_id}: route")
            task = batch.tasks[int(row["agent_index"])]
            station_row = problem["station_by_node"][station]
            if (
                station not in problem["enabled"]
                or task.task_type not in station_row["supported_task_ids"]
            ):
                violations.append(f"batch {batch_id}: capability")
            for incident in problem["incidents"]:
                if station not in incident["affected_stations"]:
                    continue
                affected = incident.get("affected_task_types")
                if affected and task.task_type not in affected:
                    continue
                if (
                    row["start_s"] < incident["end_slot"]
                    and row["end_s"] > incident["start_slot"]
                ):
                    violations.append(f"batch {batch_id}: incident")
            previous_node = station
            previous_end = row["end_s"]
        if previous_end + problem["travel"](
            previous_node, batch.takeoff_node
        ) > batch.deadline_s:
            violations.append(f"batch {batch_id}: deadline")
        for agent_index, predecessors in enumerate(batch.predecessors):
            current = by_agent[agent_index]
            for predecessor in predecessors:
                pred = by_agent[predecessor]
                required = pred["end_s"] + problem["travel"](
                    pred["station_node_id"], current["station_node_id"]
                )
                if current["start_s"] < required:
                    violations.append(f"batch {batch_id}: dependency")
    for station_index, station in enumerate(problem["station_nodes"]):
        rows = [row for row in schedule if row["station_node_id"] == station]
        points = sorted(
            {value for row in rows for value in (row["start_s"], row["end_s"])}
        )
        station_row = problem["station_rows"][station_index]
        for point in points:
            active = [row for row in rows if row["start_s"] <= point < row["end_s"]]
            if len(active) > int(station_row["max_concurrent_aircraft"]):
                violations.append(f"{station}: spatial capacity")
            usage: dict[str, int] = {}
            for row in active:
                batch = batches[int(row["batch_id"])]
                task = batch.tasks[int(row["agent_index"])]
                for resource, demand in task.demand.items():
                    usage[resource] = usage.get(resource, 0) + demand
            for resource, amount in usage.items():
                if amount > int(station_row["resource_capacity"].get(resource, 0)):
                    violations.append(f"{station}: resource {resource}")
    return sorted(set(violations))


def rolling(values: list[float], window: int = 20):
    return [
        float(np.mean(values[max(0, index - window + 1) : index + 1]))
        for index in range(len(values))
    ]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=root / "configs" / "qmix_smoke.json"
    )
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_json(args.config)
    if args.scenario:
        config["scenario"] = str(args.scenario)
        scenario_override = Path(args.scenario)
        if not scenario_override.is_absolute():
            scenario_override = root / scenario_override
        config["expert_schedule"] = str(
            scenario_override.parent / "results" / "greedy" / "greedy_schedule.json"
        )
        config["greedy_summary"] = str(
            scenario_override.parent / "results" / "greedy" / "greedy_summary.json"
        )
    if args.episodes:
        config["episodes"] = args.episodes
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device(config["device"])
    scenario_path = Path(config["scenario"])
    if not scenario_path.is_absolute():
        scenario_path = root / scenario_path
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    problem = build_problem(root, scenario_path)
    env = TaskAgentSchedulingEnv(
        problem,
        float(config["waiting_weight"]),
        float(config["reward_constant_seconds"]),
        float(config["step_budget_seconds"]),
        float(config["terminal_success_bonus_seconds"]),
        int(config.get("lookahead_batches", 0)),
    )
    agent = AgentNetwork(env.obs_dim, int(config["hidden_dim"]), env.n_actions).to(
        device
    )
    mixer = QMixer(
        env.n_agents, env.state_dim, int(config["mixing_embed_dim"])
    ).to(device)
    target_agent = copy.deepcopy(agent)
    target_mixer = copy.deepcopy(mixer)
    optimizer = torch.optim.Adam(
        list(agent.parameters()) + list(mixer.parameters()),
        lr=float(config["learning_rate"]),
    )
    replay = ReplayBuffer(int(config["replay_capacity"]), rng)
    expert_path = root / config["expert_schedule"]
    expert_actions = load_expert_actions(problem, env, expert_path)
    expert_episode, expert_return, expert_info = run_fixed_episode(
        env, expert_actions
    )
    cloning_optimizer = torch.optim.Adam(
        agent.parameters(), lr=float(config["behavior_cloning_learning_rate"])
    )
    cloning_loss = None
    for _ in range(int(config["behavior_cloning_epochs"])):
        cloning_loss = behavior_cloning_step(
            agent,
            expert_episode,
            int(config["hidden_dim"]),
            cloning_optimizer,
            device,
        )
    cloning_optimizer = torch.optim.Adam(
        agent.parameters(),
        lr=float(config["online_behavior_cloning_learning_rate"]),
    )
    target_agent.load_state_dict(agent.state_dict())
    for _ in range(int(config["expert_replay_copies"])):
        replay.add(expert_episode)

    log_root = root / config["tensorboard_log_dir"]
    run_name = (
        f"agents_{env.n_agents}_"
        f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_seed{seed}"
    )
    writer = SummaryWriter(log_dir=log_root / run_name)
    writer.add_text(
        "run/config",
        "```json\n" + json.dumps(config, ensure_ascii=False, indent=2) + "\n```",
        0,
    )
    writer.add_scalar("pretrain/behavior_cloning_loss", cloning_loss, 0)
    writer.add_scalar("pretrain/expert_episode_return", expert_return, 0)
    print(
        f"Scenario={problem['scenario']['name']}; agents={env.n_agents}; "
        f"batches={len(problem['batches'])}; operations={problem['operation_count']}"
    )
    print(f"TensorBoard log: {log_root / run_name}")
    print(
        f"Expert pretrain: loss={cloning_loss:.6f}; "
        f"return={expert_return:.3f}; "
        f"cmax={expert_info['takeoff_relative_cmax_s']}s; "
        f"wait={expert_info['average_wait_s']:.2f}s"
    )

    _, best_return, best_info = run_episode(
        env, agent, int(config["hidden_dim"]), 0.0, rng, device
    )
    if not best_info["success"]:
        raise RuntimeError("Behavior-cloned initial policy is infeasible")
    best_score = (
        int(best_info["takeoff_relative_cmax_s"]),
        float(best_info["average_wait_s"]),
    )
    best_episode = 0
    best_agent_state = copy.deepcopy(agent.state_dict())
    best_mixer_state = copy.deepcopy(mixer.state_dict())
    best_sampled_return = best_return
    best_sampled_score = best_score
    best_sampled_episode = 0
    best_sampled_transitions = None
    best_sampled_info = None

    history = []
    losses = []
    started = time.perf_counter()
    for episode_index in range(int(config["episodes"])):
        fraction = min(
            1.0,
            episode_index / max(1, int(config["epsilon_decay_episodes"])),
        )
        epsilon = float(config["epsilon_start"]) + fraction * (
            float(config["epsilon_end"]) - float(config["epsilon_start"])
        )
        transitions, episode_return, info = run_episode(
            env,
            agent,
            int(config["hidden_dim"]),
            epsilon,
            rng,
            device,
            config.get("max_exploration_agents"),
        )
        sampled_score = (
            int(info["takeoff_relative_cmax_s"]),
            float(info["average_wait_s"]),
        )
        if info["success"] and sampled_score < best_sampled_score:
            best_sampled_score = sampled_score
            best_sampled_return = episode_return
            best_sampled_episode = episode_index + 1
            best_sampled_transitions = copy.deepcopy(transitions)
            best_sampled_info = copy.deepcopy(info)
        replay.add(transitions)
        loss = None
        online_cloning_loss = None
        if len(replay) >= int(config["replay_warmup"]):
            update_losses = []
            for _ in range(int(config["q_updates_per_episode"])):
                update_losses.append(
                    train_step(
                        replay.sample(
                            min(int(config["batch_size"]), len(replay))
                        ),
                        agent,
                        mixer,
                        target_agent,
                        target_mixer,
                        optimizer,
                        float(config["gamma"]),
                        float(config["td_reward_scale"]),
                        float(config["gradient_clip"]),
                        int(config["hidden_dim"]),
                        device,
                    )
                )
            loss = float(np.mean(update_losses))
            losses.append(loss)
            for _ in range(int(config["behavior_cloning_updates_per_episode"])):
                online_cloning_loss = behavior_cloning_step(
                    agent,
                    expert_episode,
                    int(config["hidden_dim"]),
                    cloning_optimizer,
                    device,
                )
        if (episode_index + 1) % int(config["target_update_interval"]) == 0:
            target_agent.load_state_dict(agent.state_dict())
            target_mixer.load_state_dict(mixer.state_dict())
        if (episode_index + 1) % int(config["evaluation_interval"]) == 0:
            _, candidate_return, candidate_info = run_episode(
                env, agent, int(config["hidden_dim"]), 0.0, rng, device
            )
            writer.add_scalar(
                "evaluation/episode_return", candidate_return, episode_index + 1
            )
            candidate_score = (
                int(candidate_info["takeoff_relative_cmax_s"]),
                float(candidate_info["average_wait_s"]),
            )
            if candidate_info["success"] and candidate_score < best_score:
                best_score = candidate_score
                best_return = candidate_return
                best_info = candidate_info
                best_episode = episode_index + 1
                best_agent_state = copy.deepcopy(agent.state_dict())
                best_mixer_state = copy.deepcopy(mixer.state_dict())
        mapped_cmax = (
            float(config["reward_constant_seconds"])
            - episode_return
            - float(config["waiting_weight"]) * info["average_wait_s"]
            if info["success"]
            else None
        )
        row = {
            "episode": episode_index + 1,
            "epsilon": epsilon,
            "episode_return": episode_return,
            "td_loss": loss,
            "behavior_cloning_loss": online_cloning_loss,
            "success": info["success"],
            "steps": len(transitions),
            "takeoff_relative_cmax_s": info["takeoff_relative_cmax_s"],
            "support_relative_cmax_s": info["support_relative_cmax_s"],
            "average_wait_s": info["average_wait_s"],
            "mapped_takeoff_cmax_s": mapped_cmax,
            "failed_batch_count": info["failed_batch_count"],
        }
        history.append(row)
        step = episode_index + 1
        writer.add_scalar("train/episode_return", episode_return, step)
        writer.add_scalar(
            "train/return_mean_20",
            np.mean([item["episode_return"] for item in history[-20:]]),
            step,
        )
        if loss is not None:
            writer.add_scalar("train/td_loss", loss, step)
        if online_cloning_loss is not None:
            writer.add_scalar(
                "train/behavior_cloning_loss", online_cloning_loss, step
            )
        writer.add_scalar("train/epsilon", epsilon, step)
        writer.add_scalar("train/success", float(info["success"]), step)
        writer.add_scalar(
            "train/failed_batch_count", info["failed_batch_count"], step
        )
        writer.add_scalar(
            "objective/takeoff_relative_cmax_s",
            info["takeoff_relative_cmax_s"],
            step,
        )
        writer.add_scalar(
            "objective/support_relative_cmax_s",
            info["support_relative_cmax_s"],
            step,
        )
        writer.add_scalar("objective/average_wait_s", info["average_wait_s"], step)
        if mapped_cmax is not None:
            writer.add_scalar("objective/cmax_mapped_from_reward_s", mapped_cmax, step)
        if step % 5 == 0 or step == 1:
            print(
                f"episode {step:03d}/{config['episodes']} steps={len(transitions)} "
                f"return={episode_return:.3f} cmax={info['takeoff_relative_cmax_s']}s "
                f"wait={info['average_wait_s']:.2f}s "
                f"failed={info['failed_batch_count']} loss={loss}",
                flush=True,
            )
            writer.flush()

    agent.load_state_dict(best_agent_state)
    if best_sampled_transitions is not None:
        distillation_optimizer = torch.optim.Adam(
            agent.parameters(),
            lr=float(config.get("exploration_distillation_learning_rate", 5e-4)),
        )
        for _ in range(int(config.get("exploration_distillation_epochs", 500))):
            behavior_cloning_step(
                agent,
                best_sampled_transitions,
                int(config["hidden_dim"]),
                distillation_optimizer,
                device,
            )
        _, distilled_return, distilled_info = run_episode(
            env, agent, int(config["hidden_dim"]), 0.0, rng, device
        )
        distilled_score = (
            int(distilled_info["takeoff_relative_cmax_s"]),
            float(distilled_info["average_wait_s"]),
        )
        if distilled_info["success"] and distilled_score < best_score:
            best_score = distilled_score
            best_return = distilled_return
            best_info = distilled_info
            best_episode = best_sampled_episode
            best_agent_state = copy.deepcopy(agent.state_dict())
        else:
            agent.load_state_dict(best_agent_state)
    mixer.load_state_dict(best_mixer_state)
    _, evaluation_return, evaluation = run_episode(
        env,
        agent,
        int(config["hidden_dim"]),
        0.0,
        rng,
        device,
    )
    violations = validate_schedule(problem, evaluation["schedule"])
    mapped_cmax = (
        float(config["reward_constant_seconds"])
        - evaluation_return
        - float(config["waiting_weight"]) * evaluation["average_wait_s"]
        if evaluation["success"]
        else None
    )
    greedy = None
    greedy_path = Path(config["greedy_summary"])
    if not greedy_path.is_absolute():
        greedy_path = root / greedy_path
    if greedy_path.exists():
        greedy = load_json(greedy_path)
    summary = {
        "algorithm": "QMIX-task-agents",
        "scenario": problem["scenario"]["name"],
        "agent_semantics": "one aviation support task per agent",
        "agent_count": env.n_agents,
        "action_semantics": "WAIT or one of 24 support stations",
        "joint_action_semantics": "all tasks of the current aircraft batch choose stations together",
        "episode_semantics": "one full scenario; one step per aircraft batch",
        "batch_count": len(problem["batches"]),
        "operation_count": problem["operation_count"],
        "incidents": [item["event_type"] for item in problem["incidents"]],
        "slot_seconds": 1,
        "event_driven_exact_seconds": True,
        "episodes": int(config["episodes"]),
        "best_checkpoint_episode": best_episode,
        "best_checkpoint_return": best_return,
        "best_sampled_exploration": {
            "episode": best_sampled_episode,
            "episode_return": best_sampled_return,
            "takeoff_relative_cmax_s": (
                best_sampled_info["takeoff_relative_cmax_s"]
                if best_sampled_info is not None
                else None
            ),
            "distillation_attempted": best_sampled_transitions is not None,
        },
        "expert_initialization": {
            "source": str(expert_path),
            "behavior_cloning_epochs": int(config["behavior_cloning_epochs"]),
            "final_behavior_cloning_loss": cloning_loss,
            "expert_episode_return": expert_return,
            "expert_takeoff_relative_cmax_s": expert_info[
                "takeoff_relative_cmax_s"
            ],
            "expert_average_wait_s": expert_info["average_wait_s"],
        },
        "evaluation_success": evaluation["success"],
        "evaluation_failed_batches": evaluation["failed_batches"],
        "validation_passed": not violations,
        "validation_violations": violations,
        "evaluation_episode_return": evaluation_return,
        "reward_mapping": (
            "R=C-J_takeoff-waiting_weight*W_bar; "
            "J_takeoff=C-R-waiting_weight*W_bar; all values use seconds"
        ),
        "reward_constant_seconds": float(config["reward_constant_seconds"]),
        "td_reward_scale": float(config["td_reward_scale"]),
        "mapped_takeoff_relative_cmax_s": mapped_cmax,
        "evaluation_takeoff_relative_cmax_s": evaluation[
            "takeoff_relative_cmax_s"
        ],
        "reward_mapping_error_s": (
            mapped_cmax - evaluation["takeoff_relative_cmax_s"]
            if mapped_cmax is not None
            else None
        ),
        "evaluation_support_relative_cmax_s": evaluation[
            "support_relative_cmax_s"
        ],
        "evaluation_average_wait_s": evaluation["average_wait_s"],
        "evaluation_total_travel_s": evaluation["total_travel_s"],
        "evaluation_steps": len(problem["batches"]),
        "final_td_loss": losses[-1] if losses else None,
        "training_time_s": time.perf_counter() - started,
        "greedy_reference": (
            {
                "relative_cmax_s": greedy["relative_cmax_s"],
                "average_wait_s": greedy["evaluation_metrics"][
                    "average_operation_waiting_time"
                ]["value_s"],
            }
            if greedy
            else None
        ),
    }
    writer.add_scalar("evaluation/episode_return", evaluation_return, 0)
    writer.add_scalar(
        "evaluation/takeoff_relative_cmax_s",
        evaluation["takeoff_relative_cmax_s"],
        0,
    )
    writer.add_scalar("evaluation/average_wait_s", evaluation["average_wait_s"], 0)
    writer.add_text(
        "evaluation/summary",
        "```json\n"
        + json.dumps(summary, ensure_ascii=False, indent=2, default=json_default)
        + "\n```",
        0,
    )
    writer.close()

    torch.save(
        {
            "agent": agent.state_dict(),
            "mixer": mixer.state_dict(),
            "config": config,
            "agent_count": env.n_agents,
            "obs_dim": env.obs_dim,
            "state_dim": env.state_dim,
            "n_actions": env.n_actions,
        },
        output_dir / "qmix_checkpoint.pt",
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    (output_dir / "qmix_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )
    (output_dir / "qmix_schedule.json").write_text(
        json.dumps(evaluation["schedule"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "qmix_schedule.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer_csv = csv.DictWriter(
            handle,
            fieldnames=list(evaluation["schedule"][0]),
            delimiter="\t",
        )
        writer_csv.writeheader()
        writer_csv.writerows(evaluation["schedule"])

    episode_numbers = [row["episode"] for row in history]
    returns = [row["episode_return"] for row in history]
    cmax_values = [row["takeoff_relative_cmax_s"] for row in history]
    figure, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    reward_axis = axes[0]
    cmax_axis = reward_axis.twinx()
    reward_axis.plot(episode_numbers, returns, alpha=0.2, color="#4472C4")
    reward_axis.plot(
        episode_numbers,
        rolling(returns),
        color="#4472C4",
        linewidth=2,
        label="Reward mean(20)",
    )
    cmax_axis.plot(
        episode_numbers,
        rolling(cmax_values),
        color="#ED7D31",
        linewidth=2,
        label="Cmax mean(20)",
    )
    reward_axis.set_ylabel("Episode return")
    cmax_axis.set_ylabel("Takeoff relative Cmax / s")
    reward_axis.grid(alpha=0.3)
    reward_axis.legend(loc="upper left")
    cmax_axis.legend(loc="upper right")
    trained = [row for row in history if row["td_loss"] is not None]
    axes[1].plot(
        [row["episode"] for row in trained],
        [row["td_loss"] for row in trained],
        alpha=0.2,
        color="#70AD47",
    )
    axes[1].plot(
        [row["episode"] for row in trained],
        rolling([row["td_loss"] for row in trained]),
        color="#70AD47",
        linewidth=2,
        label="TD loss mean(20)",
    )
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("TD loss (reward / td_reward_scale)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    figure.savefig(output_dir / "qmix_training.png", dpi=220)
    plt.close(figure)

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default))
    return 0 if summary["evaluation_success"] and summary["validation_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
