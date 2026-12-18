#!/usr/bin/env python3
"""Evaluate only frozen Priority-STKG-QMIX checkpoints on Case-1 scenarios."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import priority_stkg_core as core
import train_priority_stkg_qmix as priority


ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ("wave_count", "tasks_per_aircraft", "aircraft_count", "station_count")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_environment(problem, config):
    priority.VARIANT_CONFIG = dict(config)
    env = priority.RegisteredEnvironment(
        problem,
        float(config["waiting_weight"]),
        float(config["reward_constant_seconds"]),
        float(config["step_budget_seconds"]),
        float(config["terminal_success_bonus_seconds"]),
        int(config.get("lookahead_batches", 0)),
    )
    template = dict(env.priority_orders)
    if template:
        template_ids = sorted(template)
        env.priority_orders = {
            batch.batch_id: list(
                template[template_ids[(batch.batch_id - 1) % len(template_ids)]]
            )
            for batch in problem["batches"]
        }
    return env


def load_agent(checkpoint_path: Path, problem, agents: int):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    config["priority_orders"] = (
        f"artifacts/priority_experts/agents_{agents:02d}/priority_orders.json"
    )
    env = make_environment(problem, config)
    expected = (
        int(checkpoint["agent_count"]),
        int(checkpoint["obs_dim"]),
        int(checkpoint["n_actions"]),
    )
    actual = (env.n_agents, env.obs_dim, env.n_actions)
    if actual != expected:
        raise ValueError(f"checkpoint dimensions {expected} != scenario {actual}")
    priority.VARIANT_CONFIG = dict(config)
    priority.ACTIVE_ENV = env
    agent = priority.STKGAgentNetwork(
        env.obs_dim, int(config["hidden_dim"]), env.n_actions
    )
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()
    return env, agent, config


def action_values(agent, obs, state_history, hidden):
    with torch.no_grad():
        states = torch.as_tensor(np.stack(state_history)).unsqueeze(0)
        task_graph, global_graph = agent.encode_states(states)
        task = task_graph[0, -1]
        global_value = global_graph[0, -1].unsqueeze(0).expand(obs.shape[0], -1)
        values, next_hidden = agent(
            torch.as_tensor(obs), hidden, task, global_value
        )
    return values.cpu().numpy(), next_hidden


def remove_probe(env, plan):
    for item in plan["items"]:
        env.by_station[item.station_index].remove(item)


def projected_actions(env, q_values, available, top_k, candidate_limit):
    direct = np.asarray(
        [
            int(valid[np.argmax(q_values[index, valid])])
            for index in range(env.n_agents)
            for valid in [np.flatnonzero(available[index] > 0)]
        ],
        dtype=np.int64,
    )
    direct_plan = env.decode_batch((direct - 1).tolist())
    if direct_plan is not None:
        remove_probe(env, direct_plan)
        return direct
    ranked = []
    for agent_index in range(env.n_agents):
        valid = np.flatnonzero(available[agent_index, 1:] > 0) + 1
        if not len(valid):
            return None
        order = valid[np.argsort(q_values[agent_index, valid])[::-1]]
        ranked.append(order[:top_k].tolist())
    initial = tuple(0 for _ in ranked)

    def score(indices):
        return -sum(
            float(q_values[index, ranked[index][rank]])
            for index, rank in enumerate(indices)
        )

    heap = [(score(initial), initial)]
    visited = {initial}
    best = None
    probes = 0
    while heap and probes < candidate_limit:
        negative_q, indices = heapq.heappop(heap)
        actions = np.asarray(
            [ranked[index][rank] for index, rank in enumerate(indices)],
            dtype=np.int64,
        )
        plan = env.decode_batch((actions - 1).tolist())
        probes += 1
        if plan is not None:
            remove_probe(env, plan)
            objective = (
                max(env.relative_cmax_s, plan["relative_takeoff_completion_s"]),
                env.total_wait_s + plan["total_wait_s"],
                negative_q,
            )
            if best is None or objective < best[0]:
                best = (objective, actions)
        for dimension in range(len(indices)):
            next_indices = list(indices)
            next_indices[dimension] += 1
            next_indices = tuple(next_indices)
            if (
                next_indices[dimension] < len(ranked[dimension])
                and next_indices not in visited
            ):
                visited.add(next_indices)
                heapq.heappush(heap, (score(next_indices), next_indices))
    return None if best is None else best[1]


def episode(env, agent, config, top_k, candidate_limit):
    obs, state, available = env.reset()
    hidden = torch.zeros(env.n_agents, int(config["hidden_dim"]))
    history = []
    elapsed = 0.0
    steps = 0
    info = None
    terminated = False
    while not terminated:
        started = time.perf_counter()
        history.append(state.copy())
        history = history[-int(config["stkg_window"]) :]
        q_values, hidden = action_values(agent, obs, history, hidden)
        actions = projected_actions(env, q_values, available, top_k, candidate_limit)
        if actions is None:
            actions = np.asarray(
                [
                    int(valid[np.argmax(q_values[index, valid])])
                    for index in range(env.n_agents)
                    for valid in [np.flatnonzero(available[index] > 0)]
                ],
                dtype=np.int64,
            )
        obs, state, available, _, terminated, info = env.step(actions)
        elapsed += time.perf_counter() - started
        steps += 1
    return info, elapsed / steps


def evaluate(case, repeats, seed, top_k, candidate_limit):
    random.seed(seed)
    agents = int(case["tasks_per_aircraft"])
    scenario = ROOT / case["scenario"]
    problem = core.build_problem(ROOT, scenario)
    checkpoint = (
        ROOT
        / "artifacts"
        / "checkpoints"
        / f"agents_{agents:02d}"
        / "stkg_qmix_checkpoint.pt"
    )
    env, agent, config = load_agent(checkpoint, problem, agents)
    episode(env, agent, config, top_k, candidate_limit)  # warm-up
    times = []
    info = None
    for _ in range(repeats):
        info, batch_time = episode(env, agent, config, top_k, candidate_limit)
        times.append(batch_time)
    violations = core.validate_schedule(problem, info["schedule"])
    return {
        "case_id": case["case_id"],
        "sensitivity_parameter": case["sensitivity_parameter"],
        "sensitivity_value": int(case["sensitivity_value"]),
        "method": "Priority-STKG-QMIX",
        "cmax_s": int(info["takeoff_relative_cmax_s"]),
        "average_wait_s": float(info["average_wait_s"]),
        "batch_decision_time_s": float(np.mean(times)),
        "batch_decision_time_std_s": float(np.std(times)),
        "batch_count": len(problem["batches"]),
        "validation_passed": bool(info["success"]) and not violations,
        "failed_batch_count": len(info["failed_batches"]),
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
    }


def plot(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, parameter in zip(axes.flat, PARAMETERS):
        selected = sorted(
            (row for row in rows if row["sensitivity_parameter"] == parameter),
            key=lambda row: row["sensitivity_value"],
        )
        axis.plot(
            [row["sensitivity_value"] for row in selected],
            [row["cmax_s"] for row in selected],
            marker="o",
            color="#ED7D31",
        )
        axis.set_title(parameter)
        axis.set_xlabel("parameter value")
        axis.set_ylabel("CMax / s")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "priority_stkg_qmix_case1_cmax.png", dpi=240)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("experiments/dynamic_sensitivity/manifest.json"),
    )
    parser.add_argument("--case-id")
    parser.add_argument("--output-dir", type=Path, default=Path("output/frozen_evaluation"))
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--projection-top-k", type=int, default=3)
    parser.add_argument("--projection-candidate-limit", type=int, default=256)
    args = parser.parse_args()
    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_json(manifest_path)
    cases = manifest["cases"]
    if args.case_id:
        cases = [case for case in cases if case["case_id"] == args.case_id]
        if not cases:
            raise ValueError(f"unknown case: {args.case_id}")
    torch.set_num_threads(1)
    rows = []
    for index, case in enumerate(cases, 1):
        print(f"[{index:02d}/{len(cases)}] {case['case_id']}", flush=True)
        row = evaluate(
            case,
            args.timing_repeats,
            args.seed,
            args.projection_top_k,
            args.projection_candidate_limit,
        )
        rows.append(row)
        print(
            f"  CMax={row['cmax_s']}s wait={row['average_wait_s']:.3f}s "
            f"Tbatch={row['batch_decision_time_s']:.6f}s "
            f"valid={row['validation_passed']}",
            flush=True,
        )
    rows.sort(
        key=lambda row: (
            PARAMETERS.index(row["sensitivity_parameter"]),
            row["sensitivity_value"],
        )
    )
    (output / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "results.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, output)
    invalid = [row for row in rows if not row["validation_passed"]]
    print(f"complete: rows={len(rows)}, invalid={len(invalid)}, output={output}")
    return 2 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
