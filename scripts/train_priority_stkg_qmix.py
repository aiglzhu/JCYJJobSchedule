#!/usr/bin/env python3
"""Train Priority-STKG-QMIX with GATv2 and a temporal Transformer."""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import priority_stkg_core as base


ROOT = Path(__file__).resolve().parents[1]
ACTIVE_ENV = None
VARIANT_CONFIG: dict[str, Any] = {}


class RegisteredEnvironment(base.TaskAgentSchedulingEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.priority_orders = {}
        priority_path = VARIANT_CONFIG.get("priority_orders")
        if priority_path:
            path = Path(priority_path)
            if not path.is_absolute():
                path = ROOT / path
            payload = base.load_json(path)
            self.priority_orders = {
                int(batch_id): list(order) for batch_id, order in payload.items()
            }
        global ACTIVE_ENV
        ACTIVE_ENV = self

    def task_priority(self, batch, agent_index):
        order = self.priority_orders.get(batch.batch_id)
        if not order:
            return super().task_priority(batch, agent_index)
        try:
            rank = order.index(batch.tasks[agent_index].task_type)
        except ValueError:
            return 0.0
        static_score = (len(order) - rank) / max(1, len(order))
        if not VARIANT_CONFIG.get("dynamic_incident_priority", False):
            return static_score

        task = batch.tasks[agent_index]
        candidates = [
            station_index
            for station_index in range(self.n_stations)
            if self.station_supports(task, station_index)
        ]
        exposure = 0.0
        for incident in self.incidents:
            affected_types = incident.get("affected_task_types")
            if affected_types and task.task_type not in affected_types:
                continue
            overlap = max(
                0,
                min(batch.deadline_s, int(incident["end_slot"]))
                - max(batch.release_s, int(incident["start_slot"])),
            )
            if not overlap or not candidates:
                continue
            affected = sum(
                self.station_nodes[index] in incident.get("affected_stations", [])
                for index in candidates
            )
            severity = {"E1": 1.0, "E2": 2.0, "E3": 3.0}.get(
                incident.get("event_type"), 1.0
            )
            exposure += (
                affected / len(candidates)
                * overlap / max(1, batch.deadline_s - batch.release_s)
                * severity / 3.0
            )
        successor_count = sum(
            agent_index in predecessors for predecessors in batch.predecessors
        )
        criticality = min(
            1.0,
            0.65 * successor_count / max(1, self.n_agents - 1)
            + 0.35 * task.duration_s / 1200.0,
        )
        # A task whose candidate stations are currently blocked must be delayed,
        # otherwise the serial aircraft route idles while unaffected ready work
        # could proceed.  Critical successors are promoted; exposure is therefore
        # a penalty rather than an urgency bonus.
        return max(
            0.0,
            min(1.0, 0.65 * static_score + 0.20 * criticality - 0.50 * min(1.0, exposure)),
        )


class RelationGATv2(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, heads: int):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("stkg_hidden_dim must be divisible by attention heads")
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.node_projection = nn.Linear(node_dim, hidden_dim)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, heads),
        )
        self.value = nn.Linear(node_dim, hidden_dim)
        self.output = nn.Sequential(nn.ELU(), nn.LayerNorm(hidden_dim))

    def forward(self, nodes, edges, adjacency):
        projected = self.node_projection(nodes)
        target = projected.unsqueeze(2).expand(-1, -1, nodes.shape[1], -1)
        source = projected.unsqueeze(1).expand(-1, nodes.shape[1], -1, -1)
        scores = self.attention(torch.cat((target, source, edges), dim=-1))
        scores = scores.masked_fill(~adjacency.unsqueeze(-1), -1e9)
        weights = torch.softmax(scores, dim=2)
        values = self.value(nodes).view(
            nodes.shape[0], nodes.shape[1], self.heads, self.head_dim
        )
        aggregated = torch.einsum("bijh,bjhd->bihd", weights, values)
        return self.output(aggregated.reshape(nodes.shape[0], nodes.shape[1], -1))


class TemporalKnowledgeGraphEncoder(nn.Module):
    RELATION_COUNT = 6

    def __init__(self, env: RegisteredEnvironment):
        super().__init__()
        self.n_agents = env.n_agents
        self.n_stations = env.n_stations
        self.n_nodes = 1 + self.n_agents + self.n_stations + 1
        self.resource_count = env.resource_count
        self.node_dim = 4 + len(base.TASK_TYPES) + self.resource_count + 10
        self.edge_dim = self.RELATION_COUNT + 3
        self.hidden_dim = int(VARIANT_CONFIG["stkg_hidden_dim"])
        self.window = int(VARIANT_CONFIG["stkg_window"])
        heads = int(VARIANT_CONFIG["stkg_attention_heads"])
        self.gat = RelationGATv2(
            self.node_dim, self.edge_dim, self.hidden_dim, heads
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=heads,
            dim_feedforward=self.hidden_dim * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(
            layer, num_layers=int(VARIANT_CONFIG["stkg_transformer_layers"])
        )
        self.position = nn.Parameter(torch.zeros(1, self.window, self.hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self._register_static_graph_data(env)

    def _register_static_graph_data(self, env):
        layout = base.load_json(ROOT / "data" / "deck_layout.json")
        coordinates = {
            item["node_id"]: (float(item["x"]) / 100.0, float(item["y"]) / 23.0)
            for item in layout["nodes"]
        }
        station_coordinates = torch.tensor(
            [coordinates[node] for node in env.station_nodes], dtype=torch.float32
        )
        capacities = torch.zeros(self.n_stations, self.resource_count)
        for station_index, row in enumerate(env.station_rows):
            for resource_index, resource in enumerate(base.RESOURCE_TYPES):
                capacities[station_index, resource_index] = min(
                    1.0, float(row["resource_capacity"].get(resource, 0)) / 4.0
                )
        transfer = torch.zeros(self.n_stations, self.n_stations)
        distance = torch.zeros_like(transfer)
        for i, source in enumerate(env.station_nodes):
            for j, target in enumerate(env.station_nodes):
                transfer[i, j] = min(1.0, env.travel(source, target) / 300.0)
                dx = station_coordinates[i, 0] - station_coordinates[j, 0]
                dy = station_coordinates[i, 1] - station_coordinates[j, 1]
                distance[i, j] = torch.sqrt(dx * dx + dy * dy)
        self.register_buffer("station_coordinates", station_coordinates)
        self.register_buffer("station_capacities", capacities)
        self.register_buffer("station_transfer", transfer)
        self.register_buffer("station_distance", distance)

    def _parse_observations(self, states):
        batch, steps, _ = states.shape
        observations = states.view(batch, steps, self.n_agents, -1)
        offset = 0
        task_type = observations[..., offset : offset + len(base.TASK_TYPES)]
        offset += len(base.TASK_TYPES)
        duration = observations[..., offset : offset + 1]
        offset += 1
        demand = observations[..., offset : offset + self.resource_count]
        offset += self.resource_count
        predecessors = observations[..., offset : offset + len(base.TASK_TYPES)]
        offset += len(base.TASK_TYPES)
        station_blocks = []
        for _ in range(6):
            station_blocks.append(
                observations[..., offset : offset + self.n_stations]
            )
            offset += self.n_stations
        context = observations[..., offset : offset + 4]
        return task_type, duration, demand, predecessors, station_blocks, context

    def build_graph(self, states):
        (
            task_type,
            duration,
            demand,
            predecessors,
            station_blocks,
            context,
        ) = self._parse_observations(states)
        candidate, transfer, wait, slack, load, reservation = station_blocks
        batch, steps = states.shape[:2]
        nodes = states.new_zeros(batch, steps, self.n_nodes, self.node_dim)
        relation_offset = 4
        resource_offset = relation_offset + len(base.TASK_TYPES)
        numeric_offset = resource_offset + self.resource_count
        aircraft = 0
        task_start = 1
        station_start = task_start + self.n_agents
        wave = station_start + self.n_stations

        nodes[:, :, aircraft, 0] = 1.0
        nodes[:, :, aircraft, numeric_offset : numeric_offset + 4] = context.mean(
            dim=2
        )
        nodes[:, :, aircraft, numeric_offset + 4] = transfer.mean(dim=(2, 3))
        nodes[:, :, aircraft, numeric_offset + 5] = load.mean(dim=(2, 3))
        nodes[:, :, task_start:station_start, 1] = 1.0
        nodes[
            :, :, task_start:station_start, relation_offset:resource_offset
        ] = task_type
        nodes[
            :, :, task_start:station_start, resource_offset:numeric_offset
        ] = demand
        nodes[:, :, task_start:station_start, numeric_offset] = duration.squeeze(-1)
        nodes[:, :, task_start:station_start, numeric_offset + 1] = (
            predecessors.sum(dim=-1) == 0
        ).float()
        nodes[:, :, task_start:station_start, numeric_offset + 2] = candidate.mean(
            dim=-1
        )
        nodes[:, :, task_start:station_start, numeric_offset + 3] = wait.mean(dim=-1)
        nodes[:, :, task_start:station_start, numeric_offset + 4] = slack.mean(
            dim=-1
        )
        nodes[:, :, task_start:station_start, numeric_offset + 5 : numeric_offset + 9] = context

        nodes[:, :, station_start:wave, 2] = 1.0
        nodes[:, :, station_start:wave, resource_offset:numeric_offset] = (
            self.station_capacities.view(1, 1, self.n_stations, -1)
        )
        nodes[:, :, station_start:wave, numeric_offset : numeric_offset + 2] = (
            self.station_coordinates.view(1, 1, self.n_stations, 2)
        )
        nodes[:, :, station_start:wave, numeric_offset + 2] = candidate.mean(dim=2)
        nodes[:, :, station_start:wave, numeric_offset + 3] = transfer.mean(dim=2)
        nodes[:, :, station_start:wave, numeric_offset + 4] = wait.mean(dim=2)
        nodes[:, :, station_start:wave, numeric_offset + 5] = slack.mean(dim=2)
        nodes[:, :, station_start:wave, numeric_offset + 6] = load.mean(dim=2)
        nodes[:, :, station_start:wave, numeric_offset + 7] = reservation.mean(dim=2)
        nodes[:, :, station_start:wave, numeric_offset + 8] = (
            candidate.sum(dim=2) > 0
        ).float()
        nodes[:, :, wave, 3] = 1.0
        nodes[:, :, wave, numeric_offset : numeric_offset + 4] = context.mean(dim=2)
        nodes[:, :, wave, numeric_offset + 4] = candidate.mean(dim=(2, 3))

        edges = states.new_zeros(
            batch, steps, self.n_nodes, self.n_nodes, self.edge_dim
        )
        adjacency = torch.eye(
            self.n_nodes, device=states.device, dtype=torch.bool
        ).view(1, 1, self.n_nodes, self.n_nodes).expand(batch, steps, -1, -1).clone()

        def fixed_relation(destinations, sources, relation):
            adjacency[:, :, destinations, sources] = True
            edges[:, :, destinations, sources, relation] = 1.0

        task_indices = torch.arange(task_start, station_start, device=states.device)
        fixed_relation(task_indices, aircraft, 1)
        fixed_relation(aircraft, task_indices, 1)
        fixed_relation(wave, aircraft, 5)
        fixed_relation(aircraft, wave, 5)

        dependency = torch.einsum("btik,btlk->btil", predecessors, task_type) > 0
        task_slice = slice(task_start, station_start)
        adjacency[:, :, task_slice, task_slice] |= dependency
        adjacency[:, :, task_slice, task_slice] |= dependency.transpose(-1, -2)
        edges[:, :, task_slice, task_slice, 0] = (
            dependency | dependency.transpose(-1, -2)
        ).float()

        station_slice = slice(station_start, wave)
        candidate_mask = candidate > 0
        adjacency[:, :, task_slice, station_slice] |= candidate_mask
        adjacency[:, :, station_slice, task_slice] |= candidate_mask.transpose(-1, -2)
        edges[:, :, task_slice, station_slice, 2] = candidate
        edges[:, :, station_slice, task_slice, 2] = candidate.transpose(-1, -2)
        edges[:, :, task_slice, station_slice, -1] = candidate
        edges[:, :, station_slice, task_slice, -1] = candidate.transpose(-1, -2)

        adjacency[:, :, aircraft, station_slice] = True
        adjacency[:, :, station_slice, aircraft] = True
        edges[:, :, aircraft, station_slice, 3] = 1.0
        edges[:, :, station_slice, aircraft, 3] = 1.0
        mean_transfer = transfer.mean(dim=2)
        edges[:, :, aircraft, station_slice, -2] = mean_transfer
        edges[:, :, station_slice, aircraft, -2] = mean_transfer

        adjacency[:, :, station_slice, station_slice] = True
        edges[:, :, station_slice, station_slice, 4] = 1.0
        edges[:, :, station_slice, station_slice, -3] = self.station_distance
        edges[:, :, station_slice, station_slice, -2] = self.station_transfer
        edges[:, :, station_slice, station_slice, -1] = 1.0
        return nodes, edges, adjacency

    def forward(self, states):
        nodes, edges, adjacency = self.build_graph(states)
        batch, steps, node_count = nodes.shape[:3]
        spatial = self.gat(
            nodes.reshape(-1, node_count, self.node_dim),
            edges.reshape(-1, node_count, node_count, self.edge_dim),
            adjacency.reshape(-1, node_count, node_count),
        ).view(batch, steps, node_count, self.hidden_dim)
        padded = torch.cat(
            (spatial[:, :1].expand(-1, self.window - 1, -1, -1), spatial), dim=1
        )
        windows = torch.stack(
            [padded[:, offset : offset + steps] for offset in range(self.window)],
            dim=2,
        )
        temporal_input = windows.permute(0, 1, 3, 2, 4).reshape(
            batch * steps * node_count, self.window, self.hidden_dim
        )
        encoded = self.temporal(temporal_input + self.position)[:, -1]
        return encoded.view(batch, steps, node_count, self.hidden_dim)


class STKGAgentNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, n_actions: int):
        super().__init__()
        if ACTIVE_ENV is None:
            raise RuntimeError("Environment must be created before STKG agent")
        self.base_obs_dim = obs_dim
        self.n_agents = ACTIVE_ENV.n_agents
        self.graph = TemporalKnowledgeGraphEncoder(ACTIVE_ENV)
        graph_dim = self.graph.hidden_dim
        self.fc = nn.Linear(obs_dim + graph_dim * 2, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, n_actions)

    def encode_states(self, states):
        nodes = self.graph(states)
        task_nodes = nodes[:, :, 1 : 1 + self.n_agents]
        global_graph = nodes.mean(dim=2)
        return task_nodes, global_graph

    def forward(self, obs, hidden, task_graph, global_graph):
        features = torch.relu(
            self.fc(torch.cat((obs, task_graph, global_graph), dim=-1))
        )
        hidden = self.gru(features, hidden)
        return self.out(hidden), hidden


class STKGMixer(base.QMixer):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int):
        graph_dim = int(VARIANT_CONFIG["stkg_hidden_dim"])
        super().__init__(n_agents, state_dim + graph_dim, embed_dim)


def enhance_observations(obs, task_graph, global_graph):
    return obs, task_graph, global_graph.unsqueeze(-2).expand(
        *task_graph.shape[:-2], task_graph.shape[-2], global_graph.shape[-1]
    )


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
    data = base.pad_episodes(episodes, device)
    batch_size, steps, n_agents, obs_dim = data["obs"].shape
    task_graph, global_graph = agent.encode_states(data["state"])
    current_mixer_state = torch.cat((data["state"], global_graph), dim=-1)
    next_sequence = torch.cat(
        (data["state"][:, :1], data["next_state"]), dim=1
    )
    with torch.no_grad():
        selector_task, selector_global = agent.encode_states(next_sequence)
        selector_task = selector_task[:, 1:]
        selector_global = selector_global[:, 1:]
        target_task, target_global = target_agent.encode_states(next_sequence)
        target_task = target_task[:, 1:]
        target_global = target_global[:, 1:]
        target_mixer_state = torch.cat((data["next_state"], target_global), dim=-1)

    hidden = torch.zeros(batch_size * n_agents, hidden_dim, device=device)
    selector_hidden = torch.zeros_like(hidden)
    target_hidden = torch.zeros_like(hidden)
    chosen_values = []
    target_values = []
    for step_index in range(steps):
        obs = data["obs"][:, step_index].reshape(batch_size * n_agents, obs_dim)
        task = task_graph[:, step_index].reshape(batch_size * n_agents, -1)
        global_value = global_graph[:, step_index].unsqueeze(1).expand(
            -1, n_agents, -1
        ).reshape(batch_size * n_agents, -1)
        q_values, hidden = agent(obs, hidden, task, global_value)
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
            selector_task_step = selector_task[:, step_index].reshape(
                batch_size * n_agents, -1
            )
            selector_global_step = selector_global[:, step_index].unsqueeze(1).expand(
                -1, n_agents, -1
            ).reshape(batch_size * n_agents, -1)
            selector_q, selector_hidden = agent(
                next_obs,
                selector_hidden,
                selector_task_step,
                selector_global_step,
            )
            selector_q = selector_q.view(batch_size, n_agents, -1)
            selector_q[data["next_available"][:, step_index] == 0] = -1e9
            selected = selector_q.argmax(dim=-1, keepdim=True)
            target_task_step = target_task[:, step_index].reshape(
                batch_size * n_agents, -1
            )
            target_global_step = target_global[:, step_index].unsqueeze(1).expand(
                -1, n_agents, -1
            ).reshape(batch_size * n_agents, -1)
            target_q, target_hidden = target_agent(
                next_obs,
                target_hidden,
                target_task_step,
                target_global_step,
            )
            target_q = target_q.view(batch_size, n_agents, -1)
            target_values.append(target_q.gather(-1, selected).squeeze(-1))
    chosen_total = mixer(torch.stack(chosen_values, dim=1), current_mixer_state)
    with torch.no_grad():
        target_total = target_mixer(
            torch.stack(target_values, dim=1), target_mixer_state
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


def choose_actions(agent, obs, state_history, available, hidden, epsilon, rng, device):
    with torch.no_grad():
        states = torch.as_tensor(np.stack(state_history), device=device).unsqueeze(0)
        task_graph, global_graph = agent.encode_states(states)
        task = task_graph[0, -1]
        global_value = global_graph[0, -1].unsqueeze(0).expand(obs.shape[0], -1)
        q_values, next_hidden = agent(
            torch.as_tensor(obs, device=device), hidden, task, global_value
        )
        q_values = q_values.cpu().numpy()
    actions = []
    for index in range(obs.shape[0]):
        valid = np.flatnonzero(available[index] > 0)
        if rng.random() < epsilon:
            top_k = max(1, int(VARIANT_CONFIG.get("exploration_top_k", len(valid))))
            ranked = valid[np.argsort(q_values[index, valid])[-top_k:]]
            actions.append(int(rng.choice(list(ranked))))
        else:
            actions.append(int(valid[np.argmax(q_values[index, valid])]))
    return np.asarray(actions, dtype=np.int64), next_hidden


def run_episode(
    env, agent, hidden_dim, epsilon, rng, device, max_exploration_agents=None
):
    obs, state, available = env.reset()
    hidden = torch.zeros(env.n_agents, hidden_dim, device=device)
    transitions = []
    total_return = 0.0
    terminated = False
    info = None
    state_history = []
    while not terminated:
        state_history.append(state.copy())
        state_history = state_history[-int(VARIANT_CONFIG["stkg_window"]) :]
        actions, hidden = choose_actions(
            agent, obs, state_history, available, hidden, epsilon, rng, device
        )
        next_obs, next_state, next_available, reward, terminated, info = env.step(
            actions
        )
        transitions.append(
            {
                "obs": obs,
                "state": state,
                "actions": np.asarray(actions, dtype=np.int64),
                "reward": np.asarray([reward], dtype=np.float32),
                "next_obs": next_obs,
                "next_state": next_state,
                "next_available": next_available,
                "terminated": np.asarray([terminated], dtype=np.float32),
            }
        )
        total_return += reward
        obs, state, available = next_obs, next_state, next_available
    return transitions, total_return, info


def behavior_cloning_step(agent, expert_episode, hidden_dim, optimizer, device):
    observations = torch.as_tensor(
        np.stack([item["obs"] for item in expert_episode]), device=device
    ).unsqueeze(0)
    states = torch.as_tensor(
        np.stack([item["state"] for item in expert_episode]), device=device
    ).unsqueeze(0)
    actions = torch.as_tensor(
        np.stack([item["actions"] for item in expert_episode]),
        device=device,
        dtype=torch.long,
    )
    task_graph, global_graph = agent.encode_states(states)
    hidden = torch.zeros(agent.n_agents, hidden_dim, device=device)
    losses = []
    for step_index in range(observations.shape[1]):
        global_value = global_graph[0, step_index].unsqueeze(0).expand(
            agent.n_agents, -1
        )
        logits, hidden = agent(
            observations[0, step_index],
            hidden,
            task_graph[0, step_index],
            global_value,
        )
        losses.append(
            torch.nn.functional.cross_entropy(logits, actions[step_index])
        )
    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def load_variant_config():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "stkg_qmix_06.json")
    )
    args, _ = parser.parse_known_args()
    path = Path(args.config)
    if not path.is_absolute():
        path = ROOT / path
    return base.load_json(path)


def write_variant_metadata(config):
    output = Path(config["output_dir"])
    if not output.is_absolute():
        output = ROOT / output
    summary_path = output / "qmix_summary.json"
    if not summary_path.exists():
        return
    summary = base.load_json(summary_path)
    summary["algorithm"] = "STKG-QMIX-task-agents"
    if config.get("priority_orders"):
        summary["algorithm"] = config.get(
            "priority_algorithm_name", "Priority-STKG-QMIX-task-agents"
        )
        summary["priority_module"] = {
            "model": config.get("priority_model", "Qwen2.5-3B-Instruct"),
            "orders": config["priority_orders"],
            "feature_fusion": "normalized task rank replaces the reserved local-observation scalar",
            "execution_rule": "highest-priority dependency-ready task is considered first; all hard masks remain active",
        }
    summary["state_encoder"] = {
        "spatial": "relation-aware multi-head GATv2",
        "temporal": "Transformer encoder over decision snapshots",
        "window": int(config["stkg_window"]),
        "hidden_dim": int(config["stkg_hidden_dim"]),
        "attention_heads": int(config["stkg_attention_heads"]),
        "transformer_layers": int(config["stkg_transformer_layers"]),
        "relations": [
            "task_dependency",
            "task_ownership",
            "task_station_compatibility",
            "aircraft_location",
            "station_transfer",
            "wave_membership",
        ],
        "fusion": "task-node embedding into local observation; pooled graph embedding into local and global state",
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    summary_path.write_text(text, encoding="utf-8")
    (output / "stkg_qmix_summary.json").write_text(text, encoding="utf-8")
    shutil.copy2(output / "qmix_training.png", output / "stkg_qmix_training.png")
    shutil.copy2(output / "qmix_checkpoint.pt", output / "stkg_qmix_checkpoint.pt")


def main():
    global VARIANT_CONFIG
    VARIANT_CONFIG = load_variant_config()
    base.TaskAgentSchedulingEnv = RegisteredEnvironment
    base.AgentNetwork = STKGAgentNetwork
    base.QMixer = STKGMixer
    base.train_step = train_step
    base.run_episode = run_episode
    base.behavior_cloning_step = behavior_cloning_step
    result = base.main()
    write_variant_metadata(VARIANT_CONFIG)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
