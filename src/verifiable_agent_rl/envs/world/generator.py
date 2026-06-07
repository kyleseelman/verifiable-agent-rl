"""Procedural grid-world quest generation."""

from __future__ import annotations

import random
from collections import deque
from typing import Any

from verifiable_agent_rl.envs.world.engine import QuestSpec, WorldConfig
from verifiable_agent_rl.envs.world.solver import solve_world
from verifiable_agent_rl.tasks import AgentTask


def _bfs_reachable(config: WorldConfig, start: tuple[int, int], open_doors: set[str] | None = None) -> set[tuple[int, int]]:
    open_doors = open_doors or set()
    walls = {tuple(w) for w in config.walls}
    locked = {
        tuple(spec["pos"])
        for door_id, spec in config.doors.items()
        if door_id not in open_doors
    }

    seen = {start}
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nxt = (x + dx, y + dy)
            if nxt in seen:
                continue
            if nxt[0] < 0 or nxt[1] < 0 or nxt[0] >= config.width or nxt[1] >= config.height:
                continue
            if nxt in walls or nxt in locked:
                continue
            seen.add(nxt)
            q.append(nxt)
    return seen


def _pick_floor_cell(rng: random.Random, config: WorldConfig, avoid: set[tuple[int, int]]) -> tuple[int, int]:
    walls = {tuple(w) for w in config.walls}
    for _ in range(200):
        x = rng.randint(1, config.width - 2)
        y = rng.randint(1, config.height - 2)
        if (x, y) not in walls and (x, y) not in avoid:
            return (x, y)
    raise RuntimeError("failed to place entity")


def _make_base_world(rng: random.Random, seed: int, width: int = 7, height: int = 7) -> WorldConfig:
    walls: list[list[int]] = []
    for x in range(width):
        walls.append([x, 0])
        walls.append([x, height - 1])
    for y in range(1, height - 1):
        walls.append([0, y])
        walls.append([width - 1, y])

    # scatter a few internal pillars
    for _ in range(rng.randint(3, 6)):
        x, y = rng.randint(2, width - 3), rng.randint(2, height - 3)
        walls.append([x, y])

    start = (1, 1)
    quest = QuestSpec("collect", "placeholder", "placeholder")
    return WorldConfig(
        width=width,
        height=height,
        walls=walls,
        player_start=list(start),
        items={},
        doors={},
        npcs={},
        quest=quest,
        seed=seed,
    )


def _gen_collect_quest(rng: random.Random, idx: int, seed: int) -> AgentTask:
    config = _make_base_world(rng, seed)
    start = tuple(config.player_start)
    gem_pos = _pick_floor_cell(rng, config, {start})
    gem_name = rng.choice(["emerald", "sapphire", "ruby", "topaz"])
    config.items[gem_name] = list(gem_pos)

    if gem_pos not in _bfs_reachable(config, start):
        return _gen_collect_quest(rng, idx, seed + 1)

    config.quest = QuestSpec(
        quest_type="collect",
        question=f"Explore the grid world, find the {gem_name}, pick it up, and submit the item name.",
        answer=gem_name,
        target_item=gem_name,
    )
    if solve_world(config) is None:
        return _gen_collect_quest(rng, idx, seed + 1)
    return AgentTask(
        id=f"world_collect_{idx:04d}",
        question=config.quest.question,
        answer=gem_name,
        task_type="world_collect",
        metadata={"world": config.to_dict()},
    )


def _gen_unlock_quest(rng: random.Random, idx: int, seed: int) -> AgentTask:
    config = _make_base_world(rng, seed, width=8, height=8)
    start = tuple(config.player_start)
    key_name = "brass_key"
    treasure = "gold_coin"

    key_pos = _pick_floor_cell(rng, config, {start})
    door_pos = _pick_floor_cell(rng, config, {start, key_pos})
    treasure_pos = _pick_floor_cell(rng, config, {start, key_pos, door_pos})

    config.items[key_name] = list(key_pos)
    config.items[treasure] = list(treasure_pos)
    config.doors["door_main"] = {"pos": list(door_pos), "key": key_name}

    reachable = _bfs_reachable(config, start)
    if key_pos not in reachable:
        return _gen_unlock_quest(rng, idx, seed + 1)

    config.quest = QuestSpec(
        quest_type="unlock",
        question=(
            "Find the brass_key, unlock the nearby door, collect the gold_coin "
            "behind it, and submit the treasure name."
        ),
        answer=treasure,
        target_item=treasure,
    )
    if solve_world(config) is None:
        return _gen_unlock_quest(rng, idx, seed + 1)
    return AgentTask(
        id=f"world_unlock_{idx:04d}",
        question=config.quest.question,
        answer=treasure,
        task_type="world_unlock",
        metadata={"world": config.to_dict()},
    )


def _gen_reach_quest(rng: random.Random, idx: int, seed: int) -> AgentTask:
    config = _make_base_world(rng, seed)
    start = tuple(config.player_start)
    altar_pos = _pick_floor_cell(rng, config, {start})
    config.items["altar_marker"] = list(altar_pos)

    if altar_pos not in _bfs_reachable(config, start):
        return _gen_reach_quest(rng, idx, seed + 1)

    answer = f"{altar_pos[0]},{altar_pos[1]}"
    config.quest = QuestSpec(
        quest_type="reach",
        question="Find the altar_marker on the map and submit its coordinates as 'x,y'.",
        answer=answer,
        target_pos=altar_pos,
    )
    if solve_world(config) is None:
        return _gen_reach_quest(rng, idx, seed + 1)
    return AgentTask(
        id=f"world_reach_{idx:04d}",
        question=config.quest.question,
        answer=answer,
        task_type="world_reach",
        metadata={"world": config.to_dict()},
    )


def _gen_riddle_quest(rng: random.Random, idx: int, seed: int) -> AgentTask:
    config = _make_base_world(rng, seed, width=8, height=8)
    start = tuple(config.player_start)
    relic = "ancient_relic"
    relic_pos = _pick_floor_cell(rng, config, {start})
    config.items[relic] = list(relic_pos)

    sage_pos = _pick_floor_cell(rng, config, {start, relic_pos})
    x, y = relic_pos
    config.npcs["sage"] = {
        "pos": list(sage_pos),
        "name": "sage",
        "dialogue": f"The relic lies at coordinates {x},{y}. Go take it and submit its name.",
    }

    if relic_pos not in _bfs_reachable(config, start):
        return _gen_riddle_quest(rng, idx, seed + 1)

    config.quest = QuestSpec(
        quest_type="riddle",
        question="Talk to the sage, follow their clue to find the relic, and submit the relic name.",
        answer=relic,
        target_item=relic,
    )
    if solve_world(config) is None:
        return _gen_riddle_quest(rng, idx, seed + 1)
    return AgentTask(
        id=f"world_riddle_{idx:04d}",
        question=config.quest.question,
        answer=relic,
        task_type="world_riddle",
        metadata={"world": config.to_dict()},
    )


WORLD_GENERATORS = [_gen_collect_quest, _gen_unlock_quest, _gen_reach_quest, _gen_riddle_quest]


def generate_world_tasks(
    n_train: int = 120,
    n_eval: int = 30,
    seed: int = 42,
) -> tuple[list[AgentTask], list[AgentTask]]:
    rng = random.Random(seed)
    train, eval_tasks = [], []
    for i in range(n_train):
        gen = WORLD_GENERATORS[i % len(WORLD_GENERATORS)]
        train.append(gen(rng, i, seed * 1000 + i))
    for i in range(n_eval):
        gen = WORLD_GENERATORS[(i + 1) % len(WORLD_GENERATORS)]
        eval_tasks.append(gen(rng, 1000 + i, seed * 1000 + 1000 + i))
    return train, eval_tasks
