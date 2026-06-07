"""BFS solver for expert world-game trajectories."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

from verifiable_agent_rl.envs.world.engine import WorldConfig, WorldEngine, WorldState


@dataclass(frozen=True)
class SearchState:
    player: tuple[int, int]
    inventory: tuple[str, ...]
    open_doors: tuple[str, ...]
    removed_items: tuple[str, ...]
    talked_npcs: tuple[str, ...]


def _state_key(state: SearchState) -> SearchState:
    return SearchState(
        state.player,
        tuple(sorted(state.inventory)),
        tuple(sorted(state.open_doors)),
        tuple(sorted(state.removed_items)),
        tuple(sorted(state.talked_npcs)),
    )


def _engine_from_search(config: WorldConfig, state: SearchState) -> WorldEngine:
    engine = WorldEngine(config)
    engine.state = WorldState(
        config=config,
        player=state.player,
        inventory=list(state.inventory),
        open_doors=set(state.open_doors),
        removed_items=set(state.removed_items),
        talked_npcs=set(state.talked_npcs),
    )
    return engine


def _success_state(engine: WorldEngine) -> bool:
    quest = engine.config.quest
    if quest.quest_type in {"collect", "unlock", "riddle"}:
        return quest.target_item in engine.state.inventory
    if quest.quest_type == "reach":
        return quest.target_pos is not None and engine.state.player == tuple(quest.target_pos)
    return False


def _neighbors(config: WorldConfig, state: SearchState) -> list[tuple[str, dict, SearchState]]:
    engine = _engine_from_search(config, state)
    results: list[tuple[str, dict, SearchState]] = []

    for direction in ("north", "south", "east", "west"):
        eng = _engine_from_search(config, state)
        obs = eng.move(direction)
        if not obs.startswith("Error"):
            results.append(("move", {"direction": direction}, _extract_state(eng)))

    eng = _engine_from_search(config, state)
    item = None
    for name, coords in config.items.items():
        if name not in eng.state.removed_items and tuple(coords) == eng.state.player:
            item = name
            break
    if item:
        eng = _engine_from_search(config, state)
        eng.take(item)
        results.append(("take", {"item": item}, _extract_state(eng)))

    for item in state.inventory:
        eng = _engine_from_search(config, state)
        before = eng.state.open_doors
        eng.use(item)
        if eng.state.open_doors != before:
            results.append(("use", {"item": item}, _extract_state(eng)))

    npc_id = None
    for nid, spec in config.npcs.items():
        if tuple(spec["pos"]) == state.player:
            npc_id = nid
            break
    if npc_id and npc_id not in state.talked_npcs:
        eng = _engine_from_search(config, state)
        eng.talk(config.npcs[npc_id]["name"])
        results.append(("talk", {"npc": config.npcs[npc_id]["name"]}, _extract_state(eng)))

    return results


def _extract_state(engine: WorldEngine) -> SearchState:
    s = engine.state
    return SearchState(
        s.player,
        tuple(s.inventory),
        tuple(s.open_doors),
        tuple(s.removed_items),
        tuple(s.talked_npcs),
    )


def solve_world(config: WorldConfig, max_depth: int = 30) -> list[tuple[str, dict]] | None:
    start = SearchState(
        tuple(config.player_start),
        tuple(),
        tuple(),
        tuple(),
        tuple(),
    )
    if _success_state(_engine_from_search(config, start)):
        return []

    q: deque[tuple[SearchState, list[tuple[str, dict]]]] = deque([(start, [])])
    seen = {_state_key(start)}

    while q:
        state, path = q.popleft()
        if len(path) >= max_depth:
            continue
        for action, action_input, nxt in _neighbors(config, state):
            key = _state_key(nxt)
            if key in seen:
                continue
            new_path = path + [(action, action_input)]
            eng = _engine_from_search(config, nxt)
            if _success_state(eng):
                return new_path
            seen.add(key)
            q.append((nxt, new_path))
    return None


def _thought_for(action: str, action_input: dict) -> str:
    if action == "look":
        return "I should orient myself in the world."
    if action == "move":
        return f"I'll move {action_input.get('direction')} to explore."
    if action == "take":
        return f"I'll pick up the {action_input.get('item')}."
    if action == "use":
        return f"I'll use the {action_input.get('item')} on the nearby door."
    if action == "talk":
        return f"I'll talk to the {action_input.get('npc')}."
    if action == "inventory":
        return "I'll check my inventory."
    if action == "submit":
        return "I'll submit the final answer."
    return "Proceeding with the next action."


def build_expert_trajectory(config: WorldConfig) -> str:
    engine = WorldEngine(config)
    lines: list[str] = []

    lines.extend(
        [
            "Thought: I should look around to understand the map and quest.",
            "Action: look",
            "Action Input: {}",
        ]
    )
    obs = engine.look()
    lines.append(f"Observation: {obs}")

    plan = solve_world(config)
    if plan is None:
        raise RuntimeError(f"unsolvable world seed={config.seed}")

    for action, action_input in plan:
        lines.extend(
            [
                f"Thought: {_thought_for(action, action_input)}",
                f"Action: {action}",
                f"Action Input: {json.dumps(action_input)}",
            ]
        )
        observation, _ = engine.run_tool(action, action_input)
        lines.append(f"Observation: {observation}")

    answer = config.quest.answer
    lines.extend(
        [
            f"Thought: Quest complete. The answer is {answer}.",
            "Action: submit",
            f'Action Input: {{"answer": "{answer}"}}',
        ]
    )
    return "\n".join(lines)
