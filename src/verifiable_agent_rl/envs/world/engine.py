"""Grid-world game engine for agent training."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

DIRS = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}


@dataclass
class NPC:
    name: str
    dialogue: str


@dataclass
class QuestSpec:
    quest_type: str  # collect | unlock | reach | riddle
    question: str
    answer: str
    target_item: str | None = None
    target_pos: tuple[int, int] | None = None


@dataclass
class WorldConfig:
    width: int
    height: int
    walls: list[list[int]]
    player_start: list[int]
    items: dict[str, list[int]]  # item_name -> [x, y]
    doors: dict[str, dict[str, Any]]  # door_id -> {pos: [x,y], key: key_name}
    npcs: dict[str, dict[str, Any]]  # npc_id -> {pos, name, dialogue}
    quest: QuestSpec
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "walls": self.walls,
            "player_start": self.player_start,
            "items": self.items,
            "doors": self.doors,
            "npcs": self.npcs,
            "quest": {
                "quest_type": self.quest.quest_type,
                "question": self.quest.question,
                "answer": self.quest.answer,
                "target_item": self.quest.target_item,
                "target_pos": list(self.quest.target_pos) if self.quest.target_pos else None,
            },
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldConfig:
        quest_data = data["quest"]
        target_pos = quest_data.get("target_pos")
        quest = QuestSpec(
            quest_type=quest_data["quest_type"],
            question=quest_data["question"],
            answer=str(quest_data["answer"]),
            target_item=quest_data.get("target_item"),
            target_pos=tuple(target_pos) if target_pos else None,
        )
        return cls(
            width=data["width"],
            height=data["height"],
            walls=[list(w) for w in data["walls"]],
            player_start=list(data["player_start"]),
            items={k: list(v) for k, v in data["items"].items()},
            doors=data["doors"],
            npcs=data["npcs"],
            quest=quest,
            seed=data["seed"],
        )


@dataclass
class WorldState:
    config: WorldConfig
    player: tuple[int, int]
    inventory: list[str] = field(default_factory=list)
    open_doors: set[str] = field(default_factory=set)
    removed_items: set[str] = field(default_factory=set)
    talked_npcs: set[str] = field(default_factory=set)

    def copy(self) -> WorldState:
        return WorldState(
            config=self.config,
            player=self.player,
            inventory=list(self.inventory),
            open_doors=set(self.open_doors),
            removed_items=set(self.removed_items),
            talked_npcs=set(self.talked_npcs),
        )


@dataclass
class WorldStep:
    thought: str
    action: str
    action_input: dict
    observation: str


@dataclass
class WorldTrajectoryResult:
    steps: list[WorldStep] = field(default_factory=list)
    submitted_answer: str | None = None
    success: bool = False
    error: str | None = None
    tool_call_count: int = 0


class WorldEngine:
    """Text-based grid world with items, doors, NPCs, and quests."""

    MAX_STEPS = 20

    def __init__(self, config: WorldConfig):
        self.config = config
        self.state = WorldState(
            config=config,
            player=tuple(config.player_start),
        )

    @classmethod
    def from_config_dict(cls, data: dict[str, Any]) -> WorldEngine:
        return cls(WorldConfig.from_dict(data))

    def _wall_set(self) -> set[tuple[int, int]]:
        return {tuple(w) for w in self.config.walls}

    def _door_positions(self) -> dict[tuple[int, int], str]:
        pos_to_id: dict[tuple[int, int], str] = {}
        for door_id, spec in self.config.doors.items():
            pos_to_id[tuple(spec["pos"])] = door_id
        return pos_to_id

    def _is_blocked(self, pos: tuple[int, int]) -> bool:
        if pos in self._wall_set():
            return True
        door_at = self._door_positions().get(pos)
        if door_at and door_at not in self.state.open_doors:
            return True
        return False

    def _item_at(self, pos: tuple[int, int]) -> str | None:
        for name, coords in self.config.items.items():
            if name in self.state.removed_items:
                continue
            if tuple(coords) == pos:
                return name
        return None

    def _npc_at(self, pos: tuple[int, int]) -> str | None:
        for npc_id, spec in self.config.npcs.items():
            if tuple(spec["pos"]) == pos:
                return npc_id
        return None

    def _describe_cell(self, x: int, y: int) -> str:
        pos = (x, y)
        if pos in self._wall_set():
            return "#"
        door_at = self._door_positions().get(pos)
        if door_at and door_at not in self.state.open_doors:
            return "D"
        item = self._item_at(pos)
        if item:
            return "?"
        npc_id = self._npc_at(pos)
        if npc_id:
            return "N"
        if pos == self.state.player:
            return "@"
        return "."

    def look(self) -> str:
        px, py = self.state.player
        lines = [
            f"You are at ({px},{py}) on a {self.config.width}x{self.config.height} grid.",
            "Nearby map (you are @, # wall, D locked door, ? item, N npc):",
        ]
        for y in range(max(0, py - 2), min(self.config.height, py + 3)):
            row = []
            for x in range(max(0, px - 2), min(self.config.width, px + 3)):
                row.append(self._describe_cell(x, y))
            lines.append(" ".join(row))
        inv = ", ".join(self.state.inventory) if self.state.inventory else "(empty)"
        lines.append(f"Inventory: {inv}")
        lines.append(f"Quest: {self.config.quest.question}")
        return "\n".join(lines)

    def inventory(self) -> str:
        if not self.state.inventory:
            return "Inventory is empty."
        return "Inventory: " + ", ".join(self.state.inventory)

    def move(self, direction: str) -> str:
        direction = direction.strip().lower()
        if direction not in DIRS:
            return f"Error: unknown direction '{direction}'. Use north/south/east/west."
        dx, dy = DIRS[direction]
        nx, ny = self.state.player[0] + dx, self.state.player[1] + dy
        if nx < 0 or ny < 0 or nx >= self.config.width or ny >= self.config.height:
            return "Error: blocked by map edge."
        if self._is_blocked((nx, ny)):
            door_id = self._door_positions().get((nx, ny))
            if door_id and door_id not in self.state.open_doors:
                key_needed = self.config.doors[door_id]["key"]
                return f"Error: locked door. Requires key '{key_needed}'."
            return "Error: blocked by wall."
        self.state.player = (nx, ny)
        item = self._item_at((nx, ny))
        npc_id = self._npc_at((nx, ny))
        msg = f"Moved {direction} to ({nx},{ny})."
        if item:
            msg += f" You see item '{item}' here."
        if npc_id:
            msg += f" NPC '{self.config.npcs[npc_id]['name']}' is here."
        return msg

    def take(self, item: str) -> str:
        item = item.strip()
        at_pos = self._item_at(self.state.player)
        if at_pos != item:
            visible = at_pos or "nothing"
            return f"Error: '{item}' is not here (you see {visible})."
        self.state.removed_items.add(item)
        self.state.inventory.append(item)
        return f"Took '{item}'."

    def use(self, item: str, target: str = "") -> str:
        item = item.strip()
        if item not in self.state.inventory:
            return f"Error: '{item}' not in inventory."
        px, py = self.state.player
        for door_id, spec in self.config.doors.items():
            if door_id in self.state.open_doors:
                continue
            dx, dy = spec["pos"]
            if abs(px - dx) + abs(py - dy) == 1 and spec["key"] == item:
                self.state.open_doors.add(door_id)
                return f"Used '{item}' on door. The door is now open."
        if target:
            return f"Error: cannot use '{item}' on '{target}'."
        return f"Error: no valid target nearby for '{item}'."

    def talk(self, npc: str) -> str:
        npc = npc.strip().lower()
        npc_id = self._npc_at(self.state.player)
        if not npc_id:
            return "Error: no NPC here to talk to."
        spec = self.config.npcs[npc_id]
        if npc and spec["name"].lower() != npc and npc_id.lower() != npc:
            return f"Error: '{npc}' is not here."
        self.state.talked_npcs.add(npc_id)
        return spec["dialogue"]

    def submit(self, answer: str) -> tuple[str, bool]:
        return f"Submitted: {answer}", True

    def run_tool(self, action: str, action_input: dict) -> tuple[str, bool]:
        action = action.strip().lower()
        if action == "look":
            return self.look(), False
        if action == "move":
            direction = action_input.get("direction") or action_input.get("input", "")
            return self.move(str(direction)), False
        if action == "take":
            item = action_input.get("item") or action_input.get("input", "")
            return self.take(str(item)), False
        if action == "use":
            item = action_input.get("item") or action_input.get("input", "")
            target = action_input.get("target", "")
            return self.use(str(item), str(target)), False
        if action == "talk":
            npc = action_input.get("npc") or action_input.get("name") or action_input.get("input", "")
            return self.talk(str(npc)), False
        if action == "inventory":
            return self.inventory(), False
        if action == "submit":
            answer = action_input.get("answer") or action_input.get("input", "")
            return self.submit(str(answer))
        return f"Error: unknown tool '{action}'", False

    def quest_satisfied(self, answer: str) -> bool:
        quest = self.config.quest
        ans = answer.strip().lower()
        gold = quest.answer.strip().lower()
        if ans != gold:
            return False
        if quest.quest_type == "collect":
            return quest.target_item in self.state.inventory or quest.target_item in self.state.removed_items
        if quest.quest_type == "unlock":
            return quest.target_item in self.state.inventory or quest.target_item in self.state.removed_items
        if quest.quest_type == "reach":
            if quest.target_pos:
                return self.state.player == tuple(quest.target_pos)
            return True
        if quest.quest_type == "riddle":
            return quest.target_item in self.state.inventory or quest.target_item in self.state.removed_items
        return True

    def replay_trajectory(self, completion_text: str) -> WorldTrajectoryResult:
        from verifiable_agent_rl.rollouts.parser import parse_react_completion

        parsed = parse_react_completion(completion_text)
        result = WorldTrajectoryResult()
        if parsed.error:
            result.error = parsed.error
            return result

        submitted = None
        for step in parsed.steps:
            observation, terminal = self.run_tool(step.action, step.action_input)
            result.steps.append(
                WorldStep(
                    thought=step.thought,
                    action=step.action,
                    action_input=step.action_input,
                    observation=observation,
                )
            )
            result.tool_call_count += 1
            if terminal:
                submitted = step.action_input.get("answer") or step.action_input.get("input")
                break
            if result.tool_call_count >= self.MAX_STEPS:
                result.error = "max steps exceeded"
                break

        result.submitted_answer = str(submitted) if submitted is not None else None
        if result.submitted_answer is not None:
            result.success = self.quest_satisfied(result.submitted_answer)
        return result


def config_to_json(config: WorldConfig) -> str:
    return json.dumps(config.to_dict())
