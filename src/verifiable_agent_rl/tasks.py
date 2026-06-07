"""Task definitions and prompt templates for agent training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

TaskType = Literal[
    "calculator",
    "python",
    "lookup",
    "multi_step",
    "world_collect",
    "world_unlock",
    "world_reach",
    "world_riddle",
]

TOOLS_SYSTEM_PROMPT = """You are a tool-using assistant. Solve tasks by reasoning step-by-step and calling tools.

Available tools:
- calculator(expression: str) — evaluate a math expression, e.g. "2*(3+4)"
- python(code: str) — run short Python code and return stdout
- lookup(key: str) — look up a fact from the knowledge base (chemistry, geography, CS trivia)
- submit(answer: str) — submit your final answer and finish

Use this exact format for each step:
Thought: <your reasoning>
Action: <tool_name>
Action Input: <JSON object with tool arguments>

After each Action you will receive:
Observation: <tool result>

When you have the final answer, call submit with {"answer": "<your answer>"}.
Keep answers concise: numbers as digits, strings as plain text (no extra punctuation)."""

WORLD_SYSTEM_PROMPT = """You are an agent exploring a grid-world game. Solve quests by moving, interacting, and submitting the final answer.

Available tools:
- look() — see nearby map, inventory, and quest
- move(direction: str) — north, south, east, or west
- take(item: str) — pick up an item at your current cell
- use(item: str) — use an inventory item (e.g. key on adjacent door)
- talk(npc: str) — speak to an NPC at your current cell
- inventory() — list carried items
- submit(answer: str) — submit final answer and finish the quest

Map legend: @ you, # wall, D locked door, ? item, N npc, . floor

Use this exact format for each step:
Thought: <your reasoning>
Action: <tool_name>
Action Input: <JSON object with tool arguments>

After each Action you will receive:
Observation: <tool result>

Explore the world, complete the quest objective, then submit the required answer."""

SYSTEM_PROMPT = WORLD_SYSTEM_PROMPT


def system_prompt_for_mode(mode: str) -> str:
    return WORLD_SYSTEM_PROMPT if mode == "world" else TOOLS_SYSTEM_PROMPT


@dataclass
class AgentTask:
    id: str
    question: str
    answer: str
    task_type: TaskType
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentTask:
        return cls(
            id=data["id"],
            question=data["question"],
            answer=str(data["answer"]),
            task_type=data["task_type"],
            metadata=data.get("metadata"),
        )

    def is_world_task(self) -> bool:
        return str(self.task_type).startswith("world_")


def build_user_prompt(task: AgentTask) -> str:
    if task.is_world_task():
        return f"Quest: {task.question}"
    return f"Task: {task.question}"


def build_chat_messages(task: AgentTask, *, mode: str = "world") -> list[dict[str, str]]:
    prompt = system_prompt_for_mode("world" if task.is_world_task() else mode)
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": build_user_prompt(task)},
    ]


def load_tasks(path: str | Path) -> list[AgentTask]:
    path = Path(path)
    tasks: list[AgentTask] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(AgentTask.from_dict(json.loads(line)))
    return tasks


def save_tasks(path: str | Path, tasks: list[AgentTask]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for task in tasks:
            f.write(json.dumps(task.to_dict()) + "\n")
