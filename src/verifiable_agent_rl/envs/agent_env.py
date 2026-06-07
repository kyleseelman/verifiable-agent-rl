"""Unified agent environment dispatch (tools vs grid world)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from verifiable_agent_rl.envs.tool_env import ToolEnvironment, answers_match
from verifiable_agent_rl.envs.world.engine import WorldEngine, WorldTrajectoryResult
from verifiable_agent_rl.tasks import AgentTask


@dataclass
class TrajectoryResult:
    steps: list[Any] = field(default_factory=list)
    submitted_answer: str | None = None
    success: bool = False
    error: str | None = None
    tool_call_count: int = 0


def is_world_task(task_type: str) -> bool:
    return task_type.startswith("world_")


def replay_task(task: AgentTask | None, completion_text: str, *, answer: str | None = None) -> TrajectoryResult:
    """Replay a completion against the task environment."""
    if task is None or not is_world_task(task.task_type):
        env = ToolEnvironment()
        raw = env.replay_trajectory(completion_text)
        gold = answer if answer is not None else (task.answer if task else "")
        success = answers_match(raw.submitted_answer, gold)
        return TrajectoryResult(
            steps=raw.steps,
            submitted_answer=raw.submitted_answer,
            success=success,
            error=raw.error,
            tool_call_count=raw.tool_call_count,
        )

    world = task.metadata.get("world") if task.metadata else None
    if not world:
        return TrajectoryResult(error="missing world metadata")

    engine = WorldEngine.from_config_dict(world)
    raw: WorldTrajectoryResult = engine.replay_trajectory(completion_text)
    return TrajectoryResult(
        steps=raw.steps,
        submitted_answer=raw.submitted_answer,
        success=raw.success,
        error=raw.error,
        tool_call_count=raw.tool_call_count,
    )
