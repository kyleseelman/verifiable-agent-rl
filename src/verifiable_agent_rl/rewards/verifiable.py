"""Verifiable and composite reward functions for GRPO."""

from __future__ import annotations

import json
from typing import Any

from verifiable_agent_rl.envs.agent_env import replay_task
from verifiable_agent_rl.tasks import AgentTask


def _task_from_kwargs(index: int, **kwargs) -> AgentTask | None:
    metadata_raw = kwargs.get("metadata")
    task_type = kwargs.get("task_type")
    task_id = kwargs.get("task_id")
    if metadata_raw is None and task_type is None:
        return None

    if isinstance(metadata_raw, str):
        metadata = json.loads(metadata_raw)
    elif isinstance(metadata_raw, dict):
        metadata = metadata_raw
    else:
        metadata = None

    answer_list = kwargs.get("answer")
    answer = answer_list[index] if isinstance(answer_list, list) else answer_list

    if task_id and task_type and answer is not None:
        question_list = kwargs.get("question") or kwargs.get("prompt")
        question = ""
        if isinstance(question_list, list):
            q = question_list[index]
            if isinstance(q, list) and q:
                question = q[-1].get("content", "")
            else:
                question = str(q)
        return AgentTask(
            id=str(task_id[index] if isinstance(task_id, list) else task_id),
            question=question,
            answer=str(answer),
            task_type=task_type[index] if isinstance(task_type, list) else task_type,
            metadata=metadata[index] if isinstance(metadata, list) else metadata,
        )
    return None


def task_success_reward(
    completions: list[list[dict[str, str]]],
    answer: list[str],
    **kwargs,
) -> list[float]:
    """Binary reward: 1.0 if replayed trajectory completes the task correctly."""
    rewards: list[float] = []
    for i, completion_msgs in enumerate(completions):
        text = completion_msgs[-1]["content"] if completion_msgs else ""
        task = _task_from_kwargs(i, answer=answer, **kwargs)
        result = replay_task(task, text, answer=answer[i] if i < len(answer) else None)
        rewards.append(1.0 if result.success else 0.0)
    return rewards


def format_reward(
    completions: list[list[dict[str, str]]],
    **kwargs,
) -> list[float]:
    """Partial credit for valid ReAct structure and tool usage."""
    from verifiable_agent_rl.rollouts.parser import parse_react_completion

    rewards: list[float] = []
    for completion_msgs in completions:
        text = completion_msgs[-1]["content"] if completion_msgs else ""
        parsed = parse_react_completion(text)
        if parsed.error:
            rewards.append(0.0)
            continue
        score = 0.2
        if any(s.action == "submit" for s in parsed.steps):
            score += 0.3
        if len(parsed.steps) >= 2:
            score += 0.2
        if all(s.thought for s in parsed.steps):
            score += 0.3
        rewards.append(min(score, 1.0))
    return rewards


def efficiency_reward(
    completions: list[list[dict[str, str]]],
    answer: list[str],
    **kwargs,
) -> list[float]:
    """Bonus for solving with fewer tool calls (only when correct)."""
    rewards: list[float] = []
    for i, completion_msgs in enumerate(completions):
        text = completion_msgs[-1]["content"] if completion_msgs else ""
        task = _task_from_kwargs(i, answer=answer, **kwargs)
        result = replay_task(task, text, answer=answer[i] if i < len(answer) else None)
        if not result.success:
            rewards.append(0.0)
            continue
        n = max(result.tool_call_count, 1)
        rewards.append(max(0.5, 1.0 - 0.05 * (n - 1)))
    return rewards


def composite_verifiable_reward(
    completions: list[list[dict[str, str]]],
    answer: list[str],
    *,
    success_weight: float = 0.7,
    format_weight: float = 0.2,
    efficiency_weight: float = 0.1,
    **kwargs,
) -> list[float]:
    """Weighted combination of verifiable rewards."""
    success = task_success_reward(completions, answer, **kwargs)
    fmt = format_reward(completions, **kwargs)
    eff = efficiency_reward(completions, answer, **kwargs)
    return [
        success_weight * s + format_weight * f + efficiency_weight * e
        for s, f, e in zip(success, fmt, eff, strict=True)
    ]
