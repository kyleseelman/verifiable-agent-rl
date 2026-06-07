"""Run model on tasks and produce visual rollouts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from verifiable_agent_rl.envs.world.engine import WorldEngine
from verifiable_agent_rl.tasks import AgentTask, build_chat_messages, load_tasks
from verifiable_agent_rl.visual.renderer import save_gif, save_png
from verifiable_agent_rl.visual.replay import replay_to_frames
from verifiable_agent_rl.visual.snapshot import WorldSnapshot

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass
class TaskRolloutResult:
    task_id: str
    task_type: str
    success: bool
    tool_calls: int
    gif_path: str
    png_path: str
    error: str | None = None


@dataclass
class VisualEvalResult:
    step: int
    label: str
    success_rate: float
    num_tasks: int
    rollouts: list[TaskRolloutResult]


def generate_completion(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    task: AgentTask,
    max_new_tokens: int = 1024,
) -> str:
    import torch

    messages = build_chat_messages(task)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    finally:
        if was_training:
            model.train()

    generated = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_visual_eval(
    model: Any,
    tokenizer: Any,
    tasks: list[AgentTask],
    output_dir: str | Path,
    *,
    step: int = 0,
    label: str = "eval",
    max_new_tokens: int = 1024,
) -> VisualEvalResult:
    """Run agent on tasks, save GIF/PNG replays, return metrics."""
    output_dir = Path(output_dir) / f"step_{step:05d}_{label}"
    output_dir.mkdir(parents=True, exist_ok=True)

    rollouts: list[TaskRolloutResult] = []
    for task in tasks:
        if not task.is_world_task():
            continue

        completion = generate_completion(model, tokenizer, task, max_new_tokens=max_new_tokens)
        engine = WorldEngine.from_config_dict(task.metadata["world"])
        result, frames = replay_to_frames(completion, engine)

        gif_path = output_dir / f"{task.id}.gif"
        png_path = output_dir / f"{task.id}.png"
        save_gif(frames, gif_path)
        save_png(
            WorldSnapshot.from_engine(engine),
            png_path,
            caption=f"Final — {'SUCCESS' if result.success else 'FAIL'}",
            success=result.success,
            trail=[f.snapshot.player for f in frames],
        )

        viz_root = output_dir.parent
        rollouts.append(
            TaskRolloutResult(
                task_id=task.id,
                task_type=task.task_type,
                success=result.success,
                tool_calls=result.tool_call_count,
                gif_path=str(gif_path.relative_to(viz_root)),
                png_path=str(png_path.relative_to(viz_root)),
                error=result.error,
            )
        )

    success_rate = sum(r.success for r in rollouts) / len(rollouts) if rollouts else 0.0
    eval_result = VisualEvalResult(
        step=step,
        label=label,
        success_rate=success_rate,
        num_tasks=len(rollouts),
        rollouts=rollouts,
    )

    with (output_dir / "result.json").open("w") as f:
        json.dump(asdict(eval_result), f, indent=2)

    return eval_result


def load_eval_tasks(path: str | Path, num_tasks: int = 4, seed: int = 0) -> list[AgentTask]:
    tasks = [t for t in load_tasks(path) if t.is_world_task()]
    if len(tasks) <= num_tasks:
        return tasks
    rng = __import__("random").Random(seed)
    return rng.sample(tasks, num_tasks)
