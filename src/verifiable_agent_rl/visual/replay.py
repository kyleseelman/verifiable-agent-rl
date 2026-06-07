"""Replay trajectories with visual frame capture."""

from __future__ import annotations

from verifiable_agent_rl.envs.world.engine import WorldEngine, WorldStep, WorldTrajectoryResult
from verifiable_agent_rl.rollouts.parser import parse_react_completion
from verifiable_agent_rl.visual.snapshot import VisualFrame, WorldSnapshot


def replay_to_frames(completion_text: str, engine: WorldEngine) -> tuple[WorldTrajectoryResult, list[VisualFrame]]:
    """Replay a completion and capture a visual frame after each action."""
    parsed = parse_react_completion(completion_text)
    result = WorldTrajectoryResult()
    frames: list[VisualFrame] = []

    frames.append(
        VisualFrame(
            snapshot=WorldSnapshot.from_engine(engine),
            step=0,
            caption="Start",
        )
    )

    if parsed.error:
        result.error = parsed.error
        return result, frames

    submitted = None
    for i, step in enumerate(parsed.steps, start=1):
        action_label = step.action
        if step.action_input:
            action_label += f" {step.action_input}"

        observation, terminal = engine.run_tool(step.action, step.action_input)
        result.steps.append(
            WorldStep(
                thought=step.thought,
                action=step.action,
                action_input=step.action_input,
                observation=observation,
            )
        )
        result.tool_call_count += 1

        obs_short = observation.replace("\n", " ")[:80]
        frames.append(
            VisualFrame(
                snapshot=WorldSnapshot.from_engine(engine),
                step=i,
                action=step.action,
                action_input=step.action_input,
                observation=observation,
                caption=f"Step {i}: {action_label} → {obs_short}",
            )
        )

        if terminal:
            submitted = step.action_input.get("answer") or step.action_input.get("input")
            break
        if result.tool_call_count >= engine.MAX_STEPS:
            result.error = "max steps exceeded"
            break

    result.submitted_answer = str(submitted) if submitted is not None else None
    if result.submitted_answer is not None:
        result.success = engine.quest_satisfied(result.submitted_answer)

    # Final frame with success/fail overlay on last snapshot
    if frames:
        last = frames[-1]
        frames[-1] = VisualFrame(
            snapshot=last.snapshot,
            step=last.step,
            action=last.action,
            action_input=last.action_input,
            observation=last.observation,
            caption=f"{last.caption} [{'SUCCESS' if result.success else 'FAIL'}]",
        )

    return result, frames


def frames_with_outcome(frames: list[VisualFrame], success: bool) -> list[VisualFrame]:
    """Re-render last frame caption with outcome (GIF saved separately with outcome banner)."""
    if not frames:
        return frames
    out = list(frames)
    last = out[-1]
    out[-1] = VisualFrame(
        snapshot=last.snapshot,
        step=last.step,
        action=last.action,
        action_input=last.action_input,
        observation=last.observation,
        caption=last.caption,
    )
    return out
