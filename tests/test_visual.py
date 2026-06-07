"""Visual replay tests."""

from pathlib import Path

from verifiable_agent_rl.envs.world.engine import WorldConfig, WorldEngine
from verifiable_agent_rl.envs.world.generator import generate_world_tasks
from verifiable_agent_rl.envs.world.solver import build_expert_trajectory
from verifiable_agent_rl.visual.dashboard import append_metrics, rebuild_dashboard
from verifiable_agent_rl.visual.eval_runner import VisualEvalResult, TaskRolloutResult
from verifiable_agent_rl.visual.renderer import save_gif, save_png
from verifiable_agent_rl.visual.replay import replay_to_frames
from verifiable_agent_rl.visual.snapshot import WorldSnapshot


def test_render_and_gif(tmp_path: Path):
    train, _ = generate_world_tasks(n_train=1, n_eval=0, seed=42)
    task = train[0]
    config = WorldConfig.from_dict(task.metadata["world"])
    demo = build_expert_trajectory(config)

    engine = WorldEngine(config)
    result, frames = replay_to_frames(demo, engine)
    assert result.success
    assert len(frames) >= 2

    gif_path = save_gif(frames, tmp_path / "test.gif")
    assert gif_path.exists()
    assert gif_path.stat().st_size > 0

    png_path = save_png(WorldSnapshot.from_engine(engine), tmp_path / "test.png", success=True)
    assert png_path.exists()


def test_dashboard_build(tmp_path: Path):
    result = VisualEvalResult(
        step=0,
        label="test",
        success_rate=1.0,
        num_tasks=1,
        rollouts=[
            TaskRolloutResult(
                task_id="world_collect_0000",
                task_type="world_collect",
                success=True,
                tool_calls=3,
                gif_path="step_00000_test/world_collect_0000.gif",
                png_path="step_00000_test/world_collect_0000.png",
            )
        ],
    )
    append_metrics(tmp_path, result)
    dash = rebuild_dashboard(tmp_path)
    assert dash.exists()
    assert "learning_curve" in dash.read_text() or "Training Dashboard" in dash.read_text()
