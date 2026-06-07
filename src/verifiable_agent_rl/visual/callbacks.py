"""Training callbacks for periodic visual evaluation."""

from __future__ import annotations

from verifiable_agent_rl.env_fix import fix_cuda_library_path

fix_cuda_library_path()

import json
from pathlib import Path

from transformers import TrainerCallback

from verifiable_agent_rl.tasks import AgentTask
from verifiable_agent_rl.visual.dashboard import append_metrics, rebuild_dashboard
from verifiable_agent_rl.visual.eval_runner import load_eval_tasks, run_visual_eval


class VisualEvalCallback(TrainerCallback):
    """Run visual rollouts on fixed eval tasks at training checkpoints."""

    def __init__(
        self,
        tokenizer,
        eval_tasks: list[AgentTask],
        viz_dir: str | Path,
        *,
        max_new_tokens: int = 1024,
        run_on_start: bool = True,
    ):
        self.tokenizer = tokenizer
        self.eval_tasks = eval_tasks
        self.viz_dir = Path(viz_dir)
        self.max_new_tokens = max_new_tokens
        self.run_on_start = run_on_start
        self.viz_dir.mkdir(parents=True, exist_ok=True)
        self._ran_start = False

    def _maybe_run(self, model, step: int, label: str, state) -> None:
        if not state.is_world_process_zero:
            return
        try:
            from accelerate.utils import unwrap_model

            model = unwrap_model(model)
        except Exception:
            pass
        result = run_visual_eval(
                model,
                self.tokenizer,
                self.eval_tasks,
                self.viz_dir,
                step=step,
                label=label,
                max_new_tokens=self.max_new_tokens,
            )
        append_metrics(self.viz_dir, result)
        rebuild_dashboard(self.viz_dir)
        print(
            f"[visual] step {step} ({label}): "
            f"success={result.success_rate:.0%} on {result.num_tasks} tasks → {self.viz_dir / 'dashboard.html'}"
        )

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.run_on_start and not self._ran_start:
            self._ran_start = True
            self._maybe_run(model, step=0, label="start", state=state)

    def on_save(self, args, state, control, model=None, **kwargs):
        self._maybe_run(model, step=state.global_step, label="checkpoint", state=state)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        self._maybe_run(model, step=state.global_step, label="final", state=state)


def build_visual_callback(cfg: dict, tokenizer) -> VisualEvalCallback | None:
    visual_cfg = cfg.get("visual", {})
    if not visual_cfg.get("enabled", False):
        return None

    eval_path = visual_cfg.get("eval_path") or cfg.get("data", {}).get("eval_path", "data/tasks/eval.jsonl")
    tasks = load_eval_tasks(
        eval_path,
        num_tasks=visual_cfg.get("num_tasks", 4),
        seed=visual_cfg.get("seed", 0),
    )
    viz_dir = visual_cfg.get("dir") or str(Path(cfg.get("training", {}).get("output_dir", "outputs")) / "viz")
    return VisualEvalCallback(
        tokenizer=tokenizer,
        eval_tasks=tasks,
        viz_dir=viz_dir,
        max_new_tokens=visual_cfg.get("max_new_tokens", 1024),
        run_on_start=visual_cfg.get("run_on_start", True),
    )
