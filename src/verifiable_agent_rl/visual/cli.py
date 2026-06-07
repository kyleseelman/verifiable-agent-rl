"""CLI to replay a task visually or open the training dashboard."""

from __future__ import annotations

from verifiable_agent_rl.env_fix import fix_cuda_library_path

fix_cuda_library_path()

import argparse
from pathlib import Path

from verifiable_agent_rl.envs.world.engine import WorldConfig, WorldEngine
from verifiable_agent_rl.envs.world.solver import build_expert_trajectory
from verifiable_agent_rl.tasks import load_tasks
from verifiable_agent_rl.visual.dashboard import rebuild_dashboard
from verifiable_agent_rl.visual.replay import replay_to_frames
from verifiable_agent_rl.visual.renderer import save_gif


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual replay and dashboard tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_replay = sub.add_parser("task", help="Replay one task with a model or expert solver")
    p_replay.add_argument("--task-id", type=str, required=True)
    p_replay.add_argument("--eval-path", type=str, default="data/tasks/eval.jsonl")
    p_replay.add_argument("--model", type=str, default=None, help="Model path (default: expert solver demo)")
    p_replay.add_argument("--output", type=str, default="outputs/replay.gif")

    p_dash = sub.add_parser("dashboard", help="Rebuild dashboard HTML from metrics")
    p_dash.add_argument("--viz-dir", type=str, default="outputs/grpo/viz")

    p_eval = sub.add_parser("eval", help="Run visual eval on N tasks")
    p_eval.add_argument("--model", type=str, required=True)
    p_eval.add_argument("--eval-path", type=str, default="data/tasks/eval.jsonl")
    p_eval.add_argument("--viz-dir", type=str, default="outputs/viz/manual")
    p_eval.add_argument("--num-tasks", type=int, default=4)

    args = parser.parse_args()

    if args.cmd == "dashboard":
        path = rebuild_dashboard(args.viz_dir)
        print(f"Dashboard: {path}")
        return

    if args.cmd == "task":
        tasks = {t.id: t for t in load_tasks(args.eval_path)}
        task = tasks.get(args.task_id)
        if not task:
            raise SystemExit(f"task {args.task_id} not found in {args.eval_path}")

        if args.model:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from verifiable_agent_rl.visual.eval_runner import generate_completion

            tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype="bfloat16", trust_remote_code=True, device_map="auto"
            )
            completion = generate_completion(model, tokenizer, task)
        else:
            config = WorldConfig.from_dict(task.metadata["world"])
            completion = build_expert_trajectory(config)

        engine = WorldEngine.from_config_dict(task.metadata["world"])
        result, frames = replay_to_frames(completion, engine)
        out = save_gif(frames, args.output)
        print(f"{'SUCCESS' if result.success else 'FAIL'} → {out}")
        return

    if args.cmd == "eval":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from verifiable_agent_rl.visual.eval_runner import load_eval_tasks, run_visual_eval

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype="bfloat16", trust_remote_code=True, device_map="auto"
        )
        tasks = load_eval_tasks(args.eval_path, num_tasks=args.num_tasks)
        result = run_visual_eval(model, tokenizer, tasks, args.viz_dir, step=0, label="manual")
        rebuild_dashboard(args.viz_dir)
        print(f"Success rate: {result.success_rate:.0%} → {Path(args.viz_dir) / 'dashboard.html'}")


if __name__ == "__main__":
    main()
