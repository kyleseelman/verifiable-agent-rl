"""Generate training tasks and SFT demonstration trajectories."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from verifiable_agent_rl.envs.sandbox import evaluate_expression, execute_python
from verifiable_agent_rl.envs.tool_env import KNOWLEDGE_BASE
from verifiable_agent_rl.envs.world.generator import generate_world_tasks
from verifiable_agent_rl.envs.world.solver import build_expert_trajectory
from verifiable_agent_rl.envs.world.engine import WorldConfig
from verifiable_agent_rl.tasks import (
    TOOLS_SYSTEM_PROMPT,
    WORLD_SYSTEM_PROMPT,
    AgentTask,
    build_user_prompt,
    save_tasks,
    system_prompt_for_mode,
)


def _calc_task(rng: random.Random, idx: int) -> AgentTask:
    a, b, c = rng.randint(10, 99), rng.randint(10, 99), rng.randint(2, 20)
    expr = f"({a} * {b} + {a}) / {c}"
    answer = evaluate_expression(expr)
    return AgentTask(
        id=f"calc_{idx:04d}",
        question=f"Compute ({a} × {b} + {a}) ÷ {c}. Give the numeric result.",
        answer=answer,
        task_type="calculator",
        metadata={"expression": expr},
    )


def _python_task(rng: random.Random, idx: int) -> AgentTask:
    n = rng.randint(8, 15)
    code = f"n = {n}\na, b = 0, 1\nfor _ in range(n):\n    a, b = b, a + b\nprint(a)"
    answer = execute_python(code).strip()
    return AgentTask(
        id=f"py_{idx:04d}",
        question=f"What is the {n}th Fibonacci number? (F(0)=0, F(1)=1)",
        answer=answer,
        task_type="python",
        metadata={"code": code},
    )


def _lookup_task(rng: random.Random, idx: int) -> AgentTask:
    key = rng.choice(list(KNOWLEDGE_BASE.keys()))
    templates = {
        "gold_atomic_number": "What is the atomic number of gold?",
        "carbon_atomic_number": "What is the atomic number of carbon?",
        "capital_france": "What is the capital of France?",
        "capital_japan": "What is the capital of Japan?",
        "python_creator": "Who created the Python programming language?",
        "transformer_paper_year": "In what year was the Transformer architecture paper published?",
        "speed_of_light_m_s": "What is the speed of light in meters per second?",
        "largest_planet": "What is the largest planet in our solar system?",
    }
    question = templates.get(key, f"Look up: {key.replace('_', ' ')}")
    return AgentTask(
        id=f"lookup_{idx:04d}",
        question=question,
        answer=KNOWLEDGE_BASE[key],
        task_type="lookup",
        metadata={"key": key},
    )


def _multi_step_task(rng: random.Random, idx: int) -> AgentTask:
    a, b = rng.randint(5, 30), rng.randint(5, 30)
    expr = f"{a} + {b}"
    mid = evaluate_expression(expr)
    final = evaluate_expression(f"{mid} * 2")
    return AgentTask(
        id=f"multi_{idx:04d}",
        question=f"First add {a} and {b}, then multiply that sum by 2. What is the final result?",
        answer=final,
        task_type="multi_step",
        metadata={"steps": [expr, f"{mid} * 2"]},
    )


TOOL_GENERATORS = [_calc_task, _python_task, _lookup_task, _multi_step_task]


def generate_tool_tasks(n_train: int = 120, n_eval: int = 30, seed: int = 42) -> tuple[list[AgentTask], list[AgentTask]]:
    rng = random.Random(seed)
    train, eval_tasks = [], []
    for i in range(n_train):
        train.append(TOOL_GENERATORS[i % len(TOOL_GENERATORS)](rng, i))
    for i in range(n_eval):
        eval_tasks.append(TOOL_GENERATORS[(i + 1) % len(TOOL_GENERATORS)](rng, 1000 + i))
    return train, eval_tasks


def _demo_for_tool_task(task: AgentTask) -> str:
    lines: list[str] = []
    meta = task.metadata or {}

    if task.task_type == "calculator":
        expr = meta["expression"]
        result = evaluate_expression(expr)
        lines.extend(
            [
                f"Thought: I need to evaluate the expression ({expr}).",
                "Action: calculator",
                f'Action Input: {{"expression": "{expr}"}}',
                f"Observation: {result}",
                f"Thought: The result is {result}. I'll submit it.",
                "Action: submit",
                f'Action Input: {{"answer": "{result}"}}',
            ]
        )
    elif task.task_type == "python":
        raw_code = meta["code"]
        result = execute_python(raw_code).strip()
        code_json = json.dumps({"code": raw_code})
        lines.extend(
            [
                "Thought: I'll compute the Fibonacci number with a short Python loop.",
                "Action: python",
                f"Action Input: {code_json}",
                f"Observation: {result}",
                f"Thought: The answer is {result}.",
                "Action: submit",
                f'Action Input: {{"answer": "{result}"}}',
            ]
        )
    elif task.task_type == "lookup":
        key = meta["key"]
        val = KNOWLEDGE_BASE[key]
        lines.extend(
            [
                f"Thought: This is a factual lookup. I'll query the knowledge base for '{key}'.",
                "Action: lookup",
                f'Action Input: {{"key": "{key}"}}',
                f"Observation: {val}",
                f"Thought: The answer is {val}.",
                "Action: submit",
                f'Action Input: {{"answer": "{val}"}}',
            ]
        )
    elif task.task_type == "multi_step":
        prev = None
        for i, expr in enumerate(meta["steps"]):
            result = evaluate_expression(expr)
            if i == 0:
                lines.extend(
                    [
                        f"Thought: First I compute {expr}.",
                        "Action: calculator",
                        f'Action Input: {{"expression": "{expr}"}}',
                        f"Observation: {result}",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"Thought: Now compute {expr}.",
                        "Action: calculator",
                        f'Action Input: {{"expression": "{expr}"}}',
                        f"Observation: {result}",
                    ]
                )
            prev = result
        lines.extend(
            [
                f"Thought: Final answer is {prev}.",
                "Action: submit",
                f'Action Input: {{"answer": "{prev}"}}',
            ]
        )
    return "\n".join(lines)


def _demo_for_task(task: AgentTask) -> str:
    if task.is_world_task():
        config = WorldConfig.from_dict(task.metadata["world"])
        return build_expert_trajectory(config)
    return _demo_for_tool_task(task)


def build_sft_records(tasks: list[AgentTask], mode: str) -> list[dict]:
    records = []
    for task in tasks:
        demo = _demo_for_task(task)
        prompt = WORLD_SYSTEM_PROMPT if task.is_world_task() else system_prompt_for_mode(mode)
        user = build_user_prompt(task)
        text = (
            f"<|im_start|>system\n{prompt}\n"
            f"<|im_start|>user\n{user}\n"
            f"<|im_start|>assistant\n{demo}"
        )
        records.append({"task_id": task.id, "text": text})
    return records


def generate_tasks(
    mode: str = "world",
    n_train: int = 120,
    n_eval: int = 30,
    seed: int = 42,
) -> tuple[list[AgentTask], list[AgentTask]]:
    if mode == "world":
        return generate_world_tasks(n_train, n_eval, seed)
    return generate_tool_tasks(n_train, n_eval, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tasks and SFT demos")
    parser.add_argument("--out-dir", type=str, default="data/tasks")
    parser.add_argument("--mode", choices=["world", "tools"], default="world")
    parser.add_argument("--n-train", type=int, default=120)
    parser.add_argument("--n-eval", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train, eval_tasks = generate_tasks(args.mode, args.n_train, args.n_eval, args.seed)
    save_tasks(out_dir / "train.jsonl", train)
    save_tasks(out_dir / "eval.jsonl", eval_tasks)

    sft_records = build_sft_records(train, args.mode)
    with (out_dir / "sft_demos.jsonl").open("w") as f:
        for rec in sft_records:
            f.write(json.dumps(rec) + "\n")

    print(
        f"Wrote {len(train)} train, {len(eval_tasks)} eval, {len(sft_records)} SFT demos "
        f"({args.mode} mode) to {out_dir}"
    )


if __name__ == "__main__":
    main()
