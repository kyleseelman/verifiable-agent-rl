"""Evaluation harness for tool-using agents."""

from __future__ import annotations

from verifiable_agent_rl.env_fix import fix_cuda_library_path

fix_cuda_library_path()

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from verifiable_agent_rl.config import load_config
from verifiable_agent_rl.envs.agent_env import replay_task
from verifiable_agent_rl.rewards.verifiable import composite_verifiable_reward, format_reward
from verifiable_agent_rl.tasks import AgentTask, build_chat_messages, load_tasks


@dataclass
class EvalMetrics:
    num_tasks: int
    success_rate: float
    format_score: float
    composite_score: float
    avg_tool_calls: float
    by_type: dict[str, dict[str, float]]


def generate_completion(model, tokenizer, task: AgentTask, max_new_tokens: int = 1024) -> str:
    messages = build_chat_messages(task)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    generated = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def evaluate(cfg: dict) -> EvalMetrics:
    model_path = cfg["model"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=cfg["model"].get("dtype", "bfloat16"),
        trust_remote_code=True,
        device_map="auto",
    )
    model.eval()

    tasks = load_tasks(cfg["data"]["eval_path"])

    successes = 0
    format_scores: list[float] = []
    composite_scores: list[float] = []
    tool_calls: list[int] = []
    by_type: dict[str, list[float]] = {}

    for task in tasks:
        completion = generate_completion(
            model, tokenizer, task, max_new_tokens=cfg["eval"].get("max_new_tokens", 1024)
        )
        result = replay_task(task, completion, answer=task.answer)
        successes += int(result.success)
        tool_calls.append(result.tool_call_count)

        comp_msgs = [[{"role": "assistant", "content": completion}]]
        fmt = format_reward(comp_msgs)[0]
        comp = composite_verifiable_reward(
            comp_msgs,
            answer=[task.answer],
            task_id=[task.id],
            task_type=[task.task_type],
            metadata=[task.metadata or {}],
        )[0]
        format_scores.append(fmt)
        composite_scores.append(comp)
        by_type.setdefault(task.task_type, []).append(float(result.success))

    type_metrics = {
        t: {"success_rate": sum(v) / len(v) if v else 0.0, "count": len(v)} for t, v in by_type.items()
    }

    return EvalMetrics(
        num_tasks=len(tasks),
        success_rate=successes / len(tasks) if tasks else 0.0,
        format_score=sum(format_scores) / len(format_scores) if format_scores else 0.0,
        composite_score=sum(composite_scores) / len(composite_scores) if composite_scores else 0.0,
        avg_tool_calls=sum(tool_calls) / len(tool_calls) if tool_calls else 0.0,
        by_type=type_metrics,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a tool-using agent")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()
    cfg = load_config(args.config)
    metrics = evaluate(cfg)
    print(json.dumps(asdict(metrics), indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(asdict(metrics), indent=2))


if __name__ == "__main__":
    main()
