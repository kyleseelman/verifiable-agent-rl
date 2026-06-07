"""Multi-turn agent rollout for GRPO training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from verifiable_agent_rl.envs.tool_env import ToolEnvironment
from verifiable_agent_rl.tasks import TOOLS_SYSTEM_PROMPT, WORLD_SYSTEM_PROMPT, AgentTask, build_user_prompt

if TYPE_CHECKING:
    from trl.trainer.grpo_trainer import GRPOTrainer


def _extract_task_from_prompt(prompt: str) -> str | None:
    for marker in ("Quest: ", "Task: "):
        if marker in prompt:
            return prompt.split(marker, 1)[1].strip()
    return None


def agent_rollout_func(prompts: list[str], trainer: GRPOTrainer) -> dict[str, Any]:
    """
    Custom GRPO rollout: generate a full ReAct trajectory in one completion.

    The model is prompted with system + user messages and generates a multi-step
    tool-use trace. We tokenize prompt/completion separately for policy gradient.
    """
    tokenizer = trainer.processing_class
    model = trainer.model
    device = trainer.accelerator.device
    gen_config = trainer.generation_config

    env = ToolEnvironment()
    max_new_tokens = trainer.max_completion_length

    prompt_ids_list: list[list[int]] = []
    completion_ids_list: list[list[int]] = []
    logprobs_list: list[list[float]] = []
    answers: list[str] = []
    task_questions: list[str] = []

    model.eval()
    with torch.no_grad():
        for prompt_text in prompts:
            # Recover task question from flattened prompt
            question = _extract_task_from_prompt(prompt_text) or prompt_text
            task_questions.append(question)

            messages = [
                {"role": "system", "content": WORLD_SYSTEM_PROMPT},
                {"role": "user", "content": f"Quest: {question}"},
            ]
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompt_enc = tokenizer(prompt_str, return_tensors="pt")
            prompt_enc = {k: v.to(device) for k, v in prompt_enc.items()}
            prompt_len = prompt_enc["input_ids"].shape[1]

            outputs = model.generate(
                **prompt_enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=trainer.temperature,
                top_p=trainer.top_p,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

            generated = outputs.sequences[0, prompt_len:]
            completion_text = tokenizer.decode(generated, skip_special_tokens=True)

            # Compute per-token logprobs from scores
            step_logprobs: list[float] = []
            if outputs.scores:
                for step_idx, score in enumerate(outputs.scores):
                    if step_idx >= len(generated):
                        break
                    token_id = generated[step_idx].item()
                    log_probs = torch.log_softmax(score[0], dim=-1)
                    step_logprobs.append(log_probs[token_id].item())

            prompt_ids_list.append(prompt_enc["input_ids"][0].tolist())
            completion_ids_list.append(generated.tolist())
            logprobs_list.append(step_logprobs)

            # Resolve gold answer from dataset row if available via trainer batch — stored in extra
            answers.append("")

    model.train()
    return {
        "prompt_ids": prompt_ids_list,
        "completion_ids": completion_ids_list,
        "logprobs": logprobs_list,
        "task_question": task_questions,
    }


def build_grpo_dataset(tasks: list[AgentTask]) -> list[dict]:
    """Convert tasks to GRPO-compatible dataset rows."""
    rows = []
    for task in tasks:
        prompt = WORLD_SYSTEM_PROMPT if task.is_world_task() else TOOLS_SYSTEM_PROMPT
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": build_user_prompt(task)},
        ]
        rows.append(
            {
                "prompt": messages,
                "answer": task.answer,
                "task_id": task.id,
                "task_type": task.task_type,
                "metadata": task.metadata or {},
            }
        )
    return rows
