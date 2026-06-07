"""GRPO post-training with verifiable rewards."""

from __future__ import annotations

from verifiable_agent_rl.env_fix import fix_cuda_library_path

fix_cuda_library_path()

import argparse
import os
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from verifiable_agent_rl.config import load_config
from verifiable_agent_rl.rewards.verifiable import composite_verifiable_reward, format_reward, task_success_reward
from verifiable_agent_rl.rollouts.agent_loop import build_grpo_dataset
from verifiable_agent_rl.tasks import load_tasks
from verifiable_agent_rl.visual.callbacks import build_visual_callback


def train_grpo(cfg: dict) -> Path:
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

    model_name = cfg["model"]["name"]
    adapter_path = cfg["model"].get("adapter_path")
    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=cfg["model"].get("dtype", "bfloat16"),
        trust_remote_code=True,
        device_map="auto",
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    elif cfg.get("lora", {}).get("enabled", True):
        from peft import get_peft_model

        peft_cfg = LoraConfig(
            r=cfg["lora"].get("r", 16),
            lora_alpha=cfg["lora"].get("alpha", 32),
            lora_dropout=cfg["lora"].get("dropout", 0.05),
            target_modules=cfg["lora"].get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)

    tasks = load_tasks(cfg["data"]["train_path"])
    train_rows = build_grpo_dataset(tasks)
    train_dataset = Dataset.from_list(train_rows)

    reward_mode = cfg["rewards"].get("mode", "composite")
    if reward_mode == "success":
        reward_funcs = [task_success_reward]
    elif reward_mode == "format":
        reward_funcs = [format_reward]
    else:
        reward_funcs = [composite_verifiable_reward]

    grpo_args = GRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=cfg["training"].get("epochs", 1),
        per_device_train_batch_size=cfg["training"].get("batch_size", 1),
        gradient_accumulation_steps=cfg["training"].get("grad_accum", 4),
        num_generations=cfg["training"].get("num_generations", 4),
        max_completion_length=cfg["training"].get("max_completion_length", 512),
        learning_rate=cfg["training"].get("lr", 5e-6),
        logging_steps=cfg["training"].get("logging_steps", 5),
        save_steps=cfg["training"].get("save_steps", 50),
        bf16=cfg["training"].get("bf16", True),
        report_to=cfg["training"].get("report_to", "none"),
        temperature=cfg["training"].get("temperature", 0.8),
        beta=cfg["training"].get("beta", 0.04),
    )

    visual_callback = build_visual_callback(cfg, tokenizer)
    callbacks = [visual_callback] if visual_callback else []

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    trainer.train()
    save_path = output_dir / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO post-training with verifiable agent rewards")
    parser.add_argument("--config", type=str, default="configs/grpo.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = train_grpo(cfg)
    print(f"GRPO complete. Model saved to {out}")


if __name__ == "__main__":
    main()
