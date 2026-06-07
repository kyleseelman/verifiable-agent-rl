"""SFT warm-start training for tool-using agents."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _bootstrap_from_argv() -> None:
    """Set CUDA_VISIBLE_DEVICES before torch loads when config requests CPU."""
    if "--config" in sys.argv:
        idx = sys.argv.index("--config")
        if idx + 1 < len(sys.argv):
            from verifiable_agent_rl.config import load_config

            cfg = load_config(sys.argv[idx + 1])
            if cfg.get("model", {}).get("device", "auto") == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""


_bootstrap_from_argv()

from verifiable_agent_rl.env_fix import fix_cuda_library_path

fix_cuda_library_path()

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from verifiable_agent_rl.config import load_config
from verifiable_agent_rl.device import model_dtype, resolve_device, use_bf16
from verifiable_agent_rl.visual.callbacks import build_visual_callback


def build_sft_dataset(path: str | Path) -> Dataset:
    import json

    rows = []
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            rows.append({"text": row["text"], "task_id": row.get("task_id", "")})
    return Dataset.from_list(rows)


def train_sft(cfg: dict) -> Path:
    model_name = cfg["model"]["name"]
    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = resolve_device(cfg)
    dtype = model_dtype(cfg, device)
    print(f"Using device: {device} (dtype={dtype})")

    load_kwargs: dict = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "device_map": "cpu" if device == "cpu" else {"": 0},
    }

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    peft_cfg = None
    if cfg.get("lora", {}).get("enabled", True):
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

    train_dataset = build_sft_dataset(cfg["data"]["sft_path"])

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=cfg["training"].get("epochs", 2),
        per_device_train_batch_size=cfg["training"].get("batch_size", 2),
        gradient_accumulation_steps=cfg["training"].get("grad_accum", 4),
        learning_rate=cfg["training"].get("lr", 2e-4),
        logging_steps=cfg["training"].get("logging_steps", 10),
        save_steps=cfg["training"].get("save_steps", 100),
        max_length=cfg["training"].get("max_length", 2048),
        bf16=use_bf16(cfg, device),
        use_cpu=(device == "cpu"),
        report_to=cfg["training"].get("report_to", "none"),
        dataset_text_field="text",
    )

    visual_callback = build_visual_callback(cfg, tokenizer)
    callbacks = [visual_callback] if visual_callback else []

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    return output_dir / "final"


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT warm-start for verifiable agent RL")
    parser.add_argument("--config", type=str, default="configs/sft.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = train_sft(cfg)
    print(f"SFT complete. Model saved to {out}")


if __name__ == "__main__":
    main()
