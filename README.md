# Verifiable Agent RL

Post-training pipeline for tool-using LLM agents: **SFT warm-start → GRPO** with verifiable rewards.

The default task domain is a **procedural grid-world game** — the agent explores a map, collects items, unlocks doors, talks to NPCs, and completes multi-step quests. Training can record **animated GIF replays** and an HTML dashboard at each checkpoint.

## Requirements

- Python 3.10+
- PyTorch, transformers, trl, peft, accelerate (pre-installed in the Cursor GPU workspace)
- CUDA GPU recommended; **CPU fallback supported** (`device: cpu` in config)

## Setup

```bash
git clone https://github.com/kyleseelman/verifiable-agent-rl.git
cd verifiable-agent-rl
uv venv --seed --system-site-packages
source .venv/bin/activate
uv pip install -e ".[dev]"
uv pip install "huggingface-hub>=0.34,<1.0"  # if transformers complains about hub version
```

## Quick demo (CPU-friendly)

Small model, short run, visual dashboard at the end:

```bash
python -m verifiable_agent_rl.data.generate --mode world --out-dir data/tasks --n-train 8 --n-eval 4
python -m verifiable_agent_rl.training.sft --config configs/demo_sft.yaml
```

Open `outputs/demo_sft/viz/dashboard.html` after training.

Expert solver replays (no model needed):

```bash
python -m verifiable_agent_rl.visual.cli task \
  --task-id world_collect_0000 \
  --eval-path data/tasks/train.jsonl \
  --output outputs/demo.gif
```

## Generate tasks

**Grid-world quests (default):**

```bash
python -m verifiable_agent_rl.data.generate --mode world --out-dir data/tasks
```

**Simple tool tasks (calculator / python / lookup):**

```bash
python -m verifiable_agent_rl.data.generate --mode tools --out-dir data/tasks
```

World quest types:

| Type | Description |
|------|-------------|
| `world_collect` | Find and pick up a gem |
| `world_unlock` | Find key → open door → collect treasure |
| `world_reach` | Navigate to a marker, submit coordinates |
| `world_riddle` | Talk to NPC, follow clue, collect relic |

## Run tests

```bash
pytest tests/ -v
```

## Train

### 1. SFT warm-start

```bash
python -m verifiable_agent_rl.training.sft --config configs/sft.yaml
```

Checkpoint: `outputs/sft/final` · Dashboard: `outputs/sft/viz/dashboard.html`

### 2. GRPO post-training

```bash
python -m verifiable_agent_rl.training.grpo --config configs/grpo.yaml
```

Checkpoint: `outputs/grpo/final` · Dashboard: `outputs/grpo/viz/dashboard.html`

Set `visual.enabled: false` in configs to skip GIF generation during training.

## Device selection

In any config under `model:`:

```yaml
device: auto   # use GPU if available, else CPU (default)
device: cuda   # force GPU
device: cpu    # force CPU (sets CUDA_VISIBLE_DEVICES="" before torch loads)
```

Use `configs/demo_sft.yaml` for a fast CPU demo with Qwen2.5-0.5B.

## Visual tools

```bash
# Single quest replay (expert solver)
python -m verifiable_agent_rl.visual.cli task \
  --task-id world_collect_0000 \
  --eval-path data/tasks/eval.jsonl \
  --output outputs/replay.gif

# Replay with trained checkpoint
python -m verifiable_agent_rl.visual.cli task \
  --task-id world_unlock_1001 \
  --model outputs/grpo/final \
  --output outputs/replay.gif

# Batch visual eval + dashboard
python -m verifiable_agent_rl.visual.cli eval \
  --model outputs/grpo/final \
  --viz-dir outputs/viz/manual
```

## Evaluate (metrics)

```bash
python -m verifiable_agent_rl.eval.harness --config configs/eval.yaml
```

## Configuration

| File | Purpose |
|------|---------|
| `configs/demo_sft.yaml` | Fast CPU demo (0.5B, 8 tasks) |
| `configs/sft.yaml` | Full SFT (3B + LoRA) |
| `configs/grpo.yaml` | GRPO post-training |
| `configs/eval.yaml` | Evaluation harness |

Default full-training model: `Qwen/Qwen2.5-3B-Instruct` with LoRA.

## Reward function

```
R = 0.7 × task_success + 0.2 × format + 0.1 × efficiency
```

World tasks require both the correct submitted answer **and** quest completion (item collected, door opened, etc.).

## Troubleshooting

**`CUBLAS_STATUS_INVALID_VALUE` on GPU**

Some container images set `LD_LIBRARY_PATH` to system CUDA libs that conflict with PyTorch's bundled cuBLAS. Training scripts call `env_fix.py` to unset this automatically. If problems persist, use `device: cpu` or run with:

```bash
CUDA_VISIBLE_DEVICES="" python -m verifiable_agent_rl.training.sft --config configs/demo_sft.yaml
```

## Project layout

```
configs/           Training YAML configs
data/tasks/        Generated quest datasets
src/verifiable_agent_rl/
  envs/world/      Grid-world game engine
  visual/          GIF renderer + training dashboard
  training/        SFT and GRPO entrypoints
  rewards/         Verifiable reward functions
tests/
outputs/           Checkpoints and dashboards (gitignored)
```

## License

MIT
