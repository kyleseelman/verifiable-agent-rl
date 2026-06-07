"""HTML dashboard for visual training progress."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verifiable_agent_rl.visual.eval_runner import VisualEvalResult


def append_metrics(viz_dir: str | Path, result: VisualEvalResult) -> None:
    viz_dir = Path(viz_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = viz_dir / "metrics.jsonl"
    with metrics_path.open("a") as f:
        f.write(json.dumps(asdict(result)) + "\n")


def load_metrics(viz_dir: str | Path) -> list[dict]:
    path = Path(viz_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _plot_learning_curve(metrics: list[dict], out_path: Path) -> None:
    if not metrics:
        return
    steps = [m["step"] for m in metrics]
    rates = [m["success_rate"] * 100 for m in metrics]
    labels = [m["label"] for m in metrics]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, rates, marker="o", linewidth=2, color="#3498db", markersize=8)
    for x, y, lbl in zip(steps, rates, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    ax.set_title("Agent performance over training")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def rebuild_dashboard(viz_dir: str | Path) -> Path:
    viz_dir = Path(viz_dir)
    metrics = load_metrics(viz_dir)
    chart_path = viz_dir / "learning_curve.png"
    _plot_learning_curve(metrics, chart_path)

    # Build rollout cards grouped by step
    rollout_sections = []
    for entry in reversed(metrics):
        step = entry["step"]
        label = entry["label"]
        rate = entry["success_rate"]
        cards = []
        for r in entry.get("rollouts", []):
            status = "success" if r["success"] else "fail"
            gif_rel = r["gif_path"]
            cards.append(
                f"""
                <div class="card {status}">
                  <h4>{r['task_id']} <span class="badge">{r['task_type']}</span></h4>
                  <img src="{gif_rel}" alt="{r['task_id']}" loading="lazy"/>
                  <p>{status.upper()} · {r['tool_calls']} steps</p>
                </div>"""
            )
        rollout_sections.append(
            f"""
            <section class="step-section">
              <h3>Step {step} — {label} <span class="rate">{rate:.0%} success</span></h3>
              <div class="grid">{''.join(cards)}</div>
            </section>"""
        )

    chart_tag = f'<img src="learning_curve.png" alt="learning curve" class="chart"/>' if chart_path.exists() else ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Agent Training Dashboard</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 0; background: #1a1a2e; color: #eee; }}
    header {{ padding: 1.5rem 2rem; background: #16213e; border-bottom: 2px solid #3498db; }}
    h1 {{ margin: 0; font-size: 1.5rem; }}
    .subtitle {{ color: #95a5a6; margin-top: 0.3rem; }}
    main {{ padding: 1.5rem 2rem; max-width: 1400px; margin: 0 auto; }}
    .chart {{ width: 100%; max-width: 800px; border-radius: 8px; margin-bottom: 2rem; }}
    .step-section {{ margin-bottom: 2.5rem; }}
    .step-section h3 {{ border-left: 4px solid #3498db; padding-left: 0.75rem; }}
    .rate {{ color: #2ecc71; font-size: 0.9rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 1rem; }}
    .card {{ background: #16213e; border-radius: 8px; padding: 0.75rem; border: 1px solid #2c3e50; }}
    .card.success {{ border-color: #27ae60; }}
    .card.fail {{ border-color: #e74c3c; }}
    .card img {{ width: 100%; border-radius: 4px; image-rendering: pixelated; }}
    .card h4 {{ margin: 0 0 0.5rem; font-size: 0.85rem; }}
    .badge {{ background: #3498db33; color: #3498db; padding: 0.1rem 0.4rem; border-radius: 4px; font-size: 0.7rem; }}
    .card p {{ margin: 0.4rem 0 0; font-size: 0.75rem; color: #95a5a6; }}
  </style>
</head>
<body>
  <header>
    <h1>Verifiable Agent RL — Training Dashboard</h1>
    <p class="subtitle">Visual replay of agent rollouts at each checkpoint · {len(metrics)} snapshots</p>
  </header>
  <main>
    {chart_tag}
    {''.join(rollout_sections) if rollout_sections else '<p>No rollouts recorded yet.</p>'}
  </main>
</body>
</html>"""

    dash_path = viz_dir / "dashboard.html"
    dash_path.write_text(html)
    return dash_path
