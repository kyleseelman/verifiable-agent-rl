"""Matplotlib renderer for the grid-world."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure
from PIL import Image

from verifiable_agent_rl.visual.snapshot import VisualFrame, WorldSnapshot

# Cell colors
COLORS = {
    "floor": "#e8e8e8",
    "wall": "#2d3436",
    "door_closed": "#8b4513",
    "door_open": "#deb887",
    "item": "#f1c40f",
    "npc": "#9b59b6",
    "player": "#3498db",
    "player_glow": "#85c1e9",
    "grid_line": "#bdc3c7",
    "success": "#27ae60",
    "fail": "#e74c3c",
}

ITEM_LABELS = {
    "emerald": "Em",
    "sapphire": "Sa",
    "ruby": "Ru",
    "topaz": "To",
    "brass_key": "Ky",
    "gold_coin": "$",
    "ancient_relic": "Rl",
    "altar_marker": "Alt",
}


def _cell_content(snapshot: WorldSnapshot, x: int, y: int) -> tuple[str, str]:
    pos = (x, y)
    walls = {tuple(w) for w in snapshot.config.walls}
    if pos in walls:
        return "wall", COLORS["wall"]

    for door_id, spec in snapshot.config.doors.items():
        if tuple(spec["pos"]) == pos:
            if door_id in snapshot.open_doors:
                return "door_open", COLORS["door_open"]
            return "door_closed", COLORS["door_closed"]

    for name, coords in snapshot.config.items.items():
        if name not in snapshot.removed_items and tuple(coords) == pos:
            return f"item:{name}", COLORS["item"]

    for npc_id, spec in snapshot.config.npcs.items():
        if tuple(spec["pos"]) == pos:
            return f"npc:{spec['name']}", COLORS["npc"]

    return "floor", COLORS["floor"]


def render_frame(
    snapshot: WorldSnapshot,
    *,
    caption: str = "",
    success: bool | None = None,
    trail: list[tuple[int, int]] | None = None,
    dpi: int = 100,
) -> Figure:
    """Render a single frame of the grid world."""
    w, h = snapshot.config.width, snapshot.config.height
    fig, ax = plt.subplots(figsize=(max(5, w * 0.9), max(4.5, h * 0.85 + 1.2)), dpi=dpi)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    if trail:
        for i, (tx, ty) in enumerate(trail[:-1]):
            alpha = 0.15 + 0.35 * (i / max(len(trail) - 1, 1))
            ax.add_patch(
                patches.Rectangle(
                    (tx - 0.5, ty - 0.5), 1, 1, facecolor=COLORS["player_glow"], alpha=alpha, edgecolor="none"
                )
            )

    for y in range(h):
        for x in range(w):
            kind, color = _cell_content(snapshot, x, y)
            ax.add_patch(
                patches.Rectangle(
                    (x - 0.5, y - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor=COLORS["grid_line"],
                    linewidth=0.8,
                )
            )
            if kind.startswith("item:"):
                name = kind.split(":", 1)[1]
                ax.text(x, y, ITEM_LABELS.get(name, "*"), ha="center", va="center", fontsize=9, fontweight="bold")
            elif kind.startswith("npc:"):
                ax.text(x, y, "N", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
            elif kind == "door_closed":
                ax.text(x, y, "+", ha="center", va="center", fontsize=14, fontweight="bold", color="white")
            elif kind == "door_open":
                ax.text(x, y, "/", ha="center", va="center", fontsize=14, color="#654321")

    px, py = snapshot.player
    ax.add_patch(patches.Circle((px, py), 0.32, facecolor=COLORS["player"], edgecolor="white", linewidth=2, zorder=10))
    ax.text(px, py, "A", ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=11)

    quest = snapshot.config.quest
    title = f"Quest ({quest.quest_type}): {quest.question[:70]}{'…' if len(quest.question) > 70 else ''}"
    ax.set_title(title, fontsize=9, loc="left", pad=8)

    inv = ", ".join(snapshot.inventory) if snapshot.inventory else "(empty)"
    status_color = COLORS["grid_line"]
    if success is True:
        status_color = COLORS["success"]
    elif success is False:
        status_color = COLORS["fail"]
    status = ""
    if success is True:
        status = "  ✓ SUCCESS"
    elif success is False:
        status = "  ✗ FAILED"

    fig.text(
        0.02,
        0.02,
        f"Pos: ({px},{py})  |  Inventory: {inv}{status}",
        fontsize=8,
        color=status_color if success is not None else "black",
    )
    if caption:
        fig.text(0.02, 0.07, caption[:120], fontsize=8, style="italic", wrap=True)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    return fig


def figure_to_image(fig: Figure) -> Image.Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE)


def save_gif(frames: list[VisualFrame] | list[Image.Image], path: str | Path, *, duration_ms: int = 900) -> Path:
    """Save visual frames as an animated GIF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    images: list[Image.Image] = []
    trail: list[tuple[int, int]] = []
    for item in frames:
        if isinstance(item, VisualFrame):
            trail.append(item.snapshot.player)
            fig = render_frame(item.snapshot, caption=item.caption, trail=list(trail))
            images.append(figure_to_image(fig))
        else:
            images.append(item)

    if not images:
        raise ValueError("no frames to save")

    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return path


def save_png(snapshot: WorldSnapshot, path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = render_frame(snapshot, **kwargs)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    return path
