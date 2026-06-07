"""Serializable world state for visualization."""

from __future__ import annotations

from dataclasses import dataclass, field

from verifiable_agent_rl.envs.world.engine import WorldConfig, WorldEngine, WorldState


@dataclass
class WorldSnapshot:
    config: WorldConfig
    player: tuple[int, int]
    inventory: list[str] = field(default_factory=list)
    open_doors: set[str] = field(default_factory=set)
    removed_items: set[str] = field(default_factory=set)
    talked_npcs: set[str] = field(default_factory=set)

    @classmethod
    def from_engine(cls, engine: WorldEngine) -> WorldSnapshot:
        s = engine.state
        return cls(
            config=engine.config,
            player=s.player,
            inventory=list(s.inventory),
            open_doors=set(s.open_doors),
            removed_items=set(s.removed_items),
            talked_npcs=set(s.talked_npcs),
        )

    def to_engine(self) -> WorldEngine:
        engine = WorldEngine(self.config)
        engine.state = WorldState(
            config=self.config,
            player=self.player,
            inventory=list(self.inventory),
            open_doors=set(self.open_doors),
            removed_items=set(self.removed_items),
            talked_npcs=set(self.talked_npcs),
        )
        return engine


@dataclass
class VisualFrame:
    snapshot: WorldSnapshot
    step: int
    action: str | None = None
    action_input: dict | None = None
    observation: str | None = None
    caption: str = ""
