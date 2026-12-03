"""Framework-free loader for BioCirV landing page content and live KPI stats."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

CONTENT_PATH = Path(__file__).with_name("landing_content.yaml")


def load_landing_content(path: Path = CONTENT_PATH) -> dict[str, Any]:
    """Load themes, guided tour steps, and starter questions from YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


def landing_stats(
    status_data: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None = None,
) -> list[tuple[str, int]]:
    """Compute live landing KPIs from API status and graph snapshot without hardcoded counts."""
    items: list[tuple[str, int]] = []
    if status_data:
        docs = int(status_data.get("documents") or 0)
        chunks = int(status_data.get("chunks") or 0)
        ents = int(status_data.get("entities") or 0)
        comms = int(status_data.get("communities") or 0)
        if docs:
            items.append(("Documents", docs))
        if chunks:
            items.append(("Indexed Passages", chunks))
        if ents:
            items.append(("Knowledge Graph Entities", ents))
        if comms:
            items.append(("Thematic Communities", comms))
        return items

    if snapshot and isinstance(snapshot.get("stats"), list) and len(snapshot["stats"]) >= 3:
        stats = snapshot["stats"]
        items.append(("Knowledge Graph Entities", int(stats[0])))
        items.append(("Graph Relationships", int(stats[1])))
        items.append(("Thematic Communities", int(stats[2])))
    return items
