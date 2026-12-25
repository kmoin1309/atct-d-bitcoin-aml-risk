from dataclasses import dataclass
import networkx as nx


@dataclass(frozen=True)
class GraphSnapshot:
    """One leakage-safe temporal graph observation."""

    timestamp: int
    graph: nx.DiGraph
    label: int | None = None
