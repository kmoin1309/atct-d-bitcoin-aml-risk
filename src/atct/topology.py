"""Global descriptors deliberately less dependent on local message passing."""

from __future__ import annotations

import networkx as nx
import numpy as np


FEATURE_NAMES = (
    "nodes", "edges", "density", "reciprocity", "giant_weak_ratio", "source_ratio",
    "sink_ratio", "core_ratio", "in_degree_gini", "out_degree_gini", "spectral_radius",
    "algebraic_connectivity", "cycle_rank",
)

PILOT_TOPOLOGY_FEATURE_NAMES = ("gscc_ratio", "in_ratio", "out_ratio", "tendril_ratio", *tuple(f"laplacian_bin_{i:02d}" for i in range(50)))
QRD_TOPOLOGY_FEATURE_NAMES = (
    "gscc_ratio", "in_ratio", "out_ratio", "tendril_ratio", "disconnected_ratio",
    *tuple(f"laplacian_bin_{i:02d}" for i in range(50)),
)

# Strictly permutation-invariant DAG structural descriptors (zero vertex-ID dependence).
DAG_INVARIANT_FEATURE_NAMES = (
    "source_ratio",
    "sink_ratio",
    "isolated_ratio",
    "edge_node_ratio",
    "in_degree_std",
    "out_degree_std",
    "in_degree_gini",
    "out_degree_gini",
    "degree_entropy",
    "wcc_ratio",
    "giant_wcc_ratio",
    "dag_longest_path_len",
    "mean_dag_depth",
    "p95_dag_depth",
)


def _gini(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    if not len(values) or values.sum() == 0:
        return 0.0
    index = np.arange(1, len(values) + 1)
    return float((2 * (index * values).sum() / (len(values) * values.sum())) - (len(values) + 1) / len(values))


def bow_tie_ratios(graph: nx.DiGraph) -> tuple[float, float, float, float]:
    """Approximate bow-tie roles around the largest strongly connected core."""
    n = graph.number_of_nodes()
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    scc = max(nx.strongly_connected_components(graph), key=len, default=set())
    reachable_from = set(nx.descendants(graph, next(iter(scc)))) if scc else set()
    reverse = graph.reverse(copy=False)
    reaches_core = set(nx.descendants(reverse, next(iter(scc)))) if scc else set()
    sources = reaches_core - scc
    sinks = reachable_from - scc
    weak = max(nx.weakly_connected_components(graph), key=len, default=set())
    return len(weak) / n, len(sources) / n, len(sinks) / n, len(scc) / n


def pilot_bow_tie_ratios(graph: nx.DiGraph) -> np.ndarray:
    """GSCC/IN/OUT/Tendril membership ratios for a directed snapshot.

    Tendrils are nodes in the GSCC's weakly connected basin that are neither in the core,
    can reach the core, nor are reachable from it. Disconnected components are excluded,
    making the descriptor an explicit systemic rather than graph-size statistic.
    """
    n = graph.number_of_nodes()
    if not n or not graph.number_of_edges():
        return np.zeros(4, dtype=float)
    sccs = sorted(nx.strongly_connected_components(graph), key=lambda c: (len(c), sorted(c)[0] if c else ""))
    core = sccs[-1] if sccs else set()
    if not core:
        return np.zeros(4, dtype=float)
    anchor = sorted(core)[0]
    descendants = nx.descendants(graph, anchor)
    ancestors = nx.descendants(graph.reverse(copy=False), anchor)
    basin_candidates = [component for component in nx.weakly_connected_components(graph) if anchor in component]
    basin = basin_candidates[0] if basin_candidates else set()
    incoming = ancestors - core
    outgoing = descendants - core
    tendrils = basin - core - incoming - outgoing
    return np.asarray([len(core), len(incoming), len(outgoing), len(tendrils)], dtype=float) / n


def normalized_laplacian_density(graph: nx.DiGraph, bins: int = 50) -> np.ndarray:
    """Fixed-width histogram of eigenvalues of the undirected normalized Laplacian.

    The range [0, 2] is intrinsic to the normalized Laplacian, permitting direct temporal
    comparisons across snapshot sizes. Edge weights are ignored deliberately: Elliptic
    edges represent transaction linkage, and the pilot tests topology rather than value.
    """
    if bins != 50:
        raise ValueError("the pilot protocol fixes 50 spectral density bins")
    if graph.number_of_nodes() == 0:
        return np.zeros(bins, dtype=float)
    undirected = graph.to_undirected()
    nodelist = sorted(undirected.nodes())
    # Dense eigendecomposition is exact for small stand-ins. For real Elliptic
    # snapshots, stochastic Lanczos quadrature estimates the same spectral measure using
    # sparse matvecs; a dense O(n^3) decomposition would make the 10-seed pilot unusable.
    if graph.number_of_nodes() > 512:
        from scipy import sparse

        adjacency = nx.to_scipy_sparse_array(undirected, nodelist=nodelist, weight=None, dtype=float, format="csr")
        degrees = np.asarray(adjacency.sum(axis=1)).ravel()
        inv_sqrt = np.zeros_like(degrees)
        nonzero = degrees > 0
        inv_sqrt[nonzero] = 1.0 / np.sqrt(degrees[nonzero])
        normalized_adjacency = sparse.diags(inv_sqrt) @ adjacency @ sparse.diags(inv_sqrt)
        laplacian = sparse.eye(len(degrees), format="csr") - normalized_adjacency
        rng = np.random.default_rng(0)
        estimate = np.zeros(bins, dtype=float)
        probes, steps = 4, 20
        for _ in range(probes):
            vector = rng.choice(np.asarray([-1.0, 1.0]), size=len(degrees)) / np.sqrt(len(degrees))
            previous = np.zeros_like(vector)
            beta_previous = 0.0
            basis = []
            diagonal, off_diagonal = [], []
            for step in range(steps):
                basis.append(vector.copy())
                work = laplacian @ vector
                alpha = float(np.dot(vector, work))
                work = work - alpha * vector - beta_previous * previous
                beta = float(np.linalg.norm(work))
                diagonal.append(alpha)
                if beta < 1e-10:
                    break
                if step < steps - 1:
                    off_diagonal.append(beta)
                previous, vector, beta_previous = vector, work / beta, beta
            tridiagonal = np.diag(diagonal)
            if off_diagonal:
                tridiagonal += np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
            eigenvalues, eigenvectors = np.linalg.eigh(tridiagonal)
            estimate += np.histogram(np.clip(eigenvalues, 0.0, 2.0), bins=bins, range=(0.0, 2.0), weights=eigenvectors[0] ** 2)[0]
        return estimate / probes

    adjacency = nx.to_numpy_array(undirected, nodelist=nodelist, weight=None, dtype=float)
    degrees = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degrees)
    nonzero = degrees > 0
    inv_sqrt[nonzero] = 1.0 / np.sqrt(degrees[nonzero])
    laplacian = np.eye(len(degrees)) - (inv_sqrt[:, None] * adjacency * inv_sqrt[None, :])
    values = np.clip(np.linalg.eigvalsh(laplacian), 0.0, 2.0)
    density, _ = np.histogram(values, bins=bins, range=(0.0, 2.0), density=False)
    return density.astype(float) / max(len(values), 1)


def pilot_topology_features(graph: nx.DiGraph) -> np.ndarray:
    """The deliberately narrow ATCT-D feature set: bow-tie + spectral density only."""
    return np.concatenate((pilot_bow_tie_ratios(graph), normalized_laplacian_density(graph)))


def scc_reachability_decomposition(graph: nx.DiGraph) -> dict[str, set]:
    """Exact 5-way SCC-centered reachability partition of V(graph).

    Partitions all nodes into pairwise-disjoint sets whose union equals V(graph):
      - gscc: largest strongly connected component (deterministic tie-break)
      - in: ancestors of gscc outside gscc
      - out: descendants of gscc outside gscc
      - tendril: remaining nodes in gscc's weakly connected component
      - disconnected: nodes outside gscc's weakly connected component
    """
    nodes = set(graph.nodes())
    if not nodes:
        return {"gscc": set(), "in": set(), "out": set(), "tendril": set(), "disconnected": set()}
    if graph.number_of_edges() == 0:
        return {"gscc": set(), "in": set(), "out": set(), "tendril": set(), "disconnected": nodes}

    sccs = sorted(
        nx.strongly_connected_components(graph),
        key=lambda c: (len(c), min(str(x) for x in c) if c else ""),
    )
    core = set(sccs[-1])
    anchor = min(core, key=str)
    descendants = nx.descendants(graph, anchor)
    ancestors = nx.descendants(graph.reverse(copy=False), anchor)
    incoming = ancestors - core
    outgoing = descendants - core
    basin = next(c for c in nx.weakly_connected_components(graph) if anchor in c)
    tendril = set(basin) - core - incoming - outgoing
    disconnected = nodes - set(basin)
    return {
        "gscc": core,
        "in": incoming,
        "out": outgoing,
        "tendril": tendril,
        "disconnected": disconnected,
    }


def scc_reachability_ratios(graph: nx.DiGraph) -> np.ndarray:
    """Normalized 5-way SCC-centered reachability ratios summing to 1.0 for non-empty graphs."""
    n = graph.number_of_nodes()
    if n == 0:
        return np.zeros(5, dtype=float)
    parts = scc_reachability_decomposition(graph)
    counts = np.asarray(
        [len(parts["gscc"]), len(parts["in"]), len(parts["out"]), len(parts["tendril"]), len(parts["disconnected"])],
        dtype=float,
    )
    return counts / float(n)


def qrd_topology_features(graph: nx.DiGraph) -> np.ndarray:
    """55-dimensional snapshot representation: 5 SCC-reachability ratios + 50 spectral bins."""
    return np.concatenate((scc_reachability_ratios(graph), normalized_laplacian_density(graph)))


def scc_reachability_decomposition_with_anchor(
    graph: nx.DiGraph,
    anchor_rule: str = "lex_max",
) -> dict[str, set]:
    """5-way SCC-centered reachability partition parameterized by singleton tie-breaking rule.

    Exposes arbitrary anchor sensitivity on cycle-free DAGs (where every vertex is a size-1 SCC).
    Supported anchor_rule values: 'lex_max', 'lex_min', 'max_out_degree', 'max_in_degree'.
    """
    nodes = set(graph.nodes())
    if not nodes:
        return {"gscc": set(), "in": set(), "out": set(), "tendril": set(), "disconnected": set()}
    if graph.number_of_edges() == 0:
        return {"gscc": set(), "in": set(), "out": set(), "tendril": set(), "disconnected": nodes}

    sccs = [set(c) for c in nx.strongly_connected_components(graph)]
    max_len = max(len(c) for c in sccs)
    candidates = [c for c in sccs if len(c) == max_len]

    if anchor_rule == "lex_max":
        core = max(candidates, key=lambda c: min(str(x) for x in c))
    elif anchor_rule == "lex_min":
        core = min(candidates, key=lambda c: min(str(x) for x in c))
    elif anchor_rule == "max_out_degree":
        core = max(candidates, key=lambda c: (sum(graph.out_degree(x) for x in c), min(str(x) for x in c)))
    elif anchor_rule == "max_in_degree":
        core = max(candidates, key=lambda c: (sum(graph.in_degree(x) for x in c), min(str(x) for x in c)))
    else:
        raise ValueError(f"unknown anchor_rule: {anchor_rule}")

    anchor = min(core, key=str)
    descendants = nx.descendants(graph, anchor)
    ancestors = nx.descendants(graph.reverse(copy=False), anchor)
    incoming = ancestors - core
    outgoing = descendants - core
    basin = next(c for c in nx.weakly_connected_components(graph) if anchor in c)
    tendril = set(basin) - core - incoming - outgoing
    disconnected = nodes - set(basin)
    return {
        "gscc": core,
        "in": incoming,
        "out": outgoing,
        "tendril": tendril,
        "disconnected": disconnected,
    }


def scc_anchor_sensitivity(graph: nx.DiGraph) -> dict[str, np.ndarray]:
    """Compute 5-way reachability ratio vectors under four deterministic singleton anchor rules."""
    n = graph.number_of_nodes()
    out: dict[str, np.ndarray] = {}
    for rule in ("lex_max", "lex_min", "max_out_degree", "max_in_degree"):
        if n == 0:
            out[rule] = np.zeros(5, dtype=float)
        else:
            p = scc_reachability_decomposition_with_anchor(graph, anchor_rule=rule)
            out[rule] = np.asarray(
                [len(p["gscc"]), len(p["in"]), len(p["out"]), len(p["tendril"]), len(p["disconnected"])],
                dtype=float,
            ) / float(n)
    return out


def dag_invariant_features(graph: nx.DiGraph) -> np.ndarray:
    """Compute 14 strictly permutation-invariant structural descriptors for a directed snapshot.

    Exact O(|V|+|E|) computation with zero dependence on vertex labels or arbitrary SCC tie-breaks.
    """
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    if n == 0:
        return np.zeros(len(DAG_INVARIANT_FEATURE_NAMES), dtype=float)

    in_deg = np.fromiter((d for _, d in graph.in_degree()), dtype=float, count=n)
    out_deg = np.fromiter((d for _, d in graph.out_degree()), dtype=float, count=n)
    tot_deg = in_deg + out_deg

    source_ratio = float(np.mean(in_deg == 0))
    sink_ratio = float(np.mean(out_deg == 0))
    isolated_ratio = float(np.mean((in_deg == 0) & (out_deg == 0)))
    edge_node_ratio = float(m) / float(n)
    in_deg_std = float(np.std(in_deg))
    out_deg_std = float(np.std(out_deg))
    in_deg_gini = _gini(in_deg)
    out_deg_gini = _gini(out_deg)

    _, counts = np.unique(tot_deg.astype(int), return_counts=True)
    probs = counts.astype(float) / float(n)
    degree_entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-15, 1.0))))

    wccs = list(nx.weakly_connected_components(graph))
    wcc_ratio = float(len(wccs)) / float(n)
    giant_wcc_ratio = float(max((len(c) for c in wccs), default=0)) / float(n)

    # Exact DAG depth via topological DP when acyclic; condensation DAG fallback if cycles exist.
    work = graph if nx.is_directed_acyclic_graph(graph) else nx.condensation(graph)
    depth: dict[object, int] = {}
    for node in nx.topological_sort(work):
        preds = list(work.predecessors(node))
        depth[node] = 0 if not preds else 1 + max(depth[p] for p in preds)
    if work is graph:
        depth_arr = np.fromiter(depth.values(), dtype=float, count=n)
    else:
        members = work.nodes(data="members")
        depth_vals = [depth[c] for c, mem in members for _ in mem]
        depth_arr = np.asarray(depth_vals, dtype=float)

    longest_path_len = float(depth_arr.max()) if len(depth_arr) else 0.0
    mean_depth = float(depth_arr.mean()) if len(depth_arr) else 0.0
    p95_depth = float(np.percentile(depth_arr, 95)) if len(depth_arr) else 0.0

    return np.asarray([
        source_ratio,
        sink_ratio,
        isolated_ratio,
        edge_node_ratio,
        in_deg_std,
        out_deg_std,
        in_deg_gini,
        out_deg_gini,
        degree_entropy,
        wcc_ratio,
        giant_wcc_ratio,
        longest_path_len,
        mean_depth,
        p95_depth,
    ], dtype=float)


def betti_numbers(*_: object, **__: object) -> np.ndarray:
    """Future work: see docs/research_protocol.md; excluded from the ATCT-D pilot."""
    raise NotImplementedError("Betti-number features are intentionally out of scope for ATCT-D.")


def hodge_decomposition(*_: object, **__: object) -> np.ndarray:
    """Future work: see docs/research_protocol.md; excluded from the ATCT-D pilot."""
    raise NotImplementedError("Hodge decomposition is intentionally out of scope for ATCT-D.")


def global_features(graph: nx.DiGraph) -> np.ndarray:
    """Return finite, deterministic graph-level descriptors for one snapshot."""
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    if n == 0:
        return np.zeros(len(FEATURE_NAMES), dtype=float)
    weak, sources, sinks, core = bow_tie_ratios(graph)
    in_deg = np.fromiter((d for _, d in graph.in_degree(weight="weight")), dtype=float)
    out_deg = np.fromiter((d for _, d in graph.out_degree(weight="weight")), dtype=float)
    adjacency = nx.to_numpy_array(graph, weight="weight", dtype=float)
    radius = float(np.max(np.abs(np.linalg.eigvals(adjacency)))) if m else 0.0
    undirected = graph.to_undirected()
    if n > 1 and nx.is_connected(undirected):
        lap = nx.laplacian_matrix(undirected, weight="weight").toarray()
        vals = np.linalg.eigvalsh(lap)
        algebraic = float(max(0.0, vals[1]))
    else:
        algebraic = 0.0
    cycle_rank = max(0, m - n + nx.number_weakly_connected_components(graph))
    return np.asarray([
        n, m, nx.density(graph), nx.reciprocity(graph) or 0.0, weak, sources, sinks, core,
        _gini(in_deg), _gini(out_deg), radius, algebraic, cycle_rank,
    ], dtype=float)
