import networkx as nx

from atct.rewiring import edge_shuffle


def test_edge_shuffle_preserves_node_and_edge_attribute_schemas():
    graph = nx.DiGraph()
    graph.add_node("a", timestep=1, role="sender")
    graph.add_node("b", timestep=1, role="recipient")
    graph.add_node("c", timestep=1, role="recipient")
    graph.add_node("d", timestep=1, role="recipient")
    graph.add_edges_from([
        ("a", "b", {"weight": 2.0, "kind": "transaction"}),
        ("b", "c", {"weight": 1.0, "kind": "transaction"}),
        ("c", "d", {"weight": 1.0, "kind": "transaction"}),
        ("d", "a", {"weight": 1.0, "kind": "transaction"}),
    ])
    shuffled = edge_shuffle(graph, seed=4)
    assert set(graph.nodes) == set(shuffled.nodes)
    assert {frozenset(data) for _, data in graph.nodes(data=True)} == {frozenset(data) for _, data in shuffled.nodes(data=True)}
    assert all(set(data) == {"weight", "kind"} for _, _, data in shuffled.edges(data=True))
