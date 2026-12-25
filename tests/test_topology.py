import networkx as nx
import numpy as np

from atct.topology import FEATURE_NAMES, global_features, normalized_laplacian_density


def test_global_features_are_finite_and_named():
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3)])
    features = global_features(graph)
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(features).all()
    assert features[0] == 4


def test_large_graph_spectral_fallback_handles_degenerate_lanczos_case():
    graph = nx.path_graph(600, create_using=nx.DiGraph)
    density = normalized_laplacian_density(graph)
    assert density.shape == (50,)
    assert np.isfinite(density).all()
