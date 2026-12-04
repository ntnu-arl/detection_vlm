"""Cluster Euclidean neighbors with SciPy's native tree and graph kernels."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def component_labels(points: np.ndarray, radius: float) -> np.ndarray:
    """Return connected component IDs in order of first appearance."""
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
        shape=(len(points), len(points)),
    )
    _, labels = connected_components(graph, directed=False)
    return labels


def euclidean_clusters(points: np.ndarray, radius: float, min_points: int):
    if len(points) < min_points:
        return []
    labels = component_labels(points, radius)
    order = np.argsort(labels, kind="stable")
    sizes = np.bincount(labels)
    return [
        order[end - size : end]
        for size, end in zip(sizes, np.cumsum(sizes))
        if size >= min_points
    ]


def largest_two_point_dbscan_cluster(points: np.ndarray, eps: float) -> np.ndarray:
    """With min_points=2, every non-isolated point is a DBSCAN core point."""
    if len(points) < 2:
        return points[:0]
    # Open3D's radius search excludes points exactly on the radius boundary.
    labels = component_labels(points, np.nextafter(eps, 0.0))
    counts = np.bincount(labels)
    best = int(np.argmax(counts))
    return points[labels == best] if counts[best] >= 2 else points[:0]
