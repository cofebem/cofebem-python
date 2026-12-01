"""Tests for graph-colored peeling (cofebem.hmatrices.peeling)."""

import numpy as np
import pytest

from cofebem.hmatrices.peeling import (
    PeelingOptions,
    QuadTree,
    check_coloring,
    dsatur,
    face_coordinates,
    incompatibility_graph,
    peel,
)


def grid(nx, ny):
    x, y = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def point_sets():
    rng = np.random.default_rng(3)
    blobs = np.vstack(
        (
            0.2 + 0.05 * rng.standard_normal((250, 2)),
            0.75 + 0.1 * rng.standard_normal((150, 2)),
        )
    )
    return {
        "grid33": (grid(33, 33), 16),
        "grid37x23": (grid(37, 23), 20),  # uneven leaf sizes, rectangle
        "uniform": (rng.random((600, 2)), 12),
        "blobs": (blobs, 10),  # strongly nonuniform occupancy
        "line": (np.column_stack((np.linspace(0, 1, 300), np.zeros(300))), 8),
    }


def dense_cover_count(tree):
    count = np.zeros((tree.n, tree.n), dtype=np.int64)
    for level in range(2, tree.depth + 1):
        for a, b in tree.far_blocks(level):
            count[tree.rows(level, a), tree.rows(level, b)] += 1
    L = tree.depth
    for a, b in tree.near_blocks():
        count[tree.rows(L, a), tree.rows(L, b)] += 1
    return count


@pytest.mark.parametrize("name", list(point_sets()))
def test_partition_covers_matrix_exactly_once(name):
    points, leaf = point_sets()[name]
    tree = QuadTree(points, leaf)
    assert np.all(np.diff(tree.start[tree.depth]) > 0)
    sizes = [tree.size(tree.depth, b) for b in range(tree.num_boxes(tree.depth))]
    assert max(sizes) <= leaf and sum(sizes) == len(points)
    tree.check_partition()
    assert np.all(dense_cover_count(tree) == 1)
    # The interaction relation is symmetric and disjoint from the neighbors.
    for level in range(1, tree.depth + 1):
        for a in range(tree.num_boxes(level)):
            assert not set(tree.interaction[level][a]) & set(tree.neighbors[level][a])
            for b in tree.interaction[level][a]:
                assert a in tree.interaction[level][b]


def test_check_partition_detects_overlap():
    tree = QuadTree(grid(17, 17), 8)
    L = tree.depth
    tree.neighbors[L][0] = np.append(tree.neighbors[L][0], tree.neighbors[L][0][0])
    with pytest.raises(AssertionError):
        tree.check_partition()


def test_dsatur_proper_coloring_and_paper_bounds():
    tree = QuadTree(grid(65, 65), 8)  # uniform 2-D tree, depth 5
    L = tree.depth
    for level in range(2, L + 1):
        keys = sorted({(int(tree.parent[level][a]), b) for a, b in tree.far_blocks(level)})
        active = np.array([b for _, b in keys])
        zero = [np.setdiff1d(tree.near_children[level][P], [b]) for P, b in keys]
        adj = incompatibility_graph(zero, active)
        colors = dsatur(adj)
        rows, cols = adj.nonzero()
        assert np.all(colors[rows] != colors[cols])
        check_coloring(zero, active, colors)
        assert colors.max() + 1 <= 6**2  # chi_nonunif <= 6^d
    keys = [(tuple(tree.neighbors[L][a]), b) for a, b in tree.near_blocks()]
    active = np.array([b for _, b in keys])
    zero = [np.setdiff1d(np.array(z), [b]) for z, b in keys]
    colors = dsatur(incompatibility_graph(zero, active))
    check_coloring(zero, active, colors)
    assert colors.max() + 1 <= 3**2  # chi_leaf <= 3^d


def random_h1(tree, k, symmetric, seed=0):
    """A dense matrix that is exactly H^1 on tree with block ranks <= k."""
    rng = np.random.default_rng(seed)
    n = tree.n
    A = np.zeros((n, n))
    for level in range(2, tree.depth + 1):
        for a, b in tree.far_blocks(level):
            if symmetric and a > b:
                continue
            ra, rb = tree.rows(level, a), tree.rows(level, b)
            kk = min(k, ra.stop - ra.start, rb.stop - rb.start)
            block = rng.standard_normal((ra.stop - ra.start, kk)) @ rng.standard_normal(
                (kk, rb.stop - rb.start)
            )
            block /= np.sqrt(kk) * 2.0**level  # mimic decay with level
            A[ra, rb] = block
            if symmetric:
                A[rb, ra] = block.T
    L = tree.depth
    for a, b in tree.near_blocks():
        if symmetric and a > b:
            continue
        ra, rb = tree.rows(L, a), tree.rows(L, b)
        block = rng.standard_normal((ra.stop - ra.start, rb.stop - rb.start))
        A[ra, rb] = block
        if symmetric:
            A[rb, ra] = block.T
    if symmetric:
        A = 0.5 * (A + A.T)
    P = np.empty_like(tree.perm)
    P[tree.perm] = np.arange(tree.n)
    return A[np.ix_(P, P)]  # tree ordering -> original ordering


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("name", ["grid37x23", "blobs"])
def test_exact_recovery_of_h1_matrix(symmetric, name):
    points, leaf = point_sets()[name]
    k = 4
    tree = QuadTree(points, leaf)
    A = random_h1(tree, k, symmetric)
    opts = PeelingOptions(rank=k, oversampling=6, leaf_size=leaf, seed=7, batch_columns=64)
    H, tree2, report = peel(
        lambda X: A @ X,
        points,
        opts,
        symmetric=symmetric,
        apply_T=None if symmetric else (lambda X: A.T @ X),
    )
    assert np.array_equal(tree2.perm, tree.perm)
    err = np.linalg.norm(H.to_dense(block=97) - A) / np.linalg.norm(A)
    assert err < 1e-10, err
    expected = sum(
        lvl["colors"] * (k + 6) for lvl in report["levels"] if lvl["level"] != "near"
    )
    near = report["levels"][-1]
    assert report["applied_columns"] == expected + near["probe_columns"]
    assert report["applied_columns_T"] == (0 if symmetric else expected)


def test_smooth_kernel_and_exact_symmetry():
    points = grid(48, 48)
    d = np.linalg.norm(points[:, None] - points[None], axis=-1)
    A = 1.0 / (d + 0.02)
    opts = PeelingOptions(rank=12, oversampling=8, leaf_size=40, seed=1)
    H, _, report = peel(lambda X: A @ X, points, opts)
    err = np.linalg.norm(H.to_dense() - A) / np.linalg.norm(A)
    assert err < 1e-6, err
    assert report["applied_columns"] < A.shape[0]
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((2, A.shape[0]))
    assert abs(x @ (H @ y) - y @ (H @ x)) <= 1e-13 * abs(x @ (H @ y))
    storage = report["storage"]
    assert storage["total_bytes"] > storage["far_bytes"] + storage["near_bytes"] - 1


def test_blockwise_symmetrization_matches_dense_formula():
    from cofebem.peeling_benchmark import symmetrize_inplace

    rng = np.random.default_rng(5)
    S = rng.standard_normal((1000, 1000))
    expected = 0.5 * (S + S.T)
    defect = np.linalg.norm(S - S.T) / np.linalg.norm(S)
    got = symmetrize_inplace(S, block=384)  # uneven last block
    assert np.allclose(S, expected, rtol=0, atol=1e-15)
    assert np.isclose(got, defect, rtol=1e-12)


def test_face_coordinates_of_tilted_plane():
    rng = np.random.default_rng(2)
    uv = rng.random((50, 2))
    n = np.array([1.0, 2.0, 2.0]) / 3.0
    t1 = np.array([2.0, -1.0, 0.0]) / np.sqrt(5.0)
    t2 = np.cross(n, t1)
    xyz = uv[:, :1] * t1 + uv[:, 1:] * t2 + 0.3
    coords, planarity = face_coordinates(xyz, np.tile(n, (50, 1)))
    assert planarity < 1e-12
    # Distances are preserved by the in-plane projection.
    d0 = np.linalg.norm(uv[:, None] - uv[None], axis=-1)
    d1 = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    assert np.allclose(d0, d1)
