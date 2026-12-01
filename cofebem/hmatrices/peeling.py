"""Graph-colored randomized peeling of H^1 matrices.

Implementation of the H^1 compression of J. Levitt and P.-G. Martinsson,
"Randomized compression of rank-structured matrices accelerated with graph
coloring", arXiv:2205.03406v2:

* Sec. 3: quadtree, neighbor lists and interaction lists; a block (a, b) of one
  level is admissible when b is in the interaction list of a, and the dense
  near field consists of the neighbor pairs of the leaf level.
* Def. 4.1 and Alg. 2.3: one vertex per distinct sampling-constraint set (4.4);
  two vertices conflict when a source box activated by one must be zero for the
  other. The graph is colored with DSatur, one test matrix per color.
* Alg. 2.1, eq. (4.3) and Alg. 4.1: coarse-to-fine peeling with the residual
  action (A - A_<l) Omega, two-sided sketches and the small least-squares core
  B = (G_a^T U)^+ G_a^T A G_b (V^T G_b)^+.
* Sec. 4.1.3: dense near-field blocks recovered with padded identity probes
  after subtracting every admissible (far-field) contribution.

The operator is accessed only through ``apply(X) = A @ X`` and, when A is not
symmetric, ``apply_T(X) = A.T @ X``. For a symmetric operator the reverse
sketch of block (a, b) is the forward sketch of block (b, a), so the transpose
pass costs no applications. Each transpose pair is then stored once and the
approximation is exactly symmetric, which conjugate-gradient solvers need.

The tree has a uniform depth: every nonempty box is split down to the smallest
depth L at which no box holds more than ``leaf_size`` points. Leaves can hold
different numbers of points; empty boxes are omitted, as in the paper. Points
are kept in Morton order so every box owns a contiguous index range.
"""

from dataclasses import dataclass, asdict
from time import perf_counter

import numpy as np
import scipy.sparse as sp

__all__ = [
    "QuadTree",
    "PeelingOptions",
    "PeeledHMatrix",
    "peel",
    "incompatibility_graph",
    "dsatur",
    "check_coloring",
    "face_coordinates",
]


def _interleave(i, j, bits):
    """Morton code with the bits of i in odd and of j in even positions."""
    code = np.zeros_like(i)
    for k in range(bits):
        code |= ((i >> k) & 1) << (2 * k + 1)
        code |= ((j >> k) & 1) << (2 * k)
    return code


def _deinterleave(code, bits):
    i = np.zeros_like(code)
    j = np.zeros_like(code)
    for k in range(bits):
        i |= ((code >> (2 * k + 1)) & 1) << k
        j |= ((code >> (2 * k)) & 1) << k
    return i, j


def face_coordinates(points, normals=None):
    """Project 3-D points of a planar face onto two in-plane coordinates.

    Uses the mean normal when given, otherwise the least-variance direction.
    Returns (coords2d, planarity) where planarity is the largest out-of-plane
    offset relative to the face diameter.
    """
    x = np.asarray(points, dtype=float)
    if x.shape[1] == 2:
        return x.copy(), 0.0
    centered = x - x.mean(axis=0)
    if normals is not None:
        n = np.asarray(normals, dtype=float).mean(axis=0)
        n /= np.linalg.norm(n)
    else:
        n = np.linalg.svd(centered, full_matrices=False)[2][-1]
    # In-plane basis: the global axis least aligned with n, orthogonalised.
    e = np.eye(3)[np.argmin(np.abs(n))]
    t1 = e - (e @ n) * n
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    coords = np.column_stack((centered @ t1, centered @ t2))
    diameter = max(float(np.ptp(coords, axis=0).max()), np.finfo(float).tiny)
    return coords, float(np.max(np.abs(centered @ n)) / diameter)


class QuadTree:
    """Uniform-depth quadtree over 2-D points; see the module docstring.

    Attributes
    ----------
    depth : int
        Leaf level L (the root is level 0).
    perm : (n,) int array
        Tree position -> original point index.
    start, stop : list of int arrays
        Contiguous tree-ordered index range of every box, per level.
    ij : list of (nb, 2) int arrays
        Integer box coordinates per level.
    parent : list of int arrays
        Parent box index (in level l-1) of every box of level l.
    """

    def __init__(self, points, leaf_size, max_depth=20):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
            raise ValueError("points must be a nonempty (n, 2) array.")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points must be finite.")
        if leaf_size < 1:
            raise ValueError("leaf_size must be positive.")
        self.n = n = len(pts)
        self.leaf_size = int(leaf_size)
        lo = pts.min(axis=0)
        side = float((pts.max(axis=0) - lo).max()) or 1.0
        unit = (pts - lo) / side
        self.origin, self.side = lo, side

        depth = 0
        while True:
            m = 1 << depth
            cell = np.minimum((unit * m).astype(np.int64), m - 1)
            _, counts = np.unique(cell[:, 0] * m + cell[:, 1], return_counts=True)
            if counts.max() <= leaf_size:
                break
            if depth == max_depth:
                raise ValueError(
                    f"More than leaf_size={leaf_size} coincident points; "
                    "increase leaf_size."
                )
            depth += 1
        self.depth = depth
        code = _interleave(cell[:, 0], cell[:, 1], depth)
        self.perm = np.lexsort((np.arange(n), code))
        code = code[self.perm]

        self.prefix, self.start, self.stop, self.ij, self.parent = [], [], [], [], []
        self._lookup = []
        for level in range(depth + 1):
            prefix = code >> (2 * (depth - level))
            first = np.flatnonzero(np.r_[True, prefix[1:] != prefix[:-1]])
            p = prefix[first]
            self.prefix.append(p)
            self.start.append(first)
            self.stop.append(np.r_[first[1:], n])
            i, j = _deinterleave(p, level)
            self.ij.append(np.column_stack((i, j)))
            self._lookup.append({(a, b): k for k, (a, b) in enumerate(zip(i, j))})
            if level == 0:
                self.parent.append(np.full(1, -1))
            else:
                self.parent.append(np.searchsorted(self.prefix[level - 1], p >> 2))
        # Children of box P of level l-1 are boxes child_lo[l][P]:child_hi[l][P].
        self.child_lo = [None] + [
            np.searchsorted(self.prefix[l] >> 2, self.prefix[l - 1], "left")
            for l in range(1, depth + 1)
        ]
        self.child_hi = [None] + [
            np.searchsorted(self.prefix[l] >> 2, self.prefix[l - 1], "right")
            for l in range(1, depth + 1)
        ]
        self.neighbors = [self._neighbors(l) for l in range(depth + 1)]
        # C(P): children of the neighbors of P = nei(a) U int(a) for a child a.
        self.near_children = [None] + [
            [
                np.concatenate(
                    [
                        np.arange(self.child_lo[l][q], self.child_hi[l][q])
                        for q in self.neighbors[l - 1][P]
                    ]
                )
                for P in range(self.num_boxes(l - 1))
            ]
            for l in range(1, depth + 1)
        ]
        self.interaction = [[np.empty(0, dtype=np.int64)]] + [
            [
                np.setdiff1d(
                    self.near_children[l][self.parent[l][a]],
                    self.neighbors[l][a],
                    assume_unique=True,
                )
                for a in range(self.num_boxes(l))
            ]
            for l in range(1, depth + 1)
        ]

    def num_boxes(self, level):
        return len(self.prefix[level])

    def size(self, level, box):
        return int(self.stop[level][box] - self.start[level][box])

    def rows(self, level, box):
        return slice(int(self.start[level][box]), int(self.stop[level][box]))

    def _neighbors(self, level):
        lookup = self._lookup[level]
        out = []
        for i, j in self.ij[level]:
            nb = [
                lookup[key]
                for key in ((i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1))
                if key in lookup
            ]
            out.append(np.array(sorted(nb), dtype=np.int64))
        return out

    def far_blocks(self, level):
        """Admissible blocks (a, b) of a level, b in the interaction list of a."""
        return [
            (a, int(b))
            for a in range(self.num_boxes(level))
            for b in self.interaction[level][a]
        ]

    def near_blocks(self):
        """Inadmissible leaf blocks (a, b), b a neighbor of a (including a)."""
        L = self.depth
        return [
            (a, int(b)) for a in range(self.num_boxes(L)) for b in self.neighbors[L][a]
        ]

    def ancestor(self, level, box, target):
        for l in range(level, target, -1):
            box = self.parent[l][box]
        return int(box)

    def check_partition(self):
        """Verify that far and near blocks cover the n x n matrix exactly once.

        Every block is a product of boxes, and a leaf is the finest box, so all
        rows of one leaf have the same column coverage: it is enough to count,
        for each leaf, how often each column is covered. Returns the number of
        (far, near) blocks; raises AssertionError on any gap or overlap.
        """
        L = self.depth
        far_by_row = [dict() for _ in range(L + 1)]
        nfar = 0
        for l in range(2, L + 1):
            for a, b in self.far_blocks(l):
                far_by_row[l].setdefault(a, []).append(b)
                nfar += 1
        if L >= 1 and self.far_blocks(1):
            raise AssertionError("level-1 admissible block found")
        nnear = 0
        for leaf in range(self.num_boxes(L)):
            diff = np.zeros(self.n + 1, dtype=np.int64)
            for b in self.neighbors[L][leaf]:
                diff[self.start[L][b]] += 1
                diff[self.stop[L][b]] -= 1
                nnear += 1
            for l in range(2, L + 1):
                a = self.ancestor(L, leaf, l)
                for b in far_by_row[l].get(a, ()):
                    diff[self.start[l][b]] += 1
                    diff[self.stop[l][b]] -= 1
            count = np.cumsum(diff[:-1])
            if not np.all(count == 1):
                bad = np.flatnonzero(count != 1)
                raise AssertionError(
                    f"leaf {leaf}: {bad.size} columns covered "
                    f"{np.unique(count[bad]).tolist()} times"
                )
        return nfar, nnear


# ---------------------------------------------------------------------------
# Constraint incompatibility graphs and DSatur coloring
# ---------------------------------------------------------------------------


def incompatibility_graph(zero_sets, active):
    """CSR adjacency of the constraint incompatibility graph (Def. 4.1).

    Vertex v activates box active[v] and requires zeros on zero_sets[v].
    Vertices v, w conflict when active[w] is in zero_sets[v] or vice versa.
    """
    active = np.asarray(active, dtype=np.int64)
    nv = active.size
    if nv == 0:
        return sp.csr_matrix((0, 0), dtype=np.int8)
    lens = np.array([len(z) for z in zero_sets], dtype=np.int64)
    v = np.repeat(np.arange(nv), lens)
    g = (
        np.concatenate([np.asarray(z, dtype=np.int64) for z in zero_sets])
        if lens.sum()
        else np.empty(0, np.int64)
    )
    order = np.argsort(active, kind="stable")
    sorted_active = active[order]
    lo = np.searchsorted(sorted_active, g, "left")
    counts = np.searchsorted(sorted_active, g, "right") - lo
    total = int(counts.sum())
    starts = np.repeat(lo, counts)
    offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(v, counts)
    cols = order[starts + offsets]
    rr = np.concatenate((rows, cols))
    cc = np.concatenate((cols, rows))
    adj = sp.csr_matrix((np.ones(rr.size, dtype=np.int8), (rr, cc)), shape=(nv, nv))
    adj.sum_duplicates()
    adj.data[:] = 1
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


def dsatur(adj):
    """Greedy DSatur coloring (Brelaz 1979; Alg. 2.3 of the paper).

    Picks the uncolored vertex with the most distinct neighbor colors (ties:
    larger degree, then smaller index) and gives it the smallest free color.
    The priority queue of Alg. 2.3 is replaced by a vectorized argmax over the
    saturation degrees; the coloring rule is the same.
    """
    n = adj.shape[0]
    colors = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return colors
    indptr, indices = adj.indptr, adj.indices
    degree = np.diff(indptr).astype(np.int64)
    max_colors = int(degree.max()) + 1
    used = np.zeros((n, max_colors), dtype=bool)  # used[v, c]: c next to v
    # Priority = saturation * max_colors + degree (max_colors > max degree).
    score = degree.astype(np.int64)
    for _ in range(n):
        v = int(np.argmax(score))
        c = int(np.argmin(used[v]))
        colors[v] = c
        score[v] = -1
        nb = indices[indptr[v] : indptr[v + 1]]
        new = ~used[nb, c]
        used[nb, c] = True
        score[nb[new & (colors[nb] < 0)]] += max_colors
    return colors


def check_coloring(zero_sets, active, colors):
    """Every color class must be satisfiable by one test matrix."""
    zero_sets = list(zero_sets)
    for c in np.unique(colors):
        members = np.flatnonzero(colors == c)
        on = set(np.asarray(active)[members].tolist())
        for v in members:
            clash = on.intersection(np.asarray(zero_sets[v]).tolist())
            if clash:
                raise AssertionError(
                    f"color {c}: vertex {v} needs zeros on activated boxes {sorted(clash)}"
                )


def _constraint_sets(keys):
    """Deduplicate (zero-set key, active box) constraint sets."""
    index = {}
    vertex_of = np.empty(len(keys), dtype=np.int64)
    for k, key in enumerate(keys):
        vertex_of[k] = index.setdefault(key, len(index))
    return index, vertex_of


# ---------------------------------------------------------------------------
# Compressed operator
# ---------------------------------------------------------------------------


class PeeledHMatrix:
    """H^1 matrix in factored form, applied with sparse factor matrices.

    Far field of each level: A_far = Lf @ Rf, with Lf = [U_ab] (n x K) and
    Rf = [B_ab V_ab^T] (K x n). Near field: dense leaf blocks. When symmetric,
    only the blocks (a, b) with a < b (and the diagonal leaf blocks) are stored
    and A = Lf Rf + Rf^T Lf^T + Dd + Du + Du^T.

    Products act in the ORIGINAL point ordering; ``perm`` maps tree positions
    to original indices.
    """

    def __init__(self, n, perm, symmetric):
        self.n = n
        self.perm = np.asarray(perm)
        self.symmetric = symmetric
        self.far = []  # list of (level, Lf, Rf)
        self.near_diag = None
        self.near_off = None
        self.factor_entries = 0
        self.num_far_blocks = 0
        self.num_near_blocks = 0
        self.ranks = []

    # -- assembly ----------------------------------------------------------
    def add_far_level(self, level, blocks, tree):
        """blocks: list of (a, b, U, R) with U |a| x k and R = B V^T k x |b|."""
        rows_l, cols_l, vals_l = [], [], []
        rows_r, cols_r, vals_r = [], [], []
        offset = 0
        for a, b, U, R in blocks:
            k = U.shape[1]
            if k == 0:
                continue
            ra = np.arange(tree.start[level][a], tree.stop[level][a])
            cb = np.arange(tree.start[level][b], tree.stop[level][b])
            kk = np.arange(offset, offset + k)
            rows_l.append(np.repeat(ra, k))
            cols_l.append(np.tile(kk, ra.size))
            vals_l.append(U.ravel())
            rows_r.append(np.repeat(kk, cb.size))
            cols_r.append(np.tile(cb, k))
            vals_r.append(R.ravel())
            offset += k
            self.factor_entries += U.size + R.size
            self.ranks.append(k)
        self.num_far_blocks += len(blocks)
        if offset == 0:
            return
        Lf = sp.csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(self.n, offset),
        )
        Rf = sp.csr_matrix(
            (np.concatenate(vals_r), (np.concatenate(rows_r), np.concatenate(cols_r))),
            shape=(offset, self.n),
        )
        self.far.append((level, Lf, Rf))

    def set_near(self, blocks, tree):
        """blocks: list of (a, b, D) dense leaf blocks (a <= b if symmetric)."""
        L = tree.depth
        parts = {"diag": ([], [], []), "off": ([], [], [])}
        for a, b, D in blocks:
            ra = np.arange(tree.start[L][a], tree.stop[L][a])
            cb = np.arange(tree.start[L][b], tree.stop[L][b])
            key = "diag" if (self.symmetric and a == b) else "off"
            r, c, v = parts[key]
            r.append(np.repeat(ra, cb.size))
            c.append(np.tile(cb, ra.size))
            v.append(D.ravel())
            self.factor_entries += D.size
        self.num_near_blocks = len(blocks)

        def csr(r, c, v):
            if not r:
                return sp.csr_matrix((self.n, self.n))
            return sp.csr_matrix(
                (np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                shape=(self.n, self.n),
            )

        self.near_diag = csr(*parts["diag"]) if self.symmetric else None
        self.near_off = csr(*parts["off"])

    # -- products in tree ordering ------------------------------------------
    def far_tree(self, X, below=None, transpose=False):
        """Far-field product in tree ordering, levels < below if given."""
        Y = np.zeros_like(X)
        for level, Lf, Rf in self.far:
            if below is not None and level >= below:
                continue
            if self.symmetric:
                Y += Lf @ (Rf @ X)
                Y += Rf.T @ (Lf.T @ X)
            elif transpose:
                Y += Rf.T @ (Lf.T @ X)
            else:
                Y += Lf @ (Rf @ X)
        return Y

    def tree_matmul(self, X, transpose=False):
        Y = self.far_tree(X, transpose=transpose)
        if self.near_off is not None:
            if self.symmetric:
                Y += self.near_diag @ X
                Y += self.near_off @ X
                Y += self.near_off.T @ X
            elif transpose:
                Y += self.near_off.T @ X
            else:
                Y += self.near_off @ X
        return Y

    def matmul(self, x, transpose=False):
        x = np.asarray(x, dtype=float)
        squeeze = x.ndim == 1
        X = x.reshape(self.n, -1)
        Y = np.empty_like(X)
        Y[self.perm] = self.tree_matmul(X[self.perm], transpose=transpose)
        return Y[:, 0] if squeeze else Y

    def __matmul__(self, x):
        return self.matmul(x)

    @property
    def T(self):
        if self.symmetric:
            return self
        return _Transposed(self)

    def to_dense(self, block=512):
        out = np.empty((self.n, self.n))
        for j in range(0, self.n, block):
            E = np.zeros((self.n, min(block, self.n - j)))
            E[np.arange(j, j + E.shape[1]), np.arange(E.shape[1])] = 1.0
            out[:, j : j + E.shape[1]] = self.matmul(E)
        return out

    # -- storage -------------------------------------------------------------
    def nbytes(self, tree=None):
        """Bytes actually held: CSR data + indices + indptr, perm, tree metadata."""

        def csr_bytes(M):
            return (
                0 if M is None else M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
            )

        factors = sum(csr_bytes(Lf) + csr_bytes(Rf) for _, Lf, Rf in self.far)
        near = csr_bytes(self.near_diag) + csr_bytes(self.near_off)
        meta = self.perm.nbytes
        if tree is not None:
            for arrays in (tree.prefix, tree.start, tree.stop, tree.ij, tree.parent):
                meta += sum(a.nbytes for a in arrays)
        return {
            "far_bytes": int(factors),
            "near_bytes": int(near),
            "metadata_bytes": int(meta),
            "total_bytes": int(factors + near + meta),
            "factor_value_bytes": int(8 * self.factor_entries),
        }


class _Transposed:
    def __init__(self, H):
        self.H = H

    def __matmul__(self, x):
        return self.H.matmul(x, transpose=True)


# ---------------------------------------------------------------------------
# Peeling
# ---------------------------------------------------------------------------


@dataclass
class PeelingOptions:
    rank: int = 20  # k: maximum rank of an admissible block
    oversampling: int = 10  # p: Gaussian columns per probe block are k + p
    leaf_size: int = 128  # m: maximum points per leaf box
    seed: int = 0
    batch_columns: int = 256  # probe columns per call of apply (streaming)
    rank_tol: float = 1e-13  # relative singular-value cut of the sketches


def _orth(Y, k, tol):
    """Leading left singular vectors of a sketch, at most k, above tol*s_max."""
    if Y.size == 0:
        return np.zeros((Y.shape[0], 0))
    U, s, _ = np.linalg.svd(Y, full_matrices=False)
    if s[0] == 0.0:
        return np.zeros((Y.shape[0], 0))
    keep = min(k, int(np.count_nonzero(s > tol * s[0])))
    return U[:, :keep]


def _group_colors(widths, max_columns):
    """Consecutive colors whose probe widths fit in one batch (>= 1 color)."""
    groups, current, used = [], [], 0
    for c, w in enumerate(widths):
        if current and used + w > max_columns:
            groups.append(current)
            current, used = [], 0
        current.append(c)
        used += w
    if current:
        groups.append(current)
    return groups


class _Gaussians:
    """Reproducible Gaussian blocks G(level, color, box), cached per level."""

    def __init__(self, seed, level, width, tree):
        self.seed, self.level, self.width, self.tree = seed, level, width, tree
        self.cache = {}

    def __call__(self, color, box):
        key = (color, box)
        G = self.cache.get(key)
        if G is None:
            rng = np.random.default_rng([self.seed, self.level, color, box])
            G = rng.standard_normal((self.tree.size(self.level, box), self.width))
            self.cache[key] = G
        return G


def _to_original(perm, X_tree):
    X = np.empty_like(X_tree)
    X[perm] = X_tree
    return X


def peel(apply, points, options=None, symmetric=True, apply_T=None, log=None):
    """Build an H^1 approximation of A from products with structured probes.

    Parameters
    ----------
    apply : callable
        apply(X) returns A @ X for an (n, m) array X in the original ordering.
    points : (n, 2) array
        Face coordinates of the n degrees of freedom.
    symmetric : bool
        Reuse the forward sketches as reverse sketches (A must be symmetric;
        verify this before passing True). Otherwise apply_T is required.
    log : callable or None
        Called with one-line progress messages.

    Returns
    -------
    H : PeeledHMatrix
    report : dict
        Tree, colors, probe columns and timings per level.
    """
    opt = options or PeelingOptions()
    if not symmetric and apply_T is None:
        raise ValueError("A nonsymmetric operator needs apply_T.")
    k, r = int(opt.rank), int(opt.rank + opt.oversampling)
    if k < 1 or opt.oversampling < 0:
        raise ValueError("rank must be >= 1 and oversampling >= 0.")
    say = log or (lambda message: None)
    timer = {
        "tree_s": 0.0,
        "coloring_s": 0.0,
        "probe_s": 0.0,
        "apply_s": 0.0,
        "residual_s": 0.0,
        "compress_s": 0.0,
        "assemble_s": 0.0,
    }
    counts = {"applied_columns": 0, "applied_columns_T": 0}

    def call(fn, X, key):
        start = perf_counter()
        Y = fn(X)
        timer["apply_s"] += perf_counter() - start
        counts[key] += X.shape[1]
        return Y

    start = perf_counter()
    tree = QuadTree(points, opt.leaf_size)
    n, L, perm = tree.n, tree.depth, tree.perm
    timer["tree_s"] = perf_counter() - start
    H = PeeledHMatrix(n, perm, symmetric)
    levels = []
    say(
        f"tree: n={n}, depth={L}, leaves={tree.num_boxes(L)}, "
        f"leaf sizes {min(tree.size(L, b) for b in range(tree.num_boxes(L)))}"
        f"-{max(tree.size(L, b) for b in range(tree.num_boxes(L)))}"
    )

    def sample(level, color_boxes, probe, transpose):
        """Yield (color, residual sample in tree ordering) batch by batch."""
        widths = [probe.width] * len(color_boxes)
        for group in _group_colors(widths, max(opt.batch_columns, r)):
            t0 = perf_counter()
            Omega = np.zeros((n, r * len(group)))
            for slot, c in enumerate(group):
                cols = slice(slot * r, (slot + 1) * r)
                for b in color_boxes[c]:
                    Omega[tree.rows(level, b), cols] = probe(c, b)
            timer["probe_s"] += perf_counter() - t0
            fn = apply_T if transpose else apply
            Y = call(
                fn,
                _to_original(perm, Omega),
                "applied_columns_T" if transpose else "applied_columns",
            )[perm]
            t0 = perf_counter()
            Y -= H.far_tree(Omega, below=level, transpose=transpose)
            timer["residual_s"] += perf_counter() - t0
            for slot, c in enumerate(group):
                yield c, Y[:, slot * r : (slot + 1) * r]

    # -- admissible levels, coarse to fine ------------------------------------
    for level in range(2, L + 1):
        t_level = perf_counter()
        before = counts["applied_columns"] + counts["applied_columns_T"]
        blocks = tree.far_blocks(level)
        if not blocks:
            continue
        t0 = perf_counter()
        # Constraint set of (a, b): activate b, zeros on C(parent(a)) \ {b}.
        keys = [(int(tree.parent[level][a]), b) for a, b in blocks]
        index, vertex_of = _constraint_sets(keys)
        vertices = list(index)
        active = np.array([b for _, b in vertices], dtype=np.int64)
        zero_sets = [
            np.setdiff1d(tree.near_children[level][P], [b]) for P, b in vertices
        ]
        adj = incompatibility_graph(zero_sets, active)
        vcolor = dsatur(adj)
        check_coloring(zero_sets, active, vcolor)
        ncolors = int(vcolor.max()) + 1
        color_boxes = [np.unique(active[vcolor == c]) for c in range(ncolors)]
        block_color = vcolor[vertex_of]
        block_id = {blk: i for i, blk in enumerate(blocks)}
        by_color = [[] for _ in range(ncolors)]
        for i, c in enumerate(block_color):
            by_color[c].append(i)
        timer["coloring_s"] += perf_counter() - t0

        G = _Gaussians(opt.seed, level, r, tree)
        U = [None] * len(blocks)  # column bases
        C = [None] * len(blocks)  # G2^T A_ab G1, r x r
        Q = [None] * len(blocks)  # U_ab^T G2, k x r
        for c, Y in sample(level, color_boxes, G, transpose=False):
            t0 = perf_counter()
            for i in by_color[c]:
                a, b = blocks[i]
                Yab = Y[tree.rows(level, a)]
                c2 = block_color[block_id[(b, a)]]
                G2 = G(c2, a)
                U[i] = _orth(Yab, k, opt.rank_tol)
                C[i] = G2.T @ Yab
                Q[i] = U[i].T @ G2
            timer["compress_s"] += perf_counter() - t0

        if symmetric:
            V, Qt = None, None
        else:
            V = [None] * len(blocks)
            Qt = [None] * len(blocks)  # V_ab^T G1
            # Reverse sketches: rows b of (A^T - A_<l^T) Psi_c for the color
            # c of the transposed constraint (b, a) give A_ab^T G(c, a).
            for c, Z in sample(level, color_boxes, G, transpose=True):
                t0 = perf_counter()
                for i in by_color[c]:
                    b, a = blocks[i]  # Z rows b hold A(a, b)^T G(c, a)
                    j = block_id[(a, b)]
                    Zab = Z[tree.rows(level, b)]
                    V[j] = _orth(Zab, k, opt.rank_tol)
                    Qt[j] = V[j].T @ G(block_color[j], b)
                timer["compress_s"] += perf_counter() - t0

        t0 = perf_counter()
        stored = []
        for i, (a, b) in enumerate(blocks):
            if symmetric:
                if a > b:
                    continue
                j = block_id[(b, a)]
                Ub, Vb = U[i], U[j]
                core = 0.5 * (C[i] + C[j].T)  # G(c_ba, a)^T A_ab G(c_ab, b)
                left, right = Q[i].T, Q[j]  # G2^T U, V^T G1
            else:
                Ub, Vb = U[i], V[i]
                core, left, right = C[i], Q[i].T, Qt[i]
            if Ub.shape[1] == 0 or Vb.shape[1] == 0:
                stored.append(
                    (a, b, np.zeros((Ub.shape[0], 0)), np.zeros((0, Vb.shape[0])))
                )
                continue
            B = np.linalg.lstsq(left, core, rcond=None)[0]
            B = np.linalg.lstsq(right.T, B.T, rcond=None)[0].T
            # Keep the stored rank equal to the column basis rank.
            stored.append((a, b, Ub, B @ Vb.T))
        timer["compress_s"] += perf_counter() - t0
        t0 = perf_counter()
        H.add_far_level(level, stored, tree)
        timer["assemble_s"] += perf_counter() - t0
        del U, C, Q, V, Qt, G
        solves = counts["applied_columns"] + counts["applied_columns_T"] - before
        ranks = [u.shape[1] for _, _, u, _ in stored]
        levels.append(
            {
                "level": level,
                "boxes": tree.num_boxes(level),
                "admissible_blocks": len(blocks),
                "stored_blocks": len(stored),
                "constraint_sets": len(vertices),
                "graph_edges": int(adj.nnz // 2),
                "colors": ncolors,
                "probe_columns": solves,
                "max_rank": int(max(ranks)) if ranks else 0,
                "mean_rank": float(np.mean(ranks)) if ranks else 0.0,
                "time_s": perf_counter() - t_level,
            }
        )
        say(
            f"level {level}: {tree.num_boxes(level)} boxes, {len(blocks)} admissible "
            f"blocks, {len(vertices)} constraint sets, {ncolors} colors, "
            f"{solves} RHS columns, {levels[-1]['time_s']:.2f}s"
        )

    # -- dense near field of the leaf level -----------------------------------
    t_level = perf_counter()
    before = counts["applied_columns"]
    t0 = perf_counter()
    near = tree.near_blocks()
    keys = [(tuple(tree.neighbors[L][a].tolist()), b) for a, b in near]
    index, vertex_of = _constraint_sets(keys)
    vertices = list(index)
    active = np.array([b for _, b in vertices], dtype=np.int64)
    zero_sets = [np.setdiff1d(np.array(z, dtype=np.int64), [b]) for z, b in vertices]
    adj = incompatibility_graph(zero_sets, active)
    vcolor = dsatur(adj)
    check_coloring(zero_sets, active, vcolor)
    ncolors = int(vcolor.max()) + 1
    color_boxes = [np.unique(active[vcolor == c]) for c in range(ncolors)]
    # Padded identity: color c needs as many columns as its largest box.
    widths = [max(tree.size(L, b) for b in boxes) for boxes in color_boxes]
    block_color = vcolor[vertex_of]
    by_color = [[] for _ in range(ncolors)]
    for i, c in enumerate(block_color):
        by_color[c].append(i)
    timer["coloring_s"] += perf_counter() - t0
    D = {}
    for group in _group_colors(widths, opt.batch_columns):
        t0 = perf_counter()
        offsets = np.cumsum([0] + [widths[c] for c in group])
        Omega = np.zeros((n, int(offsets[-1])))
        for slot, c in enumerate(group):
            for b in color_boxes[c]:
                m = tree.size(L, b)
                Omega[tree.rows(L, b), offsets[slot] : offsets[slot] + m] = np.eye(m)
        timer["probe_s"] += perf_counter() - t0
        Y = call(apply, _to_original(perm, Omega), "applied_columns")[perm]
        t0 = perf_counter()
        Y -= H.far_tree(Omega)
        timer["residual_s"] += perf_counter() - t0
        for slot, c in enumerate(group):
            for i in by_color[c]:
                a, b = near[i]
                cols = slice(offsets[slot], offsets[slot] + tree.size(L, b))
                D[(a, b)] = Y[tree.rows(L, a), cols].copy()
    t0 = perf_counter()
    if symmetric:
        dense = [(a, b, 0.5 * (D[(a, b)] + D[(b, a)].T)) for a, b in near if a <= b]
    else:
        dense = [(a, b, D[(a, b)]) for a, b in near]
    del D
    H.set_near(dense, tree)
    timer["assemble_s"] += perf_counter() - t0
    solves = counts["applied_columns"] - before
    levels.append(
        {
            "level": "near",
            "boxes": tree.num_boxes(L),
            "admissible_blocks": 0,
            "near_blocks": len(near),
            "stored_blocks": len(dense),
            "constraint_sets": len(vertices),
            "graph_edges": int(adj.nnz // 2),
            "colors": ncolors,
            "probe_columns": solves,
            "padded_width": int(max(widths)),
            "time_s": perf_counter() - t_level,
        }
    )
    say(
        f"near field: {len(near)} leaf blocks, {ncolors} colors, "
        f"padded width {max(widths)}, {solves} RHS columns"
    )
    report = {
        "options": asdict(opt),
        "symmetric": symmetric,
        "n": n,
        "depth": L,
        "leaves": tree.num_boxes(L),
        "leaf_size_min": int(min(tree.size(L, b) for b in range(tree.num_boxes(L)))),
        "leaf_size_max": int(max(tree.size(L, b) for b in range(tree.num_boxes(L)))),
        "levels": levels,
        "applied_columns": counts["applied_columns"],
        "applied_columns_T": counts["applied_columns_T"],
        "far_blocks": H.num_far_blocks,
        "near_blocks": H.num_near_blocks,
        "timings": timer,
        "storage": H.nbytes(tree),
    }
    return H, tree, report
