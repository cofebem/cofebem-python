import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
from scipy.linalg import lu_factor, lu_solve

MESH_FILE = "./msh_files/cube_tetra_meshio.msh"
MATRIX_FILE = None
N = 8
E = 1.0e9
NU = 0.3
RADIUS = 0.4
INDENTATION = 0.1
NSTEPS = 21
TOL = 1.0e-8
OUT = "ironing_vtk"


def cube_surface(n):
    points, triangles, ids = [], [], {}
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        for side in (0, n):
            grid = np.empty((n + 1, n + 1), dtype=int)
            for i in range(n + 1):
                for j in range(n + 1):
                    key = [0, 0, 0]
                    key[axis] = side
                    key[other[0]], key[other[1]] = i, j
                    key = tuple(key)
                    if key not in ids:
                        ids[key] = len(points)
                        points.append(np.array(key) / n)
                    grid[i, j] = ids[key]
            for i in range(n):
                for j in range(n):
                    a, b = grid[i, j], grid[i + 1, j]
                    c, d = grid[i + 1, j + 1], grid[i, j + 1]
                    triangles.extend(((a, b, c), (a, c, d)))
    return np.asarray(points), np.asarray(triangles)


def read_surface(filename, n):
    if filename is None:
        points, cells = cube_surface(n)
    else:
        import meshio

        mesh = meshio.read(filename)
        if "triangle" not in mesh.cells_dict:
            raise ValueError("Export the entire closed boundary as linear triangles.")
        cells = mesh.cells_dict["triangle"]
        ids, inverse = np.unique(cells, return_inverse=True)
        points = np.asarray(mesh.points[ids, :3], dtype=float)
        cells = inverse.reshape(cells.shape)
    cells = cells.copy()
    xyz = points[cells]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    reverse = np.einsum("ij,ij->i", cross, xyz.mean(axis=1) - points.mean(axis=0)) < 0
    cells[reverse] = cells[reverse][:, [0, 2, 1]]
    edges = np.sort(
        np.concatenate((cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]])), axis=1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        raise ValueError(
            "BEM requires the entire closed boundary, without duplicate facets."
        )
    xyz = points[cells]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if np.any(areas <= 0):
        raise ValueError("Degenerate boundary triangle.")
    return points, cells, xyz, cross / (2 * areas[:, None]), areas


def kelvin(x, y, normal, mu, nu):
    r = y - x
    length = np.linalg.norm(r, axis=-1)
    direction = r / length[..., None]
    rr = direction[..., :, None] * direction[..., None, :]
    eye = np.eye(3)
    G = ((3 - 4 * nu) * eye + rr) / (
        16 * np.pi * mu * (1 - nu) * length[..., None, None]
    )
    skew = (
        direction[..., :, None] * normal[..., None, :]
        - normal[..., :, None] * direction[..., None, :]
    )
    rn = np.sum(direction * normal, axis=-1)
    H = -(rn[..., None, None] * ((1 - 2 * nu) * eye + 3 * rr) - (1 - 2 * nu) * skew)
    H /= 8 * np.pi * (1 - nu) * length[..., None, None] ** 2
    return G, H


def triangle_rule():
    a, b = 0.101286507323456, 0.470142064105115
    bary = np.array(
        [
            [a, a, 1 - 2 * a],
            [a, 1 - 2 * a, a],
            [1 - 2 * a, a, a],
            [b, b, 1 - 2 * b],
            [b, 1 - 2 * b, b],
            [1 - 2 * b, b, b],
            [1 / 3, 1 / 3, 1 / 3],
        ]
    )
    weights = np.array([0.125939180544827] * 3 + [0.132394152788506] * 3 + [0.225])
    return bary, weights


def local_integrals(
    x, triangle, normal, mu, nu, singular=None, depth=0, linear_G=False
):
    # Split around an on-element collocation point, then use a Duffy map.
    if singular is not None:
        t, w = np.polynomial.legendre.leggauss(10)
        t, w = (t + 1) / 2, w / 2
        rho, tau = np.meshgrid(t, t, indexing="ij")
        wr, wt = np.meshgrid(w, w, indexing="ij")
        g = np.zeros((3, 3, 3) if linear_G else (3, 3))
        h, total = np.zeros((3, 3, 3)), np.zeros((3, 3))
        for j in range(3):
            k = (j + 1) % 3
            a = np.eye(3)[j] - singular
            b = np.eye(3)[k] - singular
            jac = np.linalg.norm(np.cross(a @ triangle, b @ triangle))
            if jac < 1e-15:
                continue
            bary = singular + rho[..., None] * (
                (1 - tau[..., None]) * a + tau[..., None] * b
            )
            G, H = kelvin(x, bary @ triangle, normal, mu, nu)
            weight = (wr * wt * rho * jac).ravel()
            G, H, bary = G.reshape(-1, 3, 3), H.reshape(-1, 3, 3), bary.reshape(-1, 3)
            g += (
                np.einsum("q,qa,qij->aij", weight, bary, G)
                if linear_G
                else np.einsum("q,qij->ij", weight, G)
            )
            h += np.einsum("q,qa,qij->aij", weight, bary, H)
            total += np.einsum("q,qij->ij", weight, H)
        return g, h, total
    bary, weight = triangle_rule()
    diameter = max(
        np.linalg.norm(triangle[i] - triangle[j]) for i, j in ((0, 1), (1, 2), (2, 0))
    )
    if depth < 3 and np.linalg.norm(x - triangle.mean(axis=0)) < 1.2 * diameter:
        mid = (triangle + np.roll(triangle, -1, axis=0)) / 2
        children = [
            np.array([triangle[0], mid[0], mid[2]]),
            np.array([mid[0], triangle[1], mid[1]]),
            np.array([mid[2], mid[1], triangle[2]]),
            mid,
        ]
        bases = [
            np.array([[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]]),
            np.array([[0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5]]),
            np.array([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1]]),
            np.array([[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]),
        ]
        g = np.zeros((3, 3, 3) if linear_G else (3, 3))
        h, total = np.zeros((3, 3, 3)), np.zeros((3, 3))
        for child, basis in zip(children, bases):
            gc, hc, tc = local_integrals(
                x, child, normal, mu, nu, depth=depth + 1, linear_G=linear_G
            )
            g += np.einsum("ba,bij->aij", basis, gc) if linear_G else gc
            h += np.einsum("ba,bij->aij", basis, hc)
            total += tc
        return g, h, total
    area = (
        np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
        / 2
    )
    G, H = kelvin(x, bary @ triangle, normal, mu, nu)
    weight = area * weight
    g = (
        np.einsum("q,qa,qij->aij", weight, bary, G)
        if linear_G
        else np.einsum("q,qij->ij", weight, G)
    )
    return (
        g,
        np.einsum("q,qa,qij->aij", weight, bary, H),
        np.einsum("q,qij->ij", weight, H),
    )


def assemble_operators(points, cells, xyz, normals, areas, free, support, E, nu):
    mu = E / (2 * (1 + nu))
    centers = xyz.mean(axis=1)
    targets = np.vstack((points[free], centers[support]))
    bary, weights = triangle_rule()
    sources = np.einsum("qa,eak->eqk", bary, xyz)
    diameter = np.max(
        np.stack(
            [
                np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1)
                for i, j in ((0, 1), (1, 2), (2, 0))
            ]
        ),
        axis=0,
    )
    H = np.zeros((3 * len(targets), 3 * len(points)))
    G = np.zeros((3 * len(targets), 3 * len(cells)))
    for i, x in enumerate(targets):
        evaluation_points = sources
        if i >= len(free):
            evaluation_points = sources.copy()
            e = support[i - len(free)]
            evaluation_points[e] += diameter[e] * normals[e]
        K_G, K_H = kelvin(x, evaluation_points, normals[:, None, :], mu, nu)
        weighted = areas[:, None] * weights
        g = np.einsum("eq,eqij->eij", weighted, K_G)
        h = np.einsum("eq,qa,eqij->eaij", weighted, bary, K_H)
        total = np.einsum("eq,eqij->eij", weighted, K_H)
        near = np.flatnonzero(np.linalg.norm(centers - x, axis=1) < 1.2 * diameter)
        for e in near:
            if i < len(free):
                corner = np.flatnonzero(cells[e] == free[i])
                singular = np.eye(3)[corner[0]] if len(corner) else None
            else:
                singular = np.full(3, 1 / 3) if e == support[i - len(free)] else None
            g[e], h[e], total[e] = local_integrals(
                x, xyz[e], normals[e], mu, nu, singular
            )
        blocks = np.zeros((len(points), 3, 3))
        for j in range(3):
            np.add.at(blocks, cells[:, j], h[:, j])
        # Integral of T(x,y)[u(y)-u(x)]: the rigid-translation identity supplies the free term.
        if i < len(free):
            blocks[free[i]] -= total.sum(axis=0)
        else:
            blocks[cells[support[i - len(free)]]] -= total.sum(axis=0) / 3
        H[3 * i : 3 * i + 3] = blocks.transpose(1, 0, 2).reshape(3, -1)
        G[3 * i : 3 * i + 3] = g.transpose(1, 0, 2).reshape(3, -1)
        if (i + 1) % 50 == 0 or i + 1 == len(targets):
            print(f"BEM assembly: {i+1}/{len(targets)} collocation points", flush=True)
    return H, G


def assemble_contact_G(
    points, cells, xyz, normals, areas, free, support, contact, E, nu
):
    # Continuous P1 pressure on the top; the support reactions retain the P0 basis.
    nodes, inverse = np.unique(cells[contact], return_inverse=True)
    conn = inverse.reshape(-1, 3)
    top_xyz, top_normals, top_areas = xyz[contact], normals[contact], areas[contact]
    bary, weights = triangle_rule()
    sources = np.einsum("qa,eak->eqk", bary, top_xyz)
    centers = top_xyz.mean(axis=1)
    diameter = np.max(
        np.stack(
            [
                np.linalg.norm(top_xyz[:, i] - top_xyz[:, j], axis=1)
                for i, j in ((0, 1), (1, 2), (2, 0))
            ]
        ),
        axis=0,
    )
    targets = np.vstack((points[free], xyz[support].mean(axis=1)))
    Gp = np.zeros((3 * len(targets), len(nodes)))
    mu = E / (2 * (1 + nu))
    for i, x in enumerate(targets):
        KG, _ = kelvin(x, sources, top_normals[:, None, :], mu, nu)
        g = np.einsum("eq,qa,eqij->eaij", top_areas[:, None] * weights, bary, KG)
        near = np.flatnonzero(np.linalg.norm(centers - x, axis=1) < 1.2 * diameter)
        for e in near:
            corner = (
                np.flatnonzero(cells[contact[e]] == free[i]) if i < len(free) else []
            )
            singular = np.eye(3)[corner[0]] if len(corner) else None
            g[e], _, _ = local_integrals(
                x, top_xyz[e], top_normals[e], mu, nu, singular=singular, linear_G=True
            )
        blocks = np.zeros((len(nodes), 3))
        for j in range(3):
            np.add.at(blocks, conn[:, j], g[:, j, :, 2])
        Gp[3 * i : 3 * i + 3] = blocks.T
    return Gp, nodes, conn


class BEM:
    def __init__(
        self, mesh_file=None, matrix_file=None, n=N, E=E, nu=NU, indentation=INDENTATION
    ):
        if E <= 0 or not -1 < nu < 0.5 or indentation <= 0:
            raise ValueError("Require E > 0, -1 < nu < 0.5 and positive indentation.")
        self.points, self.cells, xyz, self.normals, self.areas = read_surface(
            mesh_file, n
        )
        self.centers = xyz.mean(axis=1)
        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        self.lo, self.hi = lo, hi
        eps = 1e-9 * np.max(hi - lo)
        fixed = np.flatnonzero(np.abs(self.points[:, 2] - lo[2]) < eps)
        self.free = np.setdiff1d(np.arange(len(self.points)), fixed)
        support = np.flatnonzero(np.all(np.abs(xyz[:, :, 2] - lo[2]) < eps, axis=1))
        self.contact = np.flatnonzero(
            np.all(np.abs(xyz[:, :, 2] - hi[2]) < eps, axis=1)
        )
        if not len(fixed) or not len(support) or not len(self.contact):
            raise ValueError(
                "Expected a flat bottom support and a flat top contact surface."
            )
        self.support = support
        self.udofs = (3 * self.free[:, None] + np.arange(3)).ravel()
        self.tdofs = (3 * support[:, None] + np.arange(3)).ravel()
        rows = np.concatenate((self.udofs, 3 * len(self.points) + self.tdofs))
        if matrix_file is None:
            H, G = assemble_operators(
                self.points,
                self.cells,
                xyz,
                self.normals,
                self.areas,
                self.free,
                support,
                E,
                nu,
            )
        else:
            with np.load(matrix_file) as data:
                Hfull, Gfull = data["H"], data["G"]
                expected = 3 * (len(self.points) + len(self.cells))
                if Hfull.shape != (expected, 3 * len(self.points)) or Gfull.shape != (
                    expected,
                    3 * len(self.cells),
                ):
                    raise ValueError(
                        "Expected full node + element-centroid collocation H/G operators."
                    )
                if "points" in data and not np.allclose(data["points"], self.points):
                    raise ValueError("Operator archive uses different points/order.")
                if "cells" in data and not np.array_equal(
                    np.sort(data["cells"], axis=1), np.sort(self.cells, axis=1)
                ):
                    raise ValueError("Operator archive uses different triangles/order.")
                H, G = Hfull[rows], Gfull[rows]
        self.H, self.G = H, G
        self.Gp, self.contact_nodes, self.pressure_cells = assemble_contact_G(
            self.points,
            self.cells,
            xyz,
            self.normals,
            self.areas,
            self.free,
            support,
            self.contact,
            E,
            nu,
        )
        self.contact_cells = self.cells[self.contact]
        self.nc = len(self.contact_nodes)
        self.nodal_areas = np.bincount(
            self.pressure_cells.ravel(),
            weights=np.repeat(self.areas[self.contact] / 3, 3),
            minlength=self.nc,
        )
        length = np.max(hi - lo)
        self.pressure_scale = E * indentation / length
        self.gap_scale = indentation
        self.force_scale = self.pressure_scale * self.nodal_areas.mean()
        self.A = np.hstack((H[:, self.udofs], -self.pressure_scale * G[:, self.tdofs]))
        self.lu = lu_factor(self.A)
        self.Gc = self.Gp / self.nodal_areas
        self.factor = self.force_scale / self.gap_scale
        self.work_size = len(self.A)
        self.matvec_count = 0

    def average(self, solution):
        u = np.zeros((len(self.points), 3))
        u[self.free] = solution[: len(self.udofs)].reshape(-1, 3)
        return u[self.contact_nodes, 2]

    def apply(self, force):
        self.matvec_count += 1
        solution = lu_solve(self.lu, self.Gc @ force)
        return self.factor * self.average(solution)

    def transpose(self, value):
        rhs_u = np.zeros((len(self.points), 3))
        rhs_u[self.contact_nodes, 2] = value
        rhs = np.zeros(self.work_size)
        rhs[: len(self.udofs)] = rhs_u[self.free].ravel()
        dual = lu_solve(self.lu, rhs, trans=1)
        return self.factor * (self.Gc.T @ dual)

    def symmetric(self, force):
        return 0.5 * (self.apply(force) + self.transpose(force))

    def recover(self, force):
        pressure = self.force_scale * force / self.nodal_areas
        load = -self.force_scale * (self.Gc @ force)
        solution = lu_solve(self.lu, load)
        u = np.zeros((len(self.points), 3))
        u[self.free] = solution[: len(self.udofs)].reshape(-1, 3)
        traction = np.zeros((len(self.cells), 3))
        traction[self.contact, 2] = -pressure[self.pressure_cells].mean(axis=1)
        traction[self.support] = self.pressure_scale * solution[
            len(self.udofs) :
        ].reshape(-1, 3)
        residual = (
            self.H @ u.ravel()
            - load
            - self.G[:, self.tdofs] @ traction[self.support].ravel()
        )
        return u, traction, np.linalg.norm(residual, np.inf) / self.gap_scale


class NonpositiveCurvature(RuntimeError):
    pass


def gpcg(apply, q, z0=None, tol=TOL, max_iter=10000):
    z = np.zeros_like(q) if z0 is None else np.maximum(0, z0.copy())
    iterations = 0
    while iterations < max_iter:
        w = apply(z) + q
        residual = np.linalg.norm(np.minimum(z, w), np.inf)
        if residual <= tol:
            return z, iterations
        active = (z == 0) & (w >= 0)
        r = np.where(active, 0, -w)
        d = r.copy()
        rr = r @ r
        while iterations < max_iter and rr > 0:
            Md = apply(d)
            curvature = d @ Md
            if not np.isfinite(curvature):
                raise RuntimeError("Nonfinite contact curvature.")
            if curvature <= 0:
                raise NonpositiveCurvature(curvature / (d @ d))
            alpha = rr / curvature
            negative = np.flatnonzero(d < 0)
            bounds = -z[negative] / d[negative]
            feasible = np.min(bounds) if len(bounds) else np.inf
            step = min(alpha, feasible)
            z += step * d
            z = np.maximum(0, z)
            iterations += 1
            if feasible <= alpha:
                z[negative[np.isclose(bounds, feasible, rtol=1e-12, atol=0)]] = 0
                break
            r -= alpha * Md
            r[active] = 0
            new_rr = r @ r
            if np.sqrt(new_rr) <= tol * 0.1:
                break
            d = r + (new_rr / rr) * d
            rr = new_rr
    raise RuntimeError(f"GPCG failed after {max_iter} CG steps.")


def solve_contact(bem, q, z0=None, tol=TOL, max_outer=500):
    # Both the skew term and any stabilizing shift are cancelled in the outer correction.
    z = np.zeros_like(q) if z0 is None else np.maximum(0, z0.copy())
    iterations, shift = 0, 0.0
    for outer in range(max_outer + 1):
        Sz = bem.apply(z)
        gap = Sz + q
        residual = np.linalg.norm(np.minimum(z, gap), np.inf)
        if residual <= tol:
            return (
                z,
                gap,
                {
                    "residual": residual,
                    "cg_iterations": iterations,
                    "corrections": outer,
                    "shift": shift,
                },
            )
        if outer == max_outer:
            break
        skew_z = 0.5 * (Sz - bem.transpose(z))
        for attempt in range(12):
            try:
                updated, steps = gpcg(
                    lambda v: bem.symmetric(v) + shift * v,
                    q + skew_z - shift * z,
                    z0=z,
                    tol=tol * 0.05,
                )
                break
            except NonpositiveCurvature as error:
                shift = max(2 * shift, shift - 2 * float(error.args[0]), 1e-3)
        else:
            raise RuntimeError("Unable to stabilize the GPCG subproblem.")
        z = updated
        iterations += steps
    raise RuntimeError(
        f"BEM contact correction failed: original LCP residual={residual:.3e}."
    )


def sphere_mesh(center, radius, ntheta=48, nphi=64):
    points = [np.array(center) + [0, 0, -radius]]
    for k in range(1, ntheta):
        theta = np.pi * (k / ntheta) ** 2
        for j in range(nphi):
            phi = 2 * np.pi * j / nphi
            points.append(
                center
                + radius
                * np.array(
                    [
                        np.sin(theta) * np.cos(phi),
                        np.sin(theta) * np.sin(phi),
                        -np.cos(theta),
                    ]
                )
            )
    north = len(points)
    points.append(np.array(center) + [0, 0, radius])
    cells = []
    for j in range(nphi):
        cells.append((0, 1 + (j + 1) % nphi, 1 + j))
    for k in range(ntheta - 2):
        for j in range(nphi):
            a, b = 1 + k * nphi + j, 1 + k * nphi + (j + 1) % nphi
            c, d = b + nphi, a + nphi
            cells.extend(((a, b, c), (a, c, d)))
    for j in range(nphi):
        cells.append(
            (
                north,
                1 + (ntheta - 2) * nphi + j,
                1 + (ntheta - 2) * nphi + (j + 1) % nphi,
            )
        )
    return np.asarray(points), np.asarray(cells)


def write_vtu(path, points, cells, point_data=None, cell_data=None):
    vtk = ET.Element(
        "VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian"
    )
    piece = ET.SubElement(
        ET.SubElement(vtk, "UnstructuredGrid"),
        "Piece",
        NumberOfPoints=str(len(points)),
        NumberOfCells=str(len(cells)),
    )

    def add(parent, name, value, kind="Float64"):
        value = np.asarray(value)
        attributes = {"type": kind, "format": "ascii", "Name": name}
        if value.ndim == 2:
            attributes["NumberOfComponents"] = str(value.shape[1])
        array = ET.SubElement(parent, "DataArray", **attributes)
        array.text = " ".join(format(v, ".16g") for v in value.ravel())

    add(ET.SubElement(piece, "Points"), "Points", points)
    parent = ET.SubElement(piece, "Cells")
    add(parent, "connectivity", cells.ravel(), "Int64")
    add(parent, "offsets", 3 * np.arange(1, len(cells) + 1), "Int64")
    add(parent, "types", np.full(len(cells), 5), "UInt8")
    for tag, fields in (("PointData", point_data), ("CellData", cell_data)):
        parent = ET.SubElement(piece, tag)
        for name, values in (fields or {}).items():
            add(parent, name, values)
    ET.ElementTree(vtk).write(path, encoding="utf-8", xml_declaration=True)


def run(
    mesh_file=MESH_FILE,
    matrix_file=MATRIX_FILE,
    n=N,
    radius=RADIUS,
    indentation=INDENTATION,
    nsteps=NSTEPS,
    out=OUT,
):
    if radius <= 0 or nsteps < 1 or n < 1:
        raise ValueError(
            "Require positive radius, mesh subdivisions and number of positions."
        )
    start = perf_counter()
    bem = BEM(mesh_file, matrix_file, n=n, indentation=indentation)
    print(
        f"Setup: {perf_counter()-start:.2f}s, {len(bem.points)} nodes, "
        f"{len(bem.cells)} triangles, {bem.nc} contact-pressure nodes",
        flush=True,
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vtk = ET.Element(
        "VTKFile", type="Collection", version="0.1", byte_order="LittleEndian"
    )
    collection = ET.SubElement(vtk, "Collection")
    z = np.zeros(bem.nc)
    history = []
    xy = bem.points[bem.contact_nodes, :2]
    for k, cx in enumerate(np.linspace(bem.lo[0], bem.hi[0], nsteps)):
        center = np.array(
            [cx, 0.5 * (bem.lo[1] + bem.hi[1]), bem.hi[2] + radius - indentation]
        )
        rho2 = np.sum((xy - center[:2]) ** 2, axis=1)
        # Contact is imposed at top nodes inside the sphere's horizontal footprint.
        inside = rho2 < radius**2
        g0 = np.full(bem.nc, radius)
        g0[inside] = radius - indentation - np.sqrt(radius**2 - rho2[inside])
        # Exclude outside elements from the LCP exactly, without artificial contact.
        ids = np.flatnonzero(inside)
        q = g0[ids] / bem.gap_scale

        class Restricted:
            def apply(self, value):
                full = np.zeros(bem.nc)
                full[ids] = value
                return bem.apply(full)[ids]

            def transpose(self, value):
                full = np.zeros(bem.nc)
                full[ids] = value
                return bem.transpose(full)[ids]

            def symmetric(self, value):
                return 0.5 * (self.apply(value) + self.transpose(value))

        if len(ids):
            force, gap, info = solve_contact(Restricted(), q, z0=z[ids])
            z[:] = 0
            z[ids] = force
        else:
            z[:] = 0
            info = {"residual": 0.0, "cg_iterations": 0, "corrections": 0}
        u, traction, equation_error = bem.recover(z)
        tc = np.zeros(len(bem.cells))
        pressure = bem.force_scale * z / bem.nodal_areas
        tc[bem.contact] = pressure[bem.pressure_cells].mean(axis=1)
        tc_nodes = np.zeros(len(bem.points))
        tc_nodes[bem.contact_nodes] = pressure
        nodal_gap = g0 - u[bem.contact_nodes, 2]
        gaps = np.zeros(len(bem.cells))
        gaps[bem.contact] = nodal_gap[bem.pressure_cells].mean(axis=1)
        if len(ids):
            actual_gap = nodal_gap[ids] / bem.gap_scale
            actual_residual = np.linalg.norm(np.minimum(z[ids], actual_gap), np.inf)
            if actual_residual > 1.05 * TOL:
                raise RuntimeError(
                    f"Recovered displacement fails the contact check: {actual_residual:.3e}."
                )
        candidate = np.zeros(len(bem.cells))
        candidate[bem.contact] = np.all(inside[bem.pressure_cells], axis=1)
        body_file, sphere_file = f"body_{k:04d}.vtu", f"sphere_{k:04d}.vtu"
        write_vtu(
            out / body_file,
            bem.points + u,
            bem.cells,
            {"u": u, "tc_nodal": tc_nodes},
            {
                "tc": tc,
                "traction": traction,
                "gap": gaps,
                "contact_candidate": candidate,
            },
        )
        sp, sc = sphere_mesh(center, radius)
        write_vtu(out / sphere_file, sp, sc)
        for part, name, filename in (
            (0, "body", body_file),
            (1, "sphere", sphere_file),
        ):
            ET.SubElement(
                collection,
                "DataSet",
                timestep=str(k),
                group=name,
                part=str(part),
                file=filename,
            )
        ET.ElementTree(vtk).write(
            out / "ironing.pvd", encoding="utf-8", xml_declaration=True
        )
        total_force = bem.force_scale * np.sum(z)
        history.append(
            (
                cx,
                total_force,
                info["residual"],
                info["cg_iterations"],
                info["corrections"],
                equation_error,
            )
        )
        print(
            f"{k+1:02d}/{nsteps}: x={cx:.3f}, Fz={total_force:.6e}, "
            f"CG={info['cg_iterations']}, corrections={info['corrections']}, "
            f"LCP={info['residual']:.2e}, BEM={equation_error:.2e}",
            flush=True,
        )
    print(
        f"Open {out/'ironing.pvd'} in ParaView. The exported body is already deformed."
    )
    return bem, np.asarray(history)


if __name__ == "__main__":
    run()
