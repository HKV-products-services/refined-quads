"""Clip a finished mesh cell by cell, with the rules of MeshKernel's ``mesh2d_delete``.

The model-building workflow (hydrolib-core's ``mesh2d_clip`` as patched in qgis_dhydamo)
generates the mesh without water and then deletes cells with MeshKernel: one
``mesh2d_delete`` per part of the (merged) water polygon, holes as inner rings. This
module applies the same rules itself, read from MeshKernel 8.4.0 (``Mesh2D::DeleteMesh``),
on only the cells around each part, so the time grows with the size of the water areas
and not with the size of the mesh times their number:

1. A cell is a candidate when the part contains its centre (``"centre"``, MeshKernel's
   circumcentre, see :func:`_centre`), when all its nodes lie in the part and the part's
   boundary does not cross it (``"inside"``), or when all its nodes lie in the part or
   the part's boundary crosses it (``"touches"``). A point on the outer ring counts as
   inside, a point on a hole's ring as outside.
2. An edge goes when every cell next to it (one on the edge of the mesh) is a candidate.
3. A candidate goes when one of its edges goes; MeshKernel derives the cells from the
   remaining edges again, so a candidate whose edges all remain comes back.

The parts are deleted in order, each on the cells the previous ones left; a cell's
centre depends on which of its neighbours are still there.

A small hole can remain: every program that builds the cells from nodes and edges with
MeshKernel (hydrolib's ``mesh2d_from_netcdf``, the D-HYDRO GUI) makes it one cell, often
a hexagon that D-Flow FM rejects as not orthogonal. Such holes keep their cells.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray
from shapely.geometry.base import BaseGeometry

from refined_quads._generate.areas import make_valid
from refined_quads.errors import InputError

#: The water removal rules (MeshKernel's FACES_WITH_INCLUDED_CIRCUMCENTERS,
#: INSIDE_NOT_INTERSECTED and INSIDE_AND_INTERSECTED).
RULES = ("centre", "inside", "touches")

#: MeshKernel's limits for the circumcentre iteration and for the cells it finds.
_ITERATIONS = 100
_TOLERANCE = 1e-15
_MAX_RING = 6


def clip_cells(
    vertices: ArrayLike,
    cells: Iterable[Sequence[int]],
    water_areas: Iterable[BaseGeometry],
    water_removal: str = "centre",
) -> list[list[int]]:
    """Clip any 2D mesh along water areas with the rules of MeshKernel's mesh deletion.

    The same clip as ``generate`` and ``refine`` apply, for a mesh of any cells
    (triangles, quads, mixed; not only a refined quad mesh), without MeshKernel and
    on only the cells around each water area.

    Parameters
    ----------
    vertices : array_like of float, shape (n, 2)
        Node coordinates, in a projected CRS.
    cells : iterable of sequence of int
        Node indices (0-based) of each cell, at least three, without padding.
    water_areas : iterable of shapely.Polygon or shapely.MultiPolygon
        Water areas, in the CRS of ``vertices``; merged before clipping.
    water_removal : {"centre", "inside", "touches"}, default "centre"
        Water removal rule: a cell is removed when the water area contains its
        circumcentre, when it lies completely inside it, or as soon as it touches it.

    Returns
    -------
    list of list of int
        The cells that are kept, in the order of ``cells``. A cell whose removal would
        leave a closable hole (a ring of at most six nodes, that MeshKernel makes one
        cell of) is kept.

    Raises
    ------
    InputError
        If the water removal rule is unknown, ``vertices`` does not have shape (n, 2)
        or is not finite, a cell has fewer than three nodes or refers to a missing
        node, or a water area is not a non-empty (multi)polygon. An invalid water area
        is made valid with a logged warning.
    """
    if water_removal not in RULES:
        raise InputError(
            f"unknown water removal rule {water_removal!r}; choose from {', '.join(RULES)}"
        )
    xy = np.array(vertices, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise InputError(f"vertices must have shape (n, 2), got {xy.shape}")
    if not np.isfinite(xy).all():
        raise InputError("vertex coordinates must be finite")
    rows = [[int(v) for v in cell] for cell in cells]
    if any(len(cell) < 3 for cell in rows):
        raise InputError("every cell needs at least three nodes")
    flat = np.fromiter((v for cell in rows for v in cell), dtype=np.int64)
    if ((flat < 0) | (flat >= len(xy))).any():
        raise InputError("cells refer to nodes that do not exist")
    areas = []
    for i, geom in enumerate(water_areas):
        if not isinstance(geom, BaseGeometry) or geom.geom_type not in _POLYGONAL:
            kind = geom.geom_type if isinstance(geom, BaseGeometry) else type(geom).__name__
            raise InputError(f"water area {i} must be a Polygon or MultiPolygon, got {kind}")
        if geom.is_empty:
            raise InputError(f"water area {i} is empty")
        areas.append(make_valid(geom, f"water area {i}"))
    # Cells are compared on their sorted node indices, as in the clip itself.
    kept = {tuple(sorted(cell)) for cell in _clip_cells(xy, rows, areas, water_removal)}
    return [cell for cell in rows if tuple(sorted(cell)) in kept]


_POLYGONAL = ("Polygon", "MultiPolygon")


def _clip_cells(
    vertices: NDArray[np.float64],
    cells: list[list[int]],
    polygons: Sequence[BaseGeometry],
    rule: str,
    protected: NDArray[np.bool_] | None = None,
) -> list[list[int]]:
    """Delete the cells that MeshKernel deletes for the polygons and the rule.

    The unchecked clip behind :func:`clip_cells`, for input that is already valid.

    Parameters
    ----------
    vertices : numpy.ndarray of float, shape (n, 2)
        Node coordinates.
    cells : list of list of int
        Node indices per cell.
    polygons : sequence of shapely geometry
        Water areas (and holes of the domain); merged before clipping.
    rule : {"centre", "inside", "touches"}
        Water removal rule.
    protected : numpy.ndarray of bool, optional
        Per cell whether it always stays, as a neighbour that is never deleted (the
        existing cells when growing).

    Returns
    -------
    list of list of int
        The cells that are kept, plus the deleted cells of every hole that MeshKernel
        would make a cell of when it builds the cells from nodes and edges (see
        :func:`closable_holes`).
    """
    if rule not in RULES:
        raise ValueError(f"unknown water removal rule {rule!r}")
    parts = _parts(polygons)
    if not parts or not cells:
        return cells
    mesh = _Cells(vertices, cells, protected)
    for part in parts:
        mesh.delete(part, rule)
    deleted = np.flatnonzero(~mesh.present)
    if not deleted.size:
        return cells
    # Only cells near a deleted one can bound a hole or be one: two rings of node
    # neighbours around the deleted cells.
    local = mesh.node_neighbours(mesh.node_neighbours(deleted))
    in_local = np.zeros(len(cells), dtype=bool)
    in_local[local] = True
    restored = _keep_closable_holes(
        vertices,
        [cells[i] for i in local.tolist()],
        [cells[i] for i in local.tolist() if mesh.present[i]],
    )
    return [cells[i] for i in np.flatnonzero(mesh.present & ~in_local).tolist()] + restored


class _Cells:
    """The cells with their neighbours across edges, and which of them are still there.

    Cells are stored flat: the nodes of cell ``i`` are ``flat[start[i]:start[i] + size[i]]``,
    counterclockwise as MeshKernel finds them, and ``across`` holds per edge (node k to
    k + 1) the cell on its other side, or -1.
    """

    def __init__(
        self,
        vertices: NDArray[np.float64],
        cells: list[list[int]],
        protected: NDArray[np.bool_] | None = None,
    ) -> None:
        self.vertices = vertices
        n = len(cells)
        self.deletable = np.ones(n, dtype=bool) if protected is None else ~protected
        self.size = np.fromiter((len(c) for c in cells), dtype=np.int64, count=n)
        self.start = np.concatenate([[0], np.cumsum(self.size)[:-1]])
        flat = np.fromiter((v for c in cells for v in c), dtype=np.int64)
        following = np.arange(1, len(flat) + 1)
        following[self.start + self.size - 1] = self.start
        clockwise = np.flatnonzero(_signed_areas(vertices, flat, following, self.start) < 0.0)
        for i in clockwise.tolist():
            s, e = self.start[i], self.start[i] + self.size[i]
            flat[s:e] = flat[s:e][::-1]
        self.flat = flat
        xy = vertices[flat]
        centroids = np.add.reduceat(xy, self.start, axis=0) / self.size[:, None]
        # A cell that meets a part lies within its longest diagonal of it.
        lo = np.minimum.reduceat(xy, self.start, axis=0)
        hi = np.maximum.reduceat(xy, self.start, axis=0)
        self.reach = float(np.max(np.hypot(*(hi - lo).T)))
        self.tree = shapely.STRtree(np.asarray(shapely.points(centroids), dtype=object))
        owner = np.repeat(np.arange(n), self.size)
        a, b = flat, flat[following]
        key = np.minimum(a, b) * (int(flat.max()) + 1) + np.maximum(a, b)
        order = np.argsort(key, kind="stable")
        self.across = np.full(len(flat), -1, dtype=np.int64)
        same = np.flatnonzero(key[order][1:] == key[order][:-1])
        self.across[order[same]] = owner[order[same + 1]]
        self.across[order[same + 1]] = owner[order[same]]
        by_node = np.argsort(flat, kind="stable")
        self.node_cells = owner[by_node]
        self.node_start = np.searchsorted(flat[by_node], np.arange(len(vertices) + 1))
        self.present = np.ones(n, dtype=bool)

    def node_neighbours(self, idx: NDArray[np.int64]) -> NDArray[np.int64]:
        """``idx`` and every cell that shares a node with one of them, sorted."""
        nodes = np.unique(self.flat[_ranges(self.start[idx], self.size[idx])])
        return np.unique(
            self.node_cells[_ranges(self.node_start[nodes], np.diff(self.node_start)[nodes])]
        )

    def delete(self, part: shapely.Polygon, rule: str) -> None:
        """Delete the cells that one ``mesh2d_delete`` with ``part`` deletes."""
        near = self.tree.query(shapely.buffer(part, self.reach), predicate="intersects")
        near = np.sort(near[self.present[near] & self.deletable[near]])
        if not near.size:
            return
        candidate = near[self._candidates(near, part, rule)]
        if not candidate.size:
            return
        is_candidate = np.zeros(len(self.present), dtype=bool)
        is_candidate[candidate] = True
        edges = _ranges(self.start[candidate], self.size[candidate])
        other = self.across[edges]
        # An edge goes when the cell across is gone or missing, or also a candidate.
        goes = (
            (other < 0) | ~self.present[np.maximum(other, 0)] | is_candidate[np.maximum(other, 0)]
        )
        owner = np.repeat(candidate, self.size[candidate])
        self.present[np.unique(owner[goes])] = False

    def _candidates(
        self, near: NDArray[np.int64], part: shapely.Polygon, rule: str
    ) -> NDArray[np.bool_]:
        if rule == "centre":
            return _contains(part, self._centres(near))
        nodes = self.flat[_ranges(self.start[near], self.size[near])]
        node_in = _contains(part, self.vertices[nodes])
        nodes_in = np.logical_and.reduceat(
            node_in, np.concatenate([[0], np.cumsum(self.size[near])[:-1]])
        )
        rings = shapely.linearrings(
            self.vertices[nodes], indices=np.repeat(np.arange(len(near)), self.size[near])
        )
        crossed = shapely.intersects(part.boundary, rings)
        if rule == "inside":
            return nodes_in & ~crossed
        return nodes_in | crossed

    def _centres(self, near: NDArray[np.int64]) -> NDArray[np.float64]:
        """MeshKernel's circumcentres of the cells ``near`` with the neighbours left."""
        out = np.empty((len(near), 2))
        sizes = self.size[near]
        for n in np.unique(sizes).tolist():
            sel = np.flatnonzero(sizes == n)
            pos = self.start[near[sel]][:, None] + np.arange(n)
            other = self.across[pos]
            interior = (other >= 0) & self.present[np.maximum(other, 0)]
            out[sel] = _centres(self.vertices[self.flat[pos]], interior)
        return out


def _ranges(start: NDArray[np.int64], size: NDArray[np.int64]) -> NDArray[np.int64]:
    """Concatenated ``arange(start[i], start[i] + size[i])``."""
    if not len(size):
        return np.empty(0, dtype=np.int64)
    offsets = np.repeat(start - np.concatenate([[0], np.cumsum(size)[:-1]]), size)
    result: NDArray[np.int64] = np.arange(int(size.sum()), dtype=np.int64) + offsets
    return result


def _signed_areas(
    vertices: NDArray[np.float64],
    flat: NDArray[np.int64],
    following: NDArray[np.int64],
    start: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Signed area per cell (shoelace, relative to its first node)."""
    first = np.repeat(vertices[flat[start]], np.diff(np.append(start, len(flat))), axis=0)
    q = vertices[flat] - first
    r = vertices[flat[following]] - first
    return 0.5 * np.add.reduceat(q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0], start)


def _centres(p: NDArray[np.float64], interior: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Compute MeshKernel 8.4.0's circumcentres of cells of n nodes (``ComputeFaceCircumcenters``).

    Parameters
    ----------
    p : numpy.ndarray of float, shape (m, n, 2)
        The nodes per cell, counterclockwise.
    interior : numpy.ndarray of bool, shape (m, n)
        Per edge (node k to k + 1) whether a cell lies on its other side.

    Notes
    -----
    Without interior edges the area centroid. Otherwise, starting from the node
    average: for a triangle the circumcentre; for a cell with two or more interior
    edges the point where their perpendicular bisectors meet, found by MeshKernel's
    iteration; else the node average. A point outside the cell moves to where the
    segment from the node average crosses the cell's edge. The arithmetic follows
    MeshKernel's order of operations.
    """
    n = p.shape[1]
    average = p[:, 0].copy()
    for k in range(1, n):
        average += p[:, k]
    average /= n
    centre = average.copy()
    if n == 3:
        d2, d3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        den = d2[:, 1] * d3[:, 0] - d3[:, 1] * d2[:, 0]
        safe = np.where(np.abs(den) > 0.0, den, 1.0)
        z = np.where(
            np.abs(den) > 0.0,
            (d2[:, 0] * (d2[:, 0] - d3[:, 0]) + d2[:, 1] * (d2[:, 1] - d3[:, 1])) / safe,
            0.0,
        )
        centre = np.column_stack(
            [
                p[:, 0, 0] + 0.5 * (d3[:, 0] - z * d3[:, 1]),
                p[:, 0, 1] + 0.5 * (d3[:, 1] + z * d3[:, 0]),
            ]
        )
    else:
        it_rows = np.flatnonzero(interior.sum(axis=1) > 1)
        if it_rows.size:
            centre[it_rows] = _iterate(p[it_rows], interior[it_rows], average[it_rows])
    outside = np.flatnonzero(~_in_cells(centre, p))
    for i in outside.tolist():
        for k in range(n):
            hit = _crossing(average[i], centre[i], p[i, k], p[i, (k + 1) % n])
            if hit is not None:
                centre[i] = hit
                break
    none = np.flatnonzero(~interior.any(axis=1))
    if none.size:
        centre[none] = _area_centroids(p[none])
    return centre


def _iterate(
    p: NDArray[np.float64], interior: NDArray[np.bool_], average: NDArray[np.float64]
) -> NDArray[np.float64]:
    """MeshKernel's circumcentre iteration (``ComputeCircumCenter``), row by row in step."""
    m, n, _ = p.shape
    nxt = np.roll(np.arange(n), -1)
    middle = (p + p[:, nxt]) * 0.5
    tangent = p[:, nxt] - p
    length = np.hypot(tangent[..., 0], tangent[..., 1])
    tangent = tangent / np.where(length > 0.0, length, 1.0)[..., None]
    centre = average.copy()
    active = np.arange(m)
    for it in range(_ITERATIONS):
        previous = centre[active].copy()
        current = previous.copy()
        for k in range(n):
            use = interior[active, k]
            delta = previous - middle[active, k]
            t = tangent[active, k]
            increment = -0.1 * (delta[:, 0] * t[:, 0] + delta[:, 1] * t[:, 1])
            current[use] += increment[use, None] * t[use]
        centre[active] = current
        if it > 0:
            moved = np.hypot(*(current - previous).T)
            active = active[moved >= _TOLERANCE]
            if not active.size:
                break
    return centre


def _area_centroids(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Area centroids relative to a reference point, as MeshKernel computes them."""
    ref = p.min(axis=1)
    q = p - ref[:, None]
    r = np.roll(q, -1, axis=1)
    cross = q[..., 0] * r[..., 1] - q[..., 1] * r[..., 0]
    area = 0.5 * cross.sum(axis=1)
    area = np.where(np.abs(area) >= 1e-8, area, 1e-8)
    middle = 0.5 * (q + r)
    return ref + (cross[..., None] * middle).sum(axis=1) / (3.0 * area)[:, None]


def _signed_area(p: NDArray[np.float64]) -> float:
    q = p - p[0]
    r = np.roll(q, -1, axis=0)
    return 0.5 * float((q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0]).sum())


def _in_cells(point: NDArray[np.float64], p: NDArray[np.float64]) -> NDArray[np.bool_]:
    """MeshKernel's ``IsPointInPolygonNodes`` per row: inside or on an edge's line counts."""
    m, n, _ = p.shape
    inside = (p.min(axis=1) <= point).all(axis=1) & (point <= p.max(axis=1)).all(axis=1)
    on_line = np.zeros(m, dtype=bool)
    winding = np.zeros(m, dtype=np.int64)
    for k in range(n):
        a, b = p[:, k], p[:, (k + 1) % n]
        cross = (b[:, 0] - a[:, 0]) * (point[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            point[:, 0] - a[:, 0]
        )
        on_line |= cross == 0.0
        up = (a[:, 1] <= point[:, 1]) & (b[:, 1] > point[:, 1]) & (cross > 0.0)
        down = (a[:, 1] > point[:, 1]) & (b[:, 1] <= point[:, 1]) & (cross < 0.0)
        winding += up.astype(np.int64) - down.astype(np.int64)
    result: NDArray[np.bool_] = inside & (on_line | (winding != 0))
    return result


def _crossing(
    a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64], d: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Return the point where segments ab and cd cross, or None."""
    r, s = b - a, d - c
    den = r[0] * s[1] - r[1] * s[0]
    if den == 0.0:
        return None
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
    u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        point: NDArray[np.float64] = a + t * r
        return point
    return None


def _contains(part: shapely.Polygon, xy: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Points in the part: on the outer ring inside, on a hole's ring outside."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    inside = shapely.intersects_xy(shapely.Polygon(part.exterior), xy[:, 0], xy[:, 1])
    for ring in part.interiors:
        inside &= ~shapely.intersects_xy(shapely.Polygon(ring), xy[:, 0], xy[:, 1])
    return np.asarray(inside, dtype=bool)


def closable_holes(
    vertices: NDArray[np.float64],
    cells: list[list[int]],
    known: set[tuple[int, ...]] | None = None,
) -> list[shapely.Polygon]:
    """Holes that MeshKernel makes a cell of when it builds the cells from nodes and edges.

    hydrolib (``mesh2d_from_netcdf``) and the D-HYDRO GUI give MeshKernel only the nodes
    and edges of a mesh; MeshKernel then finds the cells itself, and also closes a
    small hole (a counterclockwise ring of at most six distinct nodes) with one cell.

    Parameters
    ----------
    vertices : numpy.ndarray of float, shape (n, 2)
        Node coordinates.
    cells : list of list of int
        Node indices per cell.
    known : set of tuple of int, optional
        Cells (as sorted node indices) that are not holes; default ``cells``. Pass the
        cells of the whole mesh when ``cells`` is only a part of it.

    Returns
    -------
    list of shapely.Polygon
        One polygon per ring MeshKernel closes that is not a known cell.

    Notes
    -----
    A hole lies to the left of an edge walked against a cell's counterclockwise order
    where no cell lies on the other side. The ring is followed as a face of the graph of
    edges: at every node the next edge is the first one clockwise from the edge it came
    along.
    """
    if not cells:
        return []
    if known is None:
        known = {tuple(sorted(c)) for c in cells}
    ccw = [c if _signed_area(vertices[c]) >= 0.0 else c[::-1] for c in cells]
    directed = {(c[k], c[(k + 1) % len(c)]) for c in ccw for k in range(len(c))}
    neighbours: dict[int, set[int]] = {}
    for a, b in directed:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    order: dict[int, list[int]] = {}

    def around(v: int) -> list[int]:
        """Neighbours of v by angle, counterclockwise."""
        if v not in order:
            ns = list(neighbours[v])
            d = vertices[ns] - vertices[v]
            order[v] = [ns[k] for k in np.argsort(np.arctan2(d[:, 1], d[:, 0]), kind="stable")]
        return order[v]

    holes: dict[tuple[int, ...], list[int]] = {}
    walked: set[tuple[int, int]] = set()
    for a, b in directed:
        if (b, a) in directed or (b, a) in walked:
            continue
        ring, u, v = [b], b, a  # walk b -> a with the hole on the left
        while len(ring) <= _MAX_RING:
            walked.add((u, v))
            if v == ring[0]:
                break
            ring.append(v)
            ns = around(v)
            u, v = v, ns[(ns.index(u) - 1) % len(ns)]
        else:
            continue
        key = tuple(sorted(ring))
        if (
            len(ring) >= 3
            and len(set(ring)) == len(ring)
            and _signed_area(vertices[ring]) > 0.0
            and key not in known
        ):
            holes[key] = ring
    return [shapely.Polygon(vertices[r]) for r in holes.values()]


def _keep_closable_holes(
    vertices: NDArray[np.float64], cells: list[list[int]], clipped: list[list[int]]
) -> list[list[int]]:
    """Give back the deleted cells MeshKernel makes one cell of.

    Two cases, both a region of deleted cells inside a ring of at most six nodes:

    1. ``clipped`` holds the region as one cell that is not an original cell (MeshKernel's
       own clip did that with real water areas): that cell is replaced by the original
       cells.
    2. The region is open, but MeshKernel closes it when it builds the cells from nodes
       and edges (hydrolib, the D-HYDRO GUI): the original cells are put back. A hole
       can only be bounded by cells that share a node with a deleted cell, so only those
       are searched.

    A region counts only when deleted cells fill it exactly; other rings (around cells
    left out of the selection, or a hole that was already there when refining) are
    not this clip's. Filling a region completely with original cells cannot open a
    new one.
    """
    # Cells are compared on their sorted node indices.
    originals = {tuple(sorted(c)) for c in cells}
    kept = {tuple(sorted(c)) for c in clipped}
    deleted = [c for c in cells if tuple(sorted(c)) not in kept]
    if not deleted:
        return clipped
    centres = shapely.points(np.array([vertices[c].mean(axis=0) for c in deleted]))
    areas = np.array([shapely.Polygon(vertices[c]).area for c in deleted])

    def filling(region: shapely.Polygon) -> NDArray[np.int64] | None:
        inside = np.flatnonzero(shapely.covers(region, centres))
        if abs(areas[inside].sum() - region.area) <= 1e-6 * max(region.area, 1.0):
            return inside
        return None

    result: list[list[int]] = []
    for cell in clipped:
        inside = (
            None if tuple(sorted(cell)) in originals else filling(shapely.Polygon(vertices[cell]))
        )
        if inside is None:
            result.append(cell)
        else:
            result.extend(deleted[i] for i in inside)

    kept = {tuple(sorted(c)) for c in result}
    deleted_nodes = {v for c in deleted if tuple(sorted(c)) not in kept for v in c}
    border = [c for c in result if any(v in deleted_nodes for v in c)]
    for hole in closable_holes(vertices, border, known=kept):
        inside = filling(hole)
        if inside is not None:
            result.extend(deleted[i] for i in inside)
    return result


def _parts(polygons: Sequence[BaseGeometry]) -> list[shapely.Polygon]:
    """Merge the polygons and return the parts."""
    if not polygons:
        return []
    merged = shapely.union_all(np.asarray(list(polygons), dtype=object))
    parts = []
    for part in shapely.get_parts(merged):
        if not isinstance(part, shapely.Polygon) or part.is_empty or part.area <= 0.0:
            continue  # an intersection can leave lines or points; MeshKernel needs areas
        holes = [ring for ring in part.interiors if shapely.Polygon(ring).area > 0.0]
        parts.append(shapely.Polygon(part.exterior, holes))
    return parts
