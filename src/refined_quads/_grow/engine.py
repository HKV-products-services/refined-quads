"""The grow engine: new lattice squares outside the footprint, existing squares frozen.

Grow runs the steps of the generate engine on new lattice squares only. The existing
squares take part as neighbours, so that the 2:1 balance and the transition patterns
see them, but they are never split and their cells are emitted unchanged.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import STRtree
from shapely.geometry.base import BaseGeometry

from refined_quads._common.grid import Grid, Key, Leaf
from refined_quads._common.progress import Callback as Progress
from refined_quads._common.progress import Reporter
from refined_quads._generate.areas import (
    make_valid,
    prepare_refinement_areas,
)
from refined_quads._generate.balance import balance_2_to_1, eliminate_t_junctions
from refined_quads._generate.clip import _clip_cells
from refined_quads._generate.conformity import (
    count_hanging_nodes,
    head_to_toe,
    resolve_hanging_nodes,
)
from refined_quads._generate.engine import Existing, RawRepairError, _coordinates
from refined_quads._generate.faces import Nodes, emit_cells, split_sides
from refined_quads._generate.orthogonality import repair_orthogonality
from refined_quads._generate.quadtree import build_quadtree, existing_cells
from refined_quads._generate.select import WaterAreas, prepare_water, select_leaves
from refined_quads.errors import InputError, OrthogonalityRepairError

_log = logging.getLogger("refined_quads._generate.engine")

_NO_NEW_AREA = "the growth areas have no area outside the footprint of the mesh"


def grow_cells(
    existing: Existing,
    growth_areas: Sequence[tuple[BaseGeometry, int]],
    *,
    origin: tuple[float, float],
    cell_size: float,
    levels: int,
    transition_rows: Sequence[int],
    water_areas: Sequence[BaseGeometry] = (),
    water_removal: str = "centre",
    progress: Progress | None = None,
) -> tuple[NDArray[np.float64], list[list[int]]]:
    """Add lattice squares outside an existing mesh; the input is validated by the caller.

    Parameters
    ----------
    existing : Existing
        The recognised mesh, in lattice units of ``levels``.
    growth_areas : sequence of (shapely geometry, int)
        Polygons with the refinement level (0 or higher) of their new cells.
    origin : tuple of float
        Lattice point of index ``(0, 0)``.
    cell_size : float
        Base cell size.
    levels : int
        Highest refinement level of the result.
    transition_rows : sequence of int
        Per step from coarse to fine.
    water_areas : sequence of shapely geometry
        Remove new cells by the water removal rule.
    water_removal : {"centre", "inside", "touches"}
        Water removal rule.
    progress : callable, optional
        Called with ``(percent or None, message)``; a truthy result cancels.

    Returns
    -------
    vertices : numpy.ndarray of float, shape (n, 2)
        Node coordinates: the stored ones for existing nodes, then the new ones.
    new_cells : list of list of int
        Node indices of every new cell.

    Raises
    ------
    InputError
        If the growth areas add no new cell.
    NotImplementedError
        If the new cells would still need an existing lattice square to change.
    RawRepairError
        If the orthogonality repair does not close.
    """
    report = Reporter(progress)
    grid = Grid(ox=origin[0], oy=origin[1], unit=cell_size / (2**levels), cell_size=cell_size,
                levels=levels, nx=0, ny=0)  # fmt: skip
    areas = [
        (make_valid(geom, f"growth area {i}"), lvl) for i, (geom, lvl) in enumerate(growth_areas)
    ]
    region = shapely.union_all([geom for geom, _ in areas])
    water = prepare_water(water_areas, water_removal)

    old: dict[Key, int] = {leaf[:4]: leaf[4] for leaf in existing.leaves}
    start = _free_squares(old, region, grid)
    if not start:
        raise InputError(_NO_NEW_AREA)
    # The existing squares along the new area count as refinement areas of their own
    # level, so a coarser growth area gets the transition rows generate would lay around
    # them; towards a finer growth area the seam caps the level, so the transition rows
    # lie on the new side.
    seam = _seam_squares(existing.leaves, start, grid)
    finer = [(geom, lvl) for geom, lvl in areas if lvl > 0]
    seam_areas = [(grid.box(*leaf[:4]), leaf[4]) for leaf in seam if leaf[4] > 0]
    candidates = prepare_refinement_areas(finer + seam_areas, cell_size, transition_rows, report)
    limit = _SeamLimit(seam, grid, transition_rows)
    queue = existing_cells(start, grid, candidates)
    new_leaves = build_quadtree(queue, grid, candidates, report, limit=limit)

    report(40, "Quad Grid: 2:1 balancing...")
    cell_dict = dict(old)
    cell_dict.update((leaf[:4], leaf[4]) for leaf in new_leaves)
    balance_2_to_1(cell_dict, levels, report)
    report(43, "Quad Grid: T-junction elimination (three-side halving)...")
    eliminate_t_junctions(cell_dict, levels, report)
    split_old = [key for key, lvl in old.items() if cell_dict.get(key) != lvl]
    if split_old:
        raise NotImplementedError(_frozen_message(split_old, grid))

    report(50, "Quad Grid: selecting the new squares in the growth areas...")
    new = [(*key, lvl) for key, lvl in cell_dict.items() if key not in old]
    selected = select_leaves(new, region, grid)
    if not selected:
        raise InputError(_NO_NEW_AREA)
    _check_partial_squares(existing, selected, grid)
    _warn_short_of_level(areas, selected, grid)
    kept = [*existing.leaves, *selected]
    sides = split_sides({leaf[:4]: leaf[4] for leaf in kept}, kept)
    old_sides = split_sides(old, existing.leaves)
    resplit = [key for key in old if sides[key] != old_sides[key]]
    if resplit:
        raise NotImplementedError(_frozen_message(resplit, grid))

    report(70, f"Quad Grid: {len(selected)} new squares, building nodes...")
    nodes = Nodes(existing.points)
    cells = emit_cells(kept, sides, nodes, report, existing.cells_of)
    report(99, "Quad Grid: head-to-toe correction...")
    head_to_toe(cells, nodes, report)
    resolve_hanging_nodes(cells, nodes)
    hanging = count_hanging_nodes(cells, nodes)
    if hanging:
        _log.warning("[QuadRef] %d hanging nodes after the conformity pass", hanging)

    report(msg="Quad Grid: orthogonality check...")
    log = None if progress is None else (lambda m: progress(None, m))
    fixed = {tuple(sorted(c)) for cs in existing.cells_of.values() for c in cs}
    raw_cells = [list(c) for c in cells]  # the repair changes cells in place
    origin_xy = (grid.ox, grid.oy)
    try:
        repair_orthogonality(cells, nodes, origin_xy, grid.unit, log=log, fixed=fixed)
    except OrthogonalityRepairError as exc:
        raise RawRepairError(
            str(exc), exc.bad_points, _coordinates(nodes, grid, existing), raw_cells, origin_xy
        ) from None
    if not fixed <= {tuple(sorted(c)) for c in cells}:
        raise NotImplementedError(
            "the new cells would change existing cells along the seam; growing next to "
            "these cells is not supported yet"
        )

    vertices = _coordinates(nodes, grid, existing)
    new_cells = [c for c in cells if tuple(sorted(c)) not in fixed]
    new_cells = _remove_water(vertices, cells, new_cells, water, grid.cell_size)
    if not new_cells:
        raise InputError("no new cells are left; check the growth areas and water areas")
    old_cells = [c for c in cells if tuple(sorted(c)) in fixed]
    _warn_loose_parts(vertices, old_cells, new_cells)
    report(100, f"Quad Grid: done - {len(new_cells)} new elements.")
    return vertices, new_cells


def _edges(cell: list[int]) -> list[tuple[int, int]]:
    """Return the sides of a cell as sorted node pairs."""
    return [(min(a, b), max(a, b)) for a, b in zip(cell, cell[1:] + cell[:1], strict=True)]


def _warn_loose_parts(
    vertices: NDArray[np.float64], old_cells: list[list[int]], new_cells: list[list[int]]
) -> None:
    """Warn for each group of new cells that shares no side with an existing cell.

    New cells that share a side belong to one group; a group that touches the existing
    mesh at most in a node is a loose part (an island) of the result.
    """
    old_edges = {edge for cell in old_cells for edge in _edges(cell)}
    parent = list(range(len(new_cells)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_of: dict[tuple[int, int], int] = {}
    attached: set[int] = set()
    for i, cell in enumerate(new_cells):
        for edge in _edges(cell):
            if edge in old_edges:
                attached.add(i)
            j = first_of.setdefault(edge, i)
            if j != i:
                parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(new_cells)):
        groups.setdefault(root(i), []).append(i)
    for members in groups.values():
        if attached.isdisjoint(members):
            x, y = vertices[new_cells[members[0]]].mean(axis=0)
            _log.warning(
                "%d new cells near (%.3f, %.3f) share no side with the existing mesh: a loose part",
                len(members),
                x,
                y,
            )


def _free_squares(old: dict[Key, int], region: BaseGeometry, grid: Grid) -> list[Leaf]:
    """Return the largest lattice squares around the growth areas that hold no existing square.

    Base cells that touch the growth areas are split where they contain existing
    squares, until every part is an existing square or holds none; the parts that hold
    none are the start squares of the new quadtree.
    """
    ancestors: set[Key] = set()
    for (x0, y0, x1, _y1), lvl in old.items():
        side = x1 - x0
        for _ in range(lvl):
            side *= 2
            ax, ay = x0 // side * side, y0 // side * side
            key = (ax, ay, ax + side, ay + side)
            if key in ancestors:
                break
            ancestors.add(key)

    base = grid.base
    minx, miny, maxx, maxy = region.bounds
    i0 = math.floor((minx - grid.ox) / grid.cell_size)
    j0 = math.floor((miny - grid.oy) / grid.cell_size)
    i1 = math.ceil((maxx - grid.ox) / grid.cell_size)
    j1 = math.ceil((maxy - grid.oy) / grid.cell_size)
    gx, gy = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
    x0s = gx.ravel() * base
    y0s = gy.ravel() * base
    keys = np.column_stack([x0s, y0s, x0s + base, y0s + base]).astype(np.int64)
    shapely.prepare(region)
    touching = keys[shapely.intersects(region, grid.boxes(keys))]

    free: list[Leaf] = []
    stack: list[tuple[Key, int]] = [((a, b, c, d), 0) for a, b, c, d in touching.tolist()]
    while stack:
        key, lvl = stack.pop()
        if key in old:
            continue
        if key not in ancestors:
            free.append((*key, lvl))
            continue
        x0, y0, x1, y1 = key
        xm, ym = (x0 + x1) >> 1, (y0 + y1) >> 1
        children = ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1))
        stack.extend((child, lvl + 1) for child in children)
    return free


def _seam_squares(leaves: list[Leaf], start: list[Leaf], grid: Grid) -> list[Leaf]:
    """Return the existing squares that touch a free square, by a side or a corner."""
    if not leaves:
        return []
    boxes = grid.boxes(np.asarray([leaf[:4] for leaf in leaves], dtype=np.int64))
    free = grid.boxes(np.asarray([leaf[:4] for leaf in start], dtype=np.int64))
    _, found = STRtree(boxes).query(free, predicate="intersects")
    return [leaves[j] for j in np.unique(found).tolist()]


class _SeamLimit:
    """Cap the level of new squares by their distance to the seam.

    Next to an existing square of level ``s`` a new square may not be finer than
    ``s``, or the existing square would get a node in the middle of a side. Further
    away the cap rises one level per band: a new square at lattice distance ``d``
    from it may have level ``k + 1`` only when ``d >= B_k``, with ``B_s`` the side of
    a square of level ``s`` (one row of level ``s``, which takes the transition
    pattern towards the finer rows) and ``B_k = B_(k-1) + rows_k`` for ``k > s``,
    ``rows_k`` being the transition rows of the step to level ``k`` (at least one) in
    squares of that level. So the transition rows from the seam to a finer growth area
    lie completely on the new side, and no square ends up finer than a neighbour
    allows. Distances are exact, in lattice units.
    """

    def __init__(self, seam: list[Leaf], grid: Grid, transition_rows: Sequence[int]) -> None:
        levels = grid.levels
        capping = [leaf for leaf in seam if leaf[4] < levels]
        self.keys = np.asarray([leaf[:4] for leaf in capping], dtype=np.int64).reshape(-1, 4)
        self.levels = np.asarray([leaf[4] for leaf in capping], dtype=np.int64)
        # bounds[s, k]: squared distance from a square of level s beyond which level k + 1
        # is allowed; levels below s never bind.
        bounds = np.zeros((levels + 1, levels), dtype=np.int64)
        for s in range(levels):
            b = 2 ** (levels - s)
            for k in range(s, levels):
                if k > s:
                    b += max(transition_rows[k - 1], 1) * 2 ** (levels - k)
                bounds[s, k] = b * b
        self.bounds = bounds
        reach = int(np.sqrt(bounds.max())) + 1 if levels else 0
        self.reach = reach
        self.tree = STRtree(_unit_boxes(self.keys)) if len(capping) else None

    def __call__(
        self, keys: NDArray[np.int64], level: NDArray[np.int64], req: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Tell which of these squares, which need a finer level, may split."""
        if self.tree is None:
            return np.ones(len(keys), dtype=bool)
        i, j = self.tree.query(_unit_boxes(keys), predicate="dwithin", distance=self.reach)
        a, b = keys[i], self.keys[j]
        dx = np.maximum(0, np.maximum(b[:, 0] - a[:, 2], a[:, 0] - b[:, 2]))
        dy = np.maximum(0, np.maximum(b[:, 1] - a[:, 3], a[:, 1] - b[:, 3]))
        d2 = dx * dx + dy * dy
        s = self.levels[j]
        # Level k + 1 is allowed when d2 >= bounds[s, k]; the cap is s plus the bands passed.
        passed = (d2[:, None] >= self.bounds[s]) & (np.arange(self.bounds.shape[1]) >= s[:, None])
        pair_cap = s + passed.sum(axis=1)
        cap = np.full(len(keys), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(cap, i, pair_cap)
        allowed: NDArray[np.bool_] = level + 1 <= cap
        return allowed


def _check_partial_squares(existing: Existing, selected: list[Leaf], grid: Grid) -> None:
    """Refuse new squares along the empty part of a partly filled existing square.

    A lattice square whose cells were partly removed (by the water clip) keeps its
    gap; with new cells around it the gap could become a closable hole. Completing
    such squares is not supported.
    """
    if existing.partial is None or existing.footprint is None:
        return
    missing = shapely.difference(existing.partial, existing.footprint)
    if missing.is_empty:
        return
    boxes = grid.boxes(np.asarray([leaf[:4] for leaf in selected], dtype=np.int64))
    near = boxes[shapely.intersects(missing, boxes)]
    meet = shapely.intersection(missing, near)
    along = near[(shapely.area(meet) > 0) | (shapely.length(meet) > 0)]
    if not len(along):
        return
    x, y = shapely.intersection(missing, along[0]).representative_point().coords[0]
    raise NotImplementedError(
        f"{len(along)} new lattice squares border existing squares that are only partly "
        f"filled (cells removed along water), for example near ({x:.3f}, {y:.3f}); "
        "completing such squares is not supported: keep the growth areas away from them"
    )


def _unit_boxes(keys: NDArray[np.int64]) -> NDArray[np.object_]:
    """Return lattice squares as shapely boxes in lattice units."""
    return np.asarray(shapely.box(keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3]), dtype=object)


def _warn_short_of_level(
    areas: list[tuple[BaseGeometry, int]], selected: list[Leaf], grid: Grid
) -> None:
    """Warn for each polygon of a growth area whose new cells do not reach its level.

    Next to coarser existing cells the level rises through the transition rows; a
    polygon too narrow to hold them keeps only coarser cells.
    """
    keys = np.asarray([leaf[:4] for leaf in selected], dtype=np.int64)
    levels = np.asarray([leaf[4] for leaf in selected], dtype=np.int64)
    boxes = grid.boxes(keys)
    tree = STRtree(boxes)
    for i, (geom, target) in enumerate(areas):
        if target == 0:
            continue
        for part in shapely.get_parts(geom):
            idx = tree.query(part, predicate="intersects")
            idx = idx[shapely.area(shapely.intersection(boxes[idx], part)) > 0]
            if not idx.size or levels[idx].max() >= target:
                continue
            x, y = shapely.union_all(boxes[idx]).representative_point().coords[0]
            _log.warning(
                "growth area %d: its new cells near (%.3f, %.3f) reach level %d, not %d; "
                "the area is too narrow for the transition rows from the existing cells",
                i,
                x,
                y,
                int(levels[idx].max()),
                target,
            )


def _frozen_message(keys: list[Key], grid: Grid) -> str:
    """Describe existing squares that the new cells would split or re-pattern."""
    x0, y0, x1, y1 = keys[0]
    cx = grid.ox + (x0 + x1) / 2 * grid.unit
    cy = grid.oy + (y0 + y1) / 2 * grid.unit
    return (
        f"the new cells would change {len(keys)} existing lattice squares, for example at "
        f"({cx:.3f}, {cy:.3f}); growing next to these cells is not supported yet"
    )


def _remove_water(
    vertices: NDArray[np.float64],
    cells: list[list[int]],
    new_cells: list[list[int]],
    water: WaterAreas,
    margin: float,
) -> list[list[int]]:
    """Clip the new cells along the water areas; existing cells always stay.

    The rule sees the water areas as they are, and the existing cells as neighbours
    that are never deleted. Only water areas within ``margin`` of a new cell count.
    """
    if not len(water.geometries) or not new_cells:
        return new_cells
    xy = vertices[np.unique(np.fromiter((v for c in new_cells for v in c), dtype=np.int64))]
    near = shapely.box(*(xy.min(axis=0) - margin), *(xy.max(axis=0) + margin))
    polygons = [w for w in water.geometries if shapely.intersects(w, near)]
    if not polygons:
        return new_cells
    new = {tuple(sorted(c)) for c in new_cells}
    protected = np.array([tuple(sorted(c)) not in new for c in cells])
    kept = {tuple(sorted(c)) for c in _clip_cells(vertices, cells, polygons, water.rule, protected)}
    return [c for c in new_cells if tuple(sorted(c)) in kept]
