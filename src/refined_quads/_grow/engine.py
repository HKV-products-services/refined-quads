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
    Candidates,
    make_valid,
    prepare_refinement_areas,
    required_levels,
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
        If the new cells would need an existing lattice square to change (a growth
        area finer than the existing cells next to it).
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
    # level, so the new side gets the transition rows generate would lay around them.
    seam = _seam_squares(existing.leaves, start, grid)
    finer = [(geom, lvl) for geom, lvl in areas if lvl > 0]
    growth = prepare_refinement_areas(finer, cell_size, transition_rows, report)
    seam_areas = [(grid.box(*leaf[:4]), leaf[4]) for leaf in seam if leaf[4] > 0]
    candidates = prepare_refinement_areas(finer + seam_areas, cell_size, transition_rows, report)
    limit = _SeamLimit(seam, grid, growth)
    queue = existing_cells(start, grid, candidates)
    new_leaves = build_quadtree(queue, grid, candidates, report, limit=limit)
    if limit.too_fine:
        raise NotImplementedError(_frozen_message(limit.too_fine, grid))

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
    new_cells = _remove_water(vertices, cells, new_cells, water)
    if not new_cells:
        raise InputError("no new cells are left; check the growth areas and water areas")
    report(100, f"Quad Grid: done - {len(new_cells)} new elements.")
    return vertices, new_cells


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
    """Keep new squares from becoming finer than an existing square they share a side with.

    A new square may split only when its children are not finer than every existing
    square along its sides; otherwise those squares would get a midpoint on a side.
    Squares that a growth area itself (not a seam square) wants finer than that are
    recorded in ``too_fine``: growing finer than the seam is not supported yet.
    """

    def __init__(self, seam: list[Leaf], grid: Grid, growth: Candidates) -> None:
        self.grid = grid
        self.growth = growth
        keys = np.asarray([leaf[:4] for leaf in seam], dtype=np.int64).reshape(-1, 4)
        self.boxes = grid.boxes(keys)
        self.levels = np.asarray([leaf[4] for leaf in seam], dtype=np.int64)
        self.tree = STRtree(self.boxes) if len(seam) else None
        self.too_fine: list[Key] = []

    def __call__(
        self, keys: NDArray[np.int64], level: NDArray[np.int64], req: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Tell which of these squares, which need a finer level, may split."""
        if self.tree is None:
            return np.ones(len(keys), dtype=bool)
        boxes = self.grid.boxes(keys)
        i, j = self.tree.query(boxes, predicate="touches")
        shared = shapely.length(shapely.intersection(boxes[i], self.boxes[j])) > 0
        cap = np.full(len(keys), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(cap, i[shared], self.levels[j[shared]])
        allowed: NDArray[np.bool_] = level + 1 <= cap
        blocked = np.flatnonzero(~allowed)
        cands = self.growth.query(boxes[blocked]) if blocked.size else []
        tested = [k for k, c in enumerate(cands) if c]
        if tested:
            rows = blocked[tested]
            want, _, _ = required_levels(
                boxes[rows],
                np.zeros(len(rows), dtype=np.int64),
                [cands[k] for k in tested],
                self.growth.items,
            )
            too_fine = rows[want > cap[rows]]
            self.too_fine += [(a, b, c, d) for a, b, c, d in keys[too_fine].tolist()]
        return allowed


def _frozen_message(keys: list[Key], grid: Grid) -> str:
    """Describe existing squares that the new cells would split or re-pattern."""
    x0, y0, x1, y1 = keys[0]
    cx = grid.ox + (x0 + x1) / 2 * grid.unit
    cy = grid.oy + (y0 + y1) / 2 * grid.unit
    return (
        f"the new cells would change {len(keys)} existing lattice squares, for example at "
        f"({cx:.3f}, {cy:.3f}); growing finer than the existing cells next to the new area "
        "is not supported yet"
    )


def _remove_water(
    vertices: NDArray[np.float64],
    cells: list[list[int]],
    new_cells: list[list[int]],
    water: WaterAreas,
) -> list[list[int]]:
    """Clip the new cells along the water areas; existing cells always stay."""
    polygons = list(water.geometries)
    if not polygons or not new_cells:
        return new_cells
    region = shapely.union_all([shapely.Polygon(vertices[c]) for c in new_cells])
    within = [p for p in (shapely.intersection(w, region) for w in polygons) if not p.is_empty]
    if not within:
        return new_cells
    kept = {tuple(sorted(c)) for c in _clip_cells(vertices, cells, within, water.rule)}
    return [c for c in new_cells if tuple(sorted(c)) in kept]
