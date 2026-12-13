"""Grow an existing refined quad mesh outside its footprint."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from refined_quads._generate.engine import WATER_REMOVAL_RULES, RawRepairError
from refined_quads._generate.generate import (
    WaterRemovalRule,
    _check_polygonal,
    _in_mesh_crs,
    _integer,
    _ProgressAdapter,
    _to_mesh,
    _transition_rows,
    counterclockwise,
)
from refined_quads._grow.engine import grow_cells
from refined_quads._io.gis import Areas, is_frame
from refined_quads._refine.refine import _recognise, _water
from refined_quads.errors import InputError, OrthogonalityRepairError
from refined_quads.mesh import GrowResult, Lattice, Mesh


def grow(
    mesh: Mesh,
    growth_areas: Iterable[tuple[BaseGeometry, int]] | Areas,
    *,
    transition_rows: int | Sequence[int] = 1,
    water_areas: Iterable[BaseGeometry] | Areas = (),
    water_removal: WaterRemovalRule = "centre",
    crs: CRS | str | int | None = None,
    progress: Callable[[float, str], object] | None = None,
) -> GrowResult:
    """Grow an existing mesh: add cells where growth areas lie outside its footprint.

    The lattice and the lattice squares are recognised from the cells of the mesh, as
    for :func:`refine`. New lattice squares fill the parts of the growth areas outside
    the footprint; a new square is kept whole when it overlaps a growth area, so the
    new outer edge follows the lattice. Every existing cell stays exactly as it is,
    nodes included: the transitions are made on the new side of the seam. There the
    existing squares count as refinement areas of their own level, so a coarser growth
    area gets the transition rows :func:`generate` would lay around them, and a new
    square is never finer than an existing square it shares a side with. Towards a
    finer growth area the level rises from the seam: one row at the level of the
    existing square, which takes the transition pattern, then the transition rows of
    every step (at least one each) up to the level of the area. A growth area too
    narrow for that keeps coarser cells, with a logged warning that gives the location.
    Empty lattice squares inside the footprint (a hole) are filled like those outside it.
    New cells that share no side with an existing cell (a loose part, such as a growth
    area apart from the mesh) are kept, with a logged warning per part. See the guide
    [Grow an existing mesh](../how-to/grow.qmd).

    Parameters
    ----------
    mesh : Mesh
        The existing mesh, for example from :func:`read_ugrid`.
    growth_areas : iterable of (shapely geometry, int), or Areas
        Polygons paired with the refinement level of their new cells (0 or higher,
        relative to the base cell of the mesh). Where they overlap, the highest
        level wins.
    transition_rows : int or sequence of int
        Transition rows per level step from coarse to fine, as for :func:`refine`:
        one value per step up to the highest level of the result (that of the mesh
        or of the growth areas, whichever is higher), or one value for every step;
        each at least 0.
    water_areas : iterable of shapely geometry, or Areas
        New cells are removed by the water removal rule, with the existing cells as
        neighbours that always stay.
    water_removal : {"centre", "inside", "touches"}
        Water removal rule.
    crs : pyproj.CRS or str or int, optional
        CRS of input without CRS (shapely geometries) when the mesh has a CRS; input
        with its own CRS is transformed to the CRS of the mesh.
    progress : callable, optional
        As for :func:`generate`.

    Returns
    -------
    GrowResult
        The new mesh (lattice levels raised if a growth area is finer) and the number
        of existing cells. The existing faces come first, in their order and with
        their node indices; every existing node keeps its index.

    Raises
    ------
    MeshRecognitionError
        If the mesh is not a refined quad mesh (as :func:`refine`).
    InputError
        For invalid areas, transition rows, CRS or water removal rule, and when the
        growth areas have no area outside the footprint or leave no new cell.
    NotImplementedError
        If new cells would border the empty part of an existing lattice square that is
        only partly filled (transition cells removed along water); completing such
        squares is not supported. Also if the new cells would still need an existing
        cell to change, which can happen where the footprint has a narrow notch with
        existing cells of different levels on several sides.
    OrthogonalityRepairError
        If the orthogonality repair cannot close; it carries the raw mesh.
    Cancelled
        If the progress callback returned ``True``.

    Examples
    --------
    >>> from shapely import box
    >>> from refined_quads import generate
    >>> mesh = generate(box(0, 0, 200, 100), cell_size=25.0, crs="EPSG:28992")
    >>> result = grow(mesh, [(box(200, 0, 300, 100), 0)], crs="EPSG:28992")
    >>> result.n_existing, len(result.mesh.faces)
    (32, 48)
    """
    mesh_crs = mesh.crs
    areas = _growth_areas(growth_areas, crs, mesh_crs)
    levels = max(mesh.lattice.levels, max(level for _, level in areas))
    rows = _transition_rows(transition_rows, levels)
    water = _water(water_areas, crs, mesh_crs)
    if water_removal not in WATER_REMOVAL_RULES:
        allowed = ", ".join(repr(rule) for rule in WATER_REMOVAL_RULES)
        raise InputError(f"water removal rule must be one of {allowed}, got {water_removal!r}")

    lattice = mesh.lattice
    existing, _ = _recognise(mesh, 2 ** (levels - lattice.levels))
    new_lattice = Lattice(lattice.origin, lattice.cell_size, levels)
    try:
        vertices, new_cells = grow_cells(
            existing,
            areas,
            origin=lattice.origin,
            cell_size=lattice.cell_size,
            levels=levels,
            transition_rows=rows,
            water_areas=water,
            water_removal=water_removal,
            progress=None if progress is None else _ProgressAdapter(progress),
        )
    except RawRepairError as exc:
        raw = _to_mesh(exc.vertices, exc.cells, new_lattice, mesh_crs)
        raise OrthogonalityRepairError(str(exc), exc.bad_points, mesh=raw) from None
    nodes, faces = _append(mesh, vertices, new_cells)
    return GrowResult(Mesh(nodes, faces, new_lattice, crs=mesh_crs), len(mesh.faces))


def _append(
    mesh: Mesh, vertices: NDArray[np.float64], new_cells: list[list[int]]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Put the new cells after the faces of the mesh, and their new nodes after its nodes.

    The engine numbers the used nodes of the mesh first (compacted, in index order),
    then the nodes it created; only the created nodes that a new cell uses are added.
    """
    used = np.unique(mesh.faces[mesh.faces >= 0])
    sizes = np.fromiter((len(c) for c in new_cells), dtype=np.int64, count=len(new_cells))
    flat = np.fromiter((v for c in new_cells for v in c), dtype=np.int64, count=int(sizes.sum()))
    created = np.unique(flat[flat >= len(used)])
    number = np.empty(len(vertices), dtype=np.int64)
    number[: len(used)] = used
    number[created] = len(mesh.nodes) + np.arange(len(created))
    nodes = np.concatenate([mesh.nodes, vertices[created]])

    n_old, width_old = mesh.faces.shape
    width = max(width_old, int(sizes.max()))
    faces = np.full((n_old + len(new_cells), width), -1, dtype=np.int64)
    faces[:n_old, :width_old] = mesh.faces
    rows = n_old + np.repeat(np.arange(len(new_cells)), sizes)
    cols = np.arange(len(flat)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    faces[rows, cols] = number[flat]
    counterclockwise(faces[n_old:], nodes)
    return nodes, faces


def _growth_areas(
    value: object, crs: object, mesh_crs: CRS | None
) -> list[tuple[BaseGeometry, int]]:
    """Growth areas as (geometry, level) pairs in the CRS of the mesh; levels from 0."""
    if is_frame(value):
        raise InputError(
            "growth areas from a GeoDataFrame need their levels: pass (geometry, level) pairs"
        )
    if isinstance(value, Areas):
        if mesh_crs is None:
            raise InputError("the mesh has no CRS, so areas with a CRS cannot be transformed to it")
        if value.levels is None:
            raise InputError("growth areas need a level per polygon")
        pairs = list(zip(value.to_crs(mesh_crs).geometries, value.levels, strict=True))
        areas = [_growth_area(item, i) for i, item in enumerate(pairs)]
    elif isinstance(value, Iterable):
        areas = [_growth_area(item, i) for i, item in enumerate(value)]
        if areas and mesh_crs is not None:
            geoms, levels = zip(*areas, strict=True)
            transformed = _in_mesh_crs(geoms, crs, mesh_crs, "growth areas")
            areas = list(zip(transformed, levels, strict=True))
    else:
        raise InputError(f"growth areas must be (geometry, level) pairs, got {value!r}")
    if not areas:
        raise InputError("grow needs at least one growth area")
    return areas


def _growth_area(item: object, index: int) -> tuple[BaseGeometry, int]:
    if not isinstance(item, tuple | list) or len(item) != 2:
        raise InputError(f"growth area {index} must be a (geometry, level) pair, got {item!r}")
    geom, raw_level = item
    _check_polygonal(geom, f"growth area {index}")
    level = _integer(raw_level)
    if level is None or level < 0:
        raise InputError(
            f"growth area {index}: the level must be an integer of at least 0, got {raw_level!r}"
        )
    return geom, level
