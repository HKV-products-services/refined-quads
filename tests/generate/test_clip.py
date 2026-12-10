"""Cells MeshKernel would merge after the water clip keep their own cells (issue 20)."""

import logging

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon, box

import refined_quads
from golden.holes import closable_holes
from refined_quads._generate.clip import _keep_closable_holes
from refined_quads.errors import InputError
from refined_quads.mesh import Lattice, Mesh

# A 4 x 3 grid of 10 m squares; nodes numbered row by row (5 per row, 4 rows).
VERTICES = np.array([(x * 10.0, y * 10.0) for y in range(4) for x in range(5)])


def square(i, j):
    """The square in column i, row j, counterclockwise."""
    a = j * 5 + i
    return [a, a + 1, a + 6, a + 5]


GRID = [square(i, j) for j in range(3) for i in range(4)]
MIDDLE = [square(1, 1), square(2, 1)]  # two squares a small water area deletes
REST = [c for c in GRID if c not in MIDDLE]


def as_set(cells):
    return {tuple(sorted(c)) for c in cells}


def test_a_hole_meshkernel_would_close_gets_its_cells_back():
    # The two middle squares leave a ring of six nodes that MeshKernel makes a cell of.
    mesh = Mesh(VERTICES, _padded(REST), Lattice((0.0, 0.0), 10.0, 0))
    assert len(closable_holes(mesh)) == 1

    result = _keep_closable_holes(VERTICES, GRID, [list(c) for c in REST])

    assert as_set(result) == as_set(GRID)


def test_a_cell_meshkernel_merged_is_replaced_by_its_cells():
    # MeshKernel can also return the two deleted squares as one hexagon.
    hexagon = [6, 7, 8, 13, 12, 11]
    result = _keep_closable_holes(VERTICES, GRID, [list(c) for c in REST] + [hexagon])

    assert as_set(result) == as_set(GRID)


def test_a_hole_of_a_large_water_area_stays_open():
    # Six middle squares of a 6 x 4 grid: a ring of more than six nodes stays a hole.
    vertices = np.array([(x * 10.0, y * 10.0) for y in range(5) for x in range(7)])
    grid = [[j * 7 + i, j * 7 + i + 1, j * 7 + i + 8, j * 7 + i + 7]
            for j in range(4) for i in range(6)]  # fmt: skip
    water = [c for c in grid if 1 <= c[0] % 7 <= 3 and 1 <= c[0] // 7 <= 2]
    rest = [c for c in grid if c not in water]

    result = _keep_closable_holes(vertices, grid, [list(c) for c in rest])

    assert as_set(result) == as_set(rest)


@pytest.mark.parametrize(
    ("water", "rule", "removed"),
    [
        (box(-1, -1, 21, 31), "inside", [(i, j) for i in (0, 1) for j in range(3)]),
        (box(12, -1, 50, 50), "inside", [(i, j) for i in (2, 3) for j in range(3)]),
        (box(12, -1, 50, 50), "touches", [(i, j) for i in (1, 2, 3) for j in range(3)]),
        (box(12, -1, 50, 50), "centre", [(i, j) for i in (1, 2, 3) for j in range(3)]),
        (box(16, -1, 50, 50), "centre", [(i, j) for i in (2, 3) for j in range(3)]),
    ],
)
def test_public_clip_keeps_the_other_cells_in_their_order(water, rule, removed):
    gone = [square(i, j) for i, j in removed]

    result = refined_quads.clip_cells(VERTICES, GRID, [water], rule)

    assert result == [c for c in GRID if c not in gone]


def test_public_clip_gives_a_closable_hole_its_cells_back():
    # Water over the two middle squares only would leave a ring of six nodes.
    assert refined_quads.clip_cells(VERTICES, GRID, [box(11, 11, 29, 19)]) == GRID


def test_public_clip_without_water_keeps_everything():
    assert refined_quads.clip_cells(VERTICES, GRID, []) == GRID


def test_public_clip_makes_an_invalid_water_area_valid(caplog):
    # A bowtie over the right half: both loops count.
    bowtie = Polygon([(12, -1), (50, 31), (50, -1), (12, 31)])
    valid = shapely.make_valid(bowtie, method="structure", keep_collapsed=False)

    with caplog.at_level(logging.WARNING):
        result = refined_quads.clip_cells(VERTICES, GRID, [bowtie], "touches")

    assert "water area 0 is not valid" in caplog.text
    assert result == refined_quads.clip_cells(VERTICES, GRID, [valid], "touches")


@pytest.mark.parametrize(
    ("vertices", "cells", "water", "rule", "message"),
    [
        (VERTICES, GRID, [box(0, 0, 10, 10)], "all", "unknown water removal rule"),
        (VERTICES[:, :1], GRID, [box(0, 0, 10, 10)], "centre", "shape"),
        (np.where(VERTICES == 0.0, np.nan, VERTICES), GRID, [], "centre", "finite"),
        (VERTICES, [[0, 1]], [], "centre", "three nodes"),
        (VERTICES, [[0, 1, 99]], [], "centre", "do not exist"),
        (VERTICES, [[0, 1, -1, 5]], [], "centre", "do not exist"),
        (VERTICES, GRID, [LineString([(0, 0), (10, 10)])], "centre", "LineString"),
        (VERTICES, GRID, [Polygon()], "centre", "empty"),
        (VERTICES, GRID, ["water"], "centre", "str"),
    ],
)
def test_public_clip_rejects_invalid_input(vertices, cells, water, rule, message):
    with pytest.raises(InputError, match=message):
        refined_quads.clip_cells(vertices, cells, water, rule)


def _padded(cells):
    return np.array(cells, dtype=np.int64)
