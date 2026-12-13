from collections import Counter

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from shapely import Point, Polygon, box
from shapely.affinity import rotate

from golden.compare import assert_same_cells
from golden.scenarios import SCENARIOS_BY_NAME, X0, Y0
from handmade import CLEAN, RD, generate_rd, mesh_from_cells
from refined_quads import (
    Areas,
    Cancelled,
    GrowResult,
    InputError,
    Mesh,
    MeshReport,
    check,
    grow,
    read_ugrid,
    write_ugrid,
)

BASE = SCENARIOS_BY_NAME["cell_size_32"]
KW = {"cell_size": BASE.cell_size, "transition_rows": BASE.transition_rows}
# The domain of the scenario ends at x = 900; its lattice squares reach x = 928.
EAST = box(X0 + 900, Y0 + 100, X0 + 1100, Y0 + 600)


@pytest.fixture(scope="module")
def base_mesh():
    return generate_rd(BASE.domain, refinement_areas=BASE.refinement_areas, **KW)


def grow_rd(mesh, areas, **kwargs):
    kwargs.setdefault("transition_rows", BASE.transition_rows)
    return grow(mesh, areas, crs=RD, **kwargs)


def assert_existing_unchanged(result: GrowResult, mesh: Mesh) -> None:
    """The first faces and nodes of the result are those of the mesh, bit for bit."""
    n, width = mesh.faces.shape
    assert result.n_existing == n
    np.testing.assert_array_equal(result.mesh.faces[:n, :width], mesh.faces)
    assert (result.mesh.faces[:n, width:] == -1).all()
    np.testing.assert_array_equal(result.mesh.nodes[: len(mesh.nodes)], mesh.nodes)


def edges_of(mesh: Mesh) -> dict[tuple[int, int], list[int]]:
    """Cells per edge, the edge as sorted node indices."""
    cells: dict[tuple[int, int], list[int]] = {}
    for i, face in enumerate(mesh.faces):
        f = face[face >= 0].tolist()
        for a, b in zip(f, f[1:] + f[:1], strict=True):
            cells.setdefault((min(a, b), max(a, b)), []).append(i)
    return cells


def new_findings(before, after):
    """Findings of ``check`` on the result that it did not report on the input."""
    found = {}
    for name in ("off_lattice_nodes", "duplicate_nodes", "split_edges", "hanging_nodes",
                 "balance_violations", "non_orthogonal_edges", "closable_holes"):  # fmt: skip
        old = Counter(map(tuple, np.round(getattr(before, name), 6).tolist()))
        new = Counter(map(tuple, np.round(getattr(after, name), 6).tolist()))
        if new - old:
            found[name] = sorted(new - old)
    for name in ("clockwise_cells", "unrecognised_cells"):
        extra = set(getattr(after, name).tolist()) - set(getattr(before, name).tolist())
        if extra:
            found[name] = sorted(extra)
    return found


def test_grow_at_the_level_of_the_seam_equals_generate_of_the_union(base_mesh):
    result = grow_rd(base_mesh, [(EAST, 0)])

    expected = generate_rd(BASE.domain.union(EAST), refinement_areas=BASE.refinement_areas, **KW)
    assert_same_cells(result.mesh, expected)
    assert len(result.mesh.faces) > len(base_mesh.faces)


def test_existing_faces_and_nodes_stay_bit_for_bit(base_mesh):
    result = grow_rd(base_mesh, [(EAST, 0)])

    assert_existing_unchanged(result, base_mesh)
    assert result.mesh.crs == base_mesh.crs
    assert result.mesh.lattice == base_mesh.lattice


def test_unused_and_duplicate_nodes_keep_their_index():
    mesh = mesh_from_cells(CLEAN)
    # Add an unused node and a second node on the lattice point of node 0.
    nodes = np.vstack([mesh.nodes, [[990.0, 1990.0]], mesh.nodes[:1]])
    mesh = Mesh(nodes, mesh.faces, mesh.lattice)

    result = grow(mesh, [(box(1008, 2000, 1012, 2004), 1)])

    assert_existing_unchanged(result, mesh)
    assert len(result.mesh.faces) == len(mesh.faces) + 4
    assert check(result.mesh).is_valid


def test_seam_sides_belong_to_one_existing_and_one_new_cell(base_mesh):
    result = grow_rd(base_mesh, [(EAST, 0)])
    n = result.n_existing

    old_edges = edges_of(base_mesh)
    boundary = {edge for edge, cells in old_edges.items() if len(cells) == 1}
    new_edges = edges_of(result.mesh)
    assert max(len(cells) for cells in new_edges.values()) == 2
    seam = [edge for edge in boundary if len(new_edges[edge]) == 2]
    assert seam
    for edge in seam:
        old, new = sorted(new_edges[edge])
        assert old < n <= new
    report = check(result.mesh)
    assert len(report.hanging_nodes) == 0
    assert report.is_valid


def test_check_reports_nothing_new(base_mesh):
    result = grow_rd(base_mesh, [(EAST, 0)])

    found = new_findings(check(base_mesh), check(result.mesh))
    assert found == {}


def test_growth_area_inside_the_footprint_raises(base_mesh):
    inside = box(X0 + 400, Y0 + 300, X0 + 500, Y0 + 400)

    with pytest.raises(InputError, match="no area outside the footprint"):
        grow_rd(base_mesh, [(inside, 0)])


def test_finer_growth_area_raises_the_levels_without_moving_existing_nodes():
    mesh = generate_rd(box(X0, Y0, X0 + 256, Y0 + 128), cell_size=32.0)
    far = box(X0 + 600, Y0, X0 + 700, Y0 + 64)  # no seam: no transition needed

    result = grow_rd(mesh, [(far, 2)], transition_rows=1)

    assert result.mesh.lattice.levels == 2
    assert result.mesh.lattice.unit == 8.0
    assert_existing_unchanged(result, mesh)
    assert check(result.mesh).is_valid
    assert max(check(result.mesh).cells_per_level) == 2


def test_grown_mesh_read_back_from_ugrid_grows_again(base_mesh, tmp_path):
    first = grow_rd(base_mesh, [(EAST, 0)]).mesh
    write_ugrid(first, tmp_path / "first.nc")
    south = box(X0 + 100, Y0 - 200, X0 + 1000, Y0)

    second = grow_rd(read_ugrid(tmp_path / "first.nc"), [(south, 0)])

    expected = generate_rd(
        BASE.domain.union(EAST).union(south), refinement_areas=BASE.refinement_areas, **KW
    )
    assert_same_cells(second.mesh, expected)
    assert check(second.mesh).is_valid


def test_areas_with_a_crs_are_transformed_to_the_mesh(base_mesh):
    areas = Areas((EAST,), RD, (0,))

    result = grow(base_mesh, areas, transition_rows=BASE.transition_rows)

    assert_same_cells(result.mesh, grow_rd(base_mesh, [(EAST, 0)]).mesh)


def test_mesh_without_crs_takes_plain_geometries():
    mesh = mesh_from_cells(CLEAN)

    result = grow(mesh, [(box(1008, 2000, 1012, 2004), 1)])

    assert result.mesh.crs is None


@pytest.mark.parametrize(
    ("areas", "message"),
    [
        ([], "at least one growth area"),
        ([(box(1008, 2000, 1012, 2004), -1)], "at least 0"),
        ([(box(1008, 2000, 1012, 2004), 1.5)], "at least 0"),
        ([box(1008, 2000, 1012, 2004)], "pair"),
    ],
)
def test_invalid_growth_areas_raise(areas, message):
    with pytest.raises(InputError, match=message):
        grow(mesh_from_cells(CLEAN), areas)


def test_progress_reports_and_can_cancel(base_mesh):
    calls = []
    grow_rd(base_mesh, [(EAST, 0)], progress=lambda f, m: calls.append(f))
    assert calls
    assert calls == sorted(calls)
    assert calls[-1] == 1.0

    with pytest.raises(Cancelled):
        grow_rd(base_mesh, [(EAST, 0)], progress=lambda f, m: True)


# Issue 02: growth areas coarser than the seam. A lattice-aligned origin, so that the
# lattice squares of an area end where the area ends.
OX, OY = 187_008.0, 318_432.0
WEST = box(OX, OY, OX + 256, OY + 256)
NEXT = box(OX + 256, OY, OX + 768, OY + 256)


def seam_levels(result: GrowResult, report: MeshReport | None = None) -> list[tuple[int, int]]:
    """(existing level, new level) for every side an existing and a new cell share."""
    levels = (report or check(result.mesh)).cell_levels
    n = result.n_existing
    return [
        (int(levels[cells[0]]), int(levels[cells[1]]))
        for cells in edges_of(result.mesh).values()
        if len(cells) == 2 and cells[0] < n <= cells[1]
    ]


@pytest.mark.parametrize("rows", [0, 1, 2, [1, 2, 1]], ids=str)
def test_coarser_growth_area_gets_the_transition_rows_generate_lays_around_the_seam(rows):
    mesh = generate_rd(WEST, cell_size=32.0, refinement_areas=[(WEST, 3)], transition_rows=rows)

    result = grow_rd(mesh, [(NEXT, 0)], transition_rows=rows)

    expected = generate_rd(WEST.union(NEXT), cell_size=32.0, refinement_areas=[(WEST, 3)],
                           transition_rows=rows)  # fmt: skip
    assert_same_cells(result.mesh, expected)
    assert_existing_unchanged(result, mesh)
    assert {old for old, _ in seam_levels(result)} == {3}


@pytest.mark.parametrize("rows", [0, 1, 2])
def test_seam_along_existing_cells_of_mixed_levels(rows):
    top = box(OX, OY + 128, OX + 256, OY + 256)
    mesh = generate_rd(WEST, cell_size=32.0, refinement_areas=[(top, 3)], transition_rows=rows)

    result = grow_rd(mesh, [(NEXT, 0)], transition_rows=rows)

    assert_existing_unchanged(result, mesh)
    pairs = seam_levels(result)
    assert {old for old, _ in pairs} == {0, 1, 2, 3}
    # A new square next to an existing one has its level or is one coarser.
    assert all(old - 1 <= new <= old for old, new in pairs)
    assert new_findings(check(mesh), check(result.mesh)) == {}
    assert check(result.mesh).is_valid


def test_overlapping_growth_areas_take_the_highest_level():
    mesh = generate_rd(WEST, cell_size=32.0, refinement_areas=[(WEST, 1)], transition_rows=1)
    inner = box(OX + 512, OY + 64, OX + 640, OY + 192)

    result = grow_rd(mesh, [(NEXT, 0), (inner, 2)], transition_rows=1)

    expected = generate_rd(WEST.union(NEXT), cell_size=32.0,
                           refinement_areas=[(WEST, 1), (inner, 2)], transition_rows=1)  # fmt: skip
    assert_same_cells(result.mesh, expected)
    assert check(result.mesh).is_valid


# Issue 03: growth areas finer than the seam. From the seam (level 1, 16 m cells) the
# new side gets one row of level 1, which takes the transition pattern, then the
# transition rows of the steps to level 2 (8 m) and level 3 (4 m), at least one each;
# the cells touching the level 3 area take its level too (4 m). So generate with the
# level 3 area starting that far from the seam gives the same cells.
@pytest.mark.parametrize(
    ("rows", "start"),
    [(0, 16 + 8 + 4 + 4), (1, 16 + 8 + 4 + 4), (2, 16 + 16 + 8 + 4), ([1, 2, 1], 16 + 16 + 4 + 4)],
    ids=str,
)
def test_finer_growth_area_gets_the_transition_rows_on_the_new_side(rows, start):
    seam_rows = rows if isinstance(rows, int) else rows[:1]
    mesh = generate_rd(WEST, cell_size=32.0, refinement_areas=[(WEST, 1)],
                       transition_rows=seam_rows)  # fmt: skip

    strip = box(OX + 256, OY, OX + 384, OY + 256)

    result = grow_rd(mesh, [(strip, 3)], transition_rows=rows)

    level_3 = box(OX + 256 + start, OY, OX + 384, OY + 256)
    areas = [(WEST, 1), (level_3, 3)]
    expected = generate_rd(WEST.union(strip), cell_size=32.0, refinement_areas=areas,
                           transition_rows=rows)  # fmt: skip
    assert_same_cells(result.mesh, expected)
    assert_existing_unchanged(result, mesh)
    assert set(seam_levels(result)) == {(1, 1)}
    assert new_findings(check(mesh), check(result.mesh)) == {}


# The main use: a mesh without refinement. From the seam (level 0, 32 m cells): one row
# of level 0, the transition rows of the steps to level 1 (16 m), 2 (8 m) and 3 (4 m),
# at least one each, and the cells touching the level 3 area (4 m).
@pytest.mark.parametrize(
    ("rows", "start"),
    [
        (0, 32 + 16 + 8 + 4 + 4),
        (1, 32 + 16 + 8 + 4 + 4),
        (2, 32 + 32 + 16 + 8 + 4),
        ([1, 2, 1], 32 + 16 + 16 + 4 + 4),
    ],
    ids=str,
)
def test_finer_growth_area_next_to_a_mesh_without_refinement(rows, start):
    mesh = generate_rd(WEST, cell_size=32.0)
    strip = box(OX + 256, OY, OX + 384, OY + 256)

    result = grow_rd(mesh, [(strip, 3)], transition_rows=rows)

    level_3 = box(OX + 256 + start, OY, OX + 384, OY + 256)
    expected = generate_rd(WEST.union(strip), cell_size=32.0, refinement_areas=[(level_3, 3)],
                           transition_rows=rows)  # fmt: skip
    assert_same_cells(result.mesh, expected)
    assert_existing_unchanged(result, mesh)
    assert set(seam_levels(result)) == {(0, 0)}
    assert new_findings(check(mesh), check(result.mesh)) == {}


def test_growth_area_too_narrow_for_its_level_gives_cells_and_a_warning(caplog):
    mesh = generate_rd(WEST, cell_size=32.0, refinement_areas=[(WEST, 1)], transition_rows=1)
    narrow = box(OX + 256, OY, OX + 276, OY + 256)  # 20 m; level 3 starts 24 m out

    result = grow_rd(mesh, [(narrow, 3)], transition_rows=1)

    assert len(result.mesh.faces) > result.n_existing
    new = check(result.mesh).cell_levels[result.n_existing :]
    assert new.max() == 2
    assert "growth area 0: its new cells near" in caplog.text
    assert "reach level 2, not 3" in caplog.text
    assert check(result.mesh).is_valid


@pytest.mark.parametrize(("rows", "level"), [(0, 4), (1, 4), (2, 4), (1, 5)])
def test_finer_growth_area_along_existing_cells_of_mixed_levels(rows, level):
    top = box(OX, OY + 128, OX + 256, OY + 256)
    mesh = generate_rd(WEST, cell_size=32.0, refinement_areas=[(top, 3)], transition_rows=rows)

    strip = box(OX + 256, OY, OX + 320, OY + 256)  # 64 m: level 5 next to level 0 at 62 m

    result = grow_rd(mesh, [(strip, level)], transition_rows=rows)

    assert_existing_unchanged(result, mesh)
    after = check(result.mesh)
    pairs = seam_levels(result, after)
    assert {old for old, _ in pairs} == {0, 1, 2, 3}
    # No new square is finer than an existing square it shares a side with.
    assert all(new <= old for old, new in pairs)
    assert after.cell_levels[result.n_existing :].max() == level
    assert new_findings(check(mesh), after) == {}
    assert after.is_valid


@pytest.mark.parametrize("shape", ["rotated", "circle", "around"])
def test_finer_growth_areas_of_any_shape_keep_the_existing_cells(shape):
    domain = box(OX, OY, OX + 250, OY + 230).difference(box(OX + 100, OY + 100, OX + 400, OY + 400))
    corner = box(OX, OY, OX + 60, OY + 60)
    mesh = generate_rd(domain, cell_size=32.0, refinement_areas=[(corner, 2)], transition_rows=1)
    area = {
        "rotated": rotate(box(OX + 230, OY, OX + 450, OY + 120), 25, origin=(OX + 250, OY)),
        "circle": Point(OX + 280, OY + 50).buffer(110),
        "around": box(OX - 60, OY - 60, OX + 310, OY + 290),
    }[shape]

    result = grow_rd(mesh, [(area, 3)], transition_rows=1)

    assert_existing_unchanged(result, mesh)
    assert all(new <= old for old, new in seam_levels(result))
    assert check(result.mesh).cell_levels[result.n_existing :].max() == 3
    assert new_findings(check(mesh), check(result.mesh)) == {}
    assert check(result.mesh).is_valid


# Issue 04: water areas, holes in the footprint and loose parts.
def new_cells(result: GrowResult) -> dict[tuple[float, ...], Polygon]:
    """The new cells as polygons, keyed by their sorted rounded node coordinates."""
    cells = {}
    for face in result.mesh.faces[result.n_existing :]:
        xy = result.mesh.nodes[face[face >= 0]]
        cells[tuple(sorted(np.round(xy, 3).ravel().tolist()))] = Polygon(xy)
    return cells


WATER_RULES = {
    "centre": lambda water, cell: water.contains(cell.centroid),
    "inside": lambda water, cell: water.contains(cell),
    "touches": lambda water, cell: water.intersects(cell),
}


@pytest.mark.parametrize("rule", list(WATER_RULES))
def test_water_areas_clip_only_new_cells(rule):
    mesh = generate_rd(WEST, cell_size=32.0)
    water = Point(OX + 256, OY + 128).buffer(100)  # over existing and new cells
    without = new_cells(grow_rd(mesh, [(NEXT, 0)], transition_rows=1))

    result = grow_rd(mesh, [(NEXT, 0)], transition_rows=1, water_areas=[water],
                     water_removal=rule)  # fmt: skip

    assert_existing_unchanged(result, mesh)  # the existing cells in the water stay too
    kept = new_cells(result)
    assert kept.keys() < without.keys()
    removed = [cell for key, cell in without.items() if key not in kept]
    in_water = WATER_RULES[rule]
    assert all(in_water(water, cell) for cell in removed)
    assert not any(in_water(water, cell) for cell in kept.values())
    assert new_findings(check(mesh), check(result.mesh)) == {}


def test_hole_of_whole_lattice_squares_is_filled():
    domain = WEST.union(NEXT)
    hole = box(OX + 319, OY + 95, OX + 417, OY + 161)  # just around 3 by 2 cells of 32 m
    full = generate_rd(domain, cell_size=32.0)
    mesh = generate_rd(domain, cell_size=32.0, water_areas=[hole], water_removal="inside")
    assert len(mesh.faces) == len(full.faces) - 6

    # The growth area may overlap the footprint; only the hole gets new cells.
    result = grow_rd(mesh, [(hole.buffer(50), 0)], transition_rows=1)

    assert_same_cells(result.mesh, full)
    assert len(result.mesh.faces) - result.n_existing == 6
    assert set(seam_levels(result)) == {(0, 0)}
    assert new_findings(check(mesh), check(result.mesh)) == {}


@pytest.mark.parametrize("level", [0, 2])
def test_loose_growth_areas_get_their_level_and_a_warning_each(level, caplog):
    mesh = generate_rd(WEST, cell_size=32.0)
    far = box(OX + 400, OY, OX + 464, OY + 64)
    corner = box(OX + 256, OY + 256, OX + 320, OY + 320)  # one node in common

    result = grow_rd(mesh, [(far, level), (corner, level)], transition_rows=1)

    assert_existing_unchanged(result, mesh)
    cells = new_cells(result)
    levels = check(result.mesh).cell_levels[result.n_existing :]
    in_far = np.array([far.contains(cell.centroid) for cell in cells.values()])
    assert set(levels[in_far].tolist()) == {level}
    # Near the common node the level rises from that of the existing cell, as along a
    # seam; the area still reaches its level.
    assert levels[~in_far].max() == level
    assert caplog.text.count("a loose part") == 2
    assert new_findings(check(mesh), check(result.mesh)) == {}


def test_growth_area_under_water_raises():
    mesh = generate_rd(WEST, cell_size=32.0)

    with pytest.raises(InputError, match="no new cells are left"):
        grow_rd(mesh, [(NEXT, 0)], transition_rows=1, water_areas=[NEXT.buffer(10)])


# Issue 05: water holes in a mesh on one level are filled again; partly filled lattice
# squares (transition cells partly removed along water) are not completed.
circles = st.tuples(
    st.integers(min_value=0, max_value=256),
    st.integers(min_value=0, max_value=256),
    st.integers(min_value=15, max_value=60),
)


@settings(max_examples=6, deadline=None, derandomize=True)
@given(
    level=st.sampled_from([0, 1]),
    water=st.lists(circles, min_size=1, max_size=3),
    rule=st.sampled_from(list(WATER_RULES)),
)
def test_growing_over_water_holes_gives_the_mesh_without_water(level, water, rule):
    areas = [(WEST, level)] if level else []
    kw = {"cell_size": 32.0, "refinement_areas": areas, "transition_rows": 1}
    waters = [Point(OX + x, OY + y).buffer(r) for x, y, r in water]
    full = generate_rd(WEST, **kw)
    holed = generate_rd(WEST, water_areas=waters, water_removal=rule, **kw)
    assume(len(holed.faces) < len(full.faces))
    cover = [(w.buffer(40).intersection(WEST), level) for w in waters]

    result = grow_rd(holed, cover, transition_rows=1)

    assert_same_cells(result.mesh, full)
    assert_existing_unchanged(result, holed)


def partly_clipped_mesh() -> Mesh:
    """A mesh with a level 2 east half, its transition squares partly clipped by water."""
    fine = box(OX + 128, OY, OX + 256, OY + 256)
    water = box(OX + 40, OY + 60, OX + 104, OY + 200)
    return generate_rd(WEST, cell_size=32.0, refinement_areas=[(fine, 2)], transition_rows=1,
                       water_areas=[water], water_removal="centre")  # fmt: skip


def test_growing_next_to_partly_filled_squares_is_not_supported():
    mesh = partly_clipped_mesh()
    water = box(OX + 40, OY + 60, OX + 104, OY + 200)

    with pytest.raises(NotImplementedError, match="only partly filled"):
        grow_rd(mesh, [(water, 1)], transition_rows=1)


def test_mesh_with_partly_filled_squares_grows_elsewhere():
    mesh = partly_clipped_mesh()

    result = grow_rd(mesh, [(NEXT, 2)], transition_rows=1)

    assert_existing_unchanged(result, mesh)
    assert new_findings(check(mesh), check(result.mesh)) == {}
