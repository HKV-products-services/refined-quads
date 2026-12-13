"""Generate and refine refined quad meshes for D-Flow FM.

A refined quad mesh consists of axis-aligned squares on a fixed lattice, locally
refined by repeated halving, with transition cells only where refinement levels meet.
"""

from importlib.metadata import PackageNotFoundError, version

from refined_quads._check.check import MeshReport, check
from refined_quads._generate.clip import clip_cells
from refined_quads._generate.generate import generate
from refined_quads._grow.grow import grow
from refined_quads._io.gis import (
    Areas,
    read_domain,
    read_growth_areas,
    read_refinement_areas,
    read_water_areas,
)
from refined_quads._io.ugrid import read_ugrid, write_ugrid
from refined_quads._refine.refine import refine
from refined_quads.errors import (
    Cancelled,
    InputError,
    MeshRecognitionError,
    OrthogonalityRepairError,
)
from refined_quads.mesh import GrowResult, Lattice, Mesh, RefineResult, ReplacementMap
from refined_quads.spec import LayerSource, MeshSpec, RefinementSource, RefineSpec

try:
    __version__ = version("refined-quads")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"

__all__ = [
    "Areas",
    "Cancelled",
    "GrowResult",
    "InputError",
    "Lattice",
    "LayerSource",
    "Mesh",
    "MeshRecognitionError",
    "MeshReport",
    "MeshSpec",
    "OrthogonalityRepairError",
    "RefineResult",
    "RefineSpec",
    "RefinementSource",
    "ReplacementMap",
    "__version__",
    "check",
    "clip_cells",
    "generate",
    "grow",
    "read_domain",
    "read_growth_areas",
    "read_refinement_areas",
    "read_ugrid",
    "read_water_areas",
    "refine",
    "write_ugrid",
]
