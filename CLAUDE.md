# CLAUDE.md — refined-quads

Python package that generates and refines refined quad meshes for D-Flow FM. It is the
single source of the generator formerly vendored as `meshgen` in qgis_dhydamo
(`tools/runtime/mesh/meshgen`) and DHYDRO_Varianten (`tools/standalone/measures_cli/rooster/meshgen`).
Plan: `.scratch/issues/refined-quads/PRD.md` and the issues next to it.

## Rules

- Everything in English: code, docstrings (numpy style), error and log messages, docs.
  Conversation with the user may be in Dutch.
- Output contract: the same input gives the same cells as the generator at
  qgis_dhydamo `9a324bc`, compared on integer lattice indices; cell and node order are
  free. Golden masters guard this; an intended output change is at least a minor
  version with a CHANGELOG entry.
- Replacing own code by shapely/numpy or vectorising: only if the golden masters still
  give the same cells and the benchmark is not more than 5% slower.
- Invalid input raises an error; never silently adjust (levels, transition rows, CRS).
  Exception: invalid polygons (domain, refinement areas, water areas) are made valid
  with `make_valid` and a logged warning, not an error.
- Public API only via the top-level package. Internal code lives in subpackages whose
  name starts with an underscore, grouped by task: `_generate/`, `_refine/`, `_grow/`,
  `_check/`, `_io/`, `_common/` (the modules inside have plain names). The test folders mirror them
  (`tests/generate/`, ...); tests of the public layer (`cli`, `mesh`) stay in `tests/`.
- Use the terms from `CONTEXT.md`.

## Commands

| Task | Command |
| --- | --- |
| Install | `uv sync` |
| Fast tests | `uv run pytest` (slow/benchmark/realdata via `-m <marker>`) |
| Benchmarks | `uv run pytest -m benchmark --benchmark-json=after.json`, then `uv run python tests/golden/benchmarks.py after.json --baseline before.json` (5% rule: measure before and after back to back on one machine) |
| Lint / format | `uv run pre-commit run --all-files` (ruff check and format, yamllint, file hygiene) |
| Types | `uv run mypy` |
| Docs | in `docs/`: `uv run quartodoc build`, then `uv run quarto render` (or `quarto preview`). Quarto is a separate install (`C:\Program Files\Quarto\bin`); a `WARN` in the render output is a failure |

CI runs locally: run tests, mypy, pre-commit and the docs build before a push. The GitHub
workflow `ci.yml` runs only when started by hand (it also publishes the docs to GitHub
Pages); do not start it, or wait for it, unless asked. `publish.yml` still runs on a
published release.

uv manages Python itself (`.python-version` = 3.12); the chocolatey Python shims on the
development PC are broken, so do not rely on a system Python.

## Release

The version comes from the Git tag (`v0.6.0` → `0.6.0`, hatch-vcs); never set it in
`pyproject.toml`. A new public function or an intended change to the cells is a minor
version, a fix without either a patch version.

1. Run all local checks (tests, mypy, pre-commit, docs build; see Commands). A new
   public name must also be in `docs/_quarto.yml`, or the docs build warns.
2. In `CHANGELOG.md`, keep an empty `## [Unreleased]` and put the entries under
   `## [X.Y.Z] - YYYY-MM-DD`. Commit as `Release X.Y.Z`.
3. `git push origin main`, `git tag vX.Y.Z`, `git push origin vX.Y.Z`, then
   `gh release create vX.Y.Z --title "X.Y.Z" --notes "..."`. The published release
   starts `publish.yml` (tests, build, PyPI via trusted publishing); check
   https://pypi.org/p/refined-quads afterwards.
4. Update the pin in dependent repositories (DHYDRO_Varianten: `environment*.yml`,
   `refined-quads>=X.Y,<X.(Y+1)`) and install it there.

Steps 1 and 2 may be done when asked. Step 3 publishes to PyPI and cannot be undone:
only with explicit permission of the user for that release.

## Agent skills

### Issue tracker

Local markdown in `.scratch/issues/<feature>/` (outside Git). See `docs/agents/issue-tracker.md`.

### Triage labels

Default labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) as a `Status:` line in the issue file. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the root; no ADRs. See `docs/agents/domain.md`.
