# kikuchipy

Python library for processing, simulating and indexing electron backscatter diffraction
(EBSD) patterns, built on HyperSpy.
The contributor guide in `doc/dev/` is the full reference; this file covers what is easy
to get wrong.

## Commands

```bash
pip install --editable ".[dev]"                     # Tests, docs and formatting
pytest tests/test_detectors/test_ebsd_detector.py   # Focused tests
pytest -n 4                                         # All tests, in parallel
pytest src --doctest-modules                        # Docstring examples
ruff check --fix . && ruff format .                 # Lint, sort imports and format
cd doc && make html                                 # Build docs, runs notebooks and examples
```

- Some docstring examples already fail, and CI doesn't fail on them. Compare with the
  result before your change.
- Every `pytest` call, also of a single test, downloads some datasets to a local cache if
  they are missing.
- Tests marked `weekly` or `gpu` are skipped unless `--weekly` or `--gpu` is passed.

## Code

- Add public imports to `__init__.pyi`, including `__all__`, not to `__init__.py`. The
  latter only sets up lazy loading and, in some modules, lists the API reference in its
  docstring. Update that list as well.
- Register new signal classes, including lazy ones, in
  `src/kikuchipy/hyperspy_extension.yaml`.
- Limit comments and docstrings to 72 characters where possible, and code to 88.
- Write numpydoc docstrings with types in the signature only, not in the docstring. Use
  `X | None` and `list[]`, not `Optional` and `List`.
- Projection centers (PCs) are stored and used internally in Bruker's convention. See
  `doc/tutorials/reference_frames.ipynb` for this and the reference frames.
- Use Dask to limit memory use and Numba for speed. Don't compute lazy signals
  unnecessarily.
- Don't break public API without a deprecation in a prior minor release. Use `deprecated`
  and `deprecated_argument` from `src/kikuchipy/_utils/deprecated.py`.
- Optional dependencies are listed in both `pyproject.toml` and
  `src/kikuchipy/_constants.py`. Guard their use with `dependency_version` or
  `verify_dependency_or_raise()` from the latter.
- New files get the GPL header in `.license.tmpl` or the BSD header in
  `.license_bsd.tmpl`. Add BSD files to the `licenseheaders` pattern in
  `.pre-commit-config.yaml`, otherwise they get the GPL header. BSD files must not import
  GPL code, including the GPL parts of kikuchipy. See
  `doc/dev/licensing_considerations.rst`.

## Tests

- Cover all new lines. Tests are in `tests/`, but the fixtures to reuse are in the
  top-level `conftest.py`, which must stay there.
- Tests run in a temporary working directory, so don't use paths relative to the
  repository.
- Test Numba functions both directly, `func()`, and as Python, `func.py_func()`. Only the
  latter counts towards coverage.
- Mark tests which depend on whether an optional dependency is installed with the
  `skipif_<package>_[not_]installed` markers in `conftest.py`.
- Tests using multiprocessing may hang with `pytest -n`. Run that part only when the
  `worker_id` fixture is `"master"`.

## Documentation

- Add user-facing changes to "Unreleased" in `CHANGELOG.rst`.
- Store notebooks in `doc/tutorials/` without cell output unless they are too expensive to
  run on Read the Docs. Add new ones to `doc/tutorials/index.rst`. Format them with
  `black --line-length 77`.
- Cite literature with the `:cite:` role and `doc/user/bibliography.bib`.
- Don't edit `doc/examples/` or `doc/reference/generated/`, which are generated. Edit
  `examples/` or the docstrings instead.

## Commits and pull requests

- Branch off `develop` for features and `main` for bug fixes, and target the same branch.
- Add the trailer `Assisted-by: <tool-name>:<model-version>` to every AI-assisted commit.
  Never add an AI tool as `Co-authored-by`; a commit hook and CI check for this. See
  `doc/dev/coding_with_ai_assistants.rst`.
- Fill out `.github/pull_request_template.md`. The contributor must review, understand and
  take responsibility for all changes.
