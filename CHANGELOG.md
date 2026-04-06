# Changelog

## Unreleased

### Added

- `tests/test_state_array.py`: pytest test suite for `StateArray2A` and `StateArray2B`, covering construction validation, named row read/write access, memory aliasing, indexing, and protocol support (`shape`, `__array__`).
- `[tool.pytest.ini_options]` in `pyproject.toml`: configures `testpaths = ["tests"]`.

### Changed

- `tests/test_state_array.py`: Consolidated duplicate per-class test classes into a single parametrized suite. Two module-level helpers drive parametrization: `both` (both implementations expected to pass) and `xfail_2b(reason)` (StateArray2B expected to fail). Tests where the implementations intentionally differ — identifier validation, ndarray attribute collision checking, and post-slice named access — are marked `xfail(strict=True)` for `StateArray2B` rather than omitted, so behavioural gaps are explicitly documented in the test run output. 39 passed, 3 xfailed (42 items total).
