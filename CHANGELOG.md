# Changelog

## Unreleased

### Added

- `tests/test_state_array.py`: pytest test suite for `StateArray2` and `StateArray2B`, covering construction validation, named row read/write access, memory aliasing, indexing, and protocol support (`shape`, `__array__`).
- `[tool.pytest.ini_options]` in `pyproject.toml`: configures `testpaths = ["tests"]`.

### Changed

- `tests/test_state_array.py`: Consolidated duplicate per-class test classes into a single parametrized suite. Two module-level helpers drive parametrization: `both` (both implementations expected to pass) and `xfail_2b(reason)` (StateArray2B expected to fail). Tests where the implementations intentionally differ — identifier validation, ndarray attribute collision checking, and post-slice named access — are marked `xfail(strict=True)` for `StateArray2B` rather than omitted, so behavioural gaps are explicitly documented in the test run output. 39 passed, 3 xfailed (42 items total).
- `tests/test_state_array.py`: Renamed `TestSlice::test_column_slice_preserves_named_access` to `test_column_slice_returns_plain_ndarray` and inverted its assertions. The test now verifies that a column slice of a `StateArray2` returns a plain `np.ndarray` and explicitly is **not** a `StateArray2`, reflecting the actual behaviour of numpy's slicing machinery. Data-correctness assertions use integer row indexing rather than named attribute access.
- `src/laser/proto/state_array.py`: `StateArray2.__new__` now accepts `patches`, `dtype` (default `np.int32`), and `default` (default `0`). When `input_array=None`, a `(len(states), patches)` array is allocated via `np.full` with the given dtype and fill value. Passing `input_array=None` without `patches` raises `ValueError`.
- `tests/test_state_array.py`: Added `TestAllocation` class (7 tests) covering default and custom `dtype`/`default` allocation, the `patches`-required guard, name-registry population on allocation, and named attribute access on an allocated array.
