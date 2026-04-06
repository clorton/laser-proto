# Changelog

## Unreleased

### Added

- `tests/test_state_array.py`: pytest test suite for `StateArray2A` and `StateArray2B`, covering construction validation, named row read/write access, memory aliasing, indexing, and protocol support (`shape`, `__array__`).
- `[tool.pytest.ini_options]` in `pyproject.toml`: configures `testpaths = ["tests"]`.
