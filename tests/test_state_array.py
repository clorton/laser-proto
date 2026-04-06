"""Tests for StateArray2A and StateArray2B.

Covers construction validation, named row access (read and write),
memory aliasing, and the additional protocols each class provides.

Scenario: 6 epidemiological states (S, E, I, R, V, M) across 32 patches/locations,
which is the minimum realistic configuration for a spatial disease model.
"""

import numpy as np
import pytest

from laser.proto.state_array import StateArray2A, StateArray2B

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

NUM_STATES = 6
NUM_PATCHES = 32
NAMES = ["S", "E", "I", "R", "V", "M"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def zero_data():
    """Return a zeroed (6, 32) int64 array."""
    return np.zeros((NUM_STATES, NUM_PATCHES), dtype=np.int64)


@pytest.fixture
def sample_data():
    """Return a (6, 32) int64 array where row i is filled with the value i + 1.

    This makes it trivial to assert that attribute access returns the correct row:
    arr.S should be all 1s, arr.E all 2s, etc.
    """
    data = np.zeros((NUM_STATES, NUM_PATCHES), dtype=np.int64)
    for i in range(NUM_STATES):
        data[i, :] = i + 1
    return data


# ===========================================================================
# StateArray2A
# ===========================================================================


class TestStateArray2AConstruction:
    """Construction-time validation for StateArray2A."""

    def test_valid_construction(self, zero_data):
        """Given a valid 2D array and a matching names list, constructing StateArray2A
        should succeed with the correct shape and name registry.

        Failure here indicates that basic construction is broken and every other
        test in this suite will also fail.
        """
        # when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.shape == (NUM_STATES, NUM_PATCHES)
        assert arr._names == tuple(NAMES)
        assert list(arr._name_to_index.keys()) == NAMES

    def test_rejects_1d_array(self):
        """Given a 1D array, StateArray2A should raise ValueError.

        Failure implies the dimensionality guard is absent; callers could accidentally
        wrap a flat array and get silently wrong results from all named access.
        """
        # given
        flat = np.zeros(NUM_PATCHES, dtype=np.int64)

        # when / then
        with pytest.raises(ValueError, match="2-D"):
            StateArray2A(flat, ["S"])

    def test_rejects_3d_array(self):
        """Given a 3D array, StateArray2A should raise ValueError.

        Failure implies the dimensionality guard does not catch higher-rank inputs,
        which would break all row-indexed semantics.
        """
        # given
        cube = np.zeros((NUM_STATES, NUM_PATCHES, 2), dtype=np.int64)

        # when / then
        with pytest.raises(ValueError, match="2-D"):
            StateArray2A(cube, NAMES)

    def test_rejects_mismatched_names_length(self, zero_data):
        """Given a names list shorter than shape[0], StateArray2A should raise ValueError.

        Failure means rows can be created without corresponding names, making part of the
        array unreachable by name and silently misaligning named vs. positional access.
        """
        # given - one name too few
        short_names = NAMES[:-1]

        # when / then
        with pytest.raises(ValueError, match=r"len\(names\)"):
            StateArray2A(zero_data, short_names)

    def test_rejects_names_list_longer_than_rows(self, zero_data):
        """Given a names list longer than shape[0], StateArray2A should raise ValueError.

        Failure means phantom names could be registered that point to non-existent rows.
        """
        # given - one name too many
        long_names = [*NAMES, "X"]

        # when / then
        with pytest.raises(ValueError, match=r"len\(names\)"):
            StateArray2A(zero_data, long_names)

    def test_rejects_invalid_python_identifier(self, zero_data):
        """Given a name that is not a valid Python identifier, StateArray2A should raise ValueError.

        Failure implies non-identifier names could be registered; attribute access for
        such names would always fall through to AttributeError at use-time rather than
        failing loudly at construction.
        """
        # given - "not-valid" contains a hyphen
        bad_names = [*NAMES[:-1], "not-valid"]

        # when / then
        with pytest.raises(ValueError, match="Invalid field name"):
            StateArray2A(zero_data, bad_names)

    def test_rejects_name_colliding_with_ndarray_attribute(self, zero_data):
        """Given a name that shadows an existing ndarray attribute such as 'shape',
        StateArray2A should raise ValueError.

        Failure implies the collision guard is absent; the shadowing name would make
        the built-in ndarray attribute unreachable and produce confusing runtime errors.
        """
        # given - "shape" is an ndarray attribute
        colliding_names = [*NAMES[:-1], "shape"]

        # when / then
        with pytest.raises(ValueError, match="collides with ndarray attribute"):
            StateArray2A(zero_data, colliding_names)


class TestStateArray2ANamedRead:
    """Named attribute read access for StateArray2A."""

    def test_named_attribute_returns_correct_row(self, sample_data):
        """Given a StateArray2A where row i is filled with i+1, reading the named
        attribute for each state should return the corresponding row values.

        Failure implies the name-to-index mapping is wrong; all named reads would
        silently return the wrong epidemiological compartment.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when / then
        for i, name in enumerate(NAMES):
            row = getattr(arr, name)
            assert np.all(row == i + 1), f"Expected {name} row (index {i}) to be all {i + 1}, got {row}"

    def test_named_attribute_read_is_a_view(self, zero_data):
        """Given a StateArray2A, the 1D array returned by a named attribute should
        share memory with the underlying array (i.e. be a view, not a copy).

        Failure implies named reads return copies; in-place simulation updates written
        through the named view would not propagate to the backing store, silently
        corrupting model state.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when - mutate through the view
        view = arr.S
        view[0] = 99

        # then - change visible in the original array
        assert arr[0, 0] == 99

    def test_unknown_attribute_raises_attribute_error(self, zero_data):
        """Given a StateArray2A, accessing an attribute that was not registered as a
        state name should raise AttributeError.

        Failure implies typos in state names return silently wrong data instead of
        failing loudly.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when / then
        with pytest.raises(AttributeError):
            _ = arr.nonexistent_state


class TestStateArray2ANamedWrite:
    """Named attribute write access for StateArray2A."""

    def test_named_attribute_write_scalar_fills_row(self, zero_data):
        """Given a StateArray2A initialised to zeros, assigning a scalar to a named
        attribute should broadcast to fill every element of that row.

        Failure implies scalar broadcast assignment via attribute is broken, preventing
        the common pattern of resetting a compartment to a uniform value.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when
        arr.I = 42

        # then - I row is 42, all other rows unchanged
        i_index = NAMES.index("I")
        assert np.all(arr[i_index, :] == 42)
        for name in NAMES:
            if name != "I":
                assert np.all(getattr(arr, name) == 0), f"Row {name!r} should still be zero after writing to I"

    def test_named_attribute_write_array_updates_row(self, zero_data):
        """Given a StateArray2A, assigning a 1D array to a named attribute should
        replace that row's contents with the provided values.

        Failure implies array assignment via named attribute is broken.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)
        new_values = np.arange(NUM_PATCHES, dtype=np.int64)

        # when
        arr.R = new_values

        # then
        assert np.array_equal(arr.R, new_values)

    def test_named_write_does_not_affect_other_rows(self, zero_data):
        """Given a StateArray2A, writing to one named row should leave all other rows
        untouched.

        Failure implies named writes bleed into adjacent rows, which would corrupt
        compartment counts across the whole model.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when
        arr.V = 7

        # then
        for name in NAMES:
            if name != "V":
                assert np.all(getattr(arr, name) == 0), f"Row {name!r} should be unaffected by writing to V"


class TestStateArray2AArrayFinalize:
    """Metadata propagation through numpy operations (via __array_finalize__)."""

    def test_column_slice_preserves_names(self, sample_data):
        """Given a StateArray2A, slicing a column range should return another
        StateArray2A with _names and _name_to_index intact.

        Failure implies __array_finalize__ does not propagate metadata; any numpy
        operation that creates a derived array would silently drop named access.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when - take first 16 patches
        sliced = arr[:, : NUM_PATCHES // 2]

        # then
        assert isinstance(sliced, StateArray2A)
        assert sliced.shape == (NUM_STATES, NUM_PATCHES // 2)
        assert sliced._names == tuple(NAMES)

    def test_column_slice_named_access_still_works(self, sample_data):
        """Given a column-sliced StateArray2A, named attribute access should still
        return the correct rows from the narrower array.

        Failure implies that even when __array_finalize__ preserves metadata, the
        index mapping itself is stale or pointing to wrong offsets.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when
        sliced = arr[:, : NUM_PATCHES // 2]

        # then - sample_data row 0 (S) is all 1s, row 4 (V) is all 5s
        assert np.all(sliced.S == 1)
        assert np.all(sliced.V == 5)


# ===========================================================================
# StateArray2B
# ===========================================================================

# Inconsistency note: StateArray2B does NOT validate field names against
# Python identifier rules or ndarray attribute collisions, unlike StateArray2A.
# This appears to be an intentional design trade-off (simpler wrapper, less
# overhead) but callers lose the early-error guarantee at construction time.
#
# Potential hazard in StateArray2B.__getattr__: it accesses self._name_to_index
# directly (not via getattr(..., None)), so if __getattr__ is somehow invoked
# before __init__ sets _name_to_index, it would recurse infinitely. In practice
# this cannot happen through normal usage because _name_to_index is stored via
# object.__setattr__ and therefore found by normal attribute lookup before
# __getattr__ is ever reached. StateArray2A guards against this with
# getattr(self, "_name_to_index", None) which is safer.


class TestStateArray2BConstruction:
    """Construction-time validation for StateArray2B."""

    def test_valid_construction(self, zero_data):
        """Given a valid 2D array and a matching names list, constructing StateArray2B
        should succeed with the correct shape and name registry.

        Failure here indicates that basic construction is broken and every other
        test in this suite will also fail.
        """
        # when
        arr = StateArray2B(zero_data, NAMES)

        # then
        assert arr.shape == (NUM_STATES, NUM_PATCHES)
        assert arr._names == tuple(NAMES)
        assert list(arr._name_to_index.keys()) == NAMES

    def test_rejects_1d_array(self):
        """Given a 1D array, StateArray2B should raise ValueError.

        Failure implies the dimensionality guard is absent, allowing flat arrays to be
        wrapped silently.
        """
        # given
        flat = np.zeros(NUM_PATCHES, dtype=np.int64)

        # when / then
        with pytest.raises(ValueError, match="2-D"):
            StateArray2B(flat, ["S"])

    def test_rejects_3d_array(self):
        """Given a 3D array, StateArray2B should raise ValueError.

        Failure implies the dimensionality guard does not catch higher-rank inputs.
        """
        # given
        cube = np.zeros((NUM_STATES, NUM_PATCHES, 2), dtype=np.int64)

        # when / then
        with pytest.raises(ValueError, match="2-D"):
            StateArray2B(cube, NAMES)

    def test_rejects_mismatched_names_length(self, zero_data):
        """Given a names list shorter than shape[0], StateArray2B should raise ValueError.

        Failure means rows can be created without corresponding names, silently
        misaligning named vs. positional access.
        """
        # given
        short_names = NAMES[:-1]

        # when / then
        with pytest.raises(ValueError, match=r"len\(names\)"):
            StateArray2B(zero_data, short_names)

    def test_rejects_names_list_longer_than_rows(self, zero_data):
        """Given a names list longer than shape[0], StateArray2B should raise ValueError.

        Failure means phantom names could be registered that point to non-existent rows.
        """
        # given
        long_names = [*NAMES, "X"]

        # when / then
        with pytest.raises(ValueError, match=r"len\(names\)"):
            StateArray2B(zero_data, long_names)


class TestStateArray2BNamedRead:
    """Named attribute read access for StateArray2B."""

    def test_named_attribute_returns_correct_row(self, sample_data):
        """Given a StateArray2B where row i is filled with i+1, reading the named
        attribute for each state should return the corresponding row values.

        Failure implies the name-to-index mapping is wrong; all named reads would
        silently return the wrong epidemiological compartment.
        """
        # given
        arr = StateArray2B(sample_data, NAMES)

        # when / then
        for i, name in enumerate(NAMES):
            row = getattr(arr, name)
            assert np.all(row == i + 1), f"Expected {name} row (index {i}) to be all {i + 1}, got {row}"

    def test_named_attribute_read_is_a_view(self, zero_data):
        """Given a StateArray2B, the 1D array returned by a named attribute should
        share memory with the underlying array (i.e. be a view, not a copy).

        Failure implies named reads return copies; in-place simulation updates written
        through the named view would not propagate to the backing store, silently
        corrupting model state.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)

        # when - mutate through the view
        view = arr.S
        view[0] = 99

        # then - change visible through integer indexing
        assert arr[0, 0] == 99

    def test_unknown_attribute_raises_attribute_error(self, zero_data):
        """Given a StateArray2B, accessing an attribute that was not registered as a
        state name should raise AttributeError.

        Failure implies typos in state names silently return wrong data instead of
        failing loudly.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)

        # when / then
        with pytest.raises(AttributeError):
            _ = arr.nonexistent_state


class TestStateArray2BNamedWrite:
    """Named attribute write access for StateArray2B."""

    def test_named_attribute_write_scalar_fills_row(self, zero_data):
        """Given a StateArray2B initialised to zeros, assigning a scalar to a named
        attribute should broadcast to fill every element of that row.

        Failure implies scalar broadcast assignment via attribute is broken.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)

        # when
        arr.I = 42

        # then - I row is 42, all other rows unchanged
        i_index = NAMES.index("I")
        assert np.all(arr[i_index, :] == 42)
        for name in NAMES:
            if name != "I":
                assert np.all(getattr(arr, name) == 0), f"Row {name!r} should still be zero after writing to I"

    def test_named_attribute_write_array_updates_row(self, zero_data):
        """Given a StateArray2B, assigning a 1D array to a named attribute should
        replace that row's contents with the provided values.

        Failure implies array assignment via named attribute is broken.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)
        new_values = np.arange(NUM_PATCHES, dtype=np.int64)

        # when
        arr.R = new_values

        # then
        assert np.array_equal(arr.R, new_values)

    def test_named_write_does_not_affect_other_rows(self, zero_data):
        """Given a StateArray2B, writing to one named row should leave all other rows
        untouched.

        Failure implies named writes bleed into adjacent rows, corrupting compartment
        counts across the whole model.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)

        # when
        arr.V = 7

        # then
        for name in NAMES:
            if name != "V":
                assert np.all(getattr(arr, name) == 0), f"Row {name!r} should be unaffected by writing to V"


class TestStateArray2BIndexing:
    """Direct integer and tuple indexing via __getitem__ / __setitem__."""

    def test_getitem_integer_row(self, sample_data):
        """Given a StateArray2B with distinct per-row values, indexing by integer row
        should return the correct row.

        Failure implies __getitem__ delegation to the underlying ndarray is broken.
        """
        # given
        arr = StateArray2B(sample_data, NAMES)

        # when - row 2 is the I compartment, filled with 3
        row = arr[2]

        # then
        assert np.all(row == 3)

    def test_getitem_tuple_returns_scalar(self, sample_data):
        """Given a StateArray2B, 2D tuple indexing should return the correct scalar element.

        Failure implies __getitem__ does not correctly delegate tuple indices to the
        underlying array.
        """
        # given
        arr = StateArray2B(sample_data, NAMES)

        # when - row 3 (R) is filled with 4; pick patch 7
        value = arr[3, 7]

        # then
        assert value == 4

    def test_setitem_integer_row(self, zero_data):
        """Given a StateArray2B, assigning a full row via integer index should update
        the underlying array.

        Failure implies __setitem__ delegation is broken for row-level assignment.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)
        new_row = np.ones(NUM_PATCHES, dtype=np.int64) * 7

        # when
        arr[0] = new_row

        # then
        assert np.all(arr[0] == 7)

    def test_setitem_tuple_updates_element(self, zero_data):
        """Given a StateArray2B, assigning a scalar via 2D tuple index should update
        only that element.

        Failure implies __setitem__ does not correctly delegate scalar element assignment.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)

        # when
        arr[1, 5] = 99

        # then
        assert arr[1, 5] == 99
        # neighbouring elements should be untouched
        assert arr[1, 4] == 0
        assert arr[1, 6] == 0
        assert arr[0, 5] == 0


class TestStateArray2BProtocol:
    """Additional protocol support on StateArray2B (shape, __array__)."""

    def test_shape_property_matches_data(self, zero_data):
        """Given a StateArray2B, the shape property should return the underlying
        array's shape tuple.

        Failure implies shape reporting is broken; any code that introspects dimensions
        (e.g. to validate patch counts) would receive wrong values.
        """
        # given
        arr = StateArray2B(zero_data, NAMES)

        # when / then
        assert arr.shape == (NUM_STATES, NUM_PATCHES)

    def test_array_protocol_returns_plain_ndarray(self, sample_data):
        """Given a StateArray2B, calling np.asarray() on it should return a plain
        ndarray (not a StateArray2B) with identical data.

        Failure implies the __array__ protocol is broken; StateArray2B could not be
        passed transparently to numpy functions that call np.asarray() internally.
        """
        # given
        arr = StateArray2B(sample_data, NAMES)

        # when
        plain = np.asarray(arr)

        # then
        assert isinstance(plain, np.ndarray)
        assert not isinstance(plain, StateArray2B)
        assert np.array_equal(plain, sample_data)

    def test_array_protocol_respects_dtype_argument(self, sample_data):
        """Given a StateArray2B holding int64 data, calling np.asarray() with
        dtype=float64 should return a float64 array.

        Failure implies the dtype argument in __array__ is ignored, breaking any
        caller that requests a specific numeric type.
        """
        # given
        arr = StateArray2B(sample_data, NAMES)

        # when
        plain = np.asarray(arr, dtype=np.float64)

        # then
        assert plain.dtype == np.float64
        assert np.array_equal(plain, sample_data.astype(np.float64))
