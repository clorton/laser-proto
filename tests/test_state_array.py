"""Tests for StateArray2A.

Both classes provide a 2D named-row array interface.  Every test in this module
is parametrized over both implementations.  Tests where StateArray2B is expected
to fail are marked ``xfail(strict=True)`` for that parameter so the behavioural
gap is explicitly documented rather than silently skipped.

Scenario: 6 epidemiological states (S, E, I, R, V, M) across 32 patches/locations.

"""

import numpy as np
import pytest

from laser.proto.state_array import StateArray2A

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NAMES = ["S", "E", "I", "R", "V", "M"]
NUM_STATES = len(NAMES)
NUM_PATCHES = 32


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def zero_data() -> np.ndarray:
    """Return a zeroed (6, 32) int64 array."""
    return np.zeros((NUM_STATES, NUM_PATCHES), dtype=np.int64)


@pytest.fixture
def sample_data() -> np.ndarray:
    """Return a (6, 32) int64 array where row i is filled with the value i + 1.

    This makes it trivial to assert correct row selection: ``arr.S`` should be
    all 1s, ``arr.E`` all 2s, and so on.
    """
    data = np.zeros((NUM_STATES, NUM_PATCHES), dtype=np.int64)
    for i in range(NUM_STATES):
        data[i, :] = i + 1
    return data


# ===========================================================================
# Construction validation
# ===========================================================================


class TestConstruction:
    """Construction-time guard.
    """

    def test_valid_construction(self, zero_data):
        """Given a valid 2D array and a matching names list, construction should
        succeed with the correct shape and name registry.

        Failure here means basic construction is broken and every other test
        in this module will also fail.
        """
        # when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.shape == (NUM_STATES, NUM_PATCHES)
        assert arr.states == tuple(NAMES)
        assert list(arr._state_to_index.keys()) == NAMES

    def test_rejects_1d_array(self):
        """Given a 1D array, construction should raise ValueError.

        Failure implies the dimensionality guard is absent; callers could wrap a
        flat array and get silently wrong results from all named access.
        """
        # given
        flat = np.zeros(NUM_PATCHES, dtype=np.int64)

        # when / then
        with pytest.raises(ValueError, match="2-D"):
            StateArray2A(flat, ["S"])

    def test_rejects_3d_array(self):
        """Given a 3D array, construction should raise ValueError.

        Failure implies the dimensionality guard does not catch higher-rank inputs,
        breaking all row-indexed semantics.
        """
        # given
        cube = np.zeros((NUM_STATES, NUM_PATCHES, 2), dtype=np.int64)

        # when / then
        with pytest.raises(ValueError, match="2-D"):
            StateArray2A(cube, NAMES)

    def test_rejects_names_shorter_than_rows(self, zero_data):
        """Given a names list shorter than shape[0], construction should raise ValueError.

        Failure means some rows have no name, making them unreachable by name and
        silently misaligning named vs. positional access.
        """
        # given - one name too few
        with pytest.raises(ValueError, match=r"len\(states\)"):
            StateArray2A(zero_data, NAMES[:-1])

    def test_rejects_names_longer_than_rows(self, zero_data):
        """Given a names list longer than shape[0], construction should raise ValueError.

        Failure means phantom names could be registered that point to non-existent rows.
        """
        # given - one name too many
        with pytest.raises(ValueError, match=r"len\(states\)"):
            StateArray2A(zero_data, [*NAMES, "X"])

    def test_rejects_invalid_python_identifier(self, zero_data):
        """Given a name that is not a valid Python identifier, construction should
        raise ValueError.

        Failure implies the identifier guard is absent; non-identifier
        names could be registered even though attribute access for them would always
        raise AttributeError at use-time rather than at construction.
        """
        # given - "not-valid" contains a hyphen
        bad_names = [*NAMES[:-1], "not-valid"]

        # when / then
        with pytest.raises(ValueError, match="Invalid state name"):
            StateArray2A(zero_data, bad_names)

    def test_rejects_ndarray_attribute_collision(self, zero_data):
        """Given a name that shadows an existing ndarray attribute such as 'shape',
        construction should raise ValueError.

        Failure implies the collision guard is absent; the shadowing
        name would make the built-in ndarray attribute unreachable and produce
        confusing runtime errors.
        """
        # given - "shape" is a built-in ndarray attribute
        colliding_names = [*NAMES[:-1], "shape"]

        # when / then
        with pytest.raises(ValueError, match="collides with ndarray attribute"):
            StateArray2A(zero_data, colliding_names)


# ===========================================================================
# Named read access
# ===========================================================================


class TestNamedRead:
    """Named attribute read access: correctness, aliasing, and error behaviour."""

    def test_named_attribute_returns_correct_row(self, sample_data):
        """Given an array where row i is filled with i+1, reading the named attribute
        for each state should return the corresponding row values.

        Failure implies the name-to-index mapping is wrong; all named reads would
        silently return the wrong epidemiological compartment.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when / then
        for i, name in enumerate(NAMES):
            row = getattr(arr, name)
            assert np.all(row == i + 1), f"Expected {name} row (index {i}) to be all {i + 1}, got {row}"

    def test_named_attribute_returns_plain_ndarray(self, sample_data):
        """Given a constructed StateArray2A, accessing any state name should return
        a plain np.ndarray, not a StateArray2A instance.

        Failure implies _row_view is not stripping the subclass via .view(np.ndarray),
        which would expose callers to StateArray2A internals (e.g. custom __setattr__
        and __getattr__) on what they expect to be an ordinary array.  It would also
        mean that named access on the returned row could silently recurse into
        StateArray2A's attribute machinery.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when / then - every state name must return a base ndarray, not the subclass
        for name in NAMES:
            row = getattr(arr, name)
            assert isinstance(row, np.ndarray), f"{name}: expected np.ndarray, got {type(row)}"
            assert not isinstance(row, StateArray2A), (
                f"{name}: returned a StateArray2A instead of a plain ndarray"
            )

    def test_named_attribute_read_is_a_view(self, zero_data):
        """Given a constructed array, the 1D array returned by a named attribute should
        share memory with the backing store (i.e. be a view, not a copy).

        Failure implies named reads return copies; in-place simulation updates written
        through the named view would not propagate to the backing store, silently
        corrupting model state.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when - mutate through the named view
        view = arr.S
        view[0] = 99

        # then - change is visible via integer indexing
        assert arr[0, 0] == 99

    def test_unknown_attribute_raises_attribute_error(self, zero_data):
        """Given a constructed array, accessing an attribute not registered as a state
        name should raise AttributeError.

        Failure implies typos in state names return silently wrong data instead of
        failing loudly.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when / then
        with pytest.raises(AttributeError):
            _ = arr.nonexistent_state


# ===========================================================================
# Named write access
# ===========================================================================


class TestNamedWrite:
    """Named attribute write access: scalars, arrays, and row isolation."""

    def test_named_write_scalar_fills_row(self, zero_data):
        """Given an array initialised to zeros, assigning a scalar to a named attribute
        should broadcast to fill every element of that row.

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

    def test_named_write_array_updates_row(self, zero_data):
        """Given a constructed array, assigning a 1D array to a named attribute should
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
        """Given a constructed array, writing to one named row should leave all other
        rows untouched.

        Failure implies named writes bleed into adjacent rows, corrupting compartment
        counts across the whole model.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when
        arr.V = 7

        # then
        for name in NAMES:
            if name != "V":
                assert np.all(getattr(arr, name) == 0), f"Row {name!r} should be unaffected by writing to V"


# ===========================================================================
# Integer and tuple indexing
# ===========================================================================


class TestIndexing:
    """Direct __getitem__ / __setitem__ access by integer row and (row, col) tuple."""

    def test_getitem_integer_row(self, sample_data):
        """Given distinct per-row values, indexing by integer row should return the
        correct row.

        Failure implies __getitem__ delegation to the underlying ndarray is broken.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when - row 2 is the I compartment, filled with 3
        row = arr[2]

        # then
        assert np.all(row == 3)

    def test_getitem_tuple_returns_scalar(self, sample_data):
        """Given distinct per-row values, 2D tuple indexing should return the correct
        scalar element.

        Failure implies __getitem__ does not correctly delegate tuple indices to the
        underlying array.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when - row 3 (R) is filled with 4; pick patch 7
        value = arr[3, 7]

        # then
        assert value == 4

    def test_setitem_integer_row(self, zero_data):
        """Given a zeroed array, assigning a full row via integer index should update
        the underlying data.

        Failure implies __setitem__ delegation is broken for row-level assignment.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)
        new_row = np.ones(NUM_PATCHES, dtype=np.int64) * 7

        # when
        arr[0] = new_row

        # then
        assert np.all(arr[0] == 7)

    def test_setitem_tuple_updates_single_element(self, zero_data):
        """Given a zeroed array, assigning a scalar via 2D tuple index should update
        only that element, leaving all neighbours unchanged.

        Failure implies __setitem__ does not correctly delegate scalar element
        assignment, or bleeds the write into adjacent cells.
        """
        # given
        arr = StateArray2A(zero_data, NAMES)

        # when
        arr[1, 5] = 99

        # then - target element updated
        assert arr[1, 5] == 99
        # neighbouring elements untouched
        assert arr[1, 4] == 0
        assert arr[1, 6] == 0
        assert arr[0, 5] == 0


# ===========================================================================
# Slice behaviour
# ===========================================================================


class TestSlice:
    """Column slicing returns a plain ndarray, not a StateArray2A.

    Slicing a StateArray2A delegates to numpy's ndarray machinery, which returns
    a base ndarray view rather than preserving the subclass type.  Named row
    access is therefore not available on the result.
    """

    def test_column_slice_returns_plain_ndarray(self, sample_data):
        """Given a StateArray2A, slicing a column range should return a plain
        np.ndarray, not a StateArray2A.

        Failure implies slicing unexpectedly preserves the StateArray2A subclass,
        which would give callers false confidence that named access still works on
        the result.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when - take the first half of patches
        sliced = arr[:, : NUM_PATCHES // 2]

        # then - result is a plain ndarray with the correct shape and data
        assert isinstance(sliced, np.ndarray)
        assert not isinstance(sliced, StateArray2A)
        assert sliced.shape == (NUM_STATES, NUM_PATCHES // 2)
        assert np.array_equal(sliced[0], np.ones(NUM_PATCHES // 2))  # S row filled with 1
        assert np.array_equal(sliced[4], np.full(NUM_PATCHES // 2, 5))  # V row filled with 5


# ===========================================================================
# Protocol surface
# ===========================================================================


class TestProtocol:
    """shape attribute and __array__ protocol, supported by both implementations."""

    def test_shape_reports_correct_dimensions(self, zero_data):
        """Given a constructed array, the shape attribute should report the underlying
        data's dimensions.

        Failure implies shape reporting is broken; any code that introspects dimensions
        (e.g. to validate patch counts) would receive wrong values.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.shape == (NUM_STATES, NUM_PATCHES)

    def test_asarray_returns_plain_ndarray_with_correct_data(self, sample_data):
        """Given a constructed array, np.asarray() should return a plain ndarray with
        data identical to the source.

        Failure implies the __array__ protocol is broken; the class could not be passed
        transparently to numpy functions that call np.asarray() internally.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when
        plain = np.asarray(arr)

        # then
        assert isinstance(plain, np.ndarray)
        assert np.array_equal(plain, sample_data)

    def test_asarray_respects_dtype_argument(self, sample_data):
        """Given a constructed int64 array, np.asarray(arr, dtype=float64) should return
        a float64 ndarray with the same values.

        Failure implies the dtype argument passed to __array__ is ignored, breaking
        callers that request a specific numeric type.
        """
        # given
        arr = StateArray2A(sample_data, NAMES)

        # when
        plain = np.asarray(arr, dtype=np.float64)

        # then
        assert plain.dtype == np.float64
        assert np.array_equal(plain, sample_data.astype(np.float64))


# ===========================================================================
# NumPy ndarray built-in attributes
# ===========================================================================


class TestNdarrayAttributes:
    """Built-in ndarray attributes and properties remain intact on StateArray2A.

    Because StateArray2A subclasses np.ndarray and overrides __getattr__ and
    __setattr__, there is a risk that custom attribute routing interferes with
    numpy's own attribute machinery.  These tests verify that the most commonly
    used intrinsic attributes are unaffected.
    """

    def test_dtype_reflects_input(self, zero_data):
        """Given a StateArray2A constructed from an int64 array, dtype should be int64.

        Failure implies dtype is being masked or overridden by the custom __getattr__,
        breaking any code that inspects element type before performing arithmetic.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.dtype == np.dtype(np.int64)

    def test_ndim_is_two(self, zero_data):
        """Given a StateArray2A, ndim should be 2.

        Failure implies the dimensionality property is being intercepted, which would
        break any generic code that checks array rank before operating on it.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.ndim == 2

    def test_size_is_total_element_count(self, zero_data):
        """Given a StateArray2A of shape (NUM_STATES, NUM_PATCHES), size should equal
        NUM_STATES * NUM_PATCHES.

        Failure implies the total-element count is inaccessible, breaking any code
        that uses size to validate or allocate buffers.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.size == NUM_STATES * NUM_PATCHES

    def test_itemsize_reflects_dtype(self, zero_data):
        """Given an int64 StateArray2A, itemsize should be 8 (bytes per element).

        Failure implies per-element byte size is inaccessible, breaking low-level
        memory layout calculations and interop with C extensions.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.itemsize == np.dtype(np.int64).itemsize  # 8 bytes

    def test_nbytes_is_size_times_itemsize(self, zero_data):
        """Given a StateArray2A, nbytes should equal size * itemsize.

        Failure implies total buffer size is inaccessible, breaking memory-budget
        checks and shared-memory allocation.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.nbytes == NUM_STATES * NUM_PATCHES * arr.itemsize

    def test_strides_are_c_contiguous(self, zero_data):
        """Given a C-contiguous int64 StateArray2A, strides should be
        (NUM_PATCHES * itemsize, itemsize).

        Failure implies stride information is wrong or inaccessible, which would
        corrupt any code that uses strides for manual memory navigation or
        passes the array to a C/Fortran extension expecting a specific layout.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)
        itemsize = np.dtype(np.int64).itemsize

        # then
        assert arr.strides == (NUM_PATCHES * itemsize, itemsize)

    def test_transpose_swaps_axes(self, zero_data):
        """Given a (NUM_STATES, NUM_PATCHES) StateArray2A, the .T attribute should
        return an array with shape (NUM_PATCHES, NUM_STATES).

        Failure implies the transpose property is inaccessible or returns the wrong
        shape, breaking any linear-algebra or matrix operation on the array.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.T.shape == (NUM_PATCHES, NUM_STATES)

    def test_flags_reports_c_contiguous(self, zero_data):
        """Given a StateArray2A constructed from a standard C-contiguous array, the
        C_CONTIGUOUS flag should be True.

        Failure implies memory-layout flags are inaccessible, which would break code
        that checks contiguity before passing the array to a compiled extension.
        """
        # given / when
        arr = StateArray2A(zero_data, NAMES)

        # then
        assert arr.flags["C_CONTIGUOUS"]
