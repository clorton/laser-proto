import numpy as np


class StateArray2(np.ndarray):
    def __new__(cls, states: list[str], states_dim: int, input_array: np.ndarray | None = None, dims: int | tuple[int, ...] | None = None, dtype=np.int32, default=0):

        if (input_array is not None) and (dims is not None):
            raise ValueError("specify either input_array or dims, but not both")

        if (input_array is None) and (dims is None):
            raise ValueError("must specify either input_array or dims")

        if states_dim < 0:
            raise ValueError(f"states_dim must be >= 0, got {states_dim}")

        dims = dims or input_array.shape

        if states_dim > len(dims):
            raise ValueError(f"states_dim must be between 0 and {len(dims)}, got {states_dim}")

        if len(states) != dims[states_dim]:
            raise ValueError(f"Number of states {len(states)} does not match array states dimension {dims[states_dim]}.")

        if input_array is None:
            input_array = np.full(dims, default, dtype=dtype)
        arr = np.asarray(input_array)

        for state in states:
            if not state.isidentifier():
                raise ValueError(f"Invalid state name: {state!r}")
            if hasattr(np.ndarray, state):
                raise ValueError(f"State name collides with ndarray attribute: {state!r}")

        obj = arr.view(cls)
        obj._states = tuple(states)

        def get_indexing(value, dimension, count):
            return tuple([slice(None) for i in range(dimension)] + [value] + [slice(None) for i in range(dimension+1, count)])

        obj._state_to_view = {state : obj.view(np.ndarray)[get_indexing(i, states_dim, len(dims))] for i, state in enumerate(states)}

        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self._states = getattr(obj, "_states", None)
        self._state_to_view = getattr(obj, "_state_to_view", None)

        return

    def __getattr__(self, name):
        # only called if regular attribute lookup fails

        mapping = getattr(self, "_state_to_view", None)
        if mapping is not None and name in mapping:
            return mapping[name]

        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        # Intercept field assignment like x.E = ...
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return

        mapping = getattr(self, "_state_to_view", None)
        if mapping is not None and name in mapping:
            row = mapping[name]
            row[...] = value
            return

        object.__setattr__(self, name, value)

        return

    def __getitem__(self, key):
        return self.view(np.ndarray)[key]

    @property
    def states(self):
        return self._states
