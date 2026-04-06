import numpy as np


class StateArray2A(np.ndarray):
    def __new__(cls, input_array, states):
        arr = np.asarray(input_array)
        if arr.ndim != 2:
            raise ValueError("TrackedArray must be 2-D")
        if len(states) != arr.shape[0]:
            raise ValueError("len(states) must match shape[0]")

        obj = arr.view(cls)
        obj._states = tuple(states)
        obj._state_to_index = {state: i for i, state in enumerate(states)}

        for state in states:
            if not state.isidentifier():
                raise ValueError(f"Invalid state name: {state!r}")
            if hasattr(np.ndarray, state):
                raise ValueError(f"State name collides with ndarray attribute: {state!r}")

        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self._states = getattr(obj, "_states", None)
        self._state_to_index = getattr(obj, "_state_to_index", None)

        return

    def _row_view(self, state):
        # clorton mapping = object.__getattribute__(self, "_state_to_index")
        # clorton i = mapping[state]
        i = self._state_to_index[state]
        # plain ndarray view into the same memory
        return self.view(np.ndarray)[i, :]

    def __getattr__(self, name):
        # only called if regular attribute lookup fails
        mapping = getattr(self, "_state_to_index", None)
        if mapping is not None and name in mapping:
            return self._row_view(name)
        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        # Intercept field assignment like x.E = ...
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return

        mapping = getattr(self, "_state_to_index", None)
        if mapping is not None and name in mapping:
            row = self._row_view(name)
            row[...] = value
            return

        object.__setattr__(self, name, value)

        return

    def __getitem__(self, key):
        out = super().__getitem__(key)
        if isinstance(out, StateArray2A):
            return out.view(np.ndarray)
        return out

    @property
    def states(self):
        return self._states
