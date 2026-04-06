import numpy as np


class StateArray2A(np.ndarray):
    def __new__(cls, input_array, names):
        arr = np.asarray(input_array)
        if arr.ndim != 2:
            raise ValueError("TrackedArray must be 2-D")
        if len(names) != arr.shape[0]:
            raise ValueError("len(names) must match shape[0]")

        obj = arr.view(cls)
        obj._names = tuple(names)
        obj._name_to_index = {name: i for i, name in enumerate(names)}

        # Optional: reject bad names early
        for name in names:
            if not name.isidentifier():
                raise ValueError(f"Invalid field name: {name!r}")
            if hasattr(np.ndarray, name):
                raise ValueError(f"Field name collides with ndarray attribute: {name!r}")

        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self._names = getattr(obj, "_names", None)
        self._name_to_index = getattr(obj, "_name_to_index", None)

        return

    def _row_view(self, name):
        mapping = object.__getattribute__(self, "_name_to_index")
        i = mapping[name]
        # plain ndarray view into the same memory
        return self.view(np.ndarray)[i, :]

    def __getattr__(self, name):
        # only called if regular attribute lookup fails
        mapping = getattr(self, "_name_to_index", None)
        if mapping is not None and name in mapping:
            return self._row_view(name)
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def __setattr__(self, name, value):
        # Intercept field assignment like x.E = ...
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return

        mapping = getattr(self, "_name_to_index", None)
        if mapping is not None and name in mapping:
            row = self._row_view(name)
            row[...] = value
            return

        object.__setattr__(self, name, value)

        return


class StateArray2B:
    def __init__(self, data, names):
        arr = np.asarray(data)
        if arr.ndim != 2:
            raise ValueError("TrackedArray must wrap a 2-D array")
        if len(names) != arr.shape[0]:
            raise ValueError("len(names) must match shape[0]")

        self._data = arr
        self._names = tuple(names)
        self._name_to_index = {name: i for i, name in enumerate(names)}

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __getattr__(self, name):
        if name in self._name_to_index:
            return self._data[self._name_to_index[name], :]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        elif "_name_to_index" in self.__dict__ and name in self._name_to_index:
            self._data[self._name_to_index[name], :] = value
        else:
            object.__setattr__(self, name, value)

    @property
    def shape(self):
        return self._data.shape

    def __array__(self, dtype=None):
        return np.asarray(self._data, dtype=dtype)
