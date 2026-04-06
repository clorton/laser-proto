from importlib.metadata import version

from .state_array import StateArray2A

__version__ = version("laser.proto")

__all__ = ["__version__", "hello", "StateArray2A"]

def hello() -> str:
    return "Hello from laser.proto!"
