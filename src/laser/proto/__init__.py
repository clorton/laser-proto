from importlib.metadata import version

__version__ = version("laser.proto")

__all__ = ["__version__", "hello"]

def hello() -> str:
    return "Hello from laser.proto!"
