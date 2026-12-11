from importlib.metadata import PackageNotFoundError, version

from .circuit import ClDigitRegister, QuditQuantumCircuit, QuditRegister
from .exceptions import QuditError

try:
    __version__ = version("qiskit-qudits")
except PackageNotFoundError:  # Running from a source tree, not installed.
    __version__ = "0.0.0+unknown"

__all__ = [
    "ClDigitRegister",
    "QuditError",
    "QuditQuantumCircuit",
    "QuditRegister",
    "__version__",
]
