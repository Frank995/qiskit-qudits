"""Package-level metadata of :mod:`qiskit_qudits`."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import pytest

import qiskit_qudits


class TestVersion:
    """``qiskit_qudits.__version__``."""

    def test_is_exported(self) -> None:
        """The attribute is public and listed in ``__all__``."""
        assert "__version__" in qiskit_qudits.__all__
        assert isinstance(qiskit_qudits.__version__, str)
        assert qiskit_qudits.__version__

    def test_matches_the_installed_distribution(self) -> None:
        """It is read from the installed package metadata."""
        try:
            expected = version("qiskit-qudits")
        except PackageNotFoundError:
            pytest.skip("qiskit-qudits is not installed")
        assert qiskit_qudits.__version__ == expected

    def test_falls_back_when_not_installed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bare source tree still imports, with a placeholder."""
        import importlib
        import importlib.metadata

        def missing(_: str) -> str:
            raise PackageNotFoundError

        monkeypatch.setattr(importlib.metadata, "version", missing)
        try:
            reloaded = importlib.reload(qiskit_qudits)
            assert reloaded.__version__ == "0.0.0+unknown"
        finally:
            monkeypatch.undo()
            importlib.reload(qiskit_qudits)
