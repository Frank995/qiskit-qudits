r"""Operator algebra of the register-wide Fourier transform.

The relations are checked on the :math:`N \times N` block spanned by
the valid register states, :math:`N = d^n`, indexed by the register
value :math:`x = \sum_i x_i d^i` (qudit 0 holds the least-significant
digit). With :math:`\omega = e^{2 i \pi / N}`, the register-wide
shift :math:`S \lvert x \rangle = \lvert x + 1 \bmod N \rangle` (which
carries from one qudit into the next) and the register-wide clock
:math:`C \lvert x \rangle = \omega^x \lvert x \rangle`:

* :math:`QFT^2 = R` with :math:`R \lvert x \rangle =
  \lvert -x \bmod N \rangle`, the register reversal;
* :math:`QFT^4 = 1`, hence :math:`QFT^\dagger = QFT^3` and
  :math:`(QFT^\dagger)^2 = QFT^2`;
* :math:`QFT \, S \, QFT^\dagger = C`: the transform diagonalises the
  shift, which is what Fourier-based algorithms rely on;
* :math:`QFT \, C \, QFT^\dagger = S^\dagger`, the dual relation.

These are the multi-qudit counterparts of the single-qudit ``H``
relations of ``test_gate_algebra.py``. Because the shift carries
across qudits, they also pin the digit order of the transform.

The powers of the transform are also compared on the full padded
matrix: every leakage state is a fixed point of both ``QFT`` and
``QFTdg``, so the identities hold there as well.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from qiskit_qudits.gates import QuditQFTdgGate, QuditQFTGate
from tests.helpers import assert_allclose, gate_matrix, omega

if TYPE_CHECKING:
    from collections.abc import Sequence

#: ``(num_qudits, dim)`` register layouts, both synthesis branches.
QFT_CONFIGS = ((2, 2), (3, 2), (4, 2), (2, 3), (2, 4), (3, 3), (2, 5))

parametrize_qft_configs = pytest.mark.parametrize(
    ("num_qudits", "dim"),
    [pytest.param(n, d, id=f"n{n}-d{d}") for n, d in QFT_CONFIGS],
)


def _qubit_width(dim: int) -> int:
    """Return the qubits needed by one ``dim``-level qudit."""
    return math.ceil(math.log2(dim))


def _encoded_index(dims: Sequence[int], levels: Sequence[int]) -> int:
    """Return the encoded index of a level tuple, qudit 0 lowest."""
    index = 0
    shift = 0
    for dim, level in zip(dims, levels, strict=True):
        index += level << shift
        shift += _qubit_width(dim)
    return index


def _register_indices(num_qudits: int, dim: int) -> list[int]:
    """Return the encoded index of every register value, in order.

    Entry ``x`` is where the register value ``x = sum_i x_i d**i``
    lives in the padded qubit space.
    """
    dims = (dim,) * num_qudits
    return [
        _encoded_index(
            dims,
            [(value // dim**position) % dim for position in range(num_qudits)],
        )
        for value in range(dim**num_qudits)
    ]


def _register_block(
    matrix: np.typing.NDArray[np.complex128],
    num_qudits: int,
    dim: int,
) -> np.typing.NDArray[np.complex128]:
    """Return the ``N x N`` block of ``matrix`` in register-value order."""
    indices = _register_indices(num_qudits, dim)
    return matrix[np.ix_(indices, indices)]


def _qft_block(num_qudits: int, dim: int) -> np.typing.NDArray[np.complex128]:
    """Return the valid block of the library's QFT matrix."""
    return _register_block(
        gate_matrix(QuditQFTGate(num_qudits, dim)),
        num_qudits,
        dim,
    )


def _shift(size: int) -> np.typing.NDArray[np.complex128]:
    """Return the register shift ``S|x> = |x + 1 mod N>``."""
    return np.roll(np.eye(size, dtype=np.complex128), 1, axis=0)


def _clock(size: int) -> np.typing.NDArray[np.complex128]:
    """Return the register clock ``C|x> = w**x |x>``."""
    root = omega(size)
    return np.diag([root**value for value in range(size)])


def _reversal(size: int) -> np.typing.NDArray[np.complex128]:
    """Return the register reversal ``R|x> = |-x mod N>``."""
    reversal = np.zeros((size, size), dtype=np.complex128)
    for value in range(size):
        reversal[-value % size, value] = 1.0
    return reversal


class TestReferenceOperators:
    """The hand-built operators the relations are stated with."""

    def test_reference_operators_are_what_they_claim(self) -> None:
        """Check the shift, clock and reversal on a few basis states."""
        size = 6
        basis = np.eye(size, dtype=np.complex128)

        assert_allclose(_shift(size) @ basis[:, 5], basis[:, 0])
        assert_allclose(_shift(size) @ basis[:, 2], basis[:, 3])
        assert_allclose(
            _clock(size) @ basis[:, 2],
            omega(size) ** 2 * basis[:, 2],
        )
        assert_allclose(_reversal(size) @ basis[:, 0], basis[:, 0])
        assert_allclose(_reversal(size) @ basis[:, 2], basis[:, 4])


class TestPowers:
    """The transform has order four and squares to the reversal."""

    @parametrize_qft_configs
    def test_qft_squared_is_the_register_reversal(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """Check ``QFT^2|x> = |-x mod N>``: two QFTs reverse the register."""
        block = _qft_block(num_qudits, dim)

        assert_allclose(
            block @ block,
            _reversal(dim**num_qudits),
            message="QFT^2 is not the register reversal",
        )

    @parametrize_qft_configs
    def test_qft_has_order_four(self, num_qudits: int, dim: int) -> None:
        """Check ``QFT^4 = 1`` on the full padded matrix."""
        matrix = gate_matrix(QuditQFTGate(num_qudits, dim))

        assert_allclose(
            np.linalg.matrix_power(matrix, 4),
            np.eye(matrix.shape[0], dtype=np.complex128),
            message="QFT^4 is not the identity",
        )

    @parametrize_qft_configs
    def test_qftdg_is_the_cube_of_qft(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """Check ``QFTdg = QFT^3``, leakage states included."""
        assert_allclose(
            gate_matrix(QuditQFTdgGate(num_qudits, dim)),
            np.linalg.matrix_power(
                gate_matrix(QuditQFTGate(num_qudits, dim)),
                3,
            ),
            message="QFTdg is not QFT^3",
        )

    @parametrize_qft_configs
    def test_qftdg_squared_equals_qft_squared(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """Check ``QFTdg^2 = QFT^2``: the reversal is an involution."""
        inverse = gate_matrix(QuditQFTdgGate(num_qudits, dim))
        forward = gate_matrix(QuditQFTGate(num_qudits, dim))

        assert_allclose(
            inverse @ inverse,
            forward @ forward,
            message="QFTdg^2 differs from QFT^2",
        )


class TestShiftAndClock:
    """The transform exchanges the register shift and clock."""

    @parametrize_qft_configs
    def test_qft_diagonalises_the_register_shift(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """Check ``QFT S QFTdg = C``: the shift becomes a phase ramp."""
        block = _qft_block(num_qudits, dim)
        size = dim**num_qudits

        assert_allclose(
            block @ _shift(size) @ block.conj().T,
            _clock(size),
            message="QFT does not diagonalise the register shift",
        )

    @parametrize_qft_configs
    def test_qft_turns_the_clock_into_the_inverse_shift(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """Check ``QFT C QFTdg = S^dagger``, the dual relation."""
        block = _qft_block(num_qudits, dim)
        size = dim**num_qudits

        assert_allclose(
            block @ _clock(size) @ block.conj().T,
            _shift(size).conj().T,
            message="QFT does not turn the clock into the inverse shift",
        )

    @parametrize_qft_configs
    def test_qftdg_undiagonalises_the_clock_into_the_shift(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """Check ``QFTdg C QFT = S``, with the inverse gate's own matrix."""
        inverse = _register_block(
            gate_matrix(QuditQFTdgGate(num_qudits, dim)),
            num_qudits,
            dim,
        )
        forward = _qft_block(num_qudits, dim)
        size = dim**num_qudits

        assert_allclose(
            inverse @ _clock(size) @ forward,
            _shift(size),
            message="QFTdg C QFT is not the register shift",
        )
