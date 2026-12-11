"""Regression tests for the bugs fixed before the 1.0.0 release.

Each class pins one bug found while reviewing ``v1.0.0rc1``:

* measuring a qudit into a cldigit sized for another dimension;
* register-owned qudits added as loose qudits;
* registers aliasing the encoding bits of loose qudits/cldigits;
* operations that failed half-way and left partial state behind;
* the QFT inverse losing its qudit dimensions;
* inputs that were silently accepted (string angles, negative sizes,
  unknown leakage policies) or wrongly rejected (NumPy arrays);
* integers too large for a float escaping as ``OverflowError``;
* validation errors escaping as plain ``ValueError``/``TypeError``
  instead of the library's Qiskit-style exceptions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError

from qiskit_qudits.circuit import (
    ClDigit,
    ClDigitRegister,
    Qudit,
    QuditQuantumCircuit,
    QuditRegister,
)
from qiskit_qudits.circuit.directives import QuditMeasure, QuditReset
from qiskit_qudits.circuit.exceptions import QuditCircuitError
from qiskit_qudits.exceptions import QuditError
from qiskit_qudits.gates import QuditQFTdgGate, QuditQFTGate, QuditXGate
from qiskit_qudits.gates.base.mixins import QuditGateMixin
from qiskit_qudits.utils.consts import MAX_QUDIT_DIM
from qiskit_qudits.utils.encoding import decode_bitstring, decode_counts

if TYPE_CHECKING:
    from collections.abc import Callable


def snapshot(circuit: QuditQuantumCircuit) -> tuple[Any, ...]:
    """Return everything a failed operation must leave untouched."""
    return (
        len(circuit.data),
        len(circuit.circuit.data),
        circuit.num_qudits,
        circuit.num_cldigits,
        circuit.num_qubits,
        circuit.num_clbits,
        len(circuit.qdregs),
        len(circuit.cbregs),
    )


class TestMeasurementDimension:
    """A cldigit must be sized for exactly its qudit's dimension."""

    def test_a_ququart_cannot_be_measured_into_a_qutrit_cldigit(
        self,
    ) -> None:
        """Equal widths used to be accepted, then level 3 was dropped."""
        circuit = QuditQuantumCircuit(
            QuditRegister(1, 4, "q"),
            ClDigitRegister(1, 3, "c"),
        )
        before = snapshot(circuit)
        with pytest.raises(QuditCircuitError, match="sized for 3 levels"):
            circuit.measure(0, 0)
        assert snapshot(circuit) == before

    def test_matching_dimensions_are_still_accepted(self) -> None:
        """The ordinary case is unaffected."""
        circuit = QuditQuantumCircuit(
            QuditRegister(1, 4, "q"),
            ClDigitRegister(1, 4, "c"),
        )
        assert len(circuit.measure(0, 0)) == 1


class TestForeignRegisterQudits:
    """Members of a register outside the circuit behave as loose."""

    def test_copy_keeps_only_the_added_qudit(self) -> None:
        """``copy`` used to pull in the whole foreign register."""
        register = QuditRegister(2, 3, "R")
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([register[0]])
        circuit.x(0)

        copied = circuit.copy()

        assert copied.num_qudits == circuit.num_qudits == 1
        assert copied.num_qubits == circuit.num_qubits == 2
        assert copied.qudits == circuit.qudits
        assert copied == circuit

    def test_the_ideal_view_has_one_wire(self) -> None:
        """The ideal view used to draw the whole foreign register."""
        register = QuditRegister(2, 3, "R")
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([register[0]])
        assert circuit.to_ideal_circuit().num_qubits == 1

    def test_loose_cldigits_from_a_foreign_register(self) -> None:
        """The same holds for cldigits."""
        register = ClDigitRegister(2, 3, "C")
        circuit = QuditQuantumCircuit(1, dim=3)
        circuit.add_cldigits([register[1]])
        circuit.measure(0, 0)

        copied = circuit.copy()

        assert copied.num_cldigits == 1
        assert copied.cldigits == circuit.cldigits
        assert circuit.to_ideal_circuit().num_clbits == 1

    def test_adding_the_register_afterwards_is_rejected_atomically(
        self,
    ) -> None:
        """The failed ``add_register`` used to half-add the register."""
        register = QuditRegister(2, 3, "R")
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([register[0]])
        before = snapshot(circuit)

        with pytest.raises(QuditCircuitError, match="already in this"):
            circuit.add_register(register)

        assert snapshot(circuit) == before
        # The name was not reserved by the failed call.
        circuit.add_register(QuditRegister(1, 3, "R"))


class TestRegisterBitAliasing:
    """A register cannot reuse bits that loose members brought in."""

    def test_qudit_register_over_loose_qudit_qubits(self) -> None:
        """Two ququarts used to end up on the same two qubits."""
        register = QuditRegister(1, 4, "r")
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([Qudit(4, list(register.qreg))])
        before = snapshot(circuit)

        with pytest.raises(QuditCircuitError, match="shares encoding bits"):
            circuit.add_register(register)

        assert snapshot(circuit) == before
        assert (circuit.num_qudits, circuit.num_qubits) == (1, 2)

    def test_partially_overlapping_qudit_register(self) -> None:
        """Sharing a single qubit is enough to be rejected."""
        register = QuditRegister(2, 2, "r")
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([Qudit(2, [register.qreg[1]])])

        with pytest.raises(QuditCircuitError, match="shares encoding bits"):
            circuit.add_register(register)
        assert circuit.num_qudits == 1

    def test_cldigit_register_over_loose_cldigit_clbits(self) -> None:
        """Same contract for cldigits."""
        register = ClDigitRegister(1, 4, "c")
        circuit = QuditQuantumCircuit()
        circuit.add_cldigits([ClDigit(4, list(register.creg))])
        before = snapshot(circuit)

        with pytest.raises(QuditCircuitError, match="shares encoding bits"):
            circuit.add_register(register)

        assert snapshot(circuit) == before
        assert (circuit.num_cldigits, circuit.num_clbits) == (1, 2)

    def test_failing_register_blocks_the_whole_call(self) -> None:
        """Registers listed before the aliasing one are not added."""
        register = QuditRegister(1, 4, "r")
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([Qudit(4, list(register.qreg))])
        before = snapshot(circuit)

        with pytest.raises(QuditCircuitError, match="shares encoding bits"):
            circuit.add_register(QuditRegister(1, 3, "ok"), register)
        assert snapshot(circuit) == before

    def test_unrelated_registers_are_still_accepted(self) -> None:
        """Loose qudits with fresh qubits do not block a register."""
        circuit = QuditQuantumCircuit()
        circuit.add_qudits([Qudit(4)])
        circuit.add_cldigits([ClDigit(4)])
        circuit.add_register(QuditRegister(1, 4, "q"), ClDigitRegister(1, 4))
        assert (circuit.num_qudits, circuit.num_cldigits) == (2, 2)


class TestAtomicity:
    """A failing call leaves the circuit exactly as it was."""

    def test_add_qudits_with_a_repeated_qudit(self) -> None:
        """The first copy's qubits used to stay in the encoded circuit."""
        qudit = Qudit(3)
        circuit = QuditQuantumCircuit()
        with pytest.raises(QuditCircuitError, match="already in this"):
            circuit.add_qudits([Qudit(3), qudit, qudit])
        assert snapshot(circuit) == snapshot(QuditQuantumCircuit())

    def test_add_qudits_sharing_encoding_qubits(self) -> None:
        """Two distinct qudits over the same qubits are rejected."""
        first = Qudit(3)
        second = Qudit(3, first.qubits)
        circuit = QuditQuantumCircuit()
        with pytest.raises(QuditCircuitError, match="share encoding bits"):
            circuit.add_qudits([first, second])
        assert circuit.num_qubits == 0

    def test_add_qudits_over_qubits_already_present(self) -> None:
        """Qiskit's own duplicate-bit error is translated."""
        circuit = QuditQuantumCircuit(1, dim=3)
        intruder = Qudit(3, circuit.qudits[0].qubits)
        before = snapshot(circuit)
        with pytest.raises(QuditCircuitError, match="already in this"):
            circuit.add_qudits([Qudit(3), intruder])
        assert snapshot(circuit) == before

    def test_add_cldigits_with_a_repeated_cldigit(self) -> None:
        """Same contract for cldigits."""
        cldigit = ClDigit(3)
        circuit = QuditQuantumCircuit()
        with pytest.raises(QuditCircuitError, match="already in this"):
            circuit.add_cldigits([cldigit, cldigit])
        assert circuit.num_clbits == 0

    def test_add_register_with_a_clashing_second_register(self) -> None:
        """No register of the call is added if one of them fails."""
        circuit = QuditQuantumCircuit()
        with pytest.raises(QuditCircuitError, match="already exists"):
            circuit.add_register(
                QuditRegister(1, 3, "a"),
                ClDigitRegister(1, 3, "a"),
            )
        assert snapshot(circuit) == snapshot(QuditQuantumCircuit())

    def test_add_register_with_a_non_register(self) -> None:
        """The type is checked before anything else."""
        circuit = QuditQuantumCircuit()
        with pytest.raises(QuditCircuitError, match="expected a"):
            circuit.add_register(QuditRegister(1, 3, "a"), 3)  # type: ignore[arg-type]
        assert circuit.num_qudits == 0

    def test_broadcast_gate_failing_on_a_later_target(self) -> None:
        """``sumx(0, [1, 0])`` used to keep the first instance."""
        circuit = QuditQuantumCircuit(2, dim=3)
        circuit.h(0)
        before = snapshot(circuit)
        with pytest.raises(QuditCircuitError, match="duplicate"):
            circuit.sumx(0, [1, 0])
        assert snapshot(circuit) == before

    def test_broadcast_measure_failing_on_a_later_pair(self) -> None:
        """Measurements are rolled back together."""
        circuit = QuditQuantumCircuit(
            QuditRegister.from_dims([3, 4], "q"),
            ClDigitRegister(2, 3, "c"),
        )
        before = snapshot(circuit)
        with pytest.raises(QuditCircuitError, match="cannot measure"):
            circuit.measure([0, 1], [0, 1])
        assert snapshot(circuit) == before

    def test_inplace_compose_failing_half_way(self) -> None:
        """Replayed instructions are undone if a later one fails."""
        other = QuditQuantumCircuit(2, dim=3)
        other.x(0)
        other.sumx(0, 1)
        circuit = QuditQuantumCircuit(2, dim=3)
        circuit.h(1)
        before = snapshot(circuit)
        with pytest.raises(QuditCircuitError, match="duplicate"):
            circuit.compose(other, qudits=[0, 0], inplace=True)
        assert snapshot(circuit) == before


class TestQftInverseInCircuits:
    """The QFT inverse keeps the dimension checks of the forward gate."""

    def test_inverse_cannot_be_appended_to_other_dimensions(self) -> None:
        """Qutrits and ququarts both use two qubits per qudit."""
        circuit = QuditQuantumCircuit(2, dim=4)
        with pytest.raises(QuditCircuitError, match="3-level qudit"):
            circuit.append(QuditQFTGate(2, 3).inverse(), [0, 1])

    def test_circuit_inverse_uses_the_qftdg_gate(self) -> None:
        """``inverse()`` of a circuit with a QFT yields a QFTdg."""
        circuit = QuditQuantumCircuit(3, dim=3)
        circuit.qft()
        inverted = circuit.inverse()
        operation = inverted.data[0].operation
        assert isinstance(operation, QuditQFTdgGate)
        assert operation.dims == (3, 3, 3)
        assert isinstance(inverted.inverse().data[0].operation, QuditQFTGate)


class TestInputValidation:
    """Inputs that were wrongly accepted or wrongly rejected."""

    @pytest.mark.parametrize("theta", ["1.5", True, None])
    def test_p_rejects_non_real_angles(self, theta: Any) -> None:
        """``float()`` used to turn ``'1.5'`` and ``True`` into angles."""
        circuit = QuditQuantumCircuit(1, dim=3)
        with pytest.raises(QuditCircuitError, match="theta must be"):
            circuit.p(theta, 0)
        assert len(circuit.data) == 0

    @pytest.mark.parametrize("theta", ["0.5", False])
    def test_sump_rejects_non_real_angles(self, theta: Any) -> None:
        """The controlled phase gate is validated the same way."""
        circuit = QuditQuantumCircuit(2, dim=3)
        with pytest.raises(QuditCircuitError, match="theta must be"):
            circuit.sump(theta, 0, 1)

    def test_p_rejects_integers_too_large_for_a_float(self) -> None:
        """``float(10**400)`` used to escape as ``OverflowError``."""
        circuit = QuditQuantumCircuit(1, dim=3)
        with pytest.raises(QuditCircuitError, match="theta must be finite"):
            circuit.p(10**400, 0)
        assert len(circuit.data) == 0

    def test_global_phase_rejects_integers_too_large_for_a_float(
        self,
    ) -> None:
        """Both the constructor and the setter are covered."""
        with pytest.raises(QuditCircuitError, match="global_phase must be"):
            QuditQuantumCircuit(1, dim=3, global_phase=-(10**400))
        circuit = QuditQuantumCircuit(1, dim=3)
        with pytest.raises(QuditCircuitError, match="global_phase must be"):
            circuit.global_phase = 10**400
        assert circuit.global_phase == 0

    def test_numpy_angles_are_still_accepted(self) -> None:
        """NumPy scalars remain valid angles."""
        circuit = QuditQuantumCircuit(1, dim=3)
        (instruction,) = circuit.p(np.float64(0.25), 0)
        assert instruction.operation.params == [0.25]

    def test_cldigits_accept_numpy_arrays(self) -> None:
        """Qudit operands already did; cldigits now do too."""
        circuit = QuditQuantumCircuit(2, 2, dim=3)
        instructions = circuit.measure(np.arange(2), np.arange(2))
        assert [inst.cldigits[0] for inst in instructions] == list(
            circuit.cldigits,
        )

    def test_initialize_levels_accepts_numpy_arrays(self) -> None:
        """An integer array is read in target order, like a list."""
        circuit = QuditQuantumCircuit(2, dim=3)
        instruction = circuit.initialize_levels(np.array([1, 2]))
        assert instruction.operation.params == [1, 2]

    def test_initialize_levels_rejects_float_arrays(self) -> None:
        """Floats are not levels, whatever their container."""
        circuit = QuditQuantumCircuit(2, dim=3)
        with pytest.raises(QuditCircuitError, match="non-integer level"):
            circuit.initialize_levels(np.array([1.0, 2.0]))

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: QuditRegister(-1, 3),
            lambda: ClDigitRegister(-1, 3),
            lambda: QuditQuantumCircuit(-2, dim=3),
            lambda: QuditQuantumCircuit(1, -1, dim=3),
        ],
        ids=["qudit-register", "cldigit-register", "qudits", "cldigits"],
    )
    def test_negative_sizes_are_rejected(
        self,
        factory: Callable[[], object],
    ) -> None:
        """They used to produce silently empty registers."""
        with pytest.raises(
            QuditCircuitError,
            match=r"must be (>= 0|non-negative)",
        ):
            factory()

    def test_zero_sizes_are_still_accepted(self) -> None:
        """Empty registers remain valid, as in Qiskit."""
        assert QuditRegister(0, 3).size == 0
        assert QuditQuantumCircuit(0, 0, dim=3).num_qudits == 0

    def test_dim_zero_is_reported_as_an_invalid_dimension(self) -> None:
        """``dim=0`` used to be mistaken for a missing ``dim``."""
        with pytest.raises(
            QuditCircuitError,
            match=r"dim must be in \[2, 16\]",
        ):
            QuditQuantumCircuit(1, dim=0)

    def test_unknown_leakage_policy_is_rejected_by_the_helpers(self) -> None:
        """A typo used to behave like ``'keep'``."""
        with pytest.raises(ValueError, match="on_invalid must be one of"):
            decode_bitstring("11", [2], [3], on_invalid="dorp")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="on_invalid must be one of"):
            decode_counts({}, [2], [3], on_invalid="dorp")  # type: ignore[arg-type]

    def test_unknown_leakage_policy_is_rejected_by_the_circuit(self) -> None:
        """The circuit methods translate it to a circuit error."""
        circuit = QuditQuantumCircuit(1, 1, dim=3)
        with pytest.raises(QuditCircuitError, match="on_invalid"):
            circuit.decode_counts({"00": 1}, on_invalid="dorp")  # type: ignore[arg-type]


class TestDimensionLimit:
    """Circuits share the gates' upper bound on the qudit dimension.

    ``QuditQuantumCircuit(1, dim=32)`` used to build, initialise and
    measure fine, while every gate on it was rejected.
    """

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: QuditQuantumCircuit(1, dim=17),
            lambda: QuditQuantumCircuit(1, 1, dim=32),
            lambda: QuditRegister(1, 17),
            lambda: QuditRegister.from_dims([3, 17]),
            lambda: ClDigitRegister(1, 17),
            lambda: ClDigitRegister.from_dims([3, 32]),
            lambda: Qudit(17),
            lambda: ClDigit(17),
            lambda: QuditMeasure([17]),
            lambda: QuditReset([3, 17]),
        ],
        ids=[
            "circuit",
            "circuit-with-cldigits",
            "qudit-register",
            "qudit-register-from-dims",
            "cldigit-register",
            "cldigit-register-from-dims",
            "qudit",
            "cldigit",
            "measure",
            "reset",
        ],
    )
    def test_dimensions_above_the_maximum_are_rejected(
        self,
        factory: Callable[[], object],
    ) -> None:
        """Every circuit-side object enforces the same bound."""
        with pytest.raises(
            QuditCircuitError,
            match=r"dim must be in \[2, 16\]",
        ):
            factory()

    def test_the_maximum_dimension_is_accepted_end_to_end(self) -> None:
        """A ``d = 16`` circuit still takes gates and measurements."""
        circuit = QuditQuantumCircuit(1, 1, dim=MAX_QUDIT_DIM)
        circuit.initialize_levels(15)
        circuit.x(0)
        circuit.measure(0, 0)
        assert circuit.dims == (16,)

    def test_circuits_and_gates_share_one_bound(self) -> None:
        """The limit is defined once, in :mod:`qiskit_qudits.utils.consts`."""
        assert QuditGateMixin.MAX_DIM == MAX_QUDIT_DIM == 16


class TestExceptionHierarchy:
    """User-input errors follow Qiskit's ``CircuitError`` convention."""

    @pytest.mark.parametrize(
        "action",
        [
            lambda: QuditQuantumCircuit(1, dim=1),
            lambda: QuditQuantumCircuit(1, dim=3, global_phase=np.nan),
            lambda: QuditQuantumCircuit(1, dim=3).p("a", 0),
            lambda: QuditQuantumCircuit(1, dim=3).p(10**400, 0),
            lambda: QuditQuantumCircuit(1, dim=3).initialize([1, 1, 1]),
            lambda: QuditQuantumCircuit(1, dim=3).initialize_levels("3"),
            lambda: QuditQuantumCircuit(2, dim=3).initialize_levels("1"),
            lambda: QuditQuantumCircuit(1, 1, dim=3).decode_bitstring("0"),
            lambda: QuditRegister(1, 1),
            lambda: QuditRegister(1.5, 3),  # type: ignore[arg-type]
            lambda: Qudit(2.5),  # type: ignore[arg-type]
            lambda: QuditXGate(17),
            lambda: QuditQFTGate(1, 3),
        ],
        ids=[
            "circuit-dim",
            "global-phase",
            "angle",
            "huge-angle",
            "unnormalised-state",
            "level-out-of-range",
            "level-count",
            "decode-width",
            "register-dim",
            "register-size",
            "qudit-dim",
            "gate-dim",
            "qft-size",
        ],
    )
    def test_errors_are_qudit_circuit_errors(
        self,
        action: Callable[[], object],
    ) -> None:
        """Catchable as Qiskit or as library errors alike."""
        with pytest.raises(QuditCircuitError) as info:
            action()
        assert isinstance(info.value, CircuitError)
        assert isinstance(info.value, QuditError)
        assert isinstance(info.value, QiskitError)
        # The original helper error is kept for debugging.
        assert isinstance(info.value.__cause__, (TypeError, ValueError)) or (
            info.value.__cause__ is None
        )
