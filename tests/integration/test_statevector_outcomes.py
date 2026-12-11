"""Exact amplitudes obtained through the public circuit API.

Nothing is sampled here. Every test builds a measurement-free
:class:`~qiskit_qudits.circuit.quantumcircuit.QuditQuantumCircuit`,
reads its logical state-vector and compares it against a reference
assembled by hand from :func:`tests.helpers.basis_state` and
:func:`numpy.kron`.

Qudit ``0`` is the least significant factor of the logical space, so
a multi-qudit reference is built as
``kron(last_qudit, ..., first_qudit)``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qiskit_qudits.circuit.quantumcircuit import QuditQuantumCircuit
from qiskit_qudits.circuit.qudit import QuditRegister
from tests.helpers import (
    ATOL,
    assert_allclose,
    basis_state,
    encoded_statevector,
    fourier_phase_ramp,
    logical_statevector,
)

#: Dimensions used by the (cheap) exact-amplitude tests.
STATEVECTOR_DIMS = (2, 3, 4, 5, 7, 8)

#: Ids matching :data:`STATEVECTOR_DIMS`.
STATEVECTOR_IDS = [f"d{dim}" for dim in STATEVECTOR_DIMS]

#: Dimensions that leave invalid encoded basis states behind.
LEAKY_DIMS = (3, 5, 7)

#: ``(num_qudits, dim)`` registers of the Fourier read-out tests,
#: covering both QFT synthesis branches.
FOURIER_CONFIGS = ((2, 2), (3, 2), (2, 3), (2, 4), (3, 3), (2, 5))

#: Ids matching :data:`FOURIER_CONFIGS`.
FOURIER_IDS = [f"n{n}-d{d}" for n, d in FOURIER_CONFIGS]

#: An angle that is not a multiple of pi, so the interference
#: pattern it produces is genuinely non-uniform.
GENERIC_THETA = 0.6

#: ``(control_dim, target_dim)`` pairs of the two-qudit gate tests:
#: equal dimensions on both synthesis branches, plus mixed dimensions
#: with the larger qudit on either side.
TWO_QUDIT_DIMS = ((2, 2), (3, 3), (4, 4), (2, 3), (3, 5), (5, 3), (4, 2))

#: Ids matching :data:`TWO_QUDIT_DIMS`.
TWO_QUDIT_IDS = [f"c{control}-t{target}" for control, target in TWO_QUDIT_DIMS]

#: Dimensions of the equal-dimension two-qudit tests (SWAP, Bell-like
#: states), covering both synthesis branches.
PAIR_DIMS = (2, 3, 4, 5)

#: Ids matching :data:`PAIR_DIMS`.
PAIR_IDS = [f"d{dim}" for dim in PAIR_DIMS]


def _single_qudit(dim: int) -> QuditQuantumCircuit:
    """Return a fresh, unmeasured one-qudit circuit."""
    return QuditQuantumCircuit(1, dim=dim)


def _digits(dim: int, num_qudits: int, value: int) -> tuple[int, ...]:
    """Split ``value`` into base-``dim`` digits, qudit 0 first."""
    return tuple(
        (value // dim**position) % dim for position in range(num_qudits)
    )


def _prepare_levels(
    dims: tuple[int, ...],
    levels: tuple[int, ...],
) -> QuditQuantumCircuit:
    """Return a measurement-free circuit in ``|levels>``.

    The state is reached with repeated ``x`` gates rather than
    ``initialize_levels``, so the circuit stays unitary.

    Args:
        dims: Dimension of each qudit, qudit 0 first.
        levels: Level of each qudit, in the same order.

    Returns:
        The prepared circuit.
    """
    circuit = QuditQuantumCircuit(QuditRegister.from_dims(dims, "q"))
    for qudit, level in enumerate(levels):
        for _ in range(level):
            circuit.x(qudit)
    return circuit


def _interference_amplitudes(
    dim: int,
    theta: float,
) -> np.typing.NDArray[np.complex128]:
    r"""Return the interference amplitudes, derived by hand.

    The prepared state is
    :math:`H^\dagger P(\theta) H \lvert 0 \rangle`, and the
    reference below is built from the three factors alone, so it is
    independent of the library's own matrices:

    * :math:`H[k, 0] = 1 / \sqrt{d}`;
    * :math:`P(\theta)[k, k] = e^{2 i k \theta / d}`;
    * :math:`H^\dagger[j, k] = e^{2 \pi i j k / d} / \sqrt{d}`.

    Args:
        dim: Number of levels of the qudit.
        theta: Phase-gate angle in radians.

    Returns:
        The ``dim`` logical amplitudes.
    """
    levels = np.arange(dim)
    inverse_dft = np.exp(2j * np.pi * np.outer(levels, levels) / dim)
    diagonal = np.exp(2j * levels * theta / dim)
    return (inverse_dft @ diagonal) / dim


class TestInitializeLevels:
    """Where each level specification lands its qudits."""

    def test_string_form_is_read_right_to_left(self) -> None:
        """The rightmost token belongs to the first target qudit."""
        circuit = QuditQuantumCircuit(3, dim=3)
        circuit.initialize_levels("2 0 1")

        assert_allclose(
            logical_statevector(circuit),
            basis_state((3, 3, 3), (1, 0, 2)),
            message="'2 0 1' must mean qudit 0 -> |1>, 2 -> |2>",
        )

    def test_string_form_matches_a_kron_reference(self) -> None:
        """The kron order is last qudit first, qudit 0 last."""
        circuit = QuditQuantumCircuit(3, dim=3)
        circuit.initialize_levels("2 0 1")

        ket = np.eye(3, dtype=np.complex128)
        # kron(qudit 2, qudit 1, qudit 0)
        expected = np.kron(np.kron(ket[2], ket[0]), ket[1])

        assert_allclose(logical_statevector(circuit), expected)

    def test_sequence_form_is_read_in_target_order(self) -> None:
        """A sequence is *not* reversed: entry i is qudit i."""
        circuit = QuditQuantumCircuit(3, dim=3)
        circuit.initialize_levels([1, 0, 2])

        assert_allclose(
            logical_statevector(circuit),
            basis_state((3, 3, 3), (1, 0, 2)),
        )

    def test_string_and_sequence_forms_agree(self) -> None:
        """The two spellings prepare the very same state."""
        from_string = QuditQuantumCircuit(3, dim=3)
        from_string.initialize_levels("2 0 1")
        from_sequence = QuditQuantumCircuit(3, dim=3)
        from_sequence.initialize_levels([1, 0, 2])

        assert_allclose(
            logical_statevector(from_string),
            logical_statevector(from_sequence),
        )

    def test_integer_form_prepares_a_single_qudit(self) -> None:
        """A bare integer level targets one qudit."""
        circuit = _single_qudit(5)
        circuit.initialize_levels(3)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((5,), (3,)),
        )

    def test_integer_form_leaves_the_other_qudits_alone(self) -> None:
        """Only the addressed qudit moves off level zero."""
        circuit = QuditQuantumCircuit(2, dim=3)
        circuit.initialize_levels(2, 1)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((3, 3), (0, 2)),
        )


class TestShiftGate:
    """Cyclic behaviour of the qudit shift gate."""

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_x_shifts_the_level_cyclically(self, dim: int) -> None:
        """After s shifts the qudit sits on level s mod d."""
        for steps in range(dim + 2):
            circuit = _single_qudit(dim)
            for _ in range(steps):
                circuit.x(0)

            assert_allclose(
                logical_statevector(circuit),
                basis_state((dim,), (steps % dim,)),
                message=f"{steps} shift(s) on a {dim}-level qudit",
            )

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_x_applied_d_times_is_the_identity(self, dim: int) -> None:
        """Applying d shifts brings the qudit back to the start."""
        circuit = _single_qudit(dim)
        circuit.x(0)  # start away from |0> so the test can fail
        for _ in range(dim):
            circuit.x(0)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((dim,), (1,)),
        )

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_xdg_undoes_x(self, dim: int) -> None:
        """The inverse shift walks the level back down."""
        circuit = _single_qudit(dim)
        circuit.x(0)
        circuit.x(0)
        circuit.xdg(0)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((dim,), (1,)),
        )


class TestHadamard:
    """Superposition and phases produced by the qudit Hadamard."""

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_h_on_zero_is_the_uniform_superposition(
        self,
        dim: int,
    ) -> None:
        """H|0> puts 1/sqrt(d) on every level, with no phase."""
        circuit = _single_qudit(dim)
        circuit.h(0)

        expected = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
        assert_allclose(logical_statevector(circuit), expected)

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_h_on_level_one_carries_the_documented_phases(
        self,
        dim: int,
    ) -> None:
        """H|1> is the uniform state with phases omega**(-j)."""
        circuit = _single_qudit(dim)
        circuit.x(0)  # prepare |1> unitarily
        circuit.h(0)

        levels = np.arange(dim)
        expected = np.exp(-2j * np.pi * levels / dim) / np.sqrt(dim)
        assert_allclose(logical_statevector(circuit), expected)

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_hdg_undoes_h_exactly(self, dim: int) -> None:
        """H then Hdg is the identity on |0>."""
        circuit = _single_qudit(dim)
        circuit.h(0)
        circuit.hdg(0)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((dim,), (0,)),
        )


class TestInterference:
    """Phases inserted between H and Hdg interfere predictably."""

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_a_pi_phase_shifts_the_level_down_by_one(
        self,
        dim: int,
    ) -> None:
        """Hdg P(pi) H |0> is exactly |d - 1>."""
        circuit = _single_qudit(dim)
        circuit.h(0)
        circuit.p(np.pi, 0)
        circuit.hdg(0)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((dim,), (dim - 1,)),
        )

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_z_between_h_and_hdg_behaves_like_p_of_pi(
        self,
        dim: int,
    ) -> None:
        """Z is P(pi), so Hdg Z H |0> also lands on |d - 1>."""
        circuit = _single_qudit(dim)
        circuit.h(0)
        circuit.z(0)
        circuit.hdg(0)

        assert_allclose(
            logical_statevector(circuit),
            basis_state((dim,), (dim - 1,)),
        )

    @pytest.mark.parametrize(
        "dim",
        STATEVECTOR_DIMS,
        ids=STATEVECTOR_IDS,
    )
    def test_a_generic_phase_matches_the_hand_derived_sum(
        self,
        dim: int,
    ) -> None:
        """The amplitudes are the geometric sum computed by hand."""
        circuit = _single_qudit(dim)
        circuit.h(0)
        circuit.p(GENERIC_THETA, 0)
        circuit.hdg(0)

        expected = _interference_amplitudes(dim, GENERIC_THETA)
        assert_allclose(logical_statevector(circuit), expected)

    def test_the_hand_derived_reference_is_normalised(self) -> None:
        """The analytic reference is itself a legal state."""
        for dim in STATEVECTOR_DIMS:
            amplitudes = _interference_amplitudes(dim, GENERIC_THETA)
            norm = float(np.linalg.norm(amplitudes))
            assert abs(norm - 1.0) < ATOL, f"d={dim} norm {norm}"


class TestProductStates:
    """Independent qudits must stay in a product state."""

    def test_two_qutrits_factorise(self) -> None:
        """The joint amplitudes are the kron of the marginals."""
        circuit = QuditQuantumCircuit(2, dim=3)
        circuit.h(0)
        circuit.x(1)
        circuit.h(1)

        levels = np.arange(3)
        qudit0 = np.ones(3, dtype=np.complex128) / np.sqrt(3)
        qudit1 = np.exp(-2j * np.pi * levels / 3) / np.sqrt(3)
        # qudit 0 is least significant, hence rightmost in the kron.
        expected = np.kron(qudit1, qudit0)

        assert_allclose(logical_statevector(circuit), expected)

    def test_mixed_dimensions_factorise(self) -> None:
        """A qubit and a qutrit keep their own local states."""
        register = QuditRegister.from_dims([2, 3], "mix")
        circuit = QuditQuantumCircuit(register)
        circuit.h(0)
        circuit.x(1)

        qudit0 = np.ones(2, dtype=np.complex128) / np.sqrt(2)
        qudit1 = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
        expected = np.kron(qudit1, qudit0)

        state = logical_statevector(circuit)
        assert state.size == 6
        assert_allclose(state, expected)

    def test_a_local_gate_leaves_the_other_qudit_untouched(self) -> None:
        """Acting on qudit 1 does not disturb qudit 0."""
        circuit = QuditQuantumCircuit(2, dim=4)
        circuit.x(0)
        circuit.h(1)
        circuit.z(1)
        circuit.hdg(1)

        # Hdg Z H |0> = |d - 1> = |3> on qudit 1, qudit 0 stays |1>.
        assert_allclose(
            logical_statevector(circuit),
            basis_state((4, 4), (1, 3)),
        )


class TestSubspaceIsNeverLeft:
    """Non-power-of-two encodings must carry no invalid amplitude."""

    @pytest.mark.parametrize(
        "dim",
        LEAKY_DIMS,
        ids=[f"d{dim}" for dim in LEAKY_DIMS],
    )
    def test_one_qudit_keeps_the_padding_amplitudes_at_zero(
        self,
        dim: int,
    ) -> None:
        """Encoded indices d..2**n - 1 hold exactly zero."""
        circuit = _single_qudit(dim)
        circuit.h(0)
        circuit.p(GENERIC_THETA, 0)
        circuit.x(0)

        encoded = np.asarray(
            encoded_statevector(circuit).data,
            dtype=np.complex128,
        )
        padding = encoded[dim:]

        assert padding.size == encoded.size - dim
        assert_allclose(
            padding,
            np.zeros_like(padding),
            message="amplitude leaked outside the qudit subspace",
        )

    def test_two_qutrits_keep_every_invalid_pattern_at_zero(self) -> None:
        """Neither two-qubit block may ever hold the pattern '11'."""
        circuit = QuditQuantumCircuit(2, dim=3)
        circuit.h(0)
        circuit.x(1)
        circuit.h(1)

        encoded = np.asarray(
            encoded_statevector(circuit).data,
            dtype=np.complex128,
        )
        assert encoded.size == 16

        # Qudit 0 uses qubits 0-1, qudit 1 uses qubits 2-3; the
        # value 3 is outside a 3-level qudit.
        invalid = [
            index
            for index in range(16)
            if (index & 0b11) == 3 or ((index >> 2) & 0b11) == 3
        ]
        assert len(invalid) == 7

        assert_allclose(
            encoded[invalid],
            np.zeros(len(invalid), dtype=np.complex128),
            message="the two-qutrit encoding leaked",
        )

    def test_the_valid_subspace_carries_the_whole_norm(self) -> None:
        """Projecting onto the qudit space loses no probability."""
        circuit = QuditQuantumCircuit(2, dim=3)
        circuit.h(0)
        circuit.h(1)

        logical = logical_statevector(circuit)
        norm = float(np.linalg.norm(logical))

        assert logical.size == 9
        assert abs(norm - 1.0) < ATOL


class TestFourierPhaseReadout:
    """``qftdg`` turns a phase ramp into the basis state of its frequency.

    This is the read-out step of quantum phase estimation, run end to
    end through the public circuit API.
    """

    @pytest.mark.parametrize(
        ("num_qudits", "dim"),
        FOURIER_CONFIGS,
        ids=FOURIER_IDS,
    )
    def test_the_prepared_ramp_has_the_expected_phases(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """The H/P preparation really is ``sum_x w^(kx)|x> / sqrt(N)``."""
        total = dim**num_qudits
        values = np.arange(total)
        for frequency in range(total):
            expected = np.exp(2j * np.pi * frequency * values / total)
            assert_allclose(
                logical_statevector(
                    fourier_phase_ramp(num_qudits, dim, frequency),
                ),
                expected / np.sqrt(total),
                message=f"wrong ramp for frequency {frequency}",
            )

    @pytest.mark.parametrize(
        ("num_qudits", "dim"),
        FOURIER_CONFIGS,
        ids=FOURIER_IDS,
    )
    def test_qftdg_reads_out_every_frequency(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """The register lands exactly on ``|k>``, for every ``k``."""
        dims = (dim,) * num_qudits
        for frequency in range(dim**num_qudits):
            circuit = fourier_phase_ramp(num_qudits, dim, frequency)
            circuit.qftdg()

            assert_allclose(
                logical_statevector(circuit),
                basis_state(dims, _digits(dim, num_qudits, frequency)),
                message=f"frequency {frequency} was not read out",
            )

    @pytest.mark.parametrize(
        ("num_qudits", "dim"),
        FOURIER_CONFIGS,
        ids=FOURIER_IDS,
    )
    def test_qft_rebuilds_the_ramp_from_the_read_out(
        self,
        num_qudits: int,
        dim: int,
    ) -> None:
        """``qft`` after ``qftdg`` restores the original ramp."""
        for frequency in range(dim**num_qudits):
            ramp = fourier_phase_ramp(num_qudits, dim, frequency)
            circuit = ramp.copy()
            circuit.qftdg()
            circuit.qft()

            assert_allclose(
                logical_statevector(circuit),
                logical_statevector(ramp),
                message=f"the ramp of frequency {frequency} was not rebuilt",
            )


class TestSumGates:
    """``sumx``/``sumxdg`` shift the target by the control levels."""

    @pytest.mark.parametrize("dims", TWO_QUDIT_DIMS, ids=TWO_QUDIT_IDS)
    def test_sumx_adds_the_control_onto_the_target(
        self,
        dims: tuple[int, int],
    ) -> None:
        """|j, k> -> |j, (k + j) mod d_t> for every basis input."""
        control_dim, target_dim = dims
        for j, k in itertools.product(range(control_dim), range(target_dim)):
            circuit = _prepare_levels(dims, (j, k))
            circuit.sumx(0, 1)

            assert_allclose(
                logical_statevector(circuit),
                basis_state(dims, (j, (k + j) % target_dim)),
                message=f"input |{j}, {k}>",
            )

    @pytest.mark.parametrize("dims", TWO_QUDIT_DIMS, ids=TWO_QUDIT_IDS)
    def test_sumxdg_subtracts_the_control_from_the_target(
        self,
        dims: tuple[int, int],
    ) -> None:
        """|j, k> -> |j, (k - j) mod d_t> for every basis input."""
        control_dim, target_dim = dims
        for j, k in itertools.product(range(control_dim), range(target_dim)):
            circuit = _prepare_levels(dims, (j, k))
            circuit.sumxdg(0, 1)

            assert_allclose(
                logical_statevector(circuit),
                basis_state(dims, (j, (k - j) % target_dim)),
                message=f"input |{j}, {k}>",
            )

    @pytest.mark.parametrize("dims", TWO_QUDIT_DIMS, ids=TWO_QUDIT_IDS)
    def test_sumxdg_undoes_sumx_on_a_superposition(
        self,
        dims: tuple[int, int],
    ) -> None:
        """The pair returns to the flat product state it started in."""
        control_dim, target_dim = dims
        circuit = QuditQuantumCircuit(QuditRegister.from_dims(dims, "q"))
        circuit.h([0, 1])
        circuit.sumx(0, 1)
        circuit.sumxdg(0, 1)

        flat_control = np.ones(control_dim) / np.sqrt(control_dim)
        flat_target = np.ones(target_dim) / np.sqrt(target_dim)
        assert_allclose(
            logical_statevector(circuit),
            np.kron(flat_target, flat_control),
        )

    def test_two_controls_add_their_sum(self) -> None:
        """|j0, j1, k> -> |j0, j1, (k + j0 + j1) mod d_t>."""
        dims = (3, 2, 4)
        for levels in itertools.product(*(range(dim) for dim in dims)):
            j0, j1, k = levels
            circuit = _prepare_levels(dims, levels)
            circuit.sumx([0, 1], 2)

            assert_allclose(
                logical_statevector(circuit),
                basis_state(dims, (j0, j1, (k + j0 + j1) % 4)),
                message=f"input |{j0}, {j1}, {k}>",
            )

    @pytest.mark.parametrize("dim", PAIR_DIMS, ids=PAIR_IDS)
    def test_a_flat_control_yields_a_maximally_entangled_pair(
        self,
        dim: int,
    ) -> None:
        r"""H then SUMX gives :math:`\sum_j |j, j> / \sqrt{d}`."""
        circuit = QuditQuantumCircuit(2, dim=dim)
        circuit.h(0)
        circuit.sumx(0, 1)

        expected = sum(
            basis_state((dim, dim), (level, level)) for level in range(dim)
        ) / np.sqrt(dim)
        assert_allclose(logical_statevector(circuit), expected)


class TestControlledPhase:
    """``sump`` imprints a phase on the product of the two levels."""

    @pytest.mark.parametrize("dims", TWO_QUDIT_DIMS, ids=TWO_QUDIT_IDS)
    def test_sump_imprints_the_product_phase(
        self,
        dims: tuple[int, int],
    ) -> None:
        r"""Amplitude of |j, k> picks up :math:`e^{2 i j k \theta / d_t}`."""
        control_dim, target_dim = dims
        circuit = QuditQuantumCircuit(QuditRegister.from_dims(dims, "q"))
        circuit.h([0, 1])
        circuit.sump(GENERIC_THETA, 0, 1)

        expected = sum(
            np.exp(2j * j * k * GENERIC_THETA / target_dim)
            * basis_state(dims, (j, k))
            for j, k in itertools.product(
                range(control_dim),
                range(target_dim),
            )
        ) / np.sqrt(control_dim * target_dim)
        assert_allclose(logical_statevector(circuit), expected)

    @pytest.mark.parametrize("dims", TWO_QUDIT_DIMS, ids=TWO_QUDIT_IDS)
    def test_sump_between_fourier_transforms_is_sumx(
        self,
        dims: tuple[int, int],
    ) -> None:
        r"""Hdg, SUMP(pi), H on the target act as SUMX.

        :math:`H^\dagger \lvert k \rangle` is the Fourier mode
        :math:`k`, SUMP(:math:`\pi`) shifts it to mode :math:`k + j`,
        and :math:`H` reads the mode back out, the qudit analogue of
        building ``cx`` from ``h``, ``cz`` and ``h``.
        """
        control_dim, target_dim = dims
        for j, k in itertools.product(range(control_dim), range(target_dim)):
            circuit = _prepare_levels(dims, (j, k))
            circuit.hdg(1)
            circuit.sump(np.pi, 0, 1)
            circuit.h(1)

            assert_allclose(
                logical_statevector(circuit),
                basis_state(dims, (j, (k + j) % target_dim)),
                message=f"input |{j}, {k}>",
            )


class TestSwapGate:
    """``swap`` exchanges the states of two equal-dimension qudits."""

    @pytest.mark.parametrize("dim", PAIR_DIMS, ids=PAIR_IDS)
    def test_swap_exchanges_basis_levels(self, dim: int) -> None:
        """|j, k> -> |k, j> for every basis input."""
        dims = (dim, dim)
        for j, k in itertools.product(range(dim), repeat=2):
            circuit = _prepare_levels(dims, (j, k))
            circuit.swap(0, 1)

            assert_allclose(
                logical_statevector(circuit),
                basis_state(dims, (k, j)),
                message=f"input |{j}, {k}>",
            )

    @pytest.mark.parametrize("dim", PAIR_DIMS, ids=PAIR_IDS)
    def test_swap_exchanges_superpositions(self, dim: int) -> None:
        """A flat qudit and a basis level trade places intact."""
        circuit = QuditQuantumCircuit(2, dim=dim)
        circuit.h(0)
        circuit.x(1)
        circuit.swap(0, 1)

        flat = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
        level_one = basis_state((dim,), (1,))
        # Qudit 0 now holds |1> and qudit 1 the flat state.
        assert_allclose(
            logical_statevector(circuit),
            np.kron(flat, level_one),
        )
