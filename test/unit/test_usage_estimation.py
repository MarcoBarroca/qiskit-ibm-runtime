# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for client-side QPU usage estimation."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, Measure, Reset, RXGate, RZGate, SXGate, XGate
from qiskit.primitives.containers import SamplerPub
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import InstructionProperties, Target

from qiskit_ibm_runtime.usage_estimation import (
    UsageEstimate,
    UsageEstimateBreakdown,
    estimate_estimator_usage,
    estimate_sampler_usage,
)

from ..ibm_test_case import IBMTestCase


class _Backend:
    """Minimal backend with deterministic duration metadata."""

    name = "test_backend"
    calibration_id = "calibration-1"
    default_rep_delay = 5e-6

    def __init__(self, *, simulator=False, with_durations=True):
        self._simulator = simulator
        self.target = Target(num_qubits=2)
        duration = (lambda value: value) if with_durations else (lambda value: None)
        one_qubit = {(qubit,): InstructionProperties(duration=duration(1e-6)) for qubit in range(2)}
        self.target.add_instruction(XGate(), one_qubit)
        self.target.add_instruction(RXGate(0), one_qubit)
        self.target.add_instruction(
            CXGate(), {(0, 1): InstructionProperties(duration=duration(4e-6))}
        )
        self.target.add_instruction(
            SXGate(),
            {(qubit,): InstructionProperties(duration=duration(1.5e-6)) for qubit in range(2)},
        )
        self.target.add_instruction(
            RZGate(0),
            {(qubit,): InstructionProperties(duration=duration(0.0)) for qubit in range(2)},
        )
        self.target.add_instruction(
            Measure(),
            {(qubit,): InstructionProperties(duration=duration(3e-6)) for qubit in range(2)},
        )
        self.target.add_instruction(
            Reset(),
            {(qubit,): InstructionProperties(duration=duration(2e-6)) for qubit in range(2)},
        )

    def configuration(self):
        return SimpleNamespace(simulator=self._simulator, default_rep_delay=self.default_rep_delay)


def _options(**kwargs):
    options = {
        "default_shots": 10,
        "execution": {"init_qubits": True, "rep_delay": 5e-6},
        "twirling": {"enable_gates": False, "enable_measure": False},
    }
    options.update(kwargs)
    return options


def _estimate(value=1.0, *, confidence="high", lower_bound=False, warning=""):
    breakdown = UsageEstimateBreakdown(10, value - 0.2, 0.1, 0.05, 0.05)
    return UsageEstimate(
        quantum_seconds=value,
        mode="job",
        confidence=confidence,
        is_lower_bound=lower_bound,
        backend_name="test_backend",
        calibration_id="calibration-1",
        breakdown=breakdown,
        assumptions=("same assumption",),
        warnings=(warning,) if warning else (),
    )


class TestUsageEstimation(IBMTestCase):
    """Tests for client-side QPU usage estimation."""

    def test_result_types_are_frozen_and_combine_session_estimates(self):
        """Result values are immutable and session aggregation preserves all components."""
        first = _estimate(confidence="high", warning="same warning")
        second = _estimate(confidence="low", lower_bound=True, warning="same warning")

        combined = UsageEstimate.combine([first, second], mode="session")

        self.assertAlmostEqual(combined.quantum_seconds, 2.0)
        self.assertAlmostEqual(combined.breakdown.total_seconds, 2.0)
        self.assertEqual(combined.breakdown.circuit_executions, 20)
        self.assertEqual(combined.confidence, "low")
        self.assertTrue(combined.is_lower_bound)
        self.assertEqual(combined.assumptions, ("same assumption",))
        self.assertEqual(combined.warnings.count("same warning"), 1)
        self.assertTrue(any("active reservation" in warning for warning in combined.warnings))
        with self.assertRaises(FrozenInstanceError):
            combined.quantum_seconds = 0  # type: ignore[misc]

    def test_combine_validates_mode_count_and_backend_provenance(self):
        """Aggregation rejects ambiguous job workloads and incompatible calibrations."""
        with self.assertRaisesRegex(ValueError, "exactly one"):
            UsageEstimate.combine([_estimate(), _estimate()], mode="job")

        other = UsageEstimate(
            **{
                **_estimate().__dict__,
                "calibration_id": "another-calibration",
            }
        )
        with self.assertRaisesRegex(ValueError, "same backend and calibration"):
            UsageEstimate.combine([_estimate(), other], mode="batch")

    def test_sampler_detailed_duration_broadcasting_and_no_mutation(self):
        """Sampler estimation accounts for bindings, shots, reset, and repetition delay."""
        theta = Parameter("theta")
        circuit = QuantumCircuit(1, 1)
        circuit.rx(theta, 0)
        circuit.measure(0, 0)
        original = circuit.copy()

        estimate = estimate_sampler_usage(
            [(circuit, [[0.1], [0.2]])], _Backend(), _options(), shots=10
        )

        self.assertEqual(estimate.breakdown.circuit_executions, 20)
        self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 80e-6)
        self.assertAlmostEqual(estimate.breakdown.reset_seconds, 40e-6)
        self.assertAlmostEqual(estimate.breakdown.rep_delay_seconds, 100e-6)
        self.assertEqual(estimate.breakdown.overhead_seconds, 2.0)
        self.assertAlmostEqual(estimate.quantum_seconds, 2.00022)
        self.assertEqual(estimate.backend_name, "test_backend")
        self.assertTrue(estimate.is_lower_bound)
        self.assertEqual(estimate.confidence, "medium")
        self.assertEqual(circuit, original)
        self.assertEqual(circuit.parameters, original.parameters)

    def test_sampler_parameterless_circuit_broadcasting(self):
        """Sampler counts shaped empty bindings for a parameterless circuit."""
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)

        estimate = estimate_sampler_usage(
            [(circuit, [(), (), ()])], _Backend(), _options(), shots=10
        )

        self.assertEqual(estimate.breakdown.circuit_executions, 30)

    def test_sampler_shot_and_twirling_precedence(self):
        """PUB and run shots are preserved while twirling can override Runtime defaults."""
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)
        options = _options(
            default_shots=10,
            twirling={
                "enable_gates": True,
                "enable_measure": False,
                "num_randomizations": 2,
                "shots_per_randomization": 3,
            },
        )

        pub_estimate = estimate_sampler_usage(
            [SamplerPub(circuit, shots=5)], _Backend(), options, shots=11
        )
        run_estimate = estimate_sampler_usage([circuit], _Backend(), options, shots=6)
        default_estimate = estimate_sampler_usage([circuit], _Backend(), options)

        self.assertEqual(pub_estimate.breakdown.circuit_executions, 5)
        self.assertEqual(run_estimate.breakdown.circuit_executions, 6)
        self.assertEqual(default_estimate.breakdown.circuit_executions, 6)

        with self.assertRaisesRegex(ValueError, "cannot satisfy the requested shots"):
            estimate_sampler_usage([circuit], _Backend(), options, shots=7)

    def test_estimator_precision_and_qubit_wise_commuting_groups(self):
        """Estimator execution counts include precision shots and QWC measurement bases."""
        circuit = QuantumCircuit(2)
        circuit.x(0)
        observable = SparsePauliOp.from_list([("ZI", 1), ("IZ", 1), ("XX", 1)])

        estimate = estimate_estimator_usage(
            [(circuit, observable)],
            _Backend(),
            _options(resilience_level=0),
            precision=10**-0.5,
        )

        self.assertEqual(estimate.breakdown.circuit_executions, 20)
        self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 95e-6)
        self.assertAlmostEqual(estimate.breakdown.reset_seconds, 40e-6)
        self.assertAlmostEqual(estimate.breakdown.rep_delay_seconds, 100e-6)
        self.assertTrue(any("qubit-wise commuting" in note for note in estimate.assumptions))

    def test_estimator_precision_and_default_precedence(self):
        """PUB/run precision and Runtime shot/precision defaults follow documented precedence."""
        circuit = QuantumCircuit(1)
        base_options = _options(
            resilience_level=0,
            default_shots=None,
            default_precision=0.5,
        )

        pub_precision = estimate_estimator_usage(
            [(circuit, "Z", [], 0.25)], _Backend(), base_options, precision=0.5
        )
        run_precision = estimate_estimator_usage(
            [(circuit, "Z")], _Backend(), base_options, precision=0.5
        )
        default_shots = estimate_estimator_usage(
            [(circuit, "Z")],
            _Backend(),
            {**base_options, "default_shots": 7, "default_precision": 0.25},
        )
        default_precision = estimate_estimator_usage([(circuit, "Z")], _Backend(), base_options)

        self.assertEqual(pub_precision.breakdown.circuit_executions, 16)
        self.assertEqual(run_precision.breakdown.circuit_executions, 4)
        self.assertEqual(default_shots.breakdown.circuit_executions, 7)
        self.assertEqual(default_precision.breakdown.circuit_executions, 4)

    def test_estimator_parameter_observable_broadcasting(self):
        """Estimator counts one QWC configuration per broadcast parameter/observable pair."""
        theta = Parameter("theta")
        circuit = QuantumCircuit(1)
        circuit.rx(theta, 0)

        estimate = estimate_estimator_usage(
            [(circuit, ["Z", "X"], [[0.1], [0.2]])],
            _Backend(),
            _options(resilience_level=0),
            precision=0.5,
        )

        self.assertEqual(estimate.breakdown.circuit_executions, 8)

    def test_estimator_precision_rejects_insufficient_explicit_twirling_capacity(self):
        """Explicit twirling cannot silently reduce the shots required by PUB precision."""
        circuit = QuantumCircuit(1)
        options = _options(
            resilience_level=0,
            twirling={
                "enable_gates": True,
                "enable_measure": False,
                "num_randomizations": 2,
                "shots_per_randomization": 3,
            },
        )

        with self.assertRaisesRegex(ValueError, "cannot satisfy the requested"):
            estimate_estimator_usage([(circuit, "Z", [], 0.25)], _Backend(), options)

        sufficient = estimate_estimator_usage([(circuit, "Z", [], 0.5)], _Backend(), options)
        self.assertEqual(sufficient.breakdown.circuit_executions, 4)

    def test_init_qubits_false_and_backend_default_rep_delay(self):
        """Reset can be disabled and an unset repetition delay comes from the backend."""
        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)
        options = {
            "default_shots": 10,
            "execution": {"init_qubits": False},
            "twirling": {"enable_gates": False, "enable_measure": False},
        }

        estimate = estimate_sampler_usage([circuit], _Backend(), options)

        self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 40e-6)
        self.assertEqual(estimate.breakdown.reset_seconds, 0)
        self.assertAlmostEqual(estimate.breakdown.rep_delay_seconds, 50e-6)

    def test_zne_expansion_and_advanced_option_warnings(self):
        """Deterministic ZNE factors expand executions; service work stays explicit."""
        circuit = QuantumCircuit(1)
        circuit.x(0)
        options = _options(
            default_shots=2,
            resilience_level=0,
            resilience={
                "measure_mitigation": False,
                "zne_mitigation": True,
                "zne": {"amplifier": "gate_folding", "noise_factors": "auto"},
            },
            experimental={"image": "example/custom:latest"},
        )

        estimate = estimate_estimator_usage([(circuit, "Z")], _Backend(), options)

        self.assertEqual(estimate.breakdown.circuit_executions, 6)
        # No two-qubit gate is present, so gate folding leaves the circuit unchanged.
        self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 24e-6)
        self.assertEqual(estimate.confidence, "low")
        self.assertTrue(estimate.is_lower_bound)
        self.assertTrue(any("mitigation" in warning for warning in estimate.warnings))
        self.assertTrue(any("custom-image" in warning for warning in estimate.warnings))
        self.assertTrue(any("3 configured noise factors" in note for note in estimate.assumptions))

    def test_zne_gate_folding_changes_only_foldable_gate_duration(self):
        """ZNE durations use non-mutating folded circuits, not whole-circuit scaling."""
        circuit = QuantumCircuit(2)
        circuit.cx(0, 1)
        original = circuit.copy()
        options = _options(
            default_shots=2,
            resilience_level=0,
            resilience={
                "measure_mitigation": False,
                "zne_mitigation": True,
                "zne": {"amplifier": "gate_folding"},
            },
        )

        estimate = estimate_estimator_usage([(circuit, "ZZ")], _Backend(), options)

        # Factors (1, 3, 5) produce circuit durations (4+3), (12+3), and (20+3) us.
        self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 90e-6)
        self.assertEqual(circuit, original)

    def test_pec_without_maximum_overhead_is_rejected(self):
        """PEC with unbounded sampling overhead has no finite client-side usage bound."""
        options = _options(
            resilience_level=0,
            resilience={
                "measure_mitigation": False,
                "pec_mitigation": True,
                "pec": {"max_overhead": None},
            },
        )

        with self.assertRaisesRegex(ValueError, "max_overhead=None"):
            estimate_estimator_usage([(QuantumCircuit(1), "Z")], _Backend(), options)

    def test_measure_mitigation_forces_measurement_twirling(self):
        """Measurement mitigation forces twirling when the explicit flag is false."""
        circuit = QuantumCircuit(1)
        options = _options(
            default_shots=65,
            resilience_level=0,
            resilience={"measure_mitigation": True},
        )

        estimate = estimate_estimator_usage([(circuit, "Z")], _Backend(), options)

        self.assertEqual(estimate.breakdown.circuit_executions, 128)
        self.assertTrue(any("Twirling" in warning for warning in estimate.warnings))

    def test_missing_durations_use_quick_formula(self):
        """Missing Target durations trigger the documented quick estimate."""
        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)

        estimate = estimate_sampler_usage(
            [circuit],
            _Backend(with_durations=False),
            _options(execution={"init_qubits": True}),
        )

        self.assertEqual(estimate.breakdown.circuit_executions, 10)
        self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 0.00345)
        self.assertEqual(estimate.breakdown.reset_seconds, 0)
        self.assertAlmostEqual(estimate.breakdown.rep_delay_seconds, 50e-6)
        self.assertAlmostEqual(estimate.quantum_seconds, 2.0035)
        self.assertEqual(estimate.confidence, "low")
        self.assertTrue(any("quick workload formula" in warning for warning in estimate.warnings))

    def test_quick_fallback_uses_custom_rep_delay(self):
        """Custom repetition delays replace the quick formula's typical delay allowance."""
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)

        for rep_delay, expected_rep_seconds, expected_total in (
            (0.0, 0.0, 2.001),
            (10e-6, 100e-6, 2.0011),
            (1.0, 10.0, 12.001),
        ):
            with self.subTest(rep_delay=rep_delay):
                options = _options(execution={"init_qubits": True, "rep_delay": rep_delay})
                estimate = estimate_sampler_usage(
                    [circuit], _Backend(with_durations=False), options
                )

                self.assertAlmostEqual(estimate.breakdown.circuit_seconds, 0.001)
                self.assertAlmostEqual(estimate.breakdown.rep_delay_seconds, expected_rep_seconds)
                self.assertAlmostEqual(estimate.quantum_seconds, expected_total)
                self.assertTrue(
                    any(
                        "excludes custom repetition delays" in warning
                        for warning in estimate.warnings
                    )
                )

    def test_bounded_control_flow_uses_quick_formula(self):
        """Bounded dynamic circuits fall back instead of leaking a duration error."""
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.x(0)

        estimate = estimate_sampler_usage(
            [circuit], _Backend(), _options(execution={"init_qubits": True})
        )

        self.assertEqual(estimate.confidence, "low")
        self.assertTrue(any("quick workload formula" in warning for warning in estimate.warnings))

    def test_simulator_has_no_qpu_usage(self):
        """Simulator workloads have no applicable QPU duration."""
        circuit = QuantumCircuit(1, 1)
        circuit.measure(0, 0)

        estimate = estimate_sampler_usage([circuit], _Backend(simulator=True), _options())

        self.assertEqual(estimate.quantum_seconds, 0)
        self.assertEqual(estimate.breakdown.circuit_executions, 10)
        self.assertEqual(estimate.breakdown.total_seconds, 0)
        self.assertEqual(estimate.confidence, "high")
        self.assertTrue(any("not applicable" in warning for warning in estimate.warnings))

    def test_unbounded_control_flow_is_rejected(self):
        """A while loop cannot be bounded from static circuit input."""
        circuit = QuantumCircuit(1, 1)
        body = QuantumCircuit(1, 1)
        body.x(0)
        circuit.while_loop((circuit.clbits[0], True), body, [0], [0])

        with self.assertRaisesRegex(ValueError, "unbounded while loop"):
            estimate_sampler_usage([circuit], _Backend(), _options())
