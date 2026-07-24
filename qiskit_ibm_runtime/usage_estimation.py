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

"""Estimate QPU usage for primitive workloads without submitting a job."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from qiskit.circuit import ClassicalRegister
from qiskit.exceptions import QiskitError
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.primitives.containers.sampler_pub import SamplerPub

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from qiskit.circuit import QuantumCircuit
    from qiskit.primitives.containers.estimator_pub import EstimatorPubLike
    from qiskit.primitives.containers.sampler_pub import SamplerPubLike
    from qiskit.providers import BackendV2

    from .options import EstimatorOptions, SamplerOptions


UsageMode = Literal["job", "batch", "session"]
EstimateConfidence = Literal["high", "medium", "low"]

_JOB_OVERHEAD_SECONDS = 2.0
_QUICK_SECONDS_PER_EXECUTION = 0.00035
_QUICK_CIRCUIT_SECONDS_PER_EXECUTION = 0.0001
_MISSING = object()
_CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class UsageEstimateBreakdown:
    """Components of an estimated QPU usage duration.

    Args:
        circuit_executions: Number of shot-level circuit executions in the workload.
        circuit_seconds: Estimated scheduled-circuit contribution, in seconds.
        reset_seconds: Estimated qubit-initialization contribution, in seconds.
        rep_delay_seconds: Estimated repetition-delay contribution, in seconds.
        overhead_seconds: Estimated Runtime job-overhead contribution, in seconds.
    """

    circuit_executions: int
    circuit_seconds: float
    reset_seconds: float
    rep_delay_seconds: float
    overhead_seconds: float

    @property
    def total_seconds(self) -> float:
        """Return the sum of all estimated duration components."""
        return (
            self.circuit_seconds
            + self.reset_seconds
            + self.rep_delay_seconds
            + self.overhead_seconds
        )


@dataclass(frozen=True)
class UsageEstimate:
    """An approximate QPU usage duration for one or more primitive jobs.

    Args:
        quantum_seconds: Estimated total QPU usage, in seconds.
        mode: Workload scope represented by this estimate: ``"job"``, ``"batch"``,
            or ``"session"``.
        confidence: Qualitative confidence in the estimate: ``"high"``, ``"medium"``,
            or ``"low"``.
        is_lower_bound: Whether server-side work can make actual usage exceed the estimate.
        backend_name: Name of the backend whose duration metadata was used, if available.
        calibration_id: Calibration identifier associated with that backend, if available.
        breakdown: Individual timing contributions and circuit-execution count.
        assumptions: Assumptions used to calculate the estimate.
        warnings: Limitations that can affect the estimate.
    """

    quantum_seconds: float
    mode: UsageMode
    confidence: EstimateConfidence
    is_lower_bound: bool
    backend_name: str | None
    calibration_id: str | None
    breakdown: UsageEstimateBreakdown
    assumptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @classmethod
    def combine(cls, estimates: Iterable[UsageEstimate], *, mode: UsageMode) -> UsageEstimate:
        """Combine compatible estimates into a job, batch, or session estimate.

        Job mode accepts exactly one estimate. Batch and session estimates must all
        refer to the same backend and calibration. A session estimate is necessarily
        a lower bound because reservation, classical-processing, and idle time are not
        represented by the static quantum workload.

        Args:
            estimates: Individual job estimates to combine.
            mode: Scope of the combined estimate.

        Returns:
            An estimate containing the summed timing contributions.

        Raises:
            TypeError: If an input is not a usage estimate.
            ValueError: If the mode, number of inputs, or backend provenance is incompatible.
        """
        if mode not in {"job", "batch", "session"}:
            raise ValueError("mode must be 'job', 'batch', or 'session'.")

        items = tuple(estimates)
        if not items:
            raise ValueError("At least one usage estimate is required.")
        if not all(isinstance(item, UsageEstimate) for item in items):
            raise TypeError("estimates must contain only UsageEstimate instances.")
        if any(item.mode != "job" for item in items):
            raise ValueError("Only individual job estimates can be combined.")
        if mode == "job" and len(items) != 1:
            raise ValueError("Job mode accepts exactly one usage estimate.")

        backend_keys = {(item.backend_name, item.calibration_id) for item in items}
        if len(backend_keys) != 1:
            raise ValueError("Usage estimates must use the same backend and calibration.")

        breakdown = UsageEstimateBreakdown(
            circuit_executions=sum(item.breakdown.circuit_executions for item in items),
            circuit_seconds=sum(item.breakdown.circuit_seconds for item in items),
            reset_seconds=sum(item.breakdown.reset_seconds for item in items),
            rep_delay_seconds=sum(item.breakdown.rep_delay_seconds for item in items),
            overhead_seconds=sum(item.breakdown.overhead_seconds for item in items),
        )
        confidence = min(items, key=lambda item: _CONFIDENCE_RANK[item.confidence]).confidence
        assumptions = _dedupe(note for item in items for note in item.assumptions)
        warnings = _dedupe(note for item in items for note in item.warnings)
        lower_bound = any(item.is_lower_bound for item in items)

        if mode == "session":
            lower_bound = True
            warnings = _dedupe(
                (
                    *warnings,
                    "Session usage can include active reservation, classical processing, "
                    "and idle time; the combined estimate is a lower bound.",
                )
            )

        backend_name, calibration_id = next(iter(backend_keys))
        return cls(
            quantum_seconds=breakdown.total_seconds,
            mode=mode,
            confidence=confidence,
            is_lower_bound=lower_bound,
            backend_name=backend_name,
            calibration_id=calibration_id,
            breakdown=breakdown,
            assumptions=assumptions,
            warnings=warnings,
        )


def estimate_sampler_usage(
    pubs: Iterable[SamplerPubLike] | Sequence[SamplerPub],
    backend: BackendV2,
    options: SamplerOptions | Mapping[str, Any] | None = None,
    *,
    shots: int | None = None,
    mode: UsageMode = "job",
) -> UsageEstimate:
    """Estimate QPU usage for a Sampler workload without submitting it.

    ``pubs`` may already be coerced by :class:`~.SamplerV2`, or may contain
    any Sampler PUB-like inputs accepted by Qiskit.
    """
    coerced_pubs = [SamplerPub.coerce(pub, shots) for pub in pubs]
    if not coerced_pubs:
        raise ValueError("At least one Sampler PUB is required.")
    _validate_mode(mode)
    _reject_unbounded_control_flow(pub.circuit for pub in coerced_pubs)

    twirling_enabled = bool(_option(options, "twirling", "enable_gates", default=False)) or bool(
        _option(options, "twirling", "enable_measure", default=False)
    )
    groups: list[tuple[QuantumCircuit, int]] = []
    for pub in coerced_pubs:
        pub_shots = pub.shots
        uses_runtime_default = pub_shots is None
        if pub_shots is None:
            pub_shots = int(_option(options, "default_shots", default=4096))
        if twirling_enabled and uses_runtime_default:
            actual_shots = _twirled_shots(pub_shots, options)
        elif twirling_enabled:
            # Explicit primitive-interface shots take precedence, but the configured
            # twirling allocation must still have enough physical capacity.
            _twirled_shots(pub_shots, options, minimum_required=True)
            actual_shots = pub_shots
        else:
            actual_shots = pub_shots
        groups.extend((circuit, actual_shots) for circuit in _sampler_circuits(pub))

    if _is_simulator(backend):
        return _simulator_estimate(
            backend, mode, executions=sum(repetitions for _, repetitions in groups)
        )

    warnings: list[str] = []
    assumptions = ["One Runtime sub-job is assumed, including approximately 2 seconds of overhead."]
    lower_bound = False
    confidence: EstimateConfidence = "high"

    lower_bound = True
    confidence = "medium"
    warnings.append(
        "The service can partition this workload into additional sub-jobs; each additional "
        "sub-job adds approximately 2 seconds, so the estimate is a lower bound."
    )
    if twirling_enabled:
        lower_bound = True
        confidence = "low"
        warnings.append(
            "Twirling can add server-prepared gates whose durations are not represented; "
            "the estimate is a lower bound."
        )
    _mark_common_advanced_options(options, warnings)
    if warnings and any("not represented" in warning for warning in warnings):
        lower_bound = True
        confidence = "low"

    return _estimate_groups(
        groups,
        backend,
        options,
        mode=mode,
        confidence=confidence,
        lower_bound=lower_bound,
        assumptions=assumptions,
        warnings=warnings,
    )


def estimate_estimator_usage(
    pubs: Iterable[EstimatorPubLike] | Sequence[EstimatorPub],
    backend: BackendV2,
    options: EstimatorOptions | Mapping[str, Any] | None = None,
    *,
    precision: float | None = None,
    mode: UsageMode = "job",
) -> UsageEstimate:
    """Estimate QPU usage for an Estimator workload without submitting it."""
    if precision is not None and precision <= 0:
        raise ValueError("The precision value must be strictly greater than 0.")
    coerced_pubs = [EstimatorPub.coerce(pub, precision) for pub in pubs]
    if not coerced_pubs:
        raise ValueError("At least one Estimator PUB is required.")
    _validate_mode(mode)
    _reject_unbounded_control_flow(pub.circuit for pub in coerced_pubs)

    resilience_level = int(_option(options, "resilience_level", default=1))
    measure_mitigation = bool(
        _option(
            options,
            "resilience",
            "measure_mitigation",
            default=resilience_level >= 1,
        )
    )
    zne_mitigation = bool(
        _option(options, "resilience", "zne_mitigation", default=resilience_level >= 2)
    )
    pec_mitigation = bool(_option(options, "resilience", "pec_mitigation", default=False))
    if (
        pec_mitigation
        and _option(options, "resilience", "pec", "max_overhead", default=100.0) is None
    ):
        raise ValueError("QPU usage cannot be bounded when PEC mitigation has max_overhead=None.")
    amplifier = _option(options, "resilience", "zne", "amplifier", default="gate_folding")
    twirling_enabled = _estimator_twirling_enabled(
        options,
        resilience_level,
        measure_mitigation=measure_mitigation,
        zne_mitigation=zne_mitigation,
        pec_mitigation=pec_mitigation,
        amplifier=amplifier,
    )
    groups: list[tuple[QuantumCircuit, int]] = []
    noise_factors: Sequence[float] = (1.0,)
    if zne_mitigation:
        default_noise_factors = (1, 1.5, 2, 2.5, 3) if amplifier == "pea" else (1, 3, 5)
        configured_noise_factors = _option(
            options,
            "resilience",
            "zne",
            "noise_factors",
            default=default_noise_factors,
        )
        if isinstance(configured_noise_factors, str) and configured_noise_factors == "auto":
            configured_noise_factors = default_noise_factors
        noise_factors = tuple(float(factor) for factor in configured_noise_factors)
    for pub in coerced_pubs:
        pub_shots = _estimator_shots(pub, options)
        actual_shots = (
            _twirled_shots(
                pub_shots,
                options,
                minimum_required=pub.precision is not None,
            )
            if twirling_enabled
            else pub_shots
        )
        for factor in noise_factors:
            fold_factor = factor if zne_mitigation and amplifier != "pea" else None
            for circuit in _estimator_measurement_circuits(
                pub,
                getattr(backend, "target", None),
                fold_factor=fold_factor,
                folding_method=_folding_method(amplifier),
            ):
                groups.append((circuit, actual_shots))

    if _is_simulator(backend):
        return _simulator_estimate(
            backend, mode, executions=sum(repetitions for _, repetitions in groups)
        )

    warnings: list[str] = []
    assumptions = [
        "Estimator observables are grouped into qubit-wise commuting measurement bases.",
        "One Runtime sub-job is assumed, including approximately 2 seconds of overhead.",
    ]
    if zne_mitigation:
        assumptions.append(
            f"ZNE execution counts include {len(noise_factors)} configured noise factors."
        )
    lower_bound = False
    confidence: EstimateConfidence = "high"

    lower_bound = True
    confidence = "medium"
    warnings.append(
        "The service can partition this workload into additional sub-jobs; each additional "
        "sub-job adds approximately 2 seconds, so the estimate is a lower bound."
    )

    advanced_resilience = measure_mitigation or zne_mitigation or pec_mitigation
    if advanced_resilience:
        lower_bound = True
        confidence = "low"
        warnings.append(
            "Server-dependent mitigation and noise-learning executions are not represented; "
            "the estimate is a lower bound."
        )
    if twirling_enabled:
        lower_bound = True
        confidence = "low"
        warnings.append(
            "Twirling can add server-prepared gates whose durations are not represented; "
            "the estimate is a lower bound."
        )
    _mark_common_advanced_options(options, warnings)
    if warnings and any("not represented" in warning for warning in warnings):
        lower_bound = True
        confidence = "low"

    return _estimate_groups(
        groups,
        backend,
        options,
        mode=mode,
        confidence=confidence,
        lower_bound=lower_bound,
        assumptions=assumptions,
        warnings=warnings,
    )


def _estimate_groups(
    groups: Sequence[tuple[QuantumCircuit, int]],
    backend: BackendV2,
    options: Any,
    *,
    mode: UsageMode,
    confidence: EstimateConfidence,
    lower_bound: bool,
    assumptions: list[str],
    warnings: list[str],
) -> UsageEstimate:
    """Estimate detailed durations, falling back to the documented quick formula."""
    executions = sum(repetitions for _, repetitions in groups)
    overhead_seconds = _JOB_OVERHEAD_SECONDS
    try:
        target = getattr(backend, "target", None)
        if target is None:
            raise ValueError("The backend has no Target duration metadata.")
        circuit_seconds = sum(
            _duration_seconds(
                circuit.copy().estimate_duration(target, unit="s"), "Circuit duration"
            )
            * repetitions
            for circuit, repetitions in groups
            if repetitions
        )
        init_qubits = bool(_option(options, "execution", "init_qubits", default=True))
        reset_seconds = _reset_seconds(groups, target) if init_qubits and executions else 0.0
        rep_delay = _rep_delay(options, backend) if executions else 0.0
        rep_delay_seconds = rep_delay * executions
        assumptions.append(
            "Circuit and reset durations use the selected backend Target; repetition delay "
            "uses the execution option or backend default."
        )
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, QiskitError) as exc:
        reset_seconds = 0.0
        try:
            rep_delay = _rep_delay(options, backend) if executions else 0.0
        except (AttributeError, TypeError, ValueError):
            rep_delay = None
        custom_rep_delay = _custom_rep_delay(options)
        if custom_rep_delay is not None:
            circuit_seconds = _QUICK_CIRCUIT_SECONDS_PER_EXECUTION * executions
            rep_delay_seconds = custom_rep_delay * executions
            assumptions.append(
                "Detailed circuit durations were unavailable; the custom repetition delay was "
                "added to an assumed 0.0001-second circuit contribution per execution."
            )
            warnings.append(
                "The documented 0.00035-second quick formula excludes custom repetition delays; "
                "its typical 0.00025-second delay component was replaced by the selected value."
            )
        elif rep_delay is None:
            circuit_seconds = _QUICK_SECONDS_PER_EXECUTION * executions
            rep_delay_seconds = 0.0
        else:
            # The aggregate quick allowance already includes a typical repetition delay. Allocate
            # the backend default into the breakdown without changing the documented total.
            circuit_seconds = max(0.0, _QUICK_SECONDS_PER_EXECUTION - rep_delay) * executions
            rep_delay_seconds = rep_delay * executions
        confidence = "low"
        if custom_rep_delay is None:
            assumptions.append(
                "The quick estimate of 0.00035 seconds per shot-level circuit execution is used."
            )
            warnings.append(
                "Detailed backend durations were unavailable; the quick workload formula was "
                f"used ({type(exc).__name__}: {exc})."
            )
        else:
            warnings.append(
                "Detailed backend durations were unavailable; a typical circuit-duration "
                f"fallback was used ({type(exc).__name__}: {exc})."
            )
        if (
            custom_rep_delay is None
            and rep_delay is not None
            and rep_delay > _QUICK_SECONDS_PER_EXECUTION
        ):
            warnings.append(
                "The selected repetition delay exceeds the quick-formula allowance and was "
                "preserved in full."
            )

    breakdown = UsageEstimateBreakdown(
        circuit_executions=executions,
        circuit_seconds=circuit_seconds,
        reset_seconds=reset_seconds,
        rep_delay_seconds=rep_delay_seconds,
        overhead_seconds=overhead_seconds,
    )
    return UsageEstimate(
        quantum_seconds=breakdown.total_seconds,
        mode=mode,
        confidence=confidence,
        is_lower_bound=lower_bound,
        backend_name=_backend_name(backend),
        calibration_id=getattr(backend, "calibration_id", None),
        breakdown=breakdown,
        assumptions=_dedupe(assumptions),
        warnings=_dedupe(warnings),
    )


def _sampler_circuits(pub: SamplerPub) -> list[QuantumCircuit]:
    """Return one copied, bound circuit for every Sampler parameter value set."""
    circuit = pub.circuit
    if not circuit.parameters:
        return [circuit.copy() for _ in range(pub.parameter_values.size)]
    values = np.asarray(pub.parameter_values.as_array(circuit.parameters), dtype=float)
    values = values.reshape((-1, len(circuit.parameters)))
    return [
        circuit.assign_parameters(dict(zip(circuit.parameters, row)), inplace=False)
        for row in values
    ]


def _estimator_measurement_circuits(
    pub: EstimatorPub,
    target: Any,
    *,
    fold_factor: float | None = None,
    folding_method: Literal["random", "front", "back"] = "random",
) -> list[QuantumCircuit]:
    """Build copied circuits for the QWC measurement configurations of an Estimator PUB."""
    from .executor_estimator.utils import compute_samplex_arguments

    flat_parameter_values, change_basis, _ = compute_samplex_arguments(pub)
    circuits = []
    for values, basis in zip(flat_parameter_values, change_basis):
        circuit = pub.circuit.assign_parameters(
            dict(zip(pub.circuit.parameters, values)), inplace=False
        )
        if fold_factor is not None:
            from qiskit.transpiler import PassManager

            from .executor_estimator.zne.gate_folding import GateFolding

            circuit = PassManager([GateFolding(fold_factor, folding_method, seed=0)]).run(circuit)
        circuits.append(_append_measurement_basis(circuit, basis, target))
    return circuits


def _append_measurement_basis(
    circuit: QuantumCircuit, basis: Sequence[int], target: Any
) -> QuantumCircuit:
    """Append native basis changes and final measurements to a copied Estimator circuit."""
    measured = circuit.remove_final_measurements(inplace=False)
    register_names = {register.name for register in measured.cregs}
    register_name = "_usage_measure"
    suffix = 0
    while register_name in register_names:
        suffix += 1
        register_name = f"_usage_measure_{suffix}"
    creg = ClassicalRegister(measured.num_qubits, register_name)
    measured.add_register(creg)

    for qubit, code in enumerate(basis):
        if code not in (2, 3):
            continue
        if _instruction_supported(target, "h", qubit) and (
            code != 3 or _instruction_supported(target, "sdg", qubit)
        ):
            if code == 3:
                measured.sdg(qubit)
            measured.h(qubit)
        elif _instruction_supported(target, "sx", qubit) and _instruction_supported(
            target, "rz", qubit
        ):
            if code == 3:
                measured.rz(-math.pi / 2, qubit)
            measured.rz(math.pi / 2, qubit)
            measured.sx(qubit)
            measured.rz(math.pi / 2, qubit)
        else:
            if code == 3:
                measured.sdg(qubit)
            measured.h(qubit)
    measured.measure(measured.qubits, creg)
    return measured


def _instruction_supported(target: Any, name: str, qubit: int) -> bool:
    if target is None:
        return False
    try:
        return bool(target.instruction_supported(name, (qubit,)))
    except (AttributeError, KeyError, TypeError):
        return False


def _reset_seconds(groups: Sequence[tuple[QuantumCircuit, int]], target: Any) -> float:
    """Return reset duration totaled per circuit execution group."""
    reset_properties = target["reset"]
    total = 0.0
    for circuit, repetitions in groups:
        if not repetitions:
            continue
        durations = []
        for qubit in range(circuit.num_qubits):
            properties = reset_properties.get((qubit,))
            duration = getattr(properties, "duration", None)
            if duration is None:
                raise ValueError(f"Reset duration is unavailable for qubit {qubit}.")
            durations.append(_duration_seconds(duration, f"Reset duration for qubit {qubit}"))
        total += max(durations, default=0.0) * repetitions
    return total


def _rep_delay(options: Any, backend: Any) -> float:
    rep_delay = _option(options, "execution", "rep_delay", default=_MISSING)
    if rep_delay is not _MISSING and rep_delay is not None:
        return _duration_seconds(rep_delay, "Repetition delay")

    configuration = _backend_configuration(backend)
    if configuration is not None:
        rep_delay = getattr(configuration, "default_rep_delay", _MISSING)
    if rep_delay is _MISSING:
        rep_delay = getattr(backend, "default_rep_delay", _MISSING)
    if rep_delay is _MISSING or rep_delay is None:
        raise ValueError("The backend default repetition delay is unavailable.")
    return _duration_seconds(rep_delay, "Repetition delay")


def _custom_rep_delay(options: Any) -> float | None:
    """Return the explicitly configured repetition delay, if one is present."""
    rep_delay = _option(options, "execution", "rep_delay", default=_MISSING)
    if rep_delay is _MISSING or rep_delay is None:
        return None
    return _duration_seconds(rep_delay, "Repetition delay")


def _duration_seconds(value: Any, label: str) -> float:
    """Return a finite, nonnegative duration value in seconds."""
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{label} must be finite and nonnegative.")
    return seconds


def _twirled_shots(shots: int, options: Any, *, minimum_required: bool = False) -> int:
    from .executor.calculate_twirling_shots import calculate_twirling_shots

    num_randomizations = _option(options, "twirling", "num_randomizations", default="auto")
    shots_per_randomization = _option(
        options, "twirling", "shots_per_randomization", default="auto"
    )
    num_randomizations, shots_per_randomization = calculate_twirling_shots(
        shots, num_randomizations, shots_per_randomization
    )
    actual_shots = num_randomizations * shots_per_randomization
    if minimum_required and actual_shots < shots:
        raise ValueError(
            "The product of twirling.num_randomizations and "
            "twirling.shots_per_randomization cannot satisfy the requested shots or precision."
        )
    if minimum_required:
        return shots
    return actual_shots


def _folding_method(amplifier: str) -> Literal["random", "front", "back"]:
    return {
        "gate_folding_front": "front",
        "gate_folding_back": "back",
    }.get(amplifier, "random")  # type: ignore[return-value]


def _estimator_shots(pub: EstimatorPub, options: Any) -> int:
    if pub.precision is not None:
        return int(math.ceil(1.0 / pub.precision**2))
    default_shots = _option(options, "default_shots", default=None)
    if default_shots is not None:
        return int(default_shots)
    default_precision = float(_option(options, "default_precision", default=0.015625))
    return int(math.ceil(1.0 / default_precision**2))


def _estimator_twirling_enabled(
    options: Any,
    resilience_level: int,
    *,
    measure_mitigation: bool,
    zne_mitigation: bool,
    pec_mitigation: bool,
    amplifier: str,
) -> bool:
    enable_gates = _option(options, "twirling", "enable_gates", default=_MISSING)
    enable_measure = _option(options, "twirling", "enable_measure", default=_MISSING)
    if enable_gates is _MISSING:
        enable_gates = resilience_level >= 2
    if enable_measure is _MISSING:
        enable_measure = resilience_level >= 1
    if measure_mitigation:
        enable_measure = True
    if pec_mitigation or (zne_mitigation and amplifier == "pea"):
        enable_gates = True
        enable_measure = True
    return bool(enable_gates or enable_measure)


def _mark_common_advanced_options(options: Any, warnings: list[str]) -> None:
    if bool(_option(options, "dynamical_decoupling", "enable", default=False)):
        warnings.append(
            "Dynamical-decoupling instructions are not represented; the estimate is a lower bound."
        )
    experimental = _option(options, "experimental", default=None)
    image = _option(options, "image", default=None) or _option(
        options, "environment", "image", default=None
    )
    if experimental or image:
        warnings.append(
            "Experimental or custom-image behavior is not represented; the estimate is a "
            "lower bound."
        )


def _reject_unbounded_control_flow(circuits: Iterable[QuantumCircuit]) -> None:
    def visit(circuit: QuantumCircuit) -> None:
        for instruction in circuit.data:
            operation = instruction.operation
            if operation.name == "while_loop":
                raise ValueError(
                    "QPU usage cannot be estimated for a circuit with an unbounded while loop."
                )
            for block in getattr(operation, "blocks", ()):
                visit(block)

    for circuit in circuits:
        visit(circuit)


def _simulator_estimate(backend: Any, mode: UsageMode, *, executions: int) -> UsageEstimate:
    breakdown = UsageEstimateBreakdown(executions, 0.0, 0.0, 0.0, 0.0)
    return UsageEstimate(
        quantum_seconds=0.0,
        mode=mode,
        confidence="high",
        is_lower_bound=False,
        backend_name=_backend_name(backend),
        calibration_id=getattr(backend, "calibration_id", None),
        breakdown=breakdown,
        assumptions=("The selected backend is a simulator, so QPU usage is not applicable.",),
        warnings=("QPU usage is not applicable to simulator execution.",),
    )


def _is_simulator(backend: Any) -> bool:
    configuration = _backend_configuration(backend)
    if configuration is not None and hasattr(configuration, "simulator"):
        return bool(configuration.simulator)
    return bool(getattr(backend, "simulator", False))


def _backend_configuration(backend: Any) -> Any:
    configuration = getattr(backend, "configuration", None)
    if not callable(configuration):
        return configuration
    try:
        return configuration()
    except (AttributeError, TypeError):
        return None


def _backend_name(backend: Any) -> str | None:
    name = getattr(backend, "name", None)
    return name() if callable(name) else name


def _option(options: Any, *path: str, default: Any) -> Any:
    value = options
    for field in path:
        if value is None:
            return default
        if isinstance(value, Mapping):
            value = value.get(field, _MISSING)
        else:
            value = getattr(value, field, _MISSING)
        if value is _MISSING or value.__class__.__name__ == "UnsetType":
            return default
    return value


def _estimation_options(
    primitive_options: Mapping[str, Any], runtime_options: Mapping[str, Any]
) -> dict[str, Any]:
    """Convert prepared submission options into estimation-engine options."""
    options = dict(primitive_options.get("options", {}))
    if "resilience_level" in primitive_options:
        options["resilience_level"] = primitive_options["resilience_level"]
    if image := runtime_options.get("image"):
        options["image"] = image
    return options


def _validate_mode(mode: str) -> None:
    if mode not in {"job", "batch", "session"}:
        raise ValueError("mode must be 'job', 'batch', or 'session'.")


def _dedupe(notes: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(notes))


__all__ = [
    "EstimateConfidence",
    "UsageEstimate",
    "UsageEstimateBreakdown",
    "UsageMode",
]
