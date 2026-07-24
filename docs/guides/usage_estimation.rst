Estimate QPU usage before submission
====================================

Use :meth:`~.SamplerV2.estimate_usage` or :meth:`~.EstimatorV2.estimate_usage` to
estimate how many QPU seconds a primitive workload will use before submitting it. Estimation
coerces and validates the same primitive unified blocs (PUBs) as :meth:`~.SamplerV2.run` and
:meth:`~.EstimatorV2.run`, but it does not create a job, batch, or session.

The result is a frozen :class:`~.UsageEstimate`. Its ``quantum_seconds`` value is an approximate
measure of QPU usage, not a price. Converting QPU seconds to a monetary cost depends on your plan,
instance, and current pricing.

Estimate a job
--------------

Prepare instruction set architecture (ISA) circuits in the same way as for a primitive submission,
then pass the same workload and run arguments to ``estimate_usage``. For example:

.. code-block:: python

    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False)

    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure_all()

    pass_manager = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pass_manager.run(circuit)

    sampler = SamplerV2(mode=backend)
    pubs = [isa_circuit]
    estimate = sampler.estimate_usage(pubs, shots=4096)

    print(f"Estimated QPU usage: {estimate.quantum_seconds:.3f} seconds")
    print(f"Confidence: {estimate.confidence}")
    for warning in estimate.warnings:
        print(f"Warning: {warning}")

    # Submit later using exactly the workload that was estimated.
    job = sampler.run(pubs, shots=4096)

Calling :meth:`~.EstimatorV2.estimate_usage` follows the same pattern. Its ``precision`` argument
has the same precedence as the argument to :meth:`~.EstimatorV2.run`:

.. code-block:: python

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService

    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False)

    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    observable = SparsePauliOp("ZZ")

    pass_manager = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pass_manager.run(circuit)
    isa_observable = observable.apply_layout(isa_circuit.layout)

    estimator = EstimatorV2(mode=backend)
    pubs = [(isa_circuit, isa_observable)]
    estimate = estimator.estimate_usage(pubs, precision=0.02)

    print(f"Estimated QPU usage: {estimate.quantum_seconds:.3f} seconds")

    # Submit later using exactly the workload that was estimated.
    job = estimator.run(pubs, precision=0.02)

The estimate accounts for workload broadcasting, shot or precision resolution, and Estimator grouping
of qubit-wise commuting observables. The ``breakdown`` exposes the estimated number of circuit
executions and the circuit, reset, repetition-delay, and overhead contributions. Review
``assumptions``, ``warnings``, ``confidence``, and ``is_lower_bound`` before using the total to plan
a workload.

Estimate batch and session workloads
------------------------------------

Estimate every planned primitive call separately and combine the results with
:meth:`~.UsageEstimate.combine`. All inputs must use the same backend and calibration.

For a batch, ``quantum_seconds`` is the sum of the planned jobs:

.. code-block:: python

    from qiskit_ibm_runtime import UsageEstimate

    sampler_estimate = sampler.estimate_usage(sampler_pubs, shots=4096)
    estimator_estimate = estimator.estimate_usage(estimator_pubs, precision=0.02)

    batch_estimate = UsageEstimate.combine(
        [sampler_estimate, estimator_estimate],
        mode="batch",
    )
    print(batch_estimate.quantum_seconds)

For a session, the combined value is only a lower bound on usage:

.. code-block:: python

    session_estimate = UsageEstimate.combine(
        [sampler_estimate, estimator_estimate],
        mode="session",
    )

    assert session_estimate.is_lower_bound
    print(session_estimate.quantum_seconds)

Sessions reserve the QPU while they are active. Their final usage can therefore include classical
processing and idle gaps between jobs, which cannot be predicted from primitive inputs. Combining
estimates does not create the corresponding :class:`~.Batch` or :class:`~.Session`; construct and
submit the execution mode separately after reviewing the estimate.

How the estimate is calculated
-------------------------------

The estimator implements the `workload-usage approximation
<https://quantum.cloud.ibm.com/docs/en/guides/estimate-job-run-time>`__ documented by IBM:

.. code-block:: text

    overhead + (reset/init + repetition delay + scheduled circuit duration) * executions

The detailed path estimates circuit copies against the backend target and uses its instruction
durations. The overhead is approximately two seconds per logical job. The execution count includes
the circuits created after workload broadcasting and their shots. If detailed instruction durations
are not available and no custom repetition delay is configured, the estimator can use the IBM quick
approximation, ``2 + 0.00035 * executions``, and records the fallback in the result. With a custom
repetition delay, the literal quick formula does not apply; the fallback instead combines the selected
delay with a 0.0001-second typical circuit-duration allowance per execution and reports that assumption.

This value is necessarily approximate. The service can split a primitive job into multiple
sub-jobs, each with its own overhead. Advanced error mitigation such as probabilistic error
amplification or probabilistic error cancellation, automatic noise learning, custom runtime images,
and other server-side processing can add circuits or work that is
not predictable locally. These cases reduce ``confidence``, set ``is_lower_bound`` when
appropriate, and add explanatory warnings. Workloads whose execution count cannot be bounded,
such as circuits with while loops or probabilistic error cancellation without a maximum overhead,
are rejected instead of returning a misleading total. Local simulator workloads return zero QPU
seconds with a warning
because QPU usage does not apply.

Choose the appropriate usage value
----------------------------------

The pre-submission estimate complements, but does not replace, the existing job and execution-mode
usage interfaces.

.. list-table:: Usage-related interfaces
   :header-rows: 1
   :widths: 28 25 47

   * - Interface
     - Available
     - Meaning
   * - ``SamplerV2.estimate_usage`` and ``EstimatorV2.estimate_usage``
     - Before submission
     - A local approximation for planning. No job is created.
   * - :attr:`~.RuntimeJobV2.usage_estimation`
     - After submission
     - The service-provided estimate for an existing job.
   * - :meth:`~.RuntimeJobV2.usage`
     - After submission; final after completion
     - Usage reported by the service for the submitted job.
   * - ``max_execution_time``
     - Before submission, as an option
     - A cancellation limit based on QPU usage, not a forecast of expected usage.
   * - :meth:`~.Session.usage` and :meth:`~.Batch.usage`
     - After creating the execution mode
     - Usage reported by the service for the complete session or batch.
