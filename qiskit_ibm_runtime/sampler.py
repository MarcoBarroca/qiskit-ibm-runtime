# This code is part of Qiskit.
#
# (C) Copyright IBM 2022-2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Sampler primitive."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from qiskit.primitives.base import BaseSamplerV2
from qiskit.primitives.containers.sampler_pub import SamplerPub

from .base_primitive import BasePrimitiveV2
from .options import SamplerOptions
from .usage_estimation import _estimation_options, estimate_sampler_usage
from .utils import validate_classical_registers
from .utils.deprecation import issue_deprecation_msg

if TYPE_CHECKING:
    from collections.abc import Iterable

    from qiskit.primitives.containers.sampler_pub import SamplerPubLike
    from qiskit.providers import BackendV2

    from .batch import Batch
    from .runtime_job_v2 import RuntimeJobV2
    from .session import Session
    from .usage_estimation import UsageEstimate

logger = logging.getLogger(__name__)


class Sampler:
    """Base type for Sampler."""

    version = 0


class SamplerV2(BasePrimitiveV2[SamplerOptions], Sampler, BaseSamplerV2):
    """SamplerV2 primitive for IBM Quantum Compute (formerly Qiskit Runtime).

    This class supports version 2 of the Sampler interface, which uses different
    input and output formats than version 1.

    IBM Quantum Compute Sampler primitive returns the sampled result
    according to the specified output type. For example, it returns a bitstring for each shot
    if measurement level 2 (bits) is requested.

    The :meth:`run` method can be used to submit circuits and parameters to the Sampler primitive.

    Args:
        mode: The execution mode used to make the primitive query. It can be:

            * A :class:`Backend` if you are using job mode.
            * A :class:`Session` if you are using session execution mode.
            * A :class:`Batch` if you are using batch execution mode.

            Refer to the
            `IBM Quantum Compute documentation
            <https://quantum.cloud.ibm.com/docs/guides/execution-modes>`_
            for more information about the ``Execution modes``.

        options: Sampler options, see :class:`qiskit_ibm_runtime.options.SamplerOptions` for
            detailed description.
    """

    _options_class = SamplerOptions

    version = 2

    def __init__(
        self,
        mode: BackendV2 | Session | Batch | None = None,
        options: dict | SamplerOptions | None = None,
    ):
        self.options: SamplerOptions
        BaseSamplerV2.__init__(self)
        Sampler.__init__(self)

        BasePrimitiveV2.__init__(self, mode=mode, options=options)

    def run(self, pubs: Iterable[SamplerPubLike], *, shots: int | None = None) -> RuntimeJobV2:
        """Submit a request to the sampler primitive.

        Args:
            pubs: An iterable of pub-like objects. For example, a list of circuits
                  or tuples ``(circuit, parameter_values)``.
            shots: The total number of shots to sample for each sampler pub that does
                   not specify its own shots. If ``None``, the primitive's default
                   shots value will be used, which can vary by implementation.

        Returns:
            Submitted job.
            The result of the job is an instance of
            :class:`qiskit.primitives.containers.PrimitiveResult`.

        Raises:
            ValueError: Invalid arguments are given.
        """
        coerced_pubs = self._coerce_pubs(pubs, shots)

        return self._run(coerced_pubs)

    def estimate_usage(
        self, pubs: Iterable[SamplerPubLike], *, shots: int | None = None
    ) -> UsageEstimate:
        """Estimate the QPU usage for a sampler workload without submitting it.

        Args:
            pubs: An iterable of pub-like objects. For example, a list of circuits
                or tuples ``(circuit, parameter_values)``.
            shots: The total number of shots to sample for each sampler pub that does
                not specify its own shots. If ``None``, the primitive's default
                shots value will be used.

        Returns:
            Estimated QPU usage for the complete workload.

        Raises:
            ValueError: Invalid arguments are given or the workload cannot be estimated.
        """
        coerced_pubs = self._coerce_pubs(pubs, shots)
        primitive_options, runtime_options, _ = self._prepare_inputs(coerced_pubs)
        options = _estimation_options(primitive_options, runtime_options)
        return estimate_sampler_usage(coerced_pubs, self._backend, options)

    @staticmethod
    def _coerce_pubs(pubs: Iterable[SamplerPubLike], shots: int | None = None) -> list[SamplerPub]:
        """Coerce and validate sampler PUBs."""
        coerced_pubs = [SamplerPub.coerce(pub, shots) for pub in pubs]

        if len({pub.shots for pub in coerced_pubs}) > 1:
            issue_deprecation_msg(
                msg="Specifying different 'shots' across pubs is deprecated",
                version="0.48.0",
                remedy="Submit one job for each desired shot count instead. "
                "To reduce overhead, Consider submitting these jobs inside a Batch execution mode.",
                stacklevel=3,
            )

        validate_classical_registers(coerced_pubs)
        return coerced_pubs

    def _validate_options(self, options: dict) -> None:
        """Validate that primitive inputs (options) are valid.

        Raises:
            ValidationError: if validation fails.
        """
        pass

    @classmethod
    def _program_id(cls) -> str:
        """Return the program ID."""
        return "sampler"
