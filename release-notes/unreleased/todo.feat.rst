Added :meth:`.SamplerV2.estimate_usage` and :meth:`.EstimatorV2.estimate_usage` to estimate
QPU usage before submitting a primitive workload. The methods return a :class:`.UsageEstimate`
with a duration breakdown, confidence, assumptions, and warnings. Estimates can be combined with
:meth:`.UsageEstimate.combine` to plan batch or session workloads; session totals are identified as
lower bounds. Estimation reports QPU seconds only and does not create a job, batch, or session.
