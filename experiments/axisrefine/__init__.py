# experiments/axisrefine/__init__.py
"""AxisRefine (Stage 6 / E7): training-free two-axis refinement of a backward map.

Design: ``documentation/experiments/axisrefine_proposal-vi.md``. The method wraps
any shared model (DocTr GeoTr, DocGeoNet, UVDoc) without changing its weights:

* S0 + S1 (``frontend``): AADD-style crop, flips4 ensemble, map disagreement U.
* S2 (``cues``): horizontal and vertical straight-line cues found with classical
  image processing on the near-flat image rendered by the front-end map.
* S3 (``energy``): a small smooth residual field solved per axis by weighted
  linear least squares with a bending regulariser and a confidence prior.
* S4 (``warp``): fixed-point inversion of the residual and map composition, so
  the source image is sampled exactly once.
* S5 (``gate``): per-axis acceptance (cue coverage, held-out straightness,
  Jacobian sanity); a rejected axis keeps the front-end map.

``method.AxisRefineMethod`` returns a ``models.interfaces.MethodResult`` with a
dense normalized backward map, so ``scripts.run_method.run_method`` and the
shared evaluator are used unchanged. Shared code is only imported.
"""
