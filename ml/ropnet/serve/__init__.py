"""Module 4 ML service: FastAPI + ONNX Runtime (CLAUDE.md B8; docs/INTERFACES.md section 6).

Submodules:

* :mod:`ropnet.serve.app` -- FastAPI app ``ropnet.serve.app:app`` (``/health``, ``/model-card``, ``/v1/analyze``).
* :mod:`ropnet.serve.inference` -- :class:`~ropnet.serve.inference.Analyzer`, the per-image ONNX pipeline.
* :mod:`ropnet.serve.artifacts` -- release-bundle discovery / validation and the model card.
* :mod:`ropnet.serve.stub` -- deterministic, clearly labelled stub outputs for missing components.
* :mod:`ropnet.serve.schemas` -- pydantic v2 models of every response.

Run: ``.venv/Scripts/python.exe -m uvicorn ropnet.serve.app:app --port 8000``.
Every response carries the disclaimer "Screening support only. Not a diagnosis.".
"""
from ropnet.config import DISCLAIMER

__all__ = ["DISCLAIMER"]
