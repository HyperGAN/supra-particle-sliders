"""Dispatch the installed native cohort without mixing legacy FULL or RAW files."""
from importlib.metadata import version

if version("particlegan") in ("0.16.2", "0.17.0", "0.18.0", "0.18.1"):
    from .paired import BACKEND, INFERENCE_BACKEND
else:
    from .lifecycle import BACKEND
    from .native_inference import BACKEND as INFERENCE_BACKEND
