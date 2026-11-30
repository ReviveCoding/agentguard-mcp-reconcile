"""AgentGuard-MCP package metadata and process-safe runtime defaults."""

from __future__ import annotations

import os


def _validated_native_thread_default(raw: str) -> str:
    """Return a safe positive native-thread value before numerical libraries import.

    ``AGENTGUARD_NUMERICAL_THREADS`` remains the sole public override. Its strict validation
    still occurs in the runtime policy; this early fallback only prevents an invalid inherited
    BLAS/OpenMP variable from making NumPy import or a short synthetic run hang beforehand.
    """

    try:
        workers = int(raw)
    except ValueError:
        return "1"
    return str(workers) if workers > 0 else "1"


# Set a default before NumPy/scikit-learn can import. Do not overwrite the public raw value:
# configure_numerical_threads() will report an invalid caller override deterministically later.
_REQUESTED_NUMERICAL_THREADS = os.environ.setdefault("AGENTGUARD_NUMERICAL_THREADS", "1")
_NATIVE_THREAD_DEFAULT = _validated_native_thread_default(_REQUESTED_NUMERICAL_THREADS)
for _native_thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    # These are implementation variables, not independent public overrides. Normalize every
    # inherited value so an invalid or mismatched host setting cannot preempt the package policy.
    os.environ[_native_thread_variable] = _NATIVE_THREAD_DEFAULT

__version__ = "0.5.13"
