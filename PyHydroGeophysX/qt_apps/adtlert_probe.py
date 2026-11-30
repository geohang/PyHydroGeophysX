"""Isolated ADTLERT GPU preflight used by the Qt studio.

This module intentionally imports no Qt package. It is launched with
``python -m`` so Torch, cuDSS, NVRTC, and their native DLLs are loaded in a fresh
process rather than in the long-lived GUI process.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

#: The packages whose versions a passed ADTLERT check holds for.
_SETUP_PACKAGES = ("PyHydroGeophysX", "adtlert", "torch", "nvmath-python", "cuda-core",
                   "cuda-bindings", "pygimli", "pgcore", "numpy", "scipy")


def adtlert_setup_fingerprint() -> str:
    """This Python, the versions of what ADTLERT runs on and the NVIDIA driver,
    as one string: a check that passed holds while it is unchanged.

    Read from package metadata and the driver's file, so the studio process
    imports none of the GPU packages to tell.
    """
    import importlib.metadata as metadata

    parts = [sys.executable]
    for name in _SETUP_PACKAGES:
        try:
            parts.append(f"{name}={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            parts.append(f"{name}=")
    # How MKL threads decides whether a second OpenMP runtime joins Torch's
    # (``_internal.openmp``), so a check passed under another choice is redone.
    parts.append(f"MKL_THREADING_LAYER={os.environ.get('MKL_THREADING_LAYER', '')}")
    try:
        if sys.platform == "win32":
            stat = (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
                    / "nvcuda.dll").stat()
            parts.append(f"driver={stat.st_size}:{int(stat.st_mtime)}")
        else:
            parts.append("driver=" + Path("/proc/driver/nvidia/version").read_text().split("\n")[0])
    except OSError:
        parts.append("driver=")
    return ";".join(parts)


def probe_adtlert_runtime() -> Dict[str, Any]:
    """Return the usable ADTLERT CUDA path in this clean interpreter.

    The CPU thread pools are started too, once Torch is loaded
    (``_internal.openmp.start_thread_pools``): two OpenMP runtimes abort a
    process only when both have started, which a run's first large matrix
    product does and the GPU checks alone do not.
    """
    from PyHydroGeophysX._internal.openmp import start_thread_pools
    from PyHydroGeophysX.inversion.ert_inversion import (
        _adtlert_solver_name,
        _adtlert_unavailable_reason,
    )

    reason = _adtlert_unavailable_reason()
    if reason:
        raise RuntimeError(reason[:1].upper() + reason[1:])
    import torch

    start_thread_pools()
    return {
        "device": torch.cuda.get_device_name(0),
        "forward_solver": "cudss",
        "linearized_solver": _adtlert_solver_name("cgls", prefer_gpu=True),
    }


def main() -> int:
    """Print one machine-readable result for :class:`ProcessProbeWorker`."""
    try:
        payload: Dict[str, Any] = {
            "ok": True,
            "result": probe_adtlert_runtime(),
        }
    except Exception as exc:  # noqa: BLE001 - report optional/native failures
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(json.dumps(payload, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised as a child process
    raise SystemExit(main())
