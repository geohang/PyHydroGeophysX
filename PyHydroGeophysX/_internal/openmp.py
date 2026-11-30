"""One OpenMP runtime per process where ADTLERT runs on Windows.

Torch's Windows wheels carry Intel's OpenMP runtime (``torch\\lib\\libiomp5md.dll``).
MKL - the BLAS of conda's NumPy, SciPy and SuiteSparse on Windows - threads
with OpenMP too: conda-forge's with LLVM's runtime (``Library\\bin\\libomp.dll``,
behind a ``libiomp5md.dll`` forwarder), Anaconda's defaults channel with
Intel's. LLVM's and Torch's are two runtimes, and two OpenMP runtimes do not
share a process: the second to start aborts it ("OMP: Error #15", exit code 3).
Which one is second depends on the order. Torch first: an ADTLERT run dies at
MKL's first multithreaded call, which a real survey reaches (1825 readings,
1279 cells) and the small installation checks do not. MKL first: Torch fails
to import (WinError 127), and ADTLERT looks as if it were not installed. Two
copies of Intel's runtime may instead be one: Windows can hand the second
import the module already loaded under that name. Whether they are is
measured, in a short process of its own, not assumed.

With ``MKL_THREADING_LAYER=TBB`` MKL threads with TBB and starts no OpenMP
runtime, so Torch's is the only one. MKL settles its threading once per
process, and conda's NumPy makes it do so as NumPy is imported, so
:func:`keep_mkl_off_openmp` runs when PyHydroGeophysX is imported: first in
every process PyHydroGeophysX starts (``python -m PyHydroGeophysX...``), and
inherited by the processes those start. A script that imports NumPy first is
too late for it; :func:`openmp_conflict` tells that process why before Torch
is imported or a run starts, instead of leaving the run to abort.

Only MKL in this environment (``Library\\bin``, where conda and the ``mkl``
wheels put it) is looked for.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

#: MKL's choice of threading. A value already set, by the user or by the
#: environment's activation, is kept.
LAYER_VARIABLE = "MKL_THREADING_LAYER"

#: MKL's OpenMP threading layer, by the names its releases have given it. MKL
#: loads one of these when it settles on OpenMP - conda's NumPy makes it do so
#: as NumPy is imported - and the choice holds for the process.
_MKL_OPENMP_LAYERS = ("mkl_intel_thread.3.dll", "mkl_intel_thread.2.dll",
                      "mkl_intel_thread.1.dll", "mkl_intel_thread.dll")


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _mkl_folder() -> Path | None:
    """The folder holding this environment's MKL runtime, if it has one."""
    folder = Path(sys.prefix) / "Library" / "bin"
    try:
        return folder if any(folder.glob("mkl_rt*.dll")) else None
    except OSError:
        return None


@functools.lru_cache(maxsize=None)
def _tbb_layer_loads(folder: Path) -> bool:
    """Whether MKL's TBB threading layer, with TBB itself, loads from ``folder``.

    MKL stops the process when the layer it was told to use does not load, so
    the layer that matches ``mkl_rt`` (``mkl_rt.3.dll`` with
    ``mkl_tbb_thread.3.dll``) is loaded here first. MKL loads the same file
    later.
    """
    import ctypes

    runtime = next(iter(sorted(folder.glob("mkl_rt*.dll"))), None)
    if runtime is None:
        return False
    layer = folder / runtime.name.replace("mkl_rt", "mkl_tbb_thread", 1)
    if not layer.is_file():
        return False
    try:
        ctypes.WinDLL(str(layer))
    except OSError:
        return False
    return True


def keep_mkl_off_openmp(environ=None) -> str:
    """Have MKL thread with TBB, not OpenMP, where ADTLERT may load Torch.

    Only on Windows, with ADTLERT installed, an MKL runtime in this environment
    whose TBB layer loads, and no threading layer chosen yet. MKL stays
    multithreaded. Where the TBB layer is missing or does not load, nothing is
    set: CPU work keeps MKL's threads, and ADTLERT, if asked for, says why it
    cannot run (:func:`openmp_conflict`) instead of aborting. Returns the layer
    set, or "" when nothing was changed.
    """
    environ = os.environ if environ is None else environ
    if sys.platform != "win32" or LAYER_VARIABLE in environ:
        return ""
    folder = _mkl_folder()
    if folder is None or not _installed("adtlert") or not _tbb_layer_loads(folder):
        return ""
    environ[LAYER_VARIABLE] = "TBB"
    return "TBB"


def _loaded_module(name: str) -> str:
    """The file of the module called ``name`` loaded in this process, or ""."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    kernel32.GetModuleFileNameW.restype = wintypes.DWORD
    handle = kernel32.GetModuleHandleW(name)
    if not handle:
        return ""
    buffer = ctypes.create_unicode_buffer(32768)
    length = kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
    return buffer.value[:length] if length else name


def _torch_openmp() -> Path | None:
    """Torch's own Intel OpenMP runtime, found without importing Torch."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    for location in (spec.submodule_search_locations or []) if spec else []:
        path = Path(location) / "lib" / "libiomp5md.dll"
        if path.is_file():
            return path
    return None


def _same_file(first: str, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.normcase(os.path.abspath(first)) == os.path.normcase(str(second))


#: The order of a run, in a process of its own on this process's import path
#: (argv[1]): MKL threading with OpenMP and Torch, each started twice, the
#: first named by argv[2]. The last line says whether MKL's OpenMP layer ran.
_COEXIST_PROBE = r"""
import ctypes, json, sys
sys.path[:] = json.loads(sys.argv[1])

def mkl():
    import numpy as np
    m = np.random.default_rng(0).random((768, 768))
    np.linalg.solve(m @ m.T + 768 * np.eye(768), np.ones(768))

def torch():
    import torch
    a = torch.ones(768, 768, dtype=torch.float64)
    float((a @ a).sum())

steps = (mkl, torch) if sys.argv[2] == "mkl" else (torch, mkl)
for step in steps + steps:
    step()
kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
layers = %r
print("PHGX-OPENMP-PROBE", int(any(kernel32.GetModuleHandleW(name) for name in layers)))
""" % (_MKL_OPENMP_LAYERS,)

#: Verdicts of :func:`_intel_runtimes_coexist`, by which starts first.
_COEXIST: dict = {}


def _intel_runtimes_coexist(first: str, runtime: str) -> bool | None:
    """Whether Torch runs beside MKL threading with Intel's OpenMP ``runtime``
    from this environment, ``first`` ("mkl" or "torch") starting first, as in
    this process.

    Windows may give both one runtime or two; a short process tells which. True:
    MKL's OpenMP layer and Torch ran together; False: the process aborted (OMP
    Error #15). None when that is not known: ``runtime`` is not this MKL's (it
    came with another library, which the process cannot repeat), or the process
    failed otherwise or did not finish. A known verdict is kept for the process.
    """
    folder = _mkl_folder()
    if folder is None or not _same_file(runtime, folder / "libiomp5md.dll"):
        return None
    if first in _COEXIST:
        return _COEXIST[first]
    import json

    environ = dict(os.environ)
    environ[LAYER_VARIABLE] = "INTEL"
    paths = [entry or os.getcwd() for entry in sys.path]
    try:
        done = subprocess.run(
            [sys.executable, "-c", _COEXIST_PROBE, json.dumps(paths), first],
            env=environ, cwd=sys.prefix, capture_output=True, text=True, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode == 3 or "OMP: Error #15" in (done.stderr or ""):
        verdict = False
    elif done.returncode == 0 and "PHGX-OPENMP-PROBE 1" in (done.stdout or ""):
        verdict = True
    else:
        return None
    _COEXIST[first] = verdict
    return verdict


def openmp_conflict() -> str:
    """Why Torch cannot run in this process beside another OpenMP runtime, or
    "" when it can.

    LLVM's runtime (conda-forge's MKL) and Torch's are always two runtimes: a
    conflict when ``libomp.dll`` is loaded already, or when MKL will load it at
    its first multithreaded call because it threads with OpenMP - it loaded its
    OpenMP layer already (NumPy imported before PyHydroGeophysX), or nothing
    told it otherwise. An Intel runtime other than Torch's (Anaconda's
    defaults channel) is a conflict only if a process run in the same order
    aborts (:func:`_intel_runtimes_coexist`); where that cannot be told, ADTLERT
    is not turned away.
    """
    if sys.platform != "win32":
        return ""
    torch_runtime = _torch_openmp()
    if torch_runtime is None:
        return ""
    layer = os.environ.get(LAYER_VARIABLE, "")
    kept_off = layer.upper() in ("TBB", "SEQUENTIAL")
    committed = any(_loaded_module(name) for name in _MKL_OPENMP_LAYERS)
    folder = _mkl_folder()
    llvm = _loaded_module("libomp.dll")
    intel = _loaded_module("libiomp5md.dll")
    intel_loaded = bool(intel) and not _same_file(intel, torch_runtime)
    if not intel_loaded:
        intel = ""
    if not llvm and folder is not None and (committed or not kept_off):
        if (folder / "libomp.dll").is_file():
            llvm = str(folder / "libomp.dll")
        elif not intel and (folder / "libiomp5md.dll").is_file():
            intel = str(folder / "libiomp5md.dll")
    if llvm:
        other = llvm
    elif intel and _intel_runtimes_coexist("mkl" if intel_loaded else "torch", intel) is False:
        other = intel
    else:
        return ""

    tbb = folder is not None and _tbb_layer_loads(folder)
    if kept_off and not committed:
        return (f"this process holds an OpenMP runtime ({other}) beside the one Torch, "
                f"which ADTLERT runs on, brings ({torch_runtime}); two OpenMP runtimes in "
                f"one process abort it (OMP Error #15). A library other than MKL loaded "
                f"it ({LAYER_VARIABLE} is {layer}, which keeps MKL off OpenMP), so ADTLERT "
                f"cannot run in this process")
    if committed and kept_off:
        why = (f"MKL chose OpenMP when NumPy was imported, before {LAYER_VARIABLE}={layer} "
               "was set (NumPy was imported before PyHydroGeophysX)")
    elif layer:
        why = f"{LAYER_VARIABLE} is {layer} here"
    else:
        why = f"{LAYER_VARIABLE} is not set" + (
            "" if tbb or folder is None else " (this MKL's TBB layer does not load here)")
    if tbb and layer and not kept_off:
        remedy = (f"Set {LAYER_VARIABLE}=TBB instead, before Python starts (in a conda "
                  f"environment: conda env config vars set {LAYER_VARIABLE}=TBB, then "
                  f"activate it again)")
    elif tbb:
        remedy = (f"Import PyHydroGeophysX before NumPy, which sets {LAYER_VARIABLE}=TBB, "
                  f"or set it before Python starts (in a conda environment: conda env "
                  f"config vars set {LAYER_VARIABLE}=TBB, then activate it again)")
    else:
        remedy = (f"Set {LAYER_VARIABLE}=SEQUENTIAL before Python starts, as this MKL has "
                  f"no TBB layer that loads (MKL then runs on one thread; in a conda "
                  f"environment: conda env config vars set {LAYER_VARIABLE}=SEQUENTIAL, "
                  f"then activate it again)")
    return (
        f"this environment's MKL threads with an OpenMP runtime of its own ({other}) "
        f"and Torch, which ADTLERT runs on, brings another ({torch_runtime}); two "
        f"OpenMP runtimes in one process abort it (OMP Error #15). {why}. {remedy}"
    )


def start_thread_pools() -> None:
    """Start the CPU thread pools a numerical run starts: NumPy's BLAS and
    LAPACK (MKL or OpenBLAS) and Torch's.

    A second OpenMP runtime starts with the first multithreaded call, which a
    small test problem never makes; a check that calls this fails where a run
    would, and not an hour into the run.
    """
    import numpy as np

    size = 768
    matrix = np.random.default_rng(0).random((size, size))
    np.linalg.solve(matrix @ matrix.T + size * np.eye(size), np.ones(size))
    import torch

    torch.ones(size, size, dtype=torch.float64) @ torch.ones(size, size, dtype=torch.float64)
