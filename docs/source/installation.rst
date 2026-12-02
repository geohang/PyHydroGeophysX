Installation
============

PyHydroGeophysX requires Python 3.10 or higher.

Installation video
------------------

Follow the manual installation walkthrough, using the commands below for the
current package. For guided setup, see :doc:`agent_install`.

.. raw:: html

   <div class="setup-video">
     <iframe src="https://www.youtube-nocookie.com/embed/jaqfjqq7SN0"
       title="PyHydroGeophysX manual installation walkthrough"
       loading="lazy" allow="fullscreen; picture-in-picture" allowfullscreen></iframe>
   </div>

`Watch on YouTube <https://www.youtube.com/watch?v=jaqfjqq7SN0>`_.

Install from PyPI
-----------------

.. code-block:: bash

   pip install pyhydrogeophysx

Install with geophysics engines (recommended)
---------------------------------------------

.. code-block:: bash

   pip install "pyhydrogeophysx[geophysics]"

What the pip package includes
-----------------------------

The pip package contains the library and the Qt desktop studio (see
`Desktop App (Qt Studio)`_). The example scripts and notebooks, their data in
``examples/data``, and the Streamlit web apps in ``examples/`` come with the
source repository, not the pip package. To run them, clone the repository as
shown in `Install from Source`_, or use the hosted web app at
`https://pyhydrogeophysx.streamlit.app/ <https://pyhydrogeophysx.streamlit.app/>`_.
The launchers ``pyhydrogeophysx-gui`` and ``python -m PyHydroGeophysX.gui_mesh3d``
take an app's path as their first argument; after a pip install they print
where the apps are.

.. _adert-speed-comparison:

ADERT speed comparison
----------------------

Watch the speed comparison, then see the ADTLERT backend setup below.
Runtime depends on the hardware, dataset and solver settings.
`Yang et al. (2026) <https://arxiv.org/abs/2608.14661>`_ measured the CUDA
engine against pyGIMLi and report an approximately 51-fold speedup under their
tested configuration, with forward responses, gradients and recovered
resistivity models in close agreement. The engine is aimed at larger lines and
time-lapse windows.

.. raw:: html

   <div class="setup-video">
     <iframe src="https://www.youtube-nocookie.com/embed/25FvGltrHpE"
       title="ADERT speed comparison"
       loading="lazy" allow="fullscreen; picture-in-picture" allowfullscreen></iframe>
   </div>

`Watch on YouTube <https://www.youtube.com/watch?v=25FvGltrHpE>`_.

Install the optional ADTLERT ERT backend
----------------------------------------

ADTLERT provides a differentiable ERT engine for the existing
``run_ert_manager_inversion`` pipeline: 2.5D on a profile mesh, 3D on a 3-D
survey's generated mesh (its prisms split into tetrahedra) or a tetrahedral
mesh passed as ``mesh_file`` (Gmsh, E4D or pyGIMLi). It requires Python 3.11 or newer and
is intentionally separate from the general ``geophysics`` extra because it
also installs PyTorch.

.. code-block:: bash

   pip install "pyhydrogeophysx[adtlert]"

Select it explicitly; the default ERT engine remains unchanged.

.. code-block:: python

   from PyHydroGeophysX.inversion.ert_inversion import run_ert_manager_inversion

   result = run_ert_manager_inversion(
       "survey.dat",
       "output",
       engine="adtlert",
   )

The extra installs ADTLERT with cuDSS and NVRTC (CUDA 12 wheels for Linux
and Windows); its sensitivity kernel is compiled by NVRTC, so no compiler
toolchain is needed. Both platforms use CUDA-enabled Torch, Torch GPU CGLS
and the cuDSS GPU forward solver. Linux remains the recommended, most
thoroughly tested platform. When Torch, cuDSS or NVRTC is unavailable, the
Python API can fall back to the original PyHydro ERT engine. Studio requires
a passing GPU check before starting a GPU mode and offers manual selection of
PyHydro CPU on failure. Once the check has passed, the Studio remembers it for
that Python, those package versions and that NVIDIA driver, and next time
starts runs at once without checking again; a GPU run that fails makes it
check again the next time the engine is selected.
Remote electrodes (negative ABMN indices: pole-dipole,
pole-pole) run on ADTLERT on flat and topographic 2D profiles and 3D meshes.
Measurements with either receiver polarity (positive or negative geometric
factor) are used as recorded.

On Windows, install the CUDA-enabled Torch wheel before the extra, for example
(older GPUs need another build, see :ref:`adtlert-older-gpus`):

.. code-block:: powershell

   python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   python -m pip install "pyhydrogeophysx[adtlert]"

For long monitoring sequences, select ADTLERT together with windowed
time-lapse inversion. The backend reuses one forward operator and Jacobian
cache across overlapping windows. Every timestep must have the
same electrode positions and ABMN ordering; process-level window parallelism
is disabled for ADTLERT to avoid duplicating GPU memory. The default ``cgls``
method selects Torch GPU CGLS on the CUDA-backed ADTLERT path.

.. code-block:: python

   from PyHydroGeophysX.inversion.time_lapse import run_timelapse_ert

   result = run_timelapse_ert(
       ["survey_0.dat", "survey_1.dat", "survey_2.dat"],
       [0.0, 1.0, 2.0],
       {"engine": "adtlert", "windowed": True, "window_size": 3},
       "output",
   )

Measurements are aligned by their ABMN union; missing rows receive 100%
relative error and an apparent-resistivity placeholder from the available
timesteps. This reduces their weight; it does not exclude them from fitting.
Native PyHydro time-lapse keeps each survey's own measurement count and
ordering.

.. _adtlert-older-gpus:

Which Torch build for your GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each CUDA build of Torch carries code for a range of GPU generations. On a GPU
outside that range ``torch.cuda.is_available()`` still prints True, and the
first CUDA operation fails with "no kernel image is available for execution on
the device". In PyTorch 2.11, on Windows and Linux:

- ``cu128`` and later builds run on compute capability 7.5 and newer: Turing
  (RTX 20 series, Quadro RTX, T series) and every later generation.
- ``cu126`` runs on compute capability 5.0 to 9.0, so it is the build for GPUs
  older than Turing: Maxwell, Pascal and Volta, such as the GTX 900 and 10
  series, the Quadro M and P series (a Quadro P5000 is 6.1), Titan V and V100.
  It does not cover Blackwell (RTX 50 series), which needs ``cu128`` or later.

cuDSS and CUDA 12's NVRTC, which ADTLERT installs, also run on these older
GPUs. Read the compute capability with ``nvidia-smi``, then check that Torch
runs a kernel on the GPU; the last line prints ``8.0`` when it does:

.. code-block:: powershell

   nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
   python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
   python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); print((torch.ones(4, device='cuda') * 2).sum().item())"

To replace a CUDA build of Torch that is already installed, give the build in
full, for example ``"torch==2.11.0+cu126"``: pip counts any 2.11.0 build as
meeting ``torch==2.11.0`` and would keep the old one. ADTLERT makes the same
check before a run: with a Torch that has no code for the GPU, the Studio's GPU
check fails with that reason, and the Python API falls back to the PyHydro ERT
engine as it does when Torch sees no GPU.

Install from Source
-------------------

.. code-block:: bash

   git clone https://github.com/geohang/PyHydroGeophysX.git
   cd PyHydroGeophysX
   pip install -e .

The checkout also holds the examples, their data and the Streamlit apps.

.. _conda-environment:

Conda environment
-----------------

The repository's ``environment.yml`` makes a conda environment for the
checkout:

.. code-block:: bash

   conda env create -f environment.yml
   conda activate pyhydrogeophysx
   pip install -e ".[geophysics]"

conda provides Python 3.12; pip installs NumPy 2, SciPy, PyGIMLi and the rest.
PyGIMLi's pip wheels (``pgcore``) carry its compiled libraries on Windows,
Linux and macOS 26 on Apple silicon. On Windows, install PyGIMLi this way and
not from the gimli conda channel, whose Windows build is older: ``pgcore``
1.5.0, compiled for NumPy 1.26 and Python 3.11, beside a PyGIMLi 1.5.5 that
asks pip for NumPy 2.1.3 or later. The next pip install that involves PyGIMLi,
such as ``pip install "pyhydrogeophysx[adtlert]"``, then replaces NumPy, and
PyGIMLi stops with "A module that was compiled using NumPy 1.x cannot be run in
NumPy 2". NumPy from conda channels on Windows also threads with MKL, whose
OpenMP runtime cannot share a process with Torch's (see
`Conflicting OpenMP runtimes on Windows`_). An environment made from an earlier
``environment.yml``, which took PyGIMLi from the gimli channel, is best
replaced by a new one.

Where pip has no ``pgcore`` wheel (macOS before 26, and Intel Macs with Python
3.12), ``conda env create`` stops at ``pgcore``, after it has made the
environment. The gimli channel builds PyGIMLi for those Macs; remove the
unfinished environment and make it from there:

.. code-block:: bash

   conda env remove -n pyhydrogeophysx
   conda create -n pyhydrogeophysx -c gimli -c conda-forge python=3.12 "pygimli>=1.6"
   conda activate pyhydrogeophysx
   pip install -e ".[geophysics]"

Once the environment is built, run each later pip install with ``--dry-run``
first and look at what it would replace. NumPy, PyGIMLi, ``pgcore`` and Torch
should stay as they are; a command that would change one of them is better
left out than repaired afterwards.

.. _install-resipy:

ResIPy (more ERT instrument formats)
------------------------------------

ResIPy reads ERT instrument formats that PyHydroGeophysX does not read on its
own (Syscal and the Protocol files among them). It is GPL-3.0, so it is not
installed with the package. ResIPy 3.6 declares ``numpy<2.0.0``. In an
environment made as above, ``pip install resipy`` therefore replaces NumPy 2
with NumPy 1.26, below the NumPy 2.4 that PyGIMLi 1.6 asks for, and the ``ert``
extra settles for the older ResIPy 3.5. ResIPy 3.6 runs with NumPy 2 (the test
suite reads its formats that way) but not with pandas 3: its readers pass
``read_csv`` an option pandas 3 removed, and its survey code writes into arrays
pandas 3 hands out read-only. Install it without its dependencies, with a
pandas 2:

.. code-block:: bash

   python -m pip install resipy==3.6.6 --no-deps
   python -m pip install requests psutil chardet "pandas>=2.2,<3"
   python -c "from resipy import Project; print('ResIPy OK')"

pip then prints an error line saying that resipy requires ``numpy<2.0.0``, and
``pip check`` repeats it; both are expected. The Studio's ERT page shows
"ResIPy ready" once it imports.

Core Dependencies
-----------------

.. code-block:: bash

   pip install numpy scipy matplotlib tqdm

Optional Dependencies
---------------------

- PyGIMLi for ERT/SRT forward and inversion
- ADTLERT for differentiable 2.5D and 3D ERT inversion
- SimPEG for TDEM/FDEM workflows
- ResIPy for more ERT instrument formats (installed as in
  `ResIPy (more ERT instrument formats)`_)
- CuPy for GPU acceleration
- joblib for parallel CPU workflows

.. code-block:: bash

   pip install pygimli simpeg joblib
   pip install "cupy-cuda12x[ctk]"

TetGen builds the 3-D meshes from E4D mesh configurations. It is AGPL-licensed, so it is not
installed with the package; without it, Gmsh stands in:

.. code-block:: bash

   pip install tetgen

E4D, R2 and R3t are external inversion programs, not Python packages; see
:ref:`ert-e4d` and :ref:`ert-r2-r3t` for where they run and how
PyHydroGeophysX reaches them.

Desktop App (Qt Studio)
--------------------------

Prebuilt Windows and macOS bundles are published on `GitHub Releases
<https://github.com/geohang/PyHydroGeophysX/releases/latest>`_ and need no Python
environment. To run the studio from a Python install instead:

.. code-block:: bash

   pip install "pyhydrogeophysx[desktop]"
   pyhydrogeophysx-studio

See :doc:`agents/desktop_studio` for the full usage guide.

Verification
------------

.. code-block:: python

   import PyHydroGeophysX as phg
   print("PyHydroGeophysX version:", phg.__version__)


Verify GPU time-lapse compatibility
-------------------------------------

Use the same Python interpreter as Studio::

   python -m PyHydroGeophysX.inversion.adtlert_diagnostics --report gpu-check.json

The command checks CUDA runtime availability, a single-survey GPU inversion,
and a two-iteration windowed GPU inversion in separate processes. The normal
line-search configuration remains enabled. Each stage has a 120-second timeout;
use ``--timeout`` to change it. Exit code 0 means all three passed. Inspect the
JSON report for individual results, commands, complete logs, exit codes,
package versions and interpreter/source paths. A small synthetic test does
not establish convergence for every field survey.

Studio runs these checks when ADTLERT is selected and displays single-survey
and time-lapse availability separately. A GPU mode waits for its own successful
check; switch to PyHydro for CPU operation or reselect ADTLERT to rerun checks.
Neither GPU detection nor the Studio UI self-test proves time-lapse compatibility.

.. _openmp-conflict:

Conflicting OpenMP runtimes on Windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Torch's Windows wheels bring Intel's OpenMP runtime
(``torch\lib\libiomp5md.dll``). MKL, the BLAS of NumPy, SciPy and SuiteSparse
from conda channels on Windows (not of the pip wheels ``environment.yml``
installs), threads with an OpenMP runtime of its own: LLVM's
(``Library\bin\libomp.dll``) from conda-forge, Intel's from Anaconda's defaults
channel. LLVM's and Torch's are two runtimes, and when both start in one
process the second aborts it with ``OMP: Error #15`` and exit code 3. An
ADTLERT run then stops at its first large matrix product, which small checks
never reach; the other way round, Torch fails to import and ADTLERT looks
unavailable. Two copies of Intel's runtime may be one, as Windows can give the
second import the module already loaded under that name, or two. This is a
software-runtime issue, not specific to Intel CPUs.

PyHydroGeophysX avoids it. On Windows, with ADTLERT installed and MKL in the
environment, importing the package sets ``MKL_THREADING_LAYER=TBB`` once it has
checked that this MKL's TBB layer loads, so MKL stays multithreaded and starts
no OpenMP runtime; a value you set yourself is kept. Where the TBB layer does
not load, nothing is set and CPU work keeps MKL's threads. The Studio and every
process it starts import PyHydroGeophysX first. MKL settles its threading when
NumPy is imported, so a script that imports NumPy before PyHydroGeophysX is too
late for it. Before ADTLERT loads Torch it checks for a second runtime: LLVM's
is a conflict, and with Intel's a short separate process run in the same order
tells whether the two abort. On a conflict ADTLERT falls back to the PyHydro
engine with a message naming it and the setting that removes it. To set it for
a conda environment::

   conda env config vars set MKL_THREADING_LAYER=TBB

then activate the environment again; use ``SEQUENTIAL`` where the message says
this MKL has no TBB layer that loads (MKL then runs on one thread). The runtime
check starts the CPU thread pools after loading Torch, so a remaining conflict
fails the check rather than a run. Keep the diagnostic report and verify the CPU
path separately if the GPU time-lapse check fails. Do not set
``KMP_DUPLICATE_LIB_OK``, remove DLLs, or disable line search to turn a failing
installation check into a pass.

After all required checks pass, save ``python -m pip freeze`` and, when using
Conda, ``conda env export``. Record the GPU/driver and package source commit as
well. Recheck after dependency changes. The repository's ``environment.yml``
is a starting configuration, not a universal validated GPU lockfile.

For editable installs, the source checkout and environment's launcher normally
live in different directories. Verify the actual imported checkout before
updating; do not create another checkout merely because these paths differ::

   python -c "import sys, PyHydroGeophysX; print(sys.executable); print(PyHydroGeophysX.__file__)"
