[![tests](https://github.com/geohang/PyHydroGeophysX/actions/workflows/tests.yml/badge.svg)](https://github.com/geohang/PyHydroGeophysX/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17025139.svg)](https://doi.org/10.5281/zenodo.17025139)

<div align="center">
  <img src="https://raw.githubusercontent.com/geohang/PyHydroGeophysX/main/logo.png" alt="PyHydroGeophysX Logo" width="400">
</div>

# PyHydroGeophysX

A Python package for integrating hydrological model outputs (MODFLOW, ParFlow) with geophysical forward modeling and inversion — ERT, SRT, TDEM, FDEM, MT, GPR, gravity and magnetics — for watershed monitoring and critical zone science. Includes a multi-agent AI system for automated geophysical workflows.

<div align="center">
  <img src="https://raw.githubusercontent.com/geohang/PyHydroGeophysX/main/frame.png" alt="HydroGeophysX Framework" width="600">
</div>

**Links:** [Documentation](https://geohang.github.io/PyHydroGeophysX/) · [Examples gallery](https://geohang.github.io/PyHydroGeophysX/auto_examples/index.html) · [Live demo app](https://pyhydrogeophysx.streamlit.app/) · [Issues](https://github.com/geohang/PyHydroGeophysX/issues)

---

## Features

- **Hydrological model integration** — load MODFLOW, ParFlow, ATS and PFLOTRAN outputs, and write interpreted results back as MODFLOW 6 or ParFlow input
- **Forward modeling** — 2D/3D ERT, SRT, TDEM, FDEM, gravity and magnetics synthetic data, with 3D ERT meshes from E4D mesh configurations
- **Inversion** — single-time, time-lapse, windowed and structure-constrained ERT and SRT; TDEM/FDEM soundings and laterally constrained lines; 3D gravity and magnetics; joint ERT+SRT, FDEM+TDEM and gravity+magnetics
- **ERT engines** — the built-in engine, the optional GPU engine ADTLERT ([Yang et al. 2026](https://arxiv.org/abs/2608.14661); 2.5D profiles and 3D tetrahedral meshes), and the external E4D, R2 and R3t ([where they run](https://geohang.github.io/PyHydroGeophysX/methods/ert.html#ert-e4d)); a-priori resistivity zones work with every engine
- **ERT data processing** — field data QC, reciprocal errors, temperature correction, export, and ResIPy integration
- **Magnetotellurics (MT/AMT)** — time-series processing, Occam 1D with TEM static-shift correction, 2D inversion on SimPEG
- **Ground-penetrating radar (GPR)** — read the common GPR file formats, clean up and migrate a line, fit the radar velocity and show the line in depth ([GPR guide](https://geohang.github.io/PyHydroGeophysX/methods/gpr.html))
- **Petrophysics and uncertainty** — water content ↔ resistivity (Waxman-Smits/Archie) and seismic velocity (Hertz-Mindlin, DEM); Monte Carlo uncertainty; [pore-fluid properties](https://geohang.github.io/PyHydroGeophysX/methods/petrophysics.html#petrophysics-fluid-properties)
- **Multi-agent AI system** — automated workflows via GPT, Gemini, or Claude APIs
- **GPU acceleration** — optional CuPy/CUDA support for large-scale inversions

---

## Installation

### Recommended — conda

conda provides Python, and pip installs the rest with PyGIMLi's compiled core ([details, and older Macs](https://geohang.github.io/PyHydroGeophysX/installation.html#conda-environment)):

```bash
conda env create -f environment.yml
conda activate pyhydrogeophysx
pip install -e ".[geophysics]"
```

### From PyPI

```bash
pip install pyhydrogeophysx                  # core: petrophysics, model I/O, solvers, GPR
pip install "pyhydrogeophysx[geophysics]"    # + ERT, SRT, EM, MT and gravity/magnetics modeling and inversion
pip install "pyhydrogeophysx[all]"           # every extra except adtlert, ert and mcp
```

If pip finds no PyGIMLi build for your system (older and Intel Macs), install it from the gimli conda channel first ([how](https://geohang.github.io/PyHydroGeophysX/installation.html#conda-environment)), then add the extras.

### From source

The example scripts, notebooks, their data in `examples/data/` and the Streamlit apps come only with the repository, not the pip package:

```bash
git clone https://github.com/geohang/PyHydroGeophysX.git
cd PyHydroGeophysX
pip install -e ".[geophysics]"
```

### With a coding agent (Claude Code, Codex)

Three things trip installs up. Mixing pip and conda leaves two builds of NumPy,
VTK or Qt on the path. A later pip install can quietly swap NumPy under PyGIMLi:
`pip install resipy` does this. And a CPU-only Torch wheel installs without
complaint, so the GPU engine then quietly falls back to the CPU.

Paste the block below into Claude Code or Codex. It builds a new environment from
`environment.yml`, dry-runs every later pip install, and runs a small example
before reporting success.

```text
Help me install PyHydroGeophysX and verify it on this computer.
Repository: https://github.com/geohang/PyHydroGeophysX
Official instructions: https://geohang.github.io/PyHydroGeophysX/installation.html
Desktop guide: https://geohang.github.io/PyHydroGeophysX/agents/desktop_studio.html

1. Inspect my OS, CPU, NVIDIA GPU and driver (if any), environment managers,
   and any existing PyHydroGeophysX checkout or environment. Ask whether I
   want Desktop Studio, Python workflows, or both; which methods I need;
   whether I want the GPU engine ADTLERT (NVIDIA GPU, Python 3.11+); and
   whether I want ResIPy for more ERT instrument formats (GPL-3.0).
   Show the plan before changing anything.

2. Install into a new environment. Do not use base, and do not reuse or
   repair an existing environment unless I ask; one made from an older
   environment.yml (PyGIMLi from the gimli conda channel) is best replaced.
   With conda, use the repository's environment.yml. It gives Python 3.12
   and installs NumPy 2 and PyGIMLi with its compiled core (pgcore) from pip:
     git clone https://github.com/geohang/PyHydroGeophysX.git
     cd PyHydroGeophysX
     conda env create -f environment.yml
     conda activate pyhydrogeophysx
   Clone into a new folder; never overwrite an existing checkout. Without
   git, download the repository ZIP and unpack it into a new folder. If an
   environment called pyhydrogeophysx exists, ask me for another name
   (conda env create -n <name> -f environment.yml). On Windows, do not
   install PyGIMLi from the gimli channel: that build needs NumPy 1.26. If
   pip finds no pgcore wheel (macOS before 26, Intel Macs), use the gimli
   channel recipe on the installation page. Without conda, make a Python 3.12
   venv and pip install the packages environment.yml lists. Run every later
   command with this environment's interpreter (python -m pip ...).

3. Record the versions the rest of the install must keep:
     python -c "import numpy, pygimli; print(numpy.__version__, pygimli.__version__)"
   Run each later pip install with --dry-run first. If it would remove or
   replace numpy, pygimli or pgcore (or torch, once installed), stop and
   show me instead of installing. Do not mix conda and pip copies of NumPy,
   Qt or VTK in one environment.

4. Install PyHydroGeophysX from the checkout with the extras I need:
     python -m pip install -e ".[geophysics]"                      workflows
     python -m pip install -e ".[geophysics,desktop,desktop-3d]"   + Studio
   Add other extras from the installation page only if I need them. Record:
     python -c "import sys, PyHydroGeophysX; print(sys.executable); print(PyHydroGeophysX.__file__)"
   For an update, use the checkout this interpreter already imports (git
   pull, then the same pip command); do not make another clone unless I ask.

5. ResIPy, only if I asked for it. ResIPy 3.6 asks pip for numpy<2, so
   "pip install resipy" would downgrade NumPy under PyGIMLi, and the [ert]
   extra settles for the older ResIPy 3.5. ResIPy 3.6 runs with NumPy 2 but
   not with pandas 3, so install it without its dependencies:
     python -m pip install resipy==3.6.6 --no-deps
     python -m pip install requests psutil chardet "pandas>=2.2,<3"
     python -c "from resipy import Project; print('ResIPy OK')"
   pip then prints an ERROR line saying resipy requires numpy<2.0.0, and
   pip check repeats it. That is expected, not a failed install.

6. GPU engine ADTLERT, only if I asked for it and have an NVIDIA GPU.
   Install a CUDA build of Torch first, chosen for my GPU and driver. Read
   the GPU's compute capability:
     nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
   Torch's cu128 and later builds need compute capability 7.5 or newer
   (Turing, RTX 20 series onward). Older GPUs (5.0 to 7.0: Maxwell, Pascal,
   Volta, such as a Quadro P5000) need cu126, which in turn does not cover
   Blackwell (RTX 50 series). Install that build, then the extra:
     python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
     python -m pip install -e ".[adtlert]"
     python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); print((torch.ones(4, device='cuda') * 2).sum().item())"
   with cu126 in the index URL for an older GPU. The version must carry +cu,
   and the last line must print 8.0 with no warning that the GPU is not
   compatible: a CPU-only Torch installs without complaint, and a Torch
   built for other GPUs still reports CUDA as available. To replace a CUDA
   Torch that is already installed, name the build in full, for example
   "torch==2.11.0+cu126", or pip keeps the old one. nvidia-smi reports what
   the driver supports, not an installed toolkit. Never install competing
   CuPy variants. Then run the three
   isolated checks (runtime, single survey, time-lapse) and let them finish:
     python -m PyHydroGeophysX.inversion.adtlert_diagnostics --report gpu-check.json
   Report each stage's exit code and result, and keep gpu-check.json on a
   failure. CUDA availability or a passing single survey does not verify
   time-lapse. If a run reports "OMP: Error #15", follow the installation
   page's section on conflicting OpenMP runtimes. Never set
   KMP_DUPLICATE_LIB_OK, delete or rename DLLs, disable line search or patch
   NumPy to make a check pass. Report an unsupported GPU and offer the CPU
   engine.

7. Verify, in a new test folder:
   - the versions recorded in step 3 are unchanged;
   - the CPU quick start in the README (line2.dat, max_iterations=4) prints
     engine pyhydro and a finite chi2; with ADTLERT, the GPU quick start
     (e4d.ohm) prints adtlert -> adtlert. Report a fallback as a fallback;
   - for Desktop Studio, python -m PyHydroGeophysX.qt_apps.launcher --self-test
     passes; then launch it with pyhydrogeophysx-studio and give me the
     exact commands to reopen it (activate the environment, then
     pyhydrogeophysx-studio);
   - with ResIPy, the Studio's ERT page shows "ResIPy ready".
   After the checks pass, save python -m pip freeze and conda env export.
   They record this machine; they are not a lockfile for others.

8. AQUAH, the Studio's AI assistant: keep provider, model and API key
   settings in the assistant panel on the right. The OpenAI default is
   gpt-5.6-luna with medium reasoning. Folder classification sends filenames
   and short previews to that provider; report whether a real API call was
   verified or only offline tests passed. RAG uses local reference text. If
   I ask for MCP, install the mcp extra and test the stdio server's
   list_workflows tool; leave recipe execution off unless I ask for
   --allow-run. Never claim that a generic DEM/XYZ file was used by an
   inversion because the classifier recognized it.

Do not delete environments, overwrite projects, accept third-party Terms of
Service on my behalf, or change source code during installation unless I ask
for a code fix. If a step needs my action, explain what to do. Do not
reinstall the same package combination repeatedly, and do not report success
while a required check is failing.
```

### Optional extras

| Extra | Packages installed |
|---|---|
| `geophysics` | pygimli, simpeg, pymatsolver, flopy, pftools, threadpoolctl, numba |
| `ert` | resipy (reads more ERT instrument formats; GPL-3.0, so it is a separate choice). With NumPy 2, install it [without its dependencies](https://geohang.github.io/PyHydroGeophysX/installation.html#install-resipy) instead |
| `hydrology` | h5py (the ATS and PFLOTRAN output readers) |
| `adtlert` | adtlert (Torch, cuDSS, NVRTC) and pygimli (Python 3.11+; Linux recommended) |
| `desktop` | PySide6, pyqtgraph, qtawesome, pyproj, psutil, pypdf, numpy, pandas |
| `desktop-3d` | pyvista, pyvistaqt, vtk (the 3D viewers; without it the studio shows an install message there) |
| `agents` | openai, google-genai, anthropic |
| `mcp` | mcp (the `pyhydrogeophysx-mcp` server for other MCP clients) |
| `climate` | pandas, requests |
| `webapp` | streamlit, plotly, streamlit-plotly-events, pyarrow |
| `seismic-raw` | obspy |
| `gpu` | cupy-cuda12x with CUDA Toolkit components |
| `docs` | sphinx, sphinx-gallery, sphinx_rtd_theme |
| `dev` | pytest, pytest-cov, black, flake8 |
| `all` | every group above except `adtlert`, `ert` and `mcp`, which stay opt-in |

### Optional engines

These are set up separately:

- **ADTLERT (GPU)** — `pip install "pyhydrogeophysx[adtlert]"` (on Windows, install a CUDA-enabled Torch wheel first; GPUs older than Turing, such as Pascal cards, need [its cu126 build](https://geohang.github.io/PyHydroGeophysX/installation.html#adtlert-older-gpus)). Before using field data, run `python -m PyHydroGeophysX.inversion.adtlert_diagnostics --report gpu-check.json`; see the [GPU setup and checks](https://geohang.github.io/PyHydroGeophysX/installation.html#install-the-optional-adtlert-ert-backend).
- **E4D, R2 and R3t** — external programs, not installed with the package: E4D runs on Linux (on Windows inside WSL 2), R2/R3t natively on Windows and through Wine elsewhere. See [where they run and how to call them](https://geohang.github.io/PyHydroGeophysX/methods/ert.html#ert-e4d).
- **TetGen** — `pip install tetgen` for 3D meshes from E4D mesh configurations. It is AGPL-licensed, so it is not installed with the package; without it, Gmsh stands in.

---

## Quick start

One field line, 936 measurements, roughly 10 seconds on a laptop CPU:

```bash
curl -L -o line2.dat https://raw.githubusercontent.com/geohang/PyHydroGeophysX/main/examples/data/ERT/Bert/fielddataline2.dat
```

```python
from PyHydroGeophysX.inversion.ert_inversion import run_ert_manager_inversion

result = run_ert_manager_inversion("line2.dat", "out_cpu", max_iterations=4)
print(result["engine"], result["chi2"])      # pyhydro, chi2 near 0.31
```

`out_cpu/` then holds the resistivity model (`.npy`, `.bms`, `.vtk`) and the coverage and forward-response arrays.

To check that ADTLERT really runs on the GPU, ask for it and compare what you requested with what ran:

```bash
curl -L -o e4d.ohm https://raw.githubusercontent.com/geohang/PyHydroGeophysX/main/examples/data/ERT/E4D/2021-10-08_1400.ohm
```

```python
result = run_ert_manager_inversion("e4d.ohm", "out_gpu", max_iterations=4, engine="adtlert")
print(result["engine_requested"], "->", result["engine"])   # adtlert -> adtlert
```

`adtlert -> pyhydro` means it fell back, normally because Torch is a CPU-only wheel or cuDSS or NVRTC is missing. `line2.dat` works for this check too: its remote (pole) electrodes run on ADTLERT. A 3D survey runs on ADTLERT's 3D forward, on its generated mesh or an imported tetrahedral one (`mesh_file=`).

---

## Running the apps

**Desktop studio (Qt):**

```bash
pip install "pyhydrogeophysx[desktop,desktop-3d]"
pyhydrogeophysx-studio        # or: python -m PyHydroGeophysX.qt_apps.launcher
```

Prebuilt Windows/macOS bundles need no Python environment: [GitHub Releases](https://github.com/geohang/PyHydroGeophysX/releases/latest). From a source checkout, `examples\start_studio.bat` (Windows) or `examples/start_studio.sh` (macOS, Linux) opens the studio with a double-click. Guide: [Desktop Studio](https://geohang.github.io/PyHydroGeophysX/agents/desktop_studio.html).

The **AQUAH** assistant on the right of the studio is its single AI entry point: **Step-by-step assistance** to review each action, or **Auto to report** to run a whole analysis goal and write the report (OpenAI and Claude; API charges may apply). It sorts a data folder into roles, cites local references, and can serve the workflows to other MCP clients. Guide: [Agent Workflow](https://geohang.github.io/PyHydroGeophysX/agents/agent_workbench.html).

**Web app (Streamlit)** — the [hosted app](https://pyhydrogeophysx.streamlit.app/), or locally from a source checkout:

```bash
streamlit run examples/app_geophysics_workflow.py
```

On Windows, `PyHydroGeophysX\start_webapp.bat` does the same from a double-click (`start_webapp.sh` on macOS and Linux). Guide: [Web app](https://geohang.github.io/PyHydroGeophysX/agents/webapp.html).

---

## Package Structure

```
PyHydroGeophysX/
├── core/               # Interpolation, 2D/3D mesh utilities
├── model_output/       # MODFLOW, ParFlow, ATS and PFLOTRAN output interfaces
├── model_input/        # Interpreted results written back as MODFLOW 6 / ParFlow input
├── data_processing/    # Field data readers and QC: ERT, seismic, TEM, gravity/magnetics, boreholes
│   ├── mt/             #   magnetotellurics: time series, impedances, 1D and 2D inversion
│   └── gpr.py          #   GPR: readers, processing, migration, synthetic lines
├── petrophysics/       # Resistivity, velocity and pore-fluid models
├── forward/            # ERT (2D/3D), SRT, TDEM, FDEM, gravity and magnetics forward modeling
├── inversion/          # ERT (with E4D, R2/R3t, ADTLERT), SRT, TDEM/FDEM, gravity/magnetics; joint, time-lapse
├── analysis/           # Sensitivity, resolution, depth of investigation
├── uncertainty/        # Posterior uncertainty, propagated to water content
├── assimilation/       # EnKF and ES-MDA updates of model states
├── solvers/            # CGLS, LSQR, RRLS linear solvers (optional GPU)
├── Hydro_modular/      # Hydro-to-geophysics conversion utilities
├── Geophy_modular/     # Geophysics-to-hydrology and structure integration
├── visualization/      # Sections, maps, animations, VTK export
├── workflows/          # Workflow recipes, CLI and Python code generation
├── agents/             # Multi-agent AI orchestration (AQUAH)
└── qt_apps/            # Desktop studio
```

MT and GPR each sit in one place under `data_processing/`, from reading the files to the final section; the other methods keep forward modeling in `forward/` and inversion in `inversion/`.

---

## Examples

The examples sit under `examples/`, each scientific one as a paired `.ipynb` notebook and `.py` script; the agent examples are notebooks only. Data is in `examples/data/`, outputs go to `examples/results/`.

| Example | Description |
|---|---|
| `Ex_model_output` | MODFLOW/ParFlow output loading |
| `Ex_MODFLOW_geophysics_feedback` | Interpreted regolith and bedrock depths fed into a MODFLOW 6 model, compared with uniform layers |
| `Ex_ERT_workflow` | End-to-end ERT forward + inversion |
| `Ex_ERT_single_inversion` | One ERT survey, no time-lapse: load, QC and invert |
| `Ex_Time_lapse_measurement` | Synthetic time-lapse ERT schedules |
| `Ex_TL_inversion` | Time-lapse ERT inversion |
| `Ex_TL_inversion_memory` | Memory-optimized versus standard time-lapse ERT inversion |
| `Ex_Structure_resinv` | Structure-constrained resistivity inversion |
| `Ex_structure_TLresinv` | Structure-constrained time-lapse inversion |
| `EX_SRT_forward` | SRT forward modeling |
| `Ex_SRT_inv` | SRT inversion (PyGIMLi + packaged `SRTInversion`) |
| `Ex_joint_inversion` | Joint ERT+SRT inversion (direct and geostatistical cross-gradient coupling) |
| `Ex_3D_ERT_forward` | 3D ERT forward with MODFLOW integration |
| `Ex_TDEM_workflow` | TDEM forward + inversion (SimPEG) |
| `Ex_FDEM_workflow` | FDEM forward + inversion (SimPEG) |
| `Ex_TEM_LMHM_LCI` | Low- and high-moment TEM fitted together along a line with lateral constraints, checked against the true model |
| `Ex_EM_line_section` | Airborne TEM line: response calibrated to a reference resistivity, then a section stitched from 1D inversions |
| `Ex_gravity_magnetics_inversion` | Gravity and magnetic field data: regional-residual separation, body responses, 3D inversion |
| `Ex_MT_workflow` | Magnetotellurics over the MODFLOW model: time-series processing, static shift fixed by TEM, water content, a 2D profile, and a USMTArray site |
| `Ex_GPR_workflow` | GPR line simulated over the MODFLOW model: processing, time zero and velocity checked against the CRIM permittivity, depth and elevation sections |
| `Ex_hydro_to_multigeophys` | Hydro → petrophysics → multi-method forward |
| `Ex_MC_Hydro` | Monte Carlo uncertainty quantification |
| `Ex_sensitivity_analysis` | Sensitivity, resolution and depth of investigation of an ERT survey over the MODFLOW model |
| `Ex_ensemble_assimilation` | EnKF and ES-MDA updates of MODFLOW water content with an ERT survey |
| `Ex_posterior_uncertainty` | Posterior ERT uncertainty propagated to water content, checked against MODFLOW |
| `Ex_multi_agent_workflow` | Automated multi-agent ERT+seismic workflow |
| `Ex_Unified_Workflow_ex1`–`ex3` | Agent workflows from a plain-language request: one ERT survey, time-lapse ERT with climate data, seismic-constrained ERT |

Three examples read another example's output: run `EX_SRT_forward` before
`Ex_SRT_inv`, `Ex_Structure_resinv` before `Ex_structure_TLresinv`, and both of
those before `Ex_MC_Hydro`. Run times and memory for the heavy examples are
listed in the [examples gallery](https://geohang.github.io/PyHydroGeophysX/auto_examples/index.html).

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Standard fork → feature branch → PR workflow.

---

## Acknowledgments

We gratefully acknowledge **Craig Ulrich** (Lawrence Berkeley National Laboratory)
for valuable feedback and continued support during the development of
PyHydroGeophysX.

---

## Citation

If you use PyHydroGeophysX, please cite:

```bibtex
@article{chen2026pyhydrogeophysx,
  author  = {Chen, Hang and Niu, Qifei and Wu, Yuxin},
  title   = {PyHydroGeophysX: An Extensible Open-Source Platform for Integrating
             Hydrological Models with Geophysical Measurements},
  journal = {SoftwareX},
  volume  = {34},
  pages   = {102710},
  year    = {2026},
  doi     = {10.1016/j.softx.2026.102710},
  url     = {https://github.com/geohang/PyHydroGeophysX}
}
```

```bibtex
@article{chen2026agentworkflow,
  author  = {Chen, Hang},
  title   = {A Generalizable Automated Geophysical Agent Workflow for
             Accessible Subsurface Hydrology Analysis},
  journal = {Big Data and Earth System},
  pages   = {100042},
  year    = {2026}
}
```

Please also cite the underlying libraries you use (click to expand):

<details>
<summary><b>Differentiable time-lapse ERT (ADTLERT)</b></summary>

```bibtex
@article{yang2026adtlert,
  author  = {Yang, Pu and Fang, Zhengyang and Liu, Yuxin and Su, Xuan and
             Feng, Deshan and Chen, Hang},
  title   = {An automatic-differentiation framework for time-lapse electrical
             resistivity tomography inversion of hydrologic dynamics},
  journal = {arXiv preprint arXiv:2608.14661},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.14661}
}
```

</details>

<details>
<summary><b>ERT data processing (ResIPy)</b></summary>

```bibtex
@article{blanchy2020resipy,
  title   = {ResIPy, an intuitive open source software for complex geoelectrical inversion/modeling},
  author  = {Blanchy, Guillaume and Saneiyan, Sina and Boyd, Jimmy and McLachlan, Paul and Binley, Andrew},
  journal = {Computers \& Geosciences},
  volume  = {137},
  pages   = {104423},
  year    = {2020},
  doi     = {10.1016/j.cageo.2020.104423}
}
```

</details>

<details>
<summary><b>R2 and R3t inversions (the <code>r2</code> and <code>r3t</code> engines) and their difference inversion for time-lapse series</b></summary>

```bibtex
@book{binley2020resistivity,
  author    = {Binley, Andrew and Slater, Lee},
  title     = {Resistivity and Induced Polarization: Theory and Applications to
               the Near-Surface Earth},
  publisher = {Cambridge University Press},
  year      = {2020},
  doi       = {10.1017/9781108685955}
}

@incollection{binley2015tools,
  author    = {Binley, A.},
  title     = {Tools and Techniques: Electrical Methods},
  booktitle = {Treatise on Geophysics},
  edition   = {2},
  publisher = {Elsevier},
  pages     = {233--259},
  year      = {2015},
  doi       = {10.1016/B978-0-444-53802-4.00192-5}
}

@incollection{binley2005dc,
  author    = {Binley, Andrew and Kemna, Andreas},
  title     = {{DC} Resistivity and Induced Polarization Methods},
  booktitle = {Hydrogeophysics},
  series    = {Water Science and Technology Library},
  publisher = {Springer},
  pages     = {129--156},
  year      = {2005},
  doi       = {10.1007/1-4020-3102-5_5}
}


```

</details>

<details>
<summary><b>E4D inversions (the <code>e4d</code> engine) and 3D meshes from E4D configurations (E4D, TetGen)</b></summary>

```bibtex
@article{johnson2010e4d,
  author  = {Johnson, Timothy C. and Versteeg, Roelof J. and Ward, Andy and
             Day-Lewis, Frederick D. and Revil, Andr{\'e}},
  title   = {Improved hydrogeophysical characterization and monitoring through
             parallel modeling and inversion of time-domain resistivity and
             induced-polarization data},
  journal = {Geophysics},
  volume  = {75},
  number  = {4},
  pages   = {WA27--WA41},
  year    = {2010},
  doi     = {10.1190/1.3475513}
}

@manual{johnson2020e4duserguide,
  author       = {Johnson, T. C. and Robinson, J. R. and White, S. K. and
                  Zue, Y. and Jaysaval, P.},
  title        = {{E4D} User Guide},
  organization = {Pacific Northwest National Laboratory},
  year         = {2020},
  url          = {https://e4d-userguide.pnnl.gov}
}


```

</details>

<details>
<summary><b>Geophysical modeling (PyGIMLi)</b></summary>

```bibtex
@article{rucker2017pygimli,
  title   = {pyGIMLi: An open-source library for modelling and inversion in geophysics},
  author  = {R{\"u}cker, Carsten and G{\"u}nther, Thomas and Wagner, Florian M},
  journal = {Computers \& Geosciences},
  volume  = {109},
  pages   = {106--123},
  year    = {2017},
  doi     = {10.1016/j.cageo.2017.07.011}
}
```

</details>

<details>
<summary><b>EM, MT 2D and gravity/magnetics modeling (SimPEG)</b></summary>

```bibtex
@article{cockett2015simpeg,
  title   = {SimPEG: An open source framework for simulation and gradient based parameter estimation in geophysical applications},
  author  = {Cockett, Rowan and Kang, Seogi and Heagy, Lindsey J and Pidlisecky, Adam and Oldenburg, Douglas W},
  journal = {Computers \& Geosciences},
  volume  = {85},
  pages   = {142--154},
  year    = {2015},
  doi     = {10.1016/j.cageo.2015.09.015}
}
```

</details>

<details>
<summary><b>Hydrological modeling (FloPy / MODFLOW)</b></summary>

```bibtex
@article{bakker2016flopy,
  title   = {Scripting MODFLOW Model Development Using Python and FloPy},
  author  = {Bakker, Mark and Post, Vincent and Langevin, Christian D and Hughes, Joseph D and White, Jeremy T and Starn, J Jeffrey and Fienen, Michael N},
  journal = {Groundwater},
  volume  = {54},
  number  = {5},
  pages   = {733--739},
  year    = {2016},
  doi     = {10.1111/gwat.12413}
}

@misc{langevin2017modflow6,
  author       = {Langevin, Christian D. and Hughes, Joseph D. and Banta, Edward R. and
                  Provost, Alden M. and Niswonger, Richard G. and Panday, Sorab},
  title        = {{MODFLOW} 6 Modular Hydrologic Model},
  howpublished = {U.S. Geological Survey Software},
  year         = {2017},
  doi          = {10.5066/F76Q1VQV}
}

@techreport{langevin2017modflow6gwf,
  author      = {Langevin, Christian D. and Hughes, Joseph D. and Banta, Edward R. and
                 Niswonger, Richard G. and Panday, Sorab and Provost, Alden M.},
  title       = {Documentation for the {MODFLOW} 6 Groundwater Flow Model},
  institution = {U.S. Geological Survey},
  type        = {Techniques and Methods},
  number      = {6-A55},
  year        = {2017},
  doi         = {10.3133/tm6A55}
}
```

</details>

<details>
<summary><b>Hydrological modeling (ParFlow)</b></summary>

the four papers ParFlow asks users to cite.
Cite the release you ran as well; https://doi.org/10.5281/zenodo.4816884 resolves
to the latest one.

```bibtex
@article{ashby1996parflow,
  author  = {Ashby, Steven F. and Falgout, Robert D.},
  title   = {A Parallel Multigrid Preconditioned Conjugate Gradient Algorithm for
             Groundwater Flow Simulations},
  journal = {Nuclear Science and Engineering},
  volume  = {124},
  number  = {1},
  pages   = {145--159},
  year    = {1996},
  doi     = {10.13182/NSE96-A24230}
}

@article{jones2001parflow,
  author  = {Jones, Jim E. and Woodward, Carol S.},
  title   = {Newton--{Krylov}-multigrid solvers for large-scale, highly
             heterogeneous, variably saturated flow problems},
  journal = {Advances in Water Resources},
  volume  = {24},
  number  = {7},
  pages   = {763--774},
  year    = {2001},
  doi     = {10.1016/S0309-1708(00)00075-0}
}

@article{kollet2006parflow,
  author  = {Kollet, Stefan J. and Maxwell, Reed M.},
  title   = {Integrated surface--groundwater flow modeling: A free-surface overland
             flow boundary condition in a parallel groundwater flow model},
  journal = {Advances in Water Resources},
  volume  = {29},
  number  = {7},
  pages   = {945--958},
  year    = {2006},
  doi     = {10.1016/j.advwatres.2005.08.006}
}

@article{maxwell2013parflow,
  author  = {Maxwell, Reed M.},
  title   = {A terrain-following grid transform and preconditioner for parallel,
             large-scale, integrated hydrologic modeling},
  journal = {Advances in Water Resources},
  volume  = {53},
  pages   = {109--117},
  year    = {2013},
  doi     = {10.1016/j.advwatres.2012.10.001}
}
```

</details>

<details>
<summary><b>Hydrological modeling (ATS)</b></summary>

the code, as ATS asks in all works, and its
watershed-hydrology paper.

```bibtex
@misc{coon2020ats,
  author    = {Coon, E. T. and Berndt, M. and Jan, A. and Svyatsky, D. and
               Atchley, A. L. and Kikinzon, E. and Harp, D. R. and Manzini, G. and
               Shelef, E. and Lipnikov, K. and Garimella, R. and Xu, C. and
               Moulton, J. D. and Karra, S. and Painter, S. L. and Jafarov, E. and
               Molins, S.},
  title     = {Advanced Terrestrial Simulator},
  publisher = {U.S. Department of Energy},
  note      = {Version 1.0},
  year      = {2020},
  doi       = {10.11578/dc.20190911.1}
}

@article{coon2020coupling,
  author  = {Coon, Ethan T. and Moulton, J. David and Kikinzon, Evgeny and
             Berndt, Markus and Manzini, Gianmarco and Garimella, Rao and
             Lipnikov, Konstantin and Painter, Scott L.},
  title   = {Coupling surface flow and subsurface flow in complex soil structures
             using mimetic finite differences},
  journal = {Advances in Water Resources},
  volume  = {144},
  pages   = {103701},
  year    = {2020},
  doi     = {10.1016/j.advwatres.2020.103701}
}
```

</details>

<details>
<summary><b>Hydrological modeling (PFLOTRAN)</b></summary>

the three references PFLOTRAN asks users to cite.

```bibtex
@article{hammond2014pflotran,
  author  = {Hammond, Glenn E. and Lichtner, Peter C. and Mills, Richard T.},
  title   = {Evaluating the performance of parallel subsurface simulators: An
             illustrative example with {PFLOTRAN}},
  journal = {Water Resources Research},
  volume  = {50},
  number  = {1},
  pages   = {208--228},
  year    = {2014},
  doi     = {10.1002/2012WR013483}
}

@misc{pflotran-web-page,
  author = {Lichtner, Peter C. and Hammond, Glenn E. and Lu, Chuan and Karra, Satish
            and Bisht, Gautam and Andre, Benjamin and Mills, Richard T. and
            Kumar, Jitendra and Frederick, Jennifer M.},
  title  = {{PFLOTRAN} Web page},
  note   = {http://www.pflotran.org},
  year   = {2020}
}

@techreport{pflotran-user-ref,
  author = {Lichtner, Peter C. and Hammond, Glenn E. and Lu, Chuan and Karra, Satish
            and Bisht, Gautam and Andre, Benjamin and Mills, Richard T. and
            Kumar, Jitendra and Frederick, Jennifer M.},
  title  = {{PFLOTRAN} User Manual},
  note   = {http://documentation.pflotran.org},
  year   = {2020}
}
```

</details>

Papers behind individual methods (ERT reciprocal errors, laterally constrained EM inversion, MT processing and inversion, shallow seismic and GPR processing, petrophysics and pore fluids), and the Gmsh mesher, are listed with their BibTeX on the website's [citation page](https://geohang.github.io/PyHydroGeophysX/citation.html#method-references).

**Related geophysics-hydrology study:**

- Chen, H., Niu, Q., Mendieta, A., Bradford, J., & McNamara, J. (2023). Geophysics-informed hydrologic modeling of a mountain headwater catchment for studying hydrological partitioning in the critical zone. *Water Resources Research, 59*(12), e2023WR035280. https://doi.org/10.1029/2023WR035280
