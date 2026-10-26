# Changelog

Key changes to PyHydroGeophysX, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Before 1.0, minor releases may change the API.

## [Unreleased]

### Added

- **3D ERT:** surveys over an area and profiles on imported 3D meshes invert in 3D (in-house, PyGIMLi and ADTLERT engines, single surveys and time-lapse); the Studio builds 3D meshes from sensor files and shows 3D models.
- **ADTLERT:** 3D surveys on tetrahedral meshes, and pole-dipole and pole-pole surveys.
- **Uncertainty:** `regularized_posterior_std` gives an inversion's linearised posterior std; `interval_coverage` checks a mean +/- std against a known truth.
- **Assistants:** skills in the open Agent Skills format; Studio actions that set water-content layers and rock-physics values.
- **AQUAH weather comparison:** a request that relates the surveys to the weather gets a `compare_weather` step: precipitation, reference evapotranspiration and frost days between surveys, air temperature before each, set against the water content in a table, a figure and a report section, with rank correlations and the value each would need.
- **Examples and website:** `Ex_GPR_workflow`, and videos of AQUAH on field data.
- **Reports: Decisions for the geophysicist.** ERT and survey (TEM) reports open with a section, apart from the computed results, listing what the run cannot settle: an ERT inversion the quality assessment did not pass (its score, the threshold and the final chi-squared, with accepting or re-inverting left to the geophysicist), the uncertainty of the changes, cells where the petrophysical relation caps saturation at 1, the air temperature and the surveys after frost, and for TEM the gate rule, the depth of investigation and a test against independent data.

### Changed

- **Desktop Full builds:** pyGIMLi's core solves with rustsolve instead of SuiteSparse and is built without Triangle; 2-D meshes come from rustmesh. Every archive carries its build inventory, source notes and licences.
- **ADTLERT:** requires `adtlert>=0.3,<0.4`; CuPy and a separate cuDSS are no longer needed.
- **Water content:** single-survey runs carry the inversion's posterior in the +/-.
- **Agents:** an API key is used only when given (`api_key="env"` reads the environment). AQUAH states a confidence for each decision, reads files and documents as data, and asks before removals and exports.
- **Time-lapse ERT errors:** a series that mixes measured (reciprocal) and default errors is inverted with every error raised to at least the default, so one survey no longer outweighs the rest; the report's method section says so (`inversion_params['harmonize_errors']=False` keeps them as exported). The climate period now covers the 30 days before the first survey.
- **3D Mesh Builder:** field meshes reach past their domain through a coarse outer region, about halving the error on a layered ground.
- **README and citations:** the README keeps the essentials and the core package references; method papers moved to the website's citation page. The software paper is cited as published (SoftwareX 34, 102710).
- **Water-content changes:** each change from the baseline is given with the standard deviation of its paired Monte Carlo draws (one seed for every survey; `section_mean_draws.npy`, `petrophysics/water_content_change.csv`), and the report compares changes with it only and calls none resolved, since inversion, data and temperature errors are not quantified. The weather comparison flags surveys after a day below 0 °C and gives the temperature range.
- **TEM reports:** cells below the depth of investigation are drawn grey in the sections, and the report states the gate rule the reader applied.

### Fixed

- **3D ERT meshes:** imported meshes behaved as an insulating box, and Gmsh left each electrode twice.
- **ERT forward:** NaN, infinite or non-positive cells are refused; `ertforward` modelled the background as ln(resistivity).
- **Water content:** a saturated resistivity no longer gets a second surface conductivity; `WaterContentAgent` reads layers and named parameters as AQUAH does.
- **GPR:** migration keeps its amplitude late in the record and leaves no offset; band-pass runs before the time-zero cut.
- **AQUAH and Studio:** ranges written as min/max count as the user's; reports quote only the request; the ERT QC cap follows the run's model bounds.
- **Time-lapse reports:** weather retrieved but not compared is listed under Not Delivered instead of pointing to a correlation section that did not exist; the resistivity-change finding gives the range of the changes, not the first and last; an uncertainty figure counts when the request asks to see uncertainty. A non-JSON answer from Open-Meteo is reported as such, not as "no days".
- **AQUAH questions:** an option is no longer cut inside a word (a long one ends at a word with an ellipsis, and the recommended option is matched as written); the report records the option chosen in words, not its id; a helper script that broke a rule is described in one sentence instead of quoting its whole task. AQUAH is told that a run with nobody to answer takes the recommended option, so it no longer recommends waiting for values the user would send, and the water-content step tells it how given values are drawn (5%, 0.5% for rho_sat), so it no longer reads them as fixed.
- **Reports:** saturation capped at 1 is counted (`saturation_capped_share.npy`) instead of passing as water content; the uncertainty-figure caption no longer compares changes with a level's spread; links to files on the machine that ran the assistant are removed from its interpretation; a fusion the request did not ask for is no longer listed under Not Delivered; the robust-weighting limitation is left out when no gate was down-weighted.

## [0.5.0] - 2026-10-15

First release after 0.3.0; 0.4.0 was not published. These notes cover every change since 0.3.0.

### Added

- **MT/AMT:** instrument readers, robust remote-reference processing, isotropic and anisotropic 1D inversion, TEM static-shift correction, and 2D profile inversion.
- **GPR:** file readers, signal processing, migration, velocity fitting, and time/depth/elevation views in Studio and AQUAH workflows.
- **EM:** laterally constrained line inversion, joint FDEM/TDEM inversion, and TEMcompany, TEM2Go and tTEM readers.
- **ERT:** a-priori resistivity zones, imported meshes, mesh generation from E4D configurations, automatic regularization search, reciprocal pairing, averaging and error models, and BGS PRIME/RESIMGR support.
- **ERT engines:** external E4D, R2 and R3t engines, and optional ADTLERT GPU inversion.
- **Hydrology:** ATS and PFLOTRAN output readers.
- **Hydrogeophysics:** hydrological-model input export, joint gravity/magnetic inversion, resistivity temperature correction, and Monte Carlo water-content conversion.
- **Petrophysics:** pore-fluid properties, ionic and surface conductivity helpers, and configurable pressure and fluids for Hertz–Mindlin models.
- **AQUAH:** unified tool-driven runtime, model routing, local reference retrieval, live-panel capture, and request-aware reports.
- **Assistants:** plug-in support, Codex/Claude CLI access, OpenAI-compatible inference endpoints, reusable tool loops, and approved temporary scripts.
- **Studio:** integrated workflows, joint inversion, project maps, saved results, mesh previews, and process-isolated runs.
- **Run monitoring:** live progress, pause/resume, replay, cost tracking, processing records, and unsaved-run recovery.
- **Workflows:** versioned recipes, a CLI, optional MCP access, and reproducible Python scripts and notebooks.
- **Examples:** EM sections, gravity/magnetics, hydrological feedback, sensitivity, assimilation, and posterior uncertainty.

### Changed

- **Studio:** consistent ERT-style pages, contextual controls, pinned result actions, light/dark themes, plot navigation, colour limits, and selectable length units.
- **Studio responsiveness:** deferred numerical-engine imports, background EM checks, cached slice plots, batched logs, and no refresh of hidden quality/property panels.
- **AQUAH:** shared step-by-step and automatic workflows, adaptive routes, reuse of Studio results, and model-first request parsing.
- **Water content:** conversions always include uncertainty and identify uncalibrated parameter assumptions.
- **Solvers:** time-lapse ERT and seismic solvers use Cholesky by default; time-lapse ERT adds interval-weighted temporal regularization.
- **Inversion:** updated stopping rules, EM starting-model selection, regularization search, and ERT quality controls.
- **Performance:** faster MT/TEM processing and Studio navigation; lower memory use in ERT and faster joint ERT+SRT inversion.
- **ERT reading:** E4D, DAS-1 and BERT files load 3–7x faster with identical data (a 3.7k-reading E4D survey: about 300 → 40 ms), so a long time-lapse series spends seconds rather than minutes reading.
- **Package layout:** scientific pipelines moved out of the Qt package; optional dependency groups updated.
- **Climate data:** Open-Meteo ERA5 replaces Daymet.
- **Monte Carlo example:** `Ex_MC_Hydro` estimates porosity with the package's Monte Carlo and says where porosity has no solution and where the S = 1 assumption fails.
- **Documentation:** concise README and changelog, with README images that also show on PyPI; detailed methods, references and setup guidance on the documentation website.

### Upgrade notes

- **Python 3.10+ is required.**
- **Workbench becomes Studio:** use `pyhydrogeophysx-studio` and the renamed Studio classes and launch scripts.
- **Syscal and Protocol DC/IP files require optional ResIPy.**
- Legacy agent classes and structural-mesh helpers were removed; import errors or warnings identify replacements.
- Compatibility module paths and renamed MODFLOW reader arguments are deprecated for removal in 0.6.0.
- Corrected petrophysics, FDEM receiver ordering, temporal weighting, geometry and uncertainty calculations can change results from 0.3.0.

### Fixed

- **Hertz–Mindlin:** corrected the shear-modulus formula and unified legacy and class APIs; results from affected revisions change, while default parameters are retained.
- **Numerical operators:** corrected weighted cross-gradients, rotation invariance, gravity/magnetic broadcasting, and interpolation at large map coordinates.
- **Porosity from resistivity:** where surface conduction alone exceeds the measured conductivity, porosity is now NaN with a warning instead of the solver's starting guess (~0.05); the Monte Carlo leaves those draws out of the statistics and reports their share per cell. The conversion is now closed-form and about 60x faster on the Treeline example.
- **Uncertainty:** corrected resolution and posterior covariance calculations and ES-MDA inflation validation; supplied variances are preserved.
- **Coupling:** stabilized Gassmann endpoints, corrected hydro-profile geometry, hydro-to-geophysics outputs and seismic-to-water-content model selection, and flagged assumed MODFLOW porosity.
- **ERT:** corrected geometric factors and reciprocal errors; improved format validation, electrode geometry handling, time-lapse QC, and solver memory use.
- **ERT auto-detection:** a DAS-1 file is no longer read as a one-reading E4D survey, and trying a file with PyGIMLi no longer leaves `invalid.data` in the working folder.
- **MT:** corrected interference removal, burst processing, calibration, channel directions, saturated-data handling, error propagation, and inversion data selection.
- **Seismic and TEM:** corrected SEG-2 decoding, acquisition timing, shot geometry, picking, sounding signs, and failed-sounding reporting; SRT now honors requested solver settings.
- **Agent workflows:** corrected method selection, file classification, missing products, background-job failures, recovery, and reporting of the parameters actually used.
- **Projects and reports:** improved workflow reports, project portability, Unicode paths, run cleanup, and example reproducibility.
- **Documentation:** the website builds without its 67 long-standing Sphinx warnings: example-gallery text blocks, docstring formatting, duplicate API entries, and an ambiguous `mesh` link.

## [0.3.0] - 2026-07-09

- Desktop Workbench downloads for Windows and macOS, with light and full builds.
- Automatic documentation-site deployment.
