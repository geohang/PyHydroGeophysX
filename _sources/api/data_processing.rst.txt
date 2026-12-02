Data Processing Module
======================

The ``data_processing`` module provides tools for loading, quality control, and exporting geophysical field data.

ERT Data Agent
--------------

.. automodule:: PyHydroGeophysX.data_processing.ert_data_agent
   :members:
   :undoc-members:
   :show-inheritance:

Overview
~~~~~~~~

The ``ert_data_agent`` module provides a standardized interface for working with electrical resistivity tomography (ERT) field data. It reads data from multiple commercial instruments with its own readers, or with ResIPy when that optional dependency is installed, and provides quality control visualization and export functionality.

**Key Features:**

* Load ERT data from 14+ commercial instruments (E4D, Syscal, ABEM, Sting, ARES, etc.)
* Automatic coordinate reference system handling (local, projected, geographic)
* Quality control visualizations (histograms, pseudosections)
* Export to pyGIMLi/BERT format for inversion
* Support for time-lapse ERT surveys

Data Structures
~~~~~~~~~~~~~~~

LocalRef
^^^^^^^^

.. py:class:: LocalRef
   :no-index:

   Named tuple for local coordinate reference system parameters.

   :param origin_x: X-coordinate of profile origin in world coordinates (default: 0.0)
   :type origin_x: float
   :param origin_y: Y-coordinate of profile origin in world coordinates (default: 0.0)
   :type origin_y: float
   :param azimuth_deg: Profile azimuth in degrees clockwise from north (default: 0.0)
   :type azimuth_deg: float

Electrode
^^^^^^^^^

.. py:class:: Electrode
   :no-index:

   Dataclass representing a single electrode.

   :param id: Electrode identifier
   :type id: int
   :param x: X-coordinate
   :type x: float
   :param y: Y-coordinate (default: 0.0)
   :type y: float
   :param z: Z-coordinate/elevation (default: 0.0)
   :type z: float

Quadruplet
^^^^^^^^^^

.. py:class:: Quadruplet
   :no-index:

   Dataclass representing a 4-electrode measurement configuration.

   :param A: Current injection electrode A
   :type A: int
   :param B: Current injection electrode B
   :type B: int
   :param M: Potential measurement electrode M
   :type M: int
   :param N: Potential measurement electrode N
   :type N: int

Observation
^^^^^^^^^^^

.. py:class:: Observation
   :no-index:

   Dataclass representing a single ERT measurement.

   :param quad: 4-electrode configuration
   :type quad: Quadruplet
   :param app_res: Apparent resistivity in Ω·m (optional)
   :type app_res: float | None
   :param dV: Measured potential difference in V (optional)
   :type dV: float | None
   :param I: Injected current in A (optional)
   :type I: float | None
   :param resist: Measured resistance in Ω (optional)
   :type resist: float | None
   :param K: Geometric factor (optional)
   :type K: float | None
   :param err: Measurement error/uncertainty (optional)
   :type err: float | None
   :param valid: Validity flag (optional)
   :type valid: bool | None

StandardERT
^^^^^^^^^^^

.. py:class:: StandardERT
   :no-index:

   Dataclass representing a complete ERT survey dataset.

   :param crs: Coordinate reference system ('local' or 'EPSG:XXXX')
   :type crs: str
   :param instrument: Instrument the data were read as
   :type instrument: str
   :param electrodes: List of electrode positions
   :type electrodes: List[Electrode]
   :param observations: List of measurements
   :type observations: List[Observation]
   :param metadata: Additional survey metadata, including ``epsg`` and
      ``local_ref`` when they were given
   :type metadata: Dict[str, Any]

Functions
~~~~~~~~~

load_ert_resipy
^^^^^^^^^^^^^^^

.. py:function:: load_ert_resipy(project_dir: str, data_file: str, instrument: str, crs: str = "local", local_ref: LocalRef | None = None, epsg: int | None = None) -> StandardERT
   :no-index:

   Load ERT field data from multiple instruments: through ResIPy when it is
   installed, otherwise with this package's own readers.

   :param project_dir: Working directory (the ResIPy project folder when ResIPy is used)
   :type project_dir: str
   :param data_file: Path to ERT data file (relative or absolute)
   :type data_file: str
   :param instrument: Instrument type (see Supported Instruments below)
   :type instrument: str
   :param crs: Coordinate reference system ('local', 'EPSG:XXXX', or 'WGS84')
   :type crs: str
   :param local_ref: Local coordinate reference parameters (required if crs='local')
   :type local_ref: LocalRef | None
   :param epsg: EPSG code for projected coordinates (required if crs starts with 'EPSG:')
   :type epsg: int | None
   :return: Complete ERT dataset with electrodes, measurements, and metadata
   :rtype: StandardERT
   :raises NotImplementedError: If the format has no reader of its own and ResIPy is not installed
   :raises FileNotFoundError: If data_file does not exist
   :raises ValueError: If instrument type is not supported or CRS parameters are invalid

   **Supported Instruments:**
   
   * **Protocol DC** - Iris Instruments Protocol DC systems
   * **Syscal** - Iris Instruments Syscal systems
   * **Protocol IP** - Iris Instruments Protocol IP systems
   * **ResInv** - ResInv format files
   * **PRIME/RESIMGR** - Prime/Resimgr format
   * **Sting** - AGI Sting systems
   * **ABEM-Lund** - ABEM/Lund systems
   * **Lippmann** - Lippmann systems
   * **ARES** - GF Instruments ARES systems
   * **BERT** - pyGIMLi/BERT format files
   * **E4D** - E4D format (common in watershed monitoring)
   * **DAS-1** - DAS-1 systems
   * **Electra** - Electra systems
   * **Subsurface Insights** - Subsurface Insights monitoring systems
     (``results_processed_*.csv``); read by this package's own reader whether
     or not ResIPy is installed
   * **Custom** - Custom data formats
   * **Merged** - Merged datasets

   **Example:**

   .. code-block:: python

      from PyHydroGeophysX.data_processing.ert_data_agent import (
          load_ert_resipy, LocalRef
      )

      # Load E4D data in local coordinates
      ert = load_ert_resipy(
          project_dir="data/ERT/E4D",
          data_file="data/ERT/E4D/2021-10-08_1400.ohm",
          instrument="E4D",
          crs="local",
          local_ref=LocalRef(origin_x=0.0, origin_y=0.0, azimuth_deg=90.0)
      )

      # Load Syscal data in UTM coordinates
      ert = load_ert_resipy(
          project_dir="data/ERT/Syscal",
          data_file="data/ERT/Syscal/survey.txt",
          instrument="Syscal",
          crs="EPSG:32615",  # UTM Zone 15N
          epsg=32615
      )

   **Notes:**
   
   * Function handles Windows/OneDrive permission issues automatically
   * Supports Unix-style paths on Windows
   * Flexible column name detection (app/rhoa/Rho, resError/magErr)
   * Automatically converts between resistance and apparent resistivity

qc_and_visualize
^^^^^^^^^^^^^^^^

.. py:function:: qc_and_visualize(ert: StandardERT, outdir: str = "examples/results/ert") -> Dict[str, str]
   :no-index:

   Write quality-control plots and the dataset's standardized tables.

   :param ert: ERT dataset from load_ert_resipy
   :type ert: StandardERT
   :param outdir: Output directory for the plots and tables
   :type outdir: str
   :return: Dictionary mapping artifact types to file paths
   :rtype: Dict[str, str]

   **Generated Artifacts:**

   * ``electrodes.png``: Electrode positions along the line
   * ``rhoa_hist.png``: Histogram of log10 apparent resistivity values
   * ``observations.parquet``: One row per measurement (quadrupole, apparent
     resistivity, voltage, current, relative error). Parquet needs ``pyarrow``
     or ``fastparquet``; without either the table is written as
     ``observations.csv`` and returned under ``observations_csv``.
   * ``electrodes.csv``: Electrode coordinates
   * ``ert_standard.json``: The standardized dataset

   **Example:**

   .. code-block:: python

      from PyHydroGeophysX.data_processing.ert_data_agent import (
          load_ert_resipy, qc_and_visualize
      )

      ert = load_ert_resipy(
          project_dir="data/ERT/E4D",
          data_file="data/ERT/E4D/2021-10-08_1400.ohm",
          instrument="E4D"
      )

      artifacts = qc_and_visualize(ert, outdir="results/qc")
      print(f"Histogram: {artifacts['rhoa_hist_png']}")
      print(f"Standardized dataset: {artifacts['standard_json']}")

export_for_inversion
^^^^^^^^^^^^^^^^^^^^

.. py:function:: export_for_inversion(ert: StandardERT, outdir: str = "examples/results/ert", fmt: str = "pgimli", use_source_error: bool = False, export_strategy: str = "default", default_relative_error: float = 0.01, default_absolute_error: float = 0.001, default_rhoa_limits: tuple[float, float] = (0.1, 10000.0), default_reciprocal_percent: float = 10.0, default_fit_error_lin: bool = True) -> str
   :no-index:

   Export ERT dataset to format suitable for inversion codes.

   :param ert: ERT dataset from load_ert_resipy
   :type ert: StandardERT
   :param outdir: Output directory
   :type outdir: str
   :param fmt: Export format: 'pgimli' writes a pyGIMLi/BERT data file,
      'resipy' returns the ResIPy project directory
   :type fmt: str
   :param use_source_error: Use the errors stored in the source file
      (legacy export only)
   :type use_source_error: bool
   :param export_strategy: 'default' rebuilds the survey in ResIPy and uses
      reciprocal errors when the pairing is complete; 'legacy' uses the older
      full-dataset export
   :type export_strategy: str
   :param default_relative_error: Relative error of the error model
   :type default_relative_error: float
   :param default_absolute_error: Absolute error of the error model
   :type default_absolute_error: float
   :param default_rhoa_limits: Apparent-resistivity range kept in the export
   :type default_rhoa_limits: tuple[float, float]
   :param default_reciprocal_percent: Largest reciprocal error kept, in percent
   :type default_reciprocal_percent: float
   :param default_fit_error_lin: Fit a linear error model to the reciprocals
   :type default_fit_error_lin: bool
   :return: Path to the exported file, ``bert_data.dat`` in ``outdir``
      (``bert_data_legacy.dat`` for the legacy export)
   :rtype: str

   **Supported Formats:**
   
   * **pgimli/bert**: Unified data format for pyGIMLi/BERT inversion codes

   **File Structure (pyGIMLi/BERT):**
   
   .. code-block:: text

      112                                    # Number of electrodes
      # x y z                                # Electrode coordinate header
      0.0    0.0    3213.46                  # Electrode 1 coordinates
      3.0    0.0    3211.65                  # Electrode 2 coordinates
      ...
      237.0  0.0    3134.49                  # Electrode 112 coordinates
      3647                                   # Number of measurements
      # a b m n err i ip iperr k r rhoa u valid
      1  2  3  4  0.05  0.1  0  0  1.23  45.6  56.1  1  1
      ...

   **Columns in measurement data:**
   
   * **a**: Current injection electrode A (1-indexed)
   * **b**: Current injection electrode B (1-indexed)
   * **m**: Potential measurement electrode M (1-indexed)
   * **n**: Potential measurement electrode N (1-indexed)
   * **err**: Relative error (default: 0.05 = 5%)
   * **i**: Injected current in A
   * **ip**: Induced polarization (0 for DC-only)
   * **iperr**: IP error (0 for DC-only)
   * **k**: Geometric factor
   * **r**: Measured resistance in Ω
   * **rhoa**: Apparent resistivity in Ω·m
   * **u**: Voltage/potential difference in V
   * **valid**: Validity flag (1=valid, 0=invalid)

   **Example:**

   .. code-block:: python

      from PyHydroGeophysX.data_processing.ert_data_agent import (
          load_ert_resipy, export_for_inversion
      )

      ert = load_ert_resipy(
          project_dir="data/ERT/E4D",
          data_file="data/ERT/E4D/2021-10-08_1400.ohm",
          instrument="E4D"
      )

      # Export to pyGIMLi format; the file is results/inversion/bert_data.dat
      bert_path = export_for_inversion(
          ert,
          outdir="results/inversion",
          fmt="pgimli",
      )
      print(f"Exported to: {bert_path}")

Workflow Example
~~~~~~~~~~~~~~~~

Complete workflow from field data to inversion-ready format:

.. code-block:: python

   from PyHydroGeophysX.data_processing.ert_data_agent import (
       load_ert_resipy, qc_and_visualize, export_for_inversion, LocalRef
   )

   # 1. Load field data
   ert = load_ert_resipy(
       project_dir="data/ERT/E4D",
       data_file="data/ERT/E4D/2021-10-08_1400.ohm",
       instrument="E4D",
       crs="local",
       local_ref=LocalRef(origin_x=0.0, origin_y=0.0, azimuth_deg=90.0)
   )

   # 2. Quality control
   artifacts = qc_and_visualize(ert, outdir="results/qc")
   print(f"Generated QC plots: {artifacts}")

   # 3. Export for inversion
   bert_path = export_for_inversion(
       ert,
       outdir="results/inversion",
       fmt="pgimli"
   )
   print(f"Ready for inversion: {bert_path}")

   # 4. Inspect dataset
   print(f"Survey has {len(ert.electrodes)} electrodes")
   print(f"Survey has {len(ert.observations)} measurements")
   print(f"CRS: {ert.crs}")

Time-Lapse Surveys
~~~~~~~~~~~~~~~~~~

For time-lapse monitoring, process each timestep separately:

.. code-block:: python

   from pathlib import Path
   from datetime import datetime

   # Time-lapse data files
   data_files = [
       "2021-10-08_1400.ohm",
       "2021-10-09_1400.ohm",
       "2021-10-10_1400.ohm",
   ]

   # Process all timesteps
   bert_files = []
   for data_file in data_files:
       # Extract timestamp from filename
       timestamp = datetime.strptime(
           Path(data_file).stem, "%Y-%m-%d_%H%M"
       )
       
       # Load and process
       ert = load_ert_resipy(
           project_dir="data/ERT/E4D",
           data_file=f"data/ERT/E4D/{data_file}",
           instrument="E4D",
           crs="local",
           local_ref=LocalRef(origin_x=0.0, origin_y=0.0, azimuth_deg=90.0)
       )
       
       # One output folder per survey; each holds its own bert_data.dat
       bert_path = export_for_inversion(
           ert,
           outdir=f"results/time_lapse/survey_{timestamp.strftime('%Y%m%d_%H%M')}",
           fmt="pgimli",
       )
       bert_files.append(bert_path)

   print(f"Processed {len(bert_files)} time-lapse surveys")

Ground conductivity meters
--------------------------

Geonics EM31 surveys; see :ref:`em-ground-conductivity`.

.. automodule:: PyHydroGeophysX.data_processing.emi
   :members: read_geonics_g31, write_emi_csv

Magnetotellurics
----------------

``PyHydroGeophysX.data_processing.mt`` reads MT time series and transfer functions,
estimates impedances by robust processing, and inverts them; see
:doc:`/methods/mt` for an overview.

.. automodule:: PyHydroGeophysX.data_processing.mt
   :no-members:

Transfer functions and their files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: PyHydroGeophysX.data_processing.mt.transfer_function
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.io
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.edi
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.emtf_xml
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.zfile
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.jfile
   :members:
   :show-inheritance:

Instrument time series
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: PyHydroGeophysX.data_processing.mt.timeseries
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.phoenix
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.phoenix_legacy
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.metronix
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.zonge
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.lemi
   :members:
   :show-inheritance:

Processing
~~~~~~~~~~

.. automodule:: PyHydroGeophysX.data_processing.mt.spectra
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.robust
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.processing
   :members:
   :show-inheritance:

Analysis
~~~~~~~~

.. automodule:: PyHydroGeophysX.data_processing.mt.analysis
   :members:
   :show-inheritance:

Forward modelling and inversion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: PyHydroGeophysX.data_processing.mt.forward1d
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.inversion1d
   :members:
   :show-inheritance:

.. automodule:: PyHydroGeophysX.data_processing.mt.inversion2d
   :members:
   :show-inheritance:

See Also
~~~~~~~~

* :doc:`/getting_started`: Getting started guide
* :doc:`inversion`: ERT inversion module
* :doc:`/methods/mt`: magnetotellurics

Acknowledgments
~~~~~~~~~~~~~~~

When `ResIPy <https://gitlab.com/hkex/resipy>`_ is installed, an optional dependency under its own GPL-3.0 license, the ERT data processing module reads field data through it; without it, the package's own readers handle the formats listed in :doc:`/methods/ert`.

This module integrates with `pyGIMLi <https://www.pygimli.org/>`_, an open-source library for geophysical modeling and inversion developed by Carsten Rücker, Thomas Günther, Florian Wagner, and contributors.

**Citations:**

**RESIPY:**

Blanchy, G., Saneiyan, S., Boyd, J., McLachlan, P., & Binley, A. (2020). ResIPy, an intuitive open source software for complex geoelectrical inversion/modeling. *Computers & Geosciences*, 137, 104423. https://doi.org/10.1016/j.cageo.2020.104423

**pyGIMLi:**

Rücker, C., Günther, T., & Wagner, F. M. (2017). pyGIMLi: An open-source library for modelling and inversion in geophysics. *Computers & Geosciences*, 109, 106-123. https://doi.org/10.1016/j.cageo.2017.07.011
