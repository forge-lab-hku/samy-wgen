3. Fit and project
==================

A switching autoregression drives daily temperature. Daily regressions
generate dewpoint, pressure, wind and clearness. Hourly regressions condition
on the daily drivers. The model uses independent random streams for the
weather sequence and the stationary calibration reference.

The climate input directory must contain four CSV files for the selected
city and model. For MPI the names are ``mpi_esm1_2_lr_historical.csv`` and
``mpi_esm1_2_lr_ssp245.csv``, each with a companion ending in ``_monthly.csv``.
Each file has a ``time`` column. Supply daily ``tas``, ``tasmax`` and ``tasmin``
in K, ``huss`` in kg/kg and ``psl`` in Pa. Supply monthly ``rsds`` in W/m²
and daily or monthly ``sfcWind`` in m/s.

For each target year Y, the model compares seasonal quantiles over Y−10
through Y+9 against the climate baseline. The last window is 2081–2100.
Daily temperature trends are aligned to the target year. Reconstruction
transfers daily changes to hourly weather and enforces moisture and radiation
constraints. See :doc:`../api/climate_signal`.
