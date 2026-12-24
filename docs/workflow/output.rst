4. Export and inspect
=====================

The default directory is ``output/<City>/``. Check ``run.json`` for the site,
baseline, seed, scenario, model and climate file fingerprints, and the files
belonging to this run. Use separate directories to retain multiple results.

* ``weather_model.npz`` stores the fitted model and climate reference. Changes
  to the seed, horizon or scenario reuse the fit.
* ``weather.csv`` includes every hour, including February 29. Pressure is
  sea-level hPa, relative humidity is percent and specific humidity is kg/kg.
* ``EPW/`` contains one 8,760-hour file for each requested year in range.
  Export omits leap day and converts pressure to station Pa.
* ``DDY/`` contains design days for the available portions of 2021–2040,
  2041–2060 and 2071–2090. Check the actual years in each filename.

When observations are available, the pipeline also writes baseline design
days and tries to export a complete historical EPW. Reusing a fitted archive
alone skips historical exports.
