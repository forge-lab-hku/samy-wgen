2. Prepare observations
=======================

.. code-block:: console

   samy-run --city Miami --prepare-only

Station observations are aggregated by UTC hour and shifted to fixed local
standard time. An offset of +5.5 hours retains the 30-minute timestamp.
The pipeline aligns ERA5-Land radiation with NSRDB at its actual observation
times. Calibration uses only the training period. A calibrated local CSV
with ``DATE,GHI,DNI,DHI`` can be supplied through ``--nsrdb``.

The output ``observations.csv`` retains all hours, including leap days and
missing cells. For a prepared file, specify ``--observations`` and the station
elevation. Include the following columns.

* ``DATE`` in fixed local standard time without a timezone suffix.
* ``temp`` and ``dewpoint`` in °C, ``wind_speed`` in m/s and ``pressure``
  as sea-level hPa.
* ``GHI``, ``DNI`` and ``DHI`` in W/m² with consistent solar geometry.

Training interpolates bounded meteorological gaps up to six hours. Long
gaps and invalid radiation cannot supply training pairs. Sites with sparse
pressure observations may need a quality-controlled series prepared upstream.
