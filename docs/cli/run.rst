samy-run
========

Each invocation generates one continuous sequence per city. The CLI accepts
full option names and whole calendar years.

.. code-block:: console

   samy-run --city Miami --gcm MPI --ssp ssp245 --seed 42 \
     --start 2025 --end 2050 --epw-years 2030,2050

Inputs
------

* ``--city`` accepts one or more ASCII codes from the packaged catalog.
* ``--data-dir`` defaults to ``data``. Use ``--isd-dir``, ``--nsrdb``,
  ``--era5-land`` or ``--cmip6-dir`` for explicit paths. For raw NSRDB,
  ``--nsrdb-time-basis`` accepts ``lst`` (default), ``utc`` or ``auto``.
* ``--isd-station`` selects a USAF-WBAN identifier or city-specific mappings
  such as ``Miami=722020-12839``. The default ``--isd-radius`` is 50 km.
* ``--baseline-start`` and ``--baseline-end`` default to 1991 and 2010.
  ``--prepare-only`` writes aligned observations without fitting or climate data.
* ``--observations`` takes an aligned CSV for one city. Include ``--elevation``
  in metres. Override the catalog coordinates together with ``--latitude``
  and ``--longitude``. The default ``--stream-id`` is the catalog city ID.
* ``--model`` takes a fitted NPZ archive for one city. Supply the same baseline
  years used for fitting. The archive supplies the location and random stream.

Projection and output
---------------------

* ``--start`` and ``--end`` default to 2025 and 2100. Year boundaries such as
  ``2025-01-01`` and ``2050-12-31`` are also accepted.
* ``--gcm`` selects MPI-ESM1-2-LR, CNRM-ESM2-1 or MRI-ESM2-0. If omitted,
  the first ``--cmip6-models`` entry is used, defaulting to MPI-ESM1-2-LR.
  ``--ssp`` accepts ssp126, ssp245 (default), ssp370 and ssp585.
* ``--seed`` is a nonnegative integer, default 0. Reuse it with the same
  model and date range for paired scenario comparisons.
* ``--epw-years`` defaults to ``2030,2050,2080``. Years outside the forecast
  are skipped. ``--out-dir`` overrides ``output/<City>``. For multiple cities,
  each receives a subdirectory. ``--overwrite`` bypasses intermediate caches.
* ``--skip-download`` disables retrieval. Limit sources with ``--download-data``.
  Use ``--download-years`` for ISD and NSRDB, ``--cmip6-experiments`` for CDS
  experiments and ``--cmip6-years`` to extend projection coverage.

See :doc:`../workflow/prepare` for observation units and :doc:`../workflow/output`
for file naming and cache behavior.
