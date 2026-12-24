Quick start
===========

From a checkout of the 0.3 development branch, use Python 3.10 or newer
and run the following commands.

.. code-block:: console

   python -m pip install -e ".[dev]"
   samy-run --help

Set up data access
------------------

The raw workflow uses ISD, NSRDB, ERA5-Land radiation and CMIP6 projections.
ISD needs no account. For NSRDB, obtain an
`API key <https://developer.nlr.gov/signup/>`_ and enter it with
``samy-download config``. For CMIP6 and ERA5-Land, register with the
`Copernicus Climate Data Store <https://cds.climate.copernicus.eu/>`_, accept
the licences for the datasets you need, and configure ``~/.cdsapirc`` as
described by CDS.

Run one city
------------

.. code-block:: console

   samy-run --city Miami

This retrieves missing inputs, fits the 1991–2010 baseline and projects one
hourly weather sequence from 2025 through 2100 under SSP2-4.5. The default
destination is ``output/Miami``. Supply ``--elevation`` in metres if the station
history is unavailable. For an offline run, add ``--skip-download``.

See :doc:`workflows` for the input and output contracts.
