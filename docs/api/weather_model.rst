Weather model
=============

.. py:class:: samy_wgen.Site(latitude, longitude, elevation_m, stream_id, city=None)

   Geographic metadata and a stable nonnegative site stream identifier.
   Set the catalog city code for archives that will be used by the CLI.

.. py:function:: samy_wgen.fit_weather(observations, site, *, max_gap_hours=6)

   Fit complete calendar years of local hourly :doc:`../workflow/prepare` data
   with a DatetimeIndex. Returns a fitted weather model.

.. py:method:: samy_wgen.FittedWeather.generate(start, end, *, seed)

   Draw one stationary hourly DataFrame for inclusive start and end years.
   The simulation includes a warm-up year that is discarded before return.

.. py:function:: samy_wgen.save_model(path, model, *, include_reference=False, observations_sha256=None)

   Write a new numeric NPZ archive. Set ``include_reference=True`` for
   subsequent climate projection with the CLI.

.. py:function:: samy_wgen.load_model(path)

   Return the model and its optional climate reference. The archive stores
   arrays and JSON metadata and loads without pickle.
