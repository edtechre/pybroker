pybroker.ext.data module
========================

Daily US stock and ETF bars
---------------------------

Set the ``SOSO_API_KEY`` environment variable with a key from
`SoSoValue Develop <https://sosovalue.com/developer>`_. Choose dates within
your plan's history window. Each ticker can require multiple requests.

.. code-block:: python

   from pybroker.ext.data import SoSoValue

   bars = SoSoValue().query(
       ["AAPL", "SPY"], "2026-05-04", "2026-05-08", "1d", adjust="split"
   )

The ``date`` column represents the exchange-local trading day. Both bounds
are inclusive. The source skips provisional bars and leaves missing days
unfilled. Omit ``adjust`` for raw prices. The
`daily candles reference <https://sosovalue.com/developer/docs/reference/v3-candles>`_
describes split adjustments and the official close.

Available sources
-----------------

.. automodule:: pybroker.ext.data
   :members:
   :undoc-members:
   :show-inheritance:
