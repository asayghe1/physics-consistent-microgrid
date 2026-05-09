"""Probabilistic forecasting (TFT, Section VIII).

This module is a *stub*. Our experiments use the TFT implementation from
`pytorch-forecasting` with the standard quantile loss. Because the trained
weights are produced from licensed data (Pecan Street, NSRDB, ERCOT), we
do not redistribute them.

To use a real TFT in your own experiments:

    pip install "pcrl-microgrid[forecast]"
    # then implement a loader for your data and train your own TFT

The provided `QuantileForecaster` class is a simple Gaussian baseline that
satisfies the same interface so the rest of the pipeline runs end-to-end.
"""
