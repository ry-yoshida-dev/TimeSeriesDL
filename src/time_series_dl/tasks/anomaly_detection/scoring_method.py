from enum import Enum


class AnomalyScoringMethod(Enum):
    """
    How an anomaly detector trains its model and scores time steps, written by value in a config section.

    Attributes
    ----------
    AUTOMATIC
        The model's own score if it builds an anomaly scoring network, otherwise its reconstruction error, otherwise
        its one-step-ahead forecast error, each with default parameters.
    NATIVE
        The model's own objective and anomaly score.
    RECONSTRUCTION_ERROR
        The point loss of reconstructing each window.
    FORECAST_ERROR
        The point loss of forecasting the steps after each window.
    """

    AUTOMATIC = "automatic"
    NATIVE = "native"
    RECONSTRUCTION_ERROR = "reconstruction_error"
    FORECAST_ERROR = "forecast_error"
