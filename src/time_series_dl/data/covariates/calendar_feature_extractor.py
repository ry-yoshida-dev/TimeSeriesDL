from dataclasses import dataclass

import numpy as np
from array_type import FloatArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from .calendar_feature import CalendarFeature


@dataclass(frozen=True, kw_only=True)
class CalendarFeatureExtractor:
    """
    Computes known covariates from the time stamps of a series.

    The chosen features become covariate channels in the order of ``CalendarFeature``.

    Attributes
    ----------
    is_minute_of_hour : bool
        Whether the minute within the hour is a feature.
    is_hour_of_day : bool
        Whether the hour within the day is a feature.
    is_day_of_week : bool
        Whether the day within the week is a feature.
    is_day_of_month : bool
        Whether the day within the month is a feature.
    is_day_of_year : bool
        Whether the day within the year is a feature.
    is_month_of_year : bool
        Whether the month within the year is a feature.

    Raises
    ------
    TypeError
        If a flag is not a boolean.
    ValueError
        If no feature is chosen.
    """

    is_minute_of_hour: bool = False
    is_hour_of_day: bool = True
    is_day_of_week: bool = True
    is_day_of_month: bool = True
    is_day_of_year: bool = True
    is_month_of_year: bool = False

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(
            is_minute_of_hour=self.is_minute_of_hour,
            is_hour_of_day=self.is_hour_of_day,
            is_day_of_week=self.is_day_of_week,
            is_day_of_month=self.is_day_of_month,
            is_day_of_year=self.is_day_of_year,
            is_month_of_year=self.is_month_of_year,
        )
        if not self.features:
            raise ValueError("at least one calendar feature is required.")

    @property
    def features(self) -> tuple[CalendarFeature, ...]:
        """
        Get the chosen features.

        Returns
        -------
        tuple[CalendarFeature, ...]
            The features, in the order of the covariate channels.
        """
        flags: dict[CalendarFeature, bool] = {
            CalendarFeature.MINUTE_OF_HOUR: self.is_minute_of_hour,
            CalendarFeature.HOUR_OF_DAY: self.is_hour_of_day,
            CalendarFeature.DAY_OF_WEEK: self.is_day_of_week,
            CalendarFeature.DAY_OF_MONTH: self.is_day_of_month,
            CalendarFeature.DAY_OF_YEAR: self.is_day_of_year,
            CalendarFeature.MONTH_OF_YEAR: self.is_month_of_year,
        }
        return tuple(feature for feature in CalendarFeature if flags[feature])

    def compute(self, timestamps: NDArray[np.datetime64]) -> FloatArray:
        """
        Compute the features of each time stamp.

        Parameters
        ----------
        timestamps : NDArray[np.datetime64]
            Time stamps with shape (length,); for ``Forecaster.forecast``, those of the series followed by those of the
            horizon.

        Returns
        -------
        FloatArray
            The features with shape (length, len(features)), usable as ``SeriesCovariates.known``.

        Raises
        ------
        TypeError
            If the values are not time stamps.
        ValueError
            If the time stamps are not 1-D or empty, or a time stamp is NaT.
        """
        array: NDArray[np.datetime64] = np.asarray(timestamps)
        if not np.issubdtype(array.dtype, np.datetime64):
            raise TypeError(f"timestamps must have a datetime64 dtype, got {array.dtype}")
        if array.ndim != 1 or array.size == 0:
            raise ValueError(f"timestamps must have a non-empty shape (length,), got {array.shape}")
        if np.any(np.isnat(array)):
            raise ValueError("timestamps contain NaT.")
        return np.stack([feature.encode(array) for feature in self.features], axis=1)
