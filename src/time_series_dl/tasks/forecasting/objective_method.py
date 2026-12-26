from enum import Enum

from .objective import ForecastObjective
from .objectives import (
    GaussianObjective,
    LaplaceObjective,
    LowRankGaussianObjective,
    PointObjective,
    QuantileObjective,
    SampleObjective,
    StudentTObjective,
)


class ForecastObjectiveMethod(Enum):
    """
    What a forecast network predicts for each future value, written by value in a config section.

    Attributes
    ----------
    POINT
        One value, trained with a point loss.
    QUANTILE
        Several quantiles, trained with the pinball loss.
    GAUSSIAN
        A Gaussian distribution, trained with its negative log-likelihood.
    STUDENT_T
        A Student's t distribution, trained with its negative log-likelihood.
    LAPLACE
        A Laplace distribution, trained with its negative log-likelihood.
    LOW_RANK_GAUSSIAN
        A multivariate Gaussian over the channels with a low-rank covariance.
    SAMPLE
        An ensemble of sample paths; required by generative networks.
    """

    POINT = "point"
    QUANTILE = "quantile"
    GAUSSIAN = "gaussian"
    STUDENT_T = "student_t"
    LAPLACE = "laplace"
    LOW_RANK_GAUSSIAN = "low_rank_gaussian"
    SAMPLE = "sample"

    @property
    def objective_type(self) -> type[ForecastObjective]:
        """
        Get the objective class of the method.

        Returns
        -------
        type[ForecastObjective]
            The class, such as ``QuantileObjective``.
        """
        match self:
            case ForecastObjectiveMethod.POINT:
                return PointObjective
            case ForecastObjectiveMethod.QUANTILE:
                return QuantileObjective
            case ForecastObjectiveMethod.GAUSSIAN:
                return GaussianObjective
            case ForecastObjectiveMethod.STUDENT_T:
                return StudentTObjective
            case ForecastObjectiveMethod.LAPLACE:
                return LaplaceObjective
            case ForecastObjectiveMethod.LOW_RANK_GAUSSIAN:
                return LowRankGaussianObjective
            case ForecastObjectiveMethod.SAMPLE:
                return SampleObjective
