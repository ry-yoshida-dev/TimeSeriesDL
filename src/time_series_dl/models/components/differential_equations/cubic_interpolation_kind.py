from enum import Enum

from .cubic_interpolator import CubicInterpolator
from .cubic_interpolators import HermiteCubicInterpolator, NaturalCubicInterpolator


class CubicInterpolationKind(Enum):
    """
    Piecewise cubic interpolation of the knots of a control path.

    Attributes
    ----------
    NATURAL
        Natural cubic spline, twice continuously differentiable but not causal.
    HERMITE
        Hermite cubic with backward differences, continuously differentiable and causal.
    """

    NATURAL = "natural"
    HERMITE = "hermite"

    def build(self) -> CubicInterpolator:
        """
        Build the interpolator.

        Returns
        -------
        CubicInterpolator
            The interpolator.
        """
        match self:
            case CubicInterpolationKind.NATURAL:
                return NaturalCubicInterpolator()
            case CubicInterpolationKind.HERMITE:
                return HermiteCubicInterpolator()
