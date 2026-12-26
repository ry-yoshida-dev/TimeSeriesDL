from enum import Enum

from .masking import Masking
from .maskings import GeometricMasking, PatchMasking


class MaskingMethod(Enum):
    """
    Random masks of masked-modeling pretraining, written by value in a config section.

    Attributes
    ----------
    GEOMETRIC
        Segments of geometrically distributed lengths in each channel, as in TST and SimMTM.
    PATCH
        Whole non-overlapping patches of every channel, as in the self-supervised PatchTST.
    """

    GEOMETRIC = "geometric"
    PATCH = "patch"

    @property
    def masking_type(self) -> type[Masking]:
        """
        Get the masking class of the method.

        Returns
        -------
        type[Masking]
            The class, such as ``GeometricMasking``.
        """
        match self:
            case MaskingMethod.GEOMETRIC:
                return GeometricMasking
            case MaskingMethod.PATCH:
                return PatchMasking
