from enum import Enum

from .mask_sampler import MaskSampler
from .mask_samplers import GeometricMaskSampler, PatchMaskSampler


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
    def mask_sampler_type(self) -> type[MaskSampler]:
        """
        Get the mask sampler class of the method.

        Returns
        -------
        type[MaskSampler]
            The class, such as ``GeometricMaskSampler``.
        """
        match self:
            case MaskingMethod.GEOMETRIC:
                return GeometricMaskSampler
            case MaskingMethod.PATCH:
                return PatchMaskSampler
