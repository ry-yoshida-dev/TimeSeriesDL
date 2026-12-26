from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .masking import Masking
from .masking_method import MaskingMethod


@dataclass(frozen=True, eq=False)
class MaskingConfig:
    """
    A masking method and its parameters, as written in a config section.

    Builds from a section such as ``{method: patch, parameters: {ratio: 0.4}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    maskings.

    Attributes
    ----------
    method : MaskingMethod
        The masking, written by value.
    parameters : dict[str, object | None]
        Fields of the masking class; missing fields take their defaults.
    """

    method: MaskingMethod = MaskingMethod.GEOMETRIC
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        _ = self.build()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MaskingConfig):
            return NotImplemented
        return self.build() == other.build()

    @override
    def __hash__(self) -> int:
        return hash(self.build())

    def build(self) -> Masking:
        """
        Build the masking.

        Returns
        -------
        Masking
            The masking, such as ``GeometricMasking``.
        """
        return DataclassInitializer.build(self.method.masking_type, self.parameters)
