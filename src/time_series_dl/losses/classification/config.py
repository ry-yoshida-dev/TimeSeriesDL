from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from deep_learning_loss import ClassificationLoss

from .method import ClassificationLossMethod


@dataclass(frozen=True, eq=False)
class ClassificationLossConfig:
    """
    A classification loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: focal, parameters: {gamma: 2.0}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : ClassificationLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: ClassificationLossMethod = ClassificationLossMethod.CROSS_ENTROPY
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        _ = self.build()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClassificationLossConfig):
            return NotImplemented
        return self.build() == other.build()

    @override
    def __hash__(self) -> int:
        return hash(self.build())

    def build(self) -> ClassificationLoss:
        """
        Build the loss.

        Returns
        -------
        ClassificationLoss
            The loss.
        """
        return DataclassInitializer.build(self.method.loss_type, self.parameters)
