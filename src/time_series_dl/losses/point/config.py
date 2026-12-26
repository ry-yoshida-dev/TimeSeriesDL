from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from deep_learning_loss import PointLoss

from .method import PointLossMethod


@dataclass(frozen=True, eq=False)
class PointLossConfig:
    """
    A point loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: huber, parameters: {delta: 0.5}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : PointLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: PointLossMethod = PointLossMethod.MSE
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        _ = self.build()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointLossConfig):
            return NotImplemented
        return self.build() == other.build()

    @override
    def __hash__(self) -> int:
        return hash(self.build())

    def build(self) -> PointLoss:
        """
        Build the loss.

        Returns
        -------
        PointLoss
            The loss.
        """
        return DataclassInitializer.build(self.method.loss_type, self.parameters)
