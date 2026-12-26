from dataclasses import dataclass, field
from functools import cached_property
from typing import override

import torch
from deep_learning_loss import PointLoss
from parameter_validator import ParameterValidator
from torch import Tensor

from ....losses import PointLossConfig
from ..objective import ForecastObjective


@dataclass(frozen=True)
class PointObjective(ForecastObjective):
    """
    One predicted value per forecast value, trained with a point loss.

    Attributes
    ----------
    loss : PointLossConfig
        The training loss on the scaled values.
    """

    loss: PointLossConfig = field(default_factory=PointLossConfig)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(PointLossConfig, loss=self.loss)

    @cached_property
    def built_loss(self) -> PointLoss:
        """
        Get the training loss.

        Returns
        -------
        PointLoss
            The loss built from ``loss``.
        """
        return self.loss.build()

    @property
    @override
    def num_parameters(self) -> int:
        return 1

    @property
    @override
    def location_index(self) -> int:
        return 0

    @property
    @override
    def level_parameters(self) -> tuple[int, ...]:
        return (0,)

    @property
    @override
    def scale_parameters(self) -> tuple[int, ...]:
        return ()

    @property
    @override
    def quantile_levels(self) -> tuple[float, ...]:
        return ()

    @override
    def constrain(self, raw: Tensor) -> Tensor:
        return raw

    @override
    def compute_loss(self, parameters: Tensor, targets: Tensor) -> Tensor:
        return self.built_loss.compute(parameters[..., 0], targets)

    @override
    def compute_point(self, parameters: Tensor) -> Tensor:
        return parameters[..., 0]

    @override
    def compute_quantiles(self, parameters: Tensor) -> Tensor:
        return parameters[..., :0]

    @override
    def sample(self, parameters: Tensor, num_samples: int, generator: torch.Generator | None = None) -> Tensor:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        return parameters[..., 0].unsqueeze(1).expand(-1, num_samples, -1, -1)
