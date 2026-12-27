from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from parameter_validator import ParameterValidator

from ....models import ModelSettings
from ....models.interfaces.protocols.irregular_interpolation_network_builder import IrregularInterpolationNetworkBuilder
from ....training import TrainingSettings
from .context_selection import ContextSelection

if TYPE_CHECKING:
    from .interpolator import IrregularInterpolator


@dataclass(frozen=True, kw_only=True)
class IrregularInterpolatorSettings:
    """
    Everything needed to train an interpolator or forecaster of irregularly sampled sequences, identical for every
    model. The training loss is the network's own, such as the negative evidence lower bound of the variational
    models.

    Attributes
    ----------
    model : ModelSettings
        Network architecture and its parameters, such as ``latent_ode``.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the observed training values; it must be invertible.
    context_selection : ContextSelection
        How training splits each sequence into context and targets.
    context_ratio : float
        Fraction of the observed values, or of the time range, that training gives as context; validation uses a
        fixed random selection.

    Raises
    ------
    ValueError
        If context_ratio is not in (0, 1).
    """

    model: ModelSettings
    training: TrainingSettings = field(default_factory=TrainingSettings)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))
    context_selection: ContextSelection = ContextSelection.RANDOM_OBSERVATIONS
    context_ratio: float = 0.5

    def __post_init__(self) -> None:
        ParameterValidator.require_real_numbers(context_ratio=self.context_ratio)
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(ScalingMethodConfig, scaling=self.scaling)
        ParameterValidator.require_instances(ContextSelection, context_selection=self.context_selection)
        _ = self.build_model()
        if not 0.0 < self.context_ratio < 1.0:
            raise ValueError(f"context_ratio must be in (0, 1), got {self.context_ratio}")

    def build_model(self) -> IrregularInterpolationNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        IrregularInterpolationNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_irregular_interpolation_network_builder()

    def build(self) -> IrregularInterpolator:
        """
        Build an unfitted interpolator.

        Returns
        -------
        IrregularInterpolator
            The interpolator.

        Raises
        ------
        ValueError
            If the scaling strategy mixes channels or is not invertible.
        """
        from .interpolator import IrregularInterpolator

        return IrregularInterpolator(self)
