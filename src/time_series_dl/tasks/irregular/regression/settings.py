from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from deep_learning_loss import PointLossConfig
from parameter_validator import ParameterValidator

from ....models import ModelSettings
from ....models.interfaces.protocols.irregular_summary_network_builder import IrregularSummaryNetworkBuilder
from ....training import TrainingSettings

if TYPE_CHECKING:
    from .regressor import IrregularSequenceRegressor


@dataclass(frozen=True, kw_only=True)
class IrregularRegressorSettings:
    """
    Everything needed to train a regressor of irregularly sampled sequences, identical for every model.

    Attributes
    ----------
    model : ModelSettings
        Network architecture and its parameters, such as ``neural_cde``.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    loss : PointLossConfig
        Training loss on the scaled targets, such as ``HuberLoss(delta=0.5)``.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the observed training values.
    target_scaling : ScalingMethodConfig
        Per-output scaling of the targets, fitted on the training targets; it must be invertible.
    """

    model: ModelSettings
    training: TrainingSettings = field(default_factory=TrainingSettings)
    loss: PointLossConfig = field(default_factory=PointLossConfig)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))
    target_scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(PointLossConfig, loss=self.loss)
        ParameterValidator.require_instances(
            ScalingMethodConfig, scaling=self.scaling, target_scaling=self.target_scaling
        )
        _ = self.build_model()

    def build_model(self) -> IrregularSummaryNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        IrregularSummaryNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_irregular_summary_network_builder()

    def build(self) -> IrregularSequenceRegressor:
        """
        Build an unfitted regressor.

        Returns
        -------
        IrregularSequenceRegressor
            The regressor.

        Raises
        ------
        ValueError
            If a scaling strategy mixes channels, or the target scaling is not invertible.
        """
        from .regressor import IrregularSequenceRegressor

        return IrregularSequenceRegressor(self)
