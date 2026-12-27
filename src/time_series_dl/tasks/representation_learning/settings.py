from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from data_scaler import ScalingMethod, ScalingMethodConfig
from parameter_validator import ParameterValidator

from ...models import ModelSettings
from ...models.interfaces.protocols.pretraining_network_builder import PretrainingNetworkBuilder
from ...training import TrainingSettings

if TYPE_CHECKING:
    from .learner import RepresentationLearner


@dataclass(frozen=True, kw_only=True)
class RepresentationLearnerSettings:
    """
    Everything needed to pretrain an encoder on unlabeled sequences, identical for every method.

    Attributes
    ----------
    model : ModelSettings
        Pretraining method and its encoder, such as ``ts2vec``, or ``sim_mtm`` with ``encoder: {architecture: tst}``.
    training : TrainingSettings
        Optimizer, epochs, early stopping and device.
    scaling : ScalingMethodConfig
        Per-channel scaling fitted on the training sequences.
    """

    model: ModelSettings
    training: TrainingSettings = field(default_factory=TrainingSettings)
    scaling: ScalingMethodConfig = field(default_factory=lambda: ScalingMethodConfig(ScalingMethod.STANDARD))

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ModelSettings, model=self.model)
        ParameterValidator.require_instances(TrainingSettings, training=self.training)
        ParameterValidator.require_instances(ScalingMethodConfig, scaling=self.scaling)
        _ = self.build_model()

    def build_model(self) -> PretrainingNetworkBuilder:
        """
        Build the parameters of the model.

        Returns
        -------
        PretrainingNetworkBuilder
            The parameters.

        Raises
        ------
        ValueError
            If the architecture does not support this task.
        """
        return self.model.build_pretraining_network_builder()

    def build(self) -> RepresentationLearner:
        """
        Build an unfitted representation learner.

        Returns
        -------
        RepresentationLearner
            The learner.

        Raises
        ------
        ValueError
            If the scaling strategy mixes channels.
        """
        from .learner import RepresentationLearner

        return RepresentationLearner(self)
